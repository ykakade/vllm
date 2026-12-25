// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Orientation tags that `llm-multimodal` leaves unapplied.
//!
//! `llm-multimodal` turns an image by the Exif data its decoders report. Pillow,
//! which the Python frontend uses, also reads a PNG's `eXIf` chunk behind the
//! pixels, the Exif profile ImageMagick writes to a PNG text chunk, and XMP.
//! Delete this module once `llm-multimodal` reads them.

use std::borrow::Cow;
use std::io::Read as _;

use image::metadata::Orientation;
use memchr::memmem;

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
const JPEG_SIGNATURE: &[u8] = b"\xff\xd8";
const EXIF_HEADER: &[u8] = b"Exif\0\0";
const XMP_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// Bound on the inflated size of a PNG text chunk, the same as Pillow's.
const MAX_TEXT_BYTES: u64 = 1 << 20;

/// The orientation a file states only where `llm-multimodal` does not look, or
/// `None` when there is none or the decoded image already has it applied.
///
/// As in Pillow, XMP counts only when the Exif data states no orientation.
pub(super) fn unapplied_orientation(bytes: &[u8]) -> Option<Orientation> {
    if let Some(chunks) = bytes.strip_prefix(PNG_SIGNATURE) {
        png_orientation(chunks)
    } else if let Some(segments) = bytes.strip_prefix(JPEG_SIGNATURE) {
        jpeg_orientation(segments)
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        webp_orientation(&bytes[12..])
    } else {
        None
    }
}

fn png_orientation(mut chunks: &[u8]) -> Option<Orientation> {
    let (mut exif, mut profile, mut xmp) = (None, None, None);
    let mut behind_pixels = false;
    while let Some((length, rest)) = chunks.split_first_chunk()
        && let Some((kind, rest)) = rest.split_first_chunk::<4>()
        && let Some((data, rest)) = rest.split_at_checked(u32::from_be_bytes(*length) as usize)
    {
        match kind {
            b"IDAT" => behind_pixels = true,
            b"eXIf" if !behind_pixels && Orientation::from_exif_chunk(data).is_some() => {
                return None;
            }
            b"eXIf" => exif = Some(data),
            b"tEXt" | b"zTXt" | b"iTXt" => match split_at_nul(data) {
                Some((b"Raw profile type exif", text)) => profile = Some((kind, text)),
                Some((b"XML:com.adobe.xmp", text)) => xmp = Some((kind, text)),
                _ => {}
            },
            _ => {}
        }
        // Skip the checksum.
        chunks = rest.get(4..).unwrap_or_default();
    }

    match (exif, profile) {
        (Some(exif), _) => Orientation::from_exif_chunk(exif),
        (None, Some((kind, text))) => png_text(kind, text).and_then(|text| {
            let exif = raw_profile(&text)?;
            Orientation::from_exif_chunk(exif.strip_prefix(EXIF_HEADER).unwrap_or(&exif))
        }),
        (None, None) => None,
    }
    .or_else(|| xmp_orientation(&png_text(xmp?.0, xmp?.1)?))
}

fn jpeg_orientation(mut segments: &[u8]) -> Option<Orientation> {
    let mut xmp = None;
    while let Some((0xff, rest)) = segments.split_first()
        && let Some((&marker, rest)) = rest.split_first()
    {
        segments = match marker {
            // A fill byte in front of the marker.
            0xff => &segments[1..],
            // Start of scan or end of image: the header is over.
            0xda | 0xd9 => break,
            _ => {
                let Some((length, _)) = rest.split_first_chunk() else {
                    break;
                };
                let length = u16::from_be_bytes(*length) as usize;
                let Some(body) = rest.get(2..length) else {
                    break;
                };
                if marker == 0xe1 {
                    if let Some(exif) = body.strip_prefix(EXIF_HEADER)
                        && Orientation::from_exif_chunk(exif).is_some()
                    {
                        return None;
                    }
                    xmp = body.strip_prefix(XMP_HEADER).or(xmp);
                }
                &rest[length..]
            }
        };
    }
    xmp_orientation(xmp?)
}

fn webp_orientation(mut chunks: &[u8]) -> Option<Orientation> {
    let mut xmp = None;
    while let Some((kind, rest)) = chunks.split_first_chunk::<4>()
        && let Some((length, rest)) = rest.split_first_chunk()
        && let Some((data, rest)) = rest.split_at_checked(u32::from_le_bytes(*length) as usize)
    {
        match kind {
            b"EXIF" if Orientation::from_exif_chunk(data).is_some() => return None,
            b"XMP " => xmp = Some(data),
            _ => {}
        }
        // Chunks are padded to an even length.
        chunks = rest.get(data.len() % 2..).unwrap_or_default();
    }
    xmp_orientation(xmp?)
}

fn split_at_nul(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let end = memchr::memchr(0, data)?;
    Some((&data[..end], &data[end + 1..]))
}

/// The text of a PNG text chunk, from its data behind the keyword.
fn png_text<'a>(kind: &[u8; 4], data: &'a [u8]) -> Option<Cow<'a, [u8]>> {
    let (compressed, text) = match kind {
        b"tEXt" => (false, data),
        b"zTXt" => (true, data.get(1..)?),
        _ => {
            let (&[compressed, _method], rest) = data.split_first_chunk()?;
            let (_language, rest) = split_at_nul(rest)?;
            let (_translated_keyword, text) = split_at_nul(rest)?;
            (compressed != 0, text)
        }
    };
    if !compressed {
        return Some(text.into());
    }
    let mut inflated = Vec::new();
    flate2::read::ZlibDecoder::new(text)
        .take(MAX_TEXT_BYTES)
        .read_to_end(&mut inflated)
        .ok()?;
    Some(inflated.into())
}

/// The bytes of an ImageMagick raw profile: an empty line, the profile's name
/// and its length, a line each, then the data in hexadecimal.
fn raw_profile(text: &[u8]) -> Option<Vec<u8>> {
    let digits = text.splitn(4, |&byte| byte == b'\n').nth(3)?;
    let digits: Vec<u8> =
        digits.iter().copied().filter(|byte| !byte.is_ascii_whitespace()).collect();
    hex::decode(digits).ok()
}

/// The orientation an XMP packet states, as an attribute or as an element.
fn xmp_orientation(xmp: &[u8]) -> Option<Orientation> {
    const NAME: &[u8] = b"tiff:Orientation";
    let digit = memmem::find_iter(xmp, NAME).find_map(|at| match &xmp[at + NAME.len()..] {
        [b'=', b'"', digit @ b'0'..=b'9', ..] | [b'>', digit @ b'0'..=b'9', ..] => Some(digit),
        _ => None,
    })?;
    Orientation::from_exif(digit - b'0')
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write as _};

    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use llm_multimodal::MediaContentPart;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;

    use super::super::tests::{QWEN3_IMAGE_PAD_ID, qwen3_vl_info};

    fn encode(image: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, format).unwrap();
        bytes.into_inner()
    }

    fn exif(orientation: u8) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        tiff.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
        tiff
    }

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    /// Add a chunk to a PNG, in front of its pixels or behind them.
    fn with_png_chunk(png: &[u8], behind_pixels: bool, kind: &[u8], data: &[u8]) -> Vec<u8> {
        let body = [kind, data].concat();
        let mut crc = flate2::Crc::new();
        crc.update(&body);
        let length = (data.len() as u32).to_be_bytes();
        let chunk = [&length[..], &body, &crc.sum().to_be_bytes()].concat();
        // The IHDR chunk ends at byte 33; the IEND chunk is the last 12 bytes.
        let at = if behind_pixels { png.len() - 12 } else { 33 };
        [&png[..at], &chunk, &png[at..]].concat()
    }

    fn with_app1(jpeg: &[u8], body: &[u8]) -> Vec<u8> {
        let length = (body.len() as u16 + 2).to_be_bytes();
        [&jpeg[..2], b"\xff\xe1", &length, body, &jpeg[2..]].concat()
    }

    /// Put a WebP of one chunk in the extended format, with one more chunk.
    fn with_webp_chunk(webp: &[u8], image: &DynamicImage, kind: &[u8], data: &[u8]) -> Vec<u8> {
        let flags = if kind == b"EXIF" { 0x08 } else { 0x04 };
        let mut body = b"WEBPVP8X\x0a\0\0\0".to_vec();
        body.extend([flags, 0, 0, 0]);
        body.extend(&(image.width() - 1).to_le_bytes()[..3]);
        body.extend(&(image.height() - 1).to_le_bytes()[..3]);
        body.extend(&webp[12..]);
        body.extend([kind, &(data.len() as u32).to_le_bytes(), data].concat());
        body.resize(body.len().next_multiple_of(2), 0);
        [b"RIFF", &(body.len() as u32).to_le_bytes()[..], &body].concat()
    }

    /// The orientation reaches the encoder input and the prompt wherever the
    /// file states it, and is applied once when the file states it twice.
    #[tokio::test]
    async fn images_reach_the_encoder_upright() {
        let info = qwen3_vl_info();
        let encoder_input = async |data: Vec<u8>| {
            let media = MediaContentPart::ImageData {
                data,
                mime_type: None,
                uuid: None,
                detail: None,
            };
            let mut tokens = vec![11, QWEN3_IMAGE_PAD_ID, 12];
            let mut features = info
                .prepare_multimodal(vec![media], &mut tokens, ModelDtype::Float32, None, None)
                .await
                .unwrap();
            (features.remove(0).data, tokens)
        };

        let stored: DynamicImage =
            RgbImage::from_fn(128, 64, |x, y| Rgb([x as u8 * 2, y as u8 * 4, 0])).into();
        let png = encode(&stored, ImageFormat::Png);
        let jpeg = encode(&stored, ImageFormat::Jpeg);
        let webp = encode(&stored, ImageFormat::WebP);

        let xmp = br#"<rdf:Description tiff:Orientation="6"/>"#;
        let xmp_element = b"<tiff:Orientation>6</tiff:Orientation>";
        let exif_segment = |orientation| [b"Exif\0\0", &exif(orientation)[..]].concat();
        let xmp_segment = [super::XMP_HEADER, xmp].concat();
        let profile = hex::encode(exif_segment(6));
        let profile = format!("\nexif\n      32\n{}\n{}\n", &profile[..40], &profile[40..]);
        let text = [b"Raw profile type exif\0", profile.as_bytes()].concat();
        let ztxt = [b"Raw profile type exif\0\0", &zlib(profile.as_bytes())[..]].concat();
        let itxt = [&b"XML:com.adobe.xmp\0\0\0\0\0"[..], xmp].concat();
        let itxt_zlib = [&b"XML:com.adobe.xmp\0\x01\0\0\0"[..], &zlib(xmp_element)].concat();

        let mut wrong = Vec::new();
        let upright = encoder_input(encode(&stored.rotate90(), ImageFormat::Png)).await;
        let xmp_png = with_png_chunk(&png, false, b"iTXt", &itxt);
        for (name, file) in [
            ("eXIf", with_png_chunk(&png, false, b"eXIf", &exif(6))),
            (
                "eXIf behind the pixels",
                with_png_chunk(&png, true, b"eXIf", &exif(6)),
            ),
            (
                "raw profile, tEXt",
                with_png_chunk(&png, false, b"tEXt", &text),
            ),
            (
                "raw profile, zTXt",
                with_png_chunk(&png, false, b"zTXt", &ztxt),
            ),
            ("PNG XMP", xmp_png.clone()),
            (
                "PNG XMP, compressed",
                with_png_chunk(&png, true, b"iTXt", &itxt_zlib),
            ),
            (
                "PNG eXIf and XMP",
                with_png_chunk(&xmp_png, false, b"eXIf", &exif(6)),
            ),
            (
                "WebP EXIF",
                with_webp_chunk(&webp, &stored, b"EXIF", &exif(6)),
            ),
            ("WebP XMP", with_webp_chunk(&webp, &stored, b"XMP ", xmp)),
        ] {
            if encoder_input(file).await != upright {
                wrong.push(name);
            }
        }

        // JPEG loses detail, so its reference is the same scan with an Exif tag.
        let upright = encoder_input(with_app1(&jpeg, &exif_segment(6))).await;
        assert!(encoder_input(jpeg.clone()).await != upright);
        let xmp_jpeg = with_app1(&jpeg, &xmp_segment);
        let both = with_app1(&xmp_jpeg, &exif_segment(6));
        for (name, file) in [("JPEG XMP", xmp_jpeg), ("JPEG Exif and XMP", both)] {
            if encoder_input(file).await != upright {
                wrong.push(name);
            }
        }
        assert_eq!(wrong, [""; 0]);

        // An Exif orientation of 1 wins over XMP: the image is upright as stored.
        let as_stored = encoder_input(png).await;
        let exif_wins = with_png_chunk(&xmp_png, true, b"eXIf", &exif(1));
        assert!(encoder_input(exif_wins).await == as_stored);
    }
}
