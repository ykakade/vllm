# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import vllm.utils.flashinfer as fi


def _make_exe(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o755)


@pytest.fixture
def default_cuda_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Hide any real toolkit, keep ninja on PATH, redirect /usr/local/cuda."""
    for var in ("CUDA_HOME", "CUDA_PATH", "FLASHINFER_NVCC"):
        monkeypatch.delenv(var, raising=False)
    _make_exe(tmp_path / "venv" / "bin" / "ninja")
    monkeypatch.setenv("PATH", str(tmp_path / "venv" / "bin"))
    home = tmp_path / "usr_local_cuda"
    monkeypatch.setattr(fi, "_DEFAULT_CUDA_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def flashinfer_without_cubin(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pretend flashinfer-python is installed without flashinfer-cubin."""
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: (
            object() if name == "flashinfer" else real_find_spec(name, *args)
        ),
    )
    monkeypatch.setattr(fi, "has_flashinfer_cubin", lambda: False)
    fi.has_flashinfer.cache_clear()
    fi.flashinfer_disabled_reason.cache_clear()
    yield
    fi.has_flashinfer.cache_clear()
    fi.flashinfer_disabled_reason.cache_clear()


def test_has_flashinfer_finds_toolkit_off_path(default_cuda_home: Path):
    """Bare-metal installs keep nvcc in /usr/local/cuda, off PATH, which is
    where FlashInfer's JIT finds it."""
    _make_exe(default_cuda_home / "bin" / "nvcc")
    assert fi.has_flashinfer()


def test_has_flashinfer_requires_ninja(
    default_cuda_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """FlashInfer runs `ninja` from PATH, which lacks the venv's bin directory
    when vLLM is launched without activating the venv."""
    _make_exe(tmp_path / "cuda" / "bin" / "nvcc")
    monkeypatch.setenv("PATH", str(tmp_path / "cuda" / "bin"))
    assert not fi.has_flashinfer()


def _install(site: Path, name: str, version: str, entry_points: str = "") -> None:
    dist_info = site / f"{name}-{version}.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    (dist_info / "entry_points.txt").write_text(entry_points)


@pytest.mark.parametrize(
    "jit_cache_version,has_provider,expected",
    [
        ("0.7.7+cu130", True, True),
        ("0.7.7+cu130", False, False),
        ("0.7.6+cu130", True, False),
        (None, False, False),
    ],
)
def test_has_flashinfer_without_runtime_compile(
    default_cuda_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    jit_cache_version: str | None,
    has_provider: bool,
    expected: bool,
):
    """Only a matching flashinfer-jit-cache with a provider package counts, not
    flashinfer-cubin or a toolkit that happens to be present."""
    _make_exe(default_cuda_home / "bin" / "nvcc")
    monkeypatch.setattr(fi, "has_flashinfer_cubin", lambda: True)
    site = tmp_path / "site"
    _install(site, "flashinfer_python", "0.7.7")
    if jit_cache_version is not None:
        _install(site, "flashinfer_jit_cache", jit_cache_version)
    if has_provider:
        _install(
            site,
            "flashinfer_jit_cache_provider",
            "0.7.7",
            "[flashinfer.jit_cache.providers]\nsm90 = provider:get\n",
        )
    monkeypatch.setattr(sys, "path", [str(site)])
    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_COMPILE", "0")

    assert fi.has_flashinfer() is expected
    reason = fi.flashinfer_disabled_reason()
    assert (reason is None) is expected
    if reason is not None:
        assert "VLLM_ALLOW_RUNTIME_COMPILE=0" in reason
