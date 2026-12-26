# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared constants, lazy imports and helpers for the NIXL connector."""

import contextlib
import hashlib
import hmac
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import zmq
from zmq.auth.thread import ThreadAuthenticator
from zmq.utils import z85

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import TransferId
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

# Supported platforms and types of kv transfer buffer.
# {device: tuple of supported kv buffer types}
_NIXL_SUPPORTED_DEVICE = {
    "cuda": (
        "cuda",
        "cpu",
    ),
    "tpu": ("cpu",),
    "xpu": (
        "cpu",
        "xpu",
    ),
    "cpu": ("cpu",),
}
# support for oot platform by providing mapping in current_platform
_NIXL_SUPPORTED_DEVICE.update(current_platform.get_nixl_supported_devices())


_MIN_HANDSHAKE_SECRET_BYTES = 32


@dataclass(frozen=True)
class HandshakeKeys:
    """Z85-encoded CurveZMQ keypair, the same for every holder of the secret."""

    public: bytes
    secret: bytes = field(repr=False)

    def callback(self, domain: str, key: bytes) -> bool:
        """ZAP credentials provider: accept only peers that hold the secret."""
        return hmac.compare_digest(key, self.public)


def load_handshake_keys() -> HandshakeKeys | None:
    """Derive the side channel's keys from `VLLM_NIXL_HANDSHAKE_SECRET_FILE`.

    Returns:
        The keys, or `None` when the handshake is not authenticated.

    Raises:
        ValueError: The secret is too short.
        RuntimeError: libzmq was built without CurveZMQ.

    """
    path = envs.VLLM_NIXL_HANDSHAKE_SECRET_FILE
    if path is None:
        return None
    secret = Path(path).read_bytes().strip()
    if len(secret) < _MIN_HANDSHAKE_SECRET_BYTES:
        raise ValueError(
            f"The NIXL handshake secret in {path!r} must have at least "
            f"{_MIN_HANDSHAKE_SECRET_BYTES} bytes, got {len(secret)}. "
            "Generate one with `openssl rand -hex 32`."
        )
    if not zmq.has("curve"):
        raise RuntimeError(
            "VLLM_NIXL_HANDSHAKE_SECRET_FILE needs a libzmq with CurveZMQ support"
        )
    secret_key = z85.encode(
        hmac.digest(secret, b"vllm-nixl-handshake-curve-v1", hashlib.sha256)
    )
    return HandshakeKeys(zmq.curve_public(secret_key), secret_key)


# TODO: merge with vllm.utils.network_utils.zmq_socket_ctx
@contextlib.contextmanager
def zmq_ctx(
    socket_type: Any, addr: str, keys: HandshakeKeys | None = None
) -> Generator[zmq.Socket]:
    """Context manager for a ZMQ socket.

    With `keys`, the connection is encrypted and both ends must hold them.
    """
    if socket_type not in (zmq.ROUTER, zmq.REQ):
        raise ValueError(f"Unexpected socket type: {socket_type}")

    ctx: zmq.Context | None = None
    authenticator: ThreadAuthenticator | None = None
    try:
        ctx = zmq.Context()  # type: ignore[attr-defined]
        if keys is not None:
            if socket_type == zmq.ROUTER:
                authenticator = ThreadAuthenticator(ctx)
                authenticator.configure_curve_callback(credentials_provider=keys)
                authenticator.start()
                ctx.setsockopt(zmq.CURVE_SERVER, 1)
            else:
                ctx.setsockopt(zmq.CURVE_SERVERKEY, keys.public)
                ctx.setsockopt(zmq.CURVE_PUBLICKEY, keys.public)
            ctx.setsockopt(zmq.CURVE_SECRETKEY, keys.secret)
        yield make_zmq_socket(
            ctx=ctx, path=addr, socket_type=socket_type, bind=socket_type == zmq.ROUTER
        )
    finally:
        if authenticator is not None:
            authenticator.stop()
        if ctx is not None:
            ctx.destroy(linger=0)


def get_representative_spec_type(group: KVCacheGroup) -> type[KVCacheSpec]:
    return type(next(iter(group.kv_cache_specs.values())))


def get_dcp_replicated_group_ids(groups: Sequence[KVCacheGroup]) -> set[int]:
    """MLA groups held whole on every DCP rank, e.g. a draft running at DCP=1
    under a DCP target."""
    return {
        i
        for i, group in enumerate(groups)
        if issubclass(get_representative_spec_type(group), MLAAttentionSpec)
        and not group.dcp_sharded
    }


def _is_attention_spec(spec_type: type[KVCacheSpec]) -> bool:
    return issubclass(spec_type, AttentionSpec)


def _is_ssm_spec(spec_type: type[KVCacheSpec]) -> bool:
    return issubclass(spec_type, MambaSpec)


def kv_lease_extension(kv_lease_duration: int) -> int:
    """Seconds a heartbeat extends a KV lease by (P's renewal and D's model)."""
    return kv_lease_duration * 2 // 3


def get_transfer_id(kv_transfer_params: dict[str, Any]) -> TransferId | None:
    """Id the router sets on the prefill and decode request of one dispatch."""
    transfer_id = kv_transfer_params.get("transfer_id")
    if isinstance(transfer_id, str) and transfer_id:
        return transfer_id
    return None
