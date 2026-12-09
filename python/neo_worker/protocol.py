"""Canonical Neo wire protocol hashing & M31 quantization with bit-exact Rust parity."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

M31_PRIME = (1 << 31) - 1
WIREGATE_DIM = 64

# --- Reference pure-Python BLAKE3-256 (RFC / official spec, zero native dependency) ---
_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_CHUNK_START = 1 << 0
_CHUNK_END = 1 << 1
_PARENT = 1 << 2
_ROOT = 1 << 3
_BLOCK_LEN = 64
_CHUNK_LEN = 1024
_MASK32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _MASK32)) & _MASK32


def _g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _MASK32
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _MASK32
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _compress(
    cv: tuple[int, ...],
    block: bytes,
    counter: int,
    block_len: int,
    flags: int,
) -> list[int]:
    m = list(struct.unpack("<16I", block))
    state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        _IV[0],
        _IV[1],
        _IV[2],
        _IV[3],
        counter & _MASK32,
        (counter >> 32) & _MASK32,
        block_len & _MASK32,
        flags & _MASK32,
    ]
    for r in range(7):
        _g(state, 0, 4, 8, 12, m[0], m[1])
        _g(state, 1, 5, 9, 13, m[2], m[3])
        _g(state, 2, 6, 10, 14, m[4], m[5])
        _g(state, 3, 7, 11, 15, m[6], m[7])
        _g(state, 0, 5, 10, 15, m[8], m[9])
        _g(state, 1, 6, 11, 12, m[10], m[11])
        _g(state, 2, 7, 8, 13, m[12], m[13])
        _g(state, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[p] for p in _MSG_PERM]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= cv[i]
    return state


def _chunk_cv(chunk: bytes, chunk_counter: int, is_root: bool) -> tuple[int, ...]:
    cv = _IV
    n_blocks = max(1, (len(chunk) + _BLOCK_LEN - 1) // _BLOCK_LEN)
    for b_idx in range(n_blocks):
        start = b_idx * _BLOCK_LEN
        raw = chunk[start : start + _BLOCK_LEN]
        padded = raw.ljust(_BLOCK_LEN, b"\x00")
        flags = 0
        if b_idx == 0:
            flags |= _CHUNK_START
        if b_idx == n_blocks - 1:
            flags |= _CHUNK_END
            if is_root:
                flags |= _ROOT
        out = _compress(cv, padded, chunk_counter, len(raw), flags)
        cv = tuple(out[:8])
    return cv


def _parent_cv(left: tuple[int, ...], right: tuple[int, ...], is_root: bool) -> tuple[int, ...]:
    block = struct.pack("<16I", *left, *right)
    flags = _PARENT | (_ROOT if is_root else 0)
    return tuple(_compress(_IV, block, 0, _BLOCK_LEN, flags)[:8])


def blake3_hash(data: bytes) -> bytes:
    """Bit-exact BLAKE3-256 digest matching Rust `blake3::hash`."""
    if len(data) <= _CHUNK_LEN:
        return struct.pack("<8I", *_chunk_cv(data, 0, is_root=True))

    cv_stack: list[tuple[int, ...]] = []
    n_chunks = (len(data) + _CHUNK_LEN - 1) // _CHUNK_LEN
    for idx in range(n_chunks):
        chunk = data[idx * _CHUNK_LEN : (idx + 1) * _CHUNK_LEN]
        cv = _chunk_cv(chunk, idx, is_root=False)
        if idx < n_chunks - 1:
            total = idx + 1
            while (total & 1) == 0:
                cv = _parent_cv(cv_stack.pop(), cv, is_root=False)
                total >>= 1
            cv_stack.append(cv)
        else:
            while len(cv_stack) > 1:
                cv = _parent_cv(cv_stack.pop(), cv, is_root=False)
            cv = _parent_cv(cv_stack.pop(), cv, is_root=True)
            return struct.pack("<8I", *cv)
    raise AssertionError("unreachable")


def hash_domain(domain: bytes, payload: bytes) -> bytes:
    return blake3_hash(domain + b"\x00" + payload)


def compute_commit_hash(
    worker_id: bytes,
    epoch_id: int,
    delta_blob_root: bytes,
    commit_nonce: bytes,
) -> bytes:
    if len(worker_id) != 32 or len(delta_blob_root) != 32 or len(commit_nonce) != 32:
        raise ValueError("digest fields must be 32 bytes")
    buf = worker_id + struct.pack("<Q", epoch_id) + delta_blob_root + commit_nonce
    return hash_domain(b"neo.v1.commit", buf)


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    if not leaves:
        return hash_domain(b"neo.v1.merkle.empty", b"")
    level = [hash_domain(b"neo.v1.merkle.leaf", leaf) for leaf in leaves]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hash_domain(b"neo.v1.merkle.node", left + right))
        level = nxt
    return level[0]


def _canonical_f32_le(val: float) -> bytes:
    if not math.isfinite(val):
        raise ValueError("non-finite float")
    f32 = struct.unpack("<f", struct.pack("<f", val))[0]
    if f32 == 0.0:
        f32 = 0.0
    return struct.pack("<f", f32)


def _round_half_away_from_zero(x: float) -> int:
    # Matches Rust f64::round() (halfway cases away from 0.0)
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def quantize_f32_to_m31(val: float, scale: float) -> int:
    if not math.isfinite(val) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("non-finite quantization input")
    f32 = struct.unpack("<f", struct.pack("<f", val))[0]
    scaled = _round_half_away_from_zero(float(f32) * scale)
    max_mag = M31_PRIME // 2
    clamped = max(-max_mag, min(max_mag, scaled))
    return ((clamped % M31_PRIME) + M31_PRIME) % M31_PRIME


def quantize_wiregate_q31(vec: Sequence[float], scale: float) -> list[int]:
    if len(vec) != WIREGATE_DIM:
        raise ValueError(f"expected {WIREGATE_DIM} floats, got {len(vec)}")
    return [quantize_f32_to_m31(v, scale) for v in vec]


class DeltaCodec(IntEnum):
    LORA_INT8 = 0
    SPARSE_LOCO_TOPK = 1
    DEMO_DCT = 2
    STREAMING_CHUNK = 3


@dataclass(frozen=True)
class NeoDeltaEnvelopePayload:
    epoch_id: int
    base_epoch_id: int
    worker_id: bytes
    commit_nonce: bytes
    biscuit_grant: bytes
    local_steps_k: int
    dataset_commit: bytes
    toploc_digests: Sequence[bytes]
    checkpoint_tree_root: bytes
    codec: DeltaCodec
    delta_blob_root: bytes
    ef_residual_commit: bytes
    wiregate_vec: Sequence[float]
    zk_proof: bytes


def envelope_signing_digest(env: NeoDeltaEnvelopePayload) -> bytes:
    if len(env.wiregate_vec) != WIREGATE_DIM:
        raise ValueError(f"wiregate_vec must have length {WIREGATE_DIM}")
    toploc_root = merkle_root(env.toploc_digests)
    biscuit_hash = hash_domain(b"neo.v1.biscuit", env.biscuit_grant)
    zk_hash = hash_domain(b"neo.v1.zk_proof", env.zk_proof)
    parts = [
        struct.pack("<QQ", env.epoch_id, env.base_epoch_id),
        env.worker_id,
        env.commit_nonce,
        biscuit_hash,
        struct.pack("<I", env.local_steps_k),
        env.dataset_commit,
        toploc_root,
        env.checkpoint_tree_root,
        struct.pack("<B", int(env.codec)),
        env.delta_blob_root,
        env.ef_residual_commit,
        b"".join(_canonical_f32_le(x) for x in env.wiregate_vec),
        zk_hash,
    ]
    return hash_domain(b"neo.v1.envelope", b"".join(parts))
