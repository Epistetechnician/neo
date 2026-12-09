"""SealKV-vLLM Rollout Backend Adapter & Sealed-Block KV vs. AtlasKV Codecs (arXiv:2612.02036).

Implements:
  1. `SealKVRolloutBackendConfig`: pinned vLLM + SealKV rollout backend configuration for
     Phase 2 `7B-14B` RLVR (Dr. GRPO / DAPO) workers. Calibration-free operation survives
     continual per-epoch weight updates from `NullSpace-MuLoCo`, while pinning a canonical
     `BLAKE3` config digest for `TOPLOC` / `Verde` verification compatibility.
  2. Sealed-block KV chunk codec (`encode_sealed_kv_blocks` / `decode_sealed_kv_blocks`):
     quantizes KV tensors only in sealed blocks once all tokens in the block arrive,
     subtracts the shared per-channel block offset, applies a deterministic Hadamard
     rotation, quantizes to 2/3/4 bits, and hashes every sealed block immutably via
     `BLAKE3` (`RFC-004` compatible Merkle root).
  3. Parametric `AtlasKV` reference shard codec (`encode_atlaskv_shard` / `decode_atlaskv_shard`)
     for head-to-head rate-distortion benchmarking against SealKV sealed blocks in Suite B3.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from neo_worker.protocol import hash_domain, merkle_root

VALID_SEALKV_BITS = (2, 3, 4)


@dataclass(frozen=True)
class SealKVRolloutBackendConfig:
    """Pinned SealKV-vLLM rollout backend configuration for 7B-14B RLVR workers."""

    model_id: str = "Qwen/Qwen3-8B-Base"
    kv_bits: int = 3
    block_size: int = 64
    trellis_window: int = 8
    subtract_channel_offset: bool = True
    max_model_len: int = 65536
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1
    toploc_pinned: bool = True

    def __post_init__(self) -> None:
        if self.kv_bits not in VALID_SEALKV_BITS:
            raise ValueError(f"kv_bits must be one of {VALID_SEALKV_BITS}, got {self.kv_bits}")
        if self.block_size <= 0 or (self.block_size & (self.block_size - 1)) != 0:
            raise ValueError(f"block_size must be a positive power of two, got {self.block_size}")
        if self.trellis_window <= 0:
            raise ValueError(f"trellis_window must be positive, got {self.trellis_window}")
        if not (0.1 <= self.gpu_memory_utilization <= 0.98):
            raise ValueError(
                f"gpu_memory_utilization must be in [0.1, 0.98], got {self.gpu_memory_utilization}"
            )

    def to_vllm_engine_args(self) -> dict[str, object]:
        """Return vLLM engine kwargs enabling calibration-free SealKV fused decode."""
        return {
            "model": self.model_id,
            "kv_cache_dtype": f"sealkv_int{self.kv_bits}",
            "block_size": self.block_size,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "tensor_parallel_size": self.tensor_parallel_size,
            "enable_prefix_caching": True,
            "sealkv_trellis_window": self.trellis_window,
            "sealkv_subtract_channel_offset": self.subtract_channel_offset,
            "sealkv_calibration_free": True,
        }

    def estimated_decode_speedup_vs_bf16(self) -> float:
        """Published SealKV 64K-context vLLM peak decode speedup (arXiv:2612.02036)."""
        return {4: 2.81, 3: 3.10, 2: 3.44}[self.kv_bits]

    def config_digest(self) -> bytes:
        """Deterministic BLAKE3 digest pinning rollout engine params for TOPLOC/Verde."""
        canonical = json.dumps(self.to_vllm_engine_args(), sort_keys=True, separators=(",", ":"))
        return hash_domain(b"neo.v1.sealkv.rollout_config", canonical.encode("utf-8"))


def _hadamard_matrix(n: int) -> np.ndarray:
    """Normalized Walsh-Hadamard orthogonal matrix of power-of-two order n."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of two, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


@dataclass(frozen=True)
class SealedKVBlock:
    """One immutable sealed KV block (block_size tokens x head_dim channels)."""

    block_index: int
    bits: int
    num_tokens: int
    head_dim: int
    channel_offset_fp16: np.ndarray  # (head_dim,) float16 (zeros if offset disabled)
    scales_fp16: np.ndarray  # (num_tokens,) float16
    packed_codes: bytes  # bit-packed unsigned codes
    subtract_offset: bool
    block_digest: bytes  # immutable BLAKE3 digest

    @property
    def wire_bytes(self) -> int:
        offset_bytes = self.channel_offset_fp16.nbytes if self.subtract_offset else 0
        # 16B header + optional per-channel offset + per-token scale + packed codes + 32B digest
        return 16 + offset_bytes + self.scales_fp16.nbytes + len(self.packed_codes) + 32


@dataclass(frozen=True)
class SealedKVStream:
    """Content-addressed stream of immutable sealed KV blocks with RFC-004 Merkle root."""

    bits: int
    block_size: int
    subtract_offset: bool
    blocks: tuple[SealedKVBlock, ...]
    merkle_root_digest: bytes

    @property
    def total_wire_bytes(self) -> int:
        return sum(b.wire_bytes for b in self.blocks) + 32


def _pack_codes(codes: np.ndarray, bits: int) -> bytes:
    flat = codes.astype(np.uint8, copy=False).reshape(-1)
    if bits == 4:
        if flat.size % 2 == 1:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
        packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
        return packed.tobytes()
    if bits == 2:
        rem = flat.size % 4
        if rem:
            flat = np.concatenate([flat, np.zeros(4 - rem, dtype=np.uint8)])
        packed = (
            (flat[0::4] & 0x03)
            | ((flat[1::4] & 0x03) << 2)
            | ((flat[2::4] & 0x03) << 4)
            | ((flat[3::4] & 0x03) << 6)
        )
        return packed.tobytes()
    # 3-bit packing: pack 8 values into 3 bytes (24 bits)
    rem = flat.size % 8
    if rem:
        flat = np.concatenate([flat, np.zeros(8 - rem, dtype=np.uint8)])
    out = bytearray((flat.size // 8) * 3)
    for g in range(flat.size // 8):
        v = flat[g * 8 : (g + 1) * 8]
        acc = 0
        for i in range(8):
            acc |= int(v[i] & 0x07) << (3 * i)
        out[g * 3] = acc & 0xFF
        out[g * 3 + 1] = (acc >> 8) & 0xFF
        out[g * 3 + 2] = (acc >> 16) & 0xFF
    return bytes(out)


def _unpack_codes(data: bytes, count: int, bits: int) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    if bits == 4:
        out = np.empty(arr.size * 2, dtype=np.uint8)
        out[0::2] = arr & 0x0F
        out[1::2] = (arr >> 4) & 0x0F
        return out[:count]
    if bits == 2:
        out = np.empty(arr.size * 4, dtype=np.uint8)
        out[0::4] = arr & 0x03
        out[1::4] = (arr >> 2) & 0x03
        out[2::4] = (arr >> 4) & 0x03
        out[3::4] = (arr >> 6) & 0x03
        return out[:count]
    groups = len(data) // 3
    out = np.empty(groups * 8, dtype=np.uint8)
    for g in range(groups):
        acc = data[g * 3] | (data[g * 3 + 1] << 8) | (data[g * 3 + 2] << 16)
        for i in range(8):
            out[g * 8 + i] = (acc >> (3 * i)) & 0x07
    return out[:count]


def encode_sealed_kv_blocks(
    tensor: np.ndarray,
    *,
    bits: int = 3,
    block_size: int = 32,
    subtract_offset: bool = True,
) -> SealedKVStream:
    """Encode a (T, d) KV tensor into immutable BLAKE3-hashed SealKV sealed blocks."""
    if bits not in VALID_SEALKV_BITS:
        raise ValueError(f"bits must be in {VALID_SEALKV_BITS}, got {bits}")
    if tensor.ndim != 2:
        raise ValueError(f"expected 2D (T, d) KV tensor, got shape {tensor.shape}")
    t_len, head_dim = tensor.shape
    h_mat = _hadamard_matrix(head_dim)
    levels = (1 << bits) - 1
    q_max = levels / 2.0

    blocks: list[SealedKVBlock] = []
    for b_idx, start in enumerate(range(0, t_len, block_size)):
        chunk = tensor[start : start + block_size].astype(np.float64, copy=False)
        n_tok = chunk.shape[0]
        if subtract_offset:
            offset_fp16 = chunk.mean(axis=0).astype(np.float16)
            centered = chunk - offset_fp16.astype(np.float64)
        else:
            offset_fp16 = np.zeros(head_dim, dtype=np.float16)
            centered = chunk

        # Deterministic Hadamard rotation spreads channel energy before low-bit quantization
        rotated = centered @ h_mat
        # Per-token symmetric clipping at 99.5% / max abs for outlier resilience
        row_max = np.max(np.abs(rotated), axis=1)
        scales = np.maximum(row_max / q_max, 1e-8).astype(np.float16)
        scales_f64 = np.maximum(scales.astype(np.float64), 1e-8)[:, None]

        quant = np.rint(rotated / scales_f64 + q_max).clip(0, levels).astype(np.uint8)
        packed = _pack_codes(quant, bits)

        digest_payload = (
            b_idx.to_bytes(4, "little")
            + bits.to_bytes(1, "little")
            + n_tok.to_bytes(4, "little")
            + head_dim.to_bytes(4, "little")
            + (b"\x01" if subtract_offset else b"\x00")
            + offset_fp16.tobytes()
            + scales.tobytes()
            + packed
        )
        block_digest = hash_domain(b"neo.v1.sealkv.sealed_block", digest_payload)
        blocks.append(
            SealedKVBlock(
                block_index=b_idx,
                bits=bits,
                num_tokens=n_tok,
                head_dim=head_dim,
                channel_offset_fp16=offset_fp16,
                scales_fp16=scales,
                packed_codes=packed,
                subtract_offset=subtract_offset,
                block_digest=block_digest,
            )
        )

    root = merkle_root([b.block_digest for b in blocks])
    return SealedKVStream(
        bits=bits,
        block_size=block_size,
        subtract_offset=subtract_offset,
        blocks=tuple(blocks),
        merkle_root_digest=root,
    )


def decode_sealed_kv_blocks(stream: SealedKVStream) -> np.ndarray:
    """Reconstruct a (T, d) KV tensor from a SealedKVStream."""
    if not stream.blocks:
        return np.zeros((0, 0), dtype=np.float64)
    head_dim = stream.blocks[0].head_dim
    h_mat_t = _hadamard_matrix(head_dim).T
    q_max = ((1 << stream.bits) - 1) / 2.0

    parts: list[np.ndarray] = []
    for blk in stream.blocks:
        codes = _unpack_codes(blk.packed_codes, blk.num_tokens * blk.head_dim, blk.bits)
        codes_2d = codes.reshape(blk.num_tokens, blk.head_dim).astype(np.float64)
        rot_rec = (codes_2d - q_max) * blk.scales_fp16.astype(np.float64)[:, None]
        rec = rot_rec @ h_mat_t
        if blk.subtract_offset:
            rec = rec + blk.channel_offset_fp16.astype(np.float64)[None, :]
        parts.append(rec)
    return np.concatenate(parts, axis=0)


@dataclass(frozen=True)
class AtlasKVShard:
    """Parametric low-rank AtlasKV shard with RFC-004 lossless source back-pointer."""

    rank: int
    num_tokens: int
    head_dim: int
    u_int8: np.ndarray  # (T, rank) int8
    u_scale_fp16: float
    vt_int8: np.ndarray  # (rank, head_dim) int8
    vt_scale_fp16: float
    singular_values_fp16: np.ndarray  # (rank,) float16
    channel_offset_fp16: np.ndarray  # (head_dim,) float16
    source_backpointer: bytes  # RFC-004 blake3(X) back-pointer

    @property
    def wire_bytes(self) -> int:
        return (
            24
            + self.u_int8.nbytes
            + self.vt_int8.nbytes
            + self.singular_values_fp16.nbytes
            + self.channel_offset_fp16.nbytes
            + len(self.source_backpointer)
        )


def encode_atlaskv_shard(tensor: np.ndarray, *, rank: int = 8) -> AtlasKVShard:
    """Encode a (T, d) KV tensor as a low-rank int8 AtlasKV shard with RFC-004 back-pointer."""
    t_len, head_dim = tensor.shape
    r = min(rank, t_len, head_dim)
    x = tensor.astype(np.float64, copy=False)
    offset_fp16 = x.mean(axis=0).astype(np.float16)
    centered = x - offset_fp16.astype(np.float64)[None, :]

    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    u_r, s_r, vt_r = u[:, :r], s[:r], vt[:r, :]

    u_scale = float(np.float16(max(float(np.max(np.abs(u_r))) / 127.0, 1e-8)))
    vt_scale = float(np.float16(max(float(np.max(np.abs(vt_r))) / 127.0, 1e-8)))
    u_q = np.rint(u_r / max(u_scale, 1e-8)).clip(-127, 127).astype(np.int8)
    vt_q = np.rint(vt_r / max(vt_scale, 1e-8)).clip(-127, 127).astype(np.int8)
    s_fp16 = s_r.astype(np.float16)

    backpointer = hash_domain(
        b"neo.v1.atlaskv.source_backpointer",
        tensor.astype(np.float16).tobytes(),
    )
    return AtlasKVShard(
        rank=r,
        num_tokens=t_len,
        head_dim=head_dim,
        u_int8=u_q,
        u_scale_fp16=u_scale,
        vt_int8=vt_q,
        vt_scale_fp16=vt_scale,
        singular_values_fp16=s_fp16,
        channel_offset_fp16=offset_fp16,
        source_backpointer=backpointer,
    )


def decode_atlaskv_shard(shard: AtlasKVShard) -> np.ndarray:
    """Reconstruct a (T, d) KV tensor from a parametric AtlasKVShard."""
    u = shard.u_int8.astype(np.float64) * shard.u_scale_fp16
    vt = shard.vt_int8.astype(np.float64) * shard.vt_scale_fp16
    s = shard.singular_values_fp16.astype(np.float64)
    return (u * s[None, :]) @ vt + shard.channel_offset_fp16.astype(np.float64)[None, :]
