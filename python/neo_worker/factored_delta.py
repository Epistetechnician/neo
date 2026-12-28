"""Exact low-rank updates: quantize, encode and merge them bit for bit like `neo-stark`."""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from neo_worker.protocol import blake3_hash

MAGIC = b"NEOFACT1"
MAX_TOTAL_RANK = 4096
Hash = Callable[[bytes], bytes]


class FactoredLayer(NamedTuple):
    b: np.ndarray
    a: np.ndarray


def quantize(values: np.ndarray, scale_log2: int) -> np.ndarray:
    """Round `values * 2**scale_log2` to int16; refuse values that do not fit."""
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 2.0**scale_log2)
    if not np.isfinite(scaled).all() or np.abs(scaled).max(initial=0.0) > 32767:
        raise ValueError(f"factor does not fit int16 at scale 2^{scale_log2}")
    return scaled.astype("<i2")


def encode(layers: Sequence[FactoredLayer], scale_log2: int) -> bytes:
    out = [MAGIC, struct.pack("<II", scale_log2, len(layers))]
    for b, a in layers:
        if b.dtype != np.int16 or a.dtype != np.int16 or b.shape[1] != a.shape[0]:
            raise ValueError("factors must be int16 with matching rank")
        out.append(struct.pack("<III", b.shape[0], a.shape[1], a.shape[0]))
        out.append(b.astype("<i2").tobytes())
        out.append(a.astype("<i2").tobytes())
    return b"".join(out)


def decode(raw: bytes) -> tuple[int, list[FactoredLayer]]:
    if raw[:8] != MAGIC:
        raise ValueError("not a factored delta")
    scale_log2, count = struct.unpack_from("<II", raw, 8)
    at, layers = 16, []
    for _ in range(count):
        d_out, d_in, rank = struct.unpack_from("<III", raw, at)
        at += 12
        split, end = at + 2 * d_out * rank, at + 2 * rank * (d_out + d_in)
        if end > len(raw):
            raise ValueError("factored delta is truncated")
        b = np.frombuffer(raw[at:split], dtype="<i2").reshape(d_out, rank)
        a = np.frombuffer(raw[split:end], dtype="<i2").reshape(rank, d_in)
        layers.append(FactoredLayer(b, a))
        at = end
    if at != len(raw):
        raise ValueError("factored delta has trailing bytes")
    return scale_log2, layers


def commitment(raw: bytes, hash_fn: Hash = blake3_hash) -> bytes:
    return hash_fn(b"neo.v4.factored_delta\0" + raw)


def layer_sum(parts: Sequence[FactoredLayer]) -> np.ndarray:
    """Exact integer sum of `B @ A`. Every partial sum stays below 2**53, so float64 is exact."""
    b = np.concatenate([p.b for p in parts], axis=1).astype(np.float64)
    a = np.concatenate([p.a for p in parts], axis=0).astype(np.float64)
    if a.shape[0] > MAX_TOTAL_RANK:
        raise ValueError("merged rank is too large")
    return (b @ a).astype("<i8")


class VerifiedMerge:
    """The merge named by a coordinator receipt, recomputed from the archived factors.

    Raises before returning if any file, commitment or the merged sum differs from the receipt.
    `neo_full_merge` checks signatures, policy and leak; this checks the numbers being applied.
    """

    def __init__(self, receipt: Path, updates_dir: Path, hash_fn: Hash = blake3_hash) -> None:
        self._hash = hash_fn
        doc = json.loads(Path(receipt).read_text())
        claim, admitted = doc["full_merge"], doc["admitted_full_deltas"]
        self.divisor = int(claim["divisor"])
        if not admitted or self.divisor != len(admitted):
            raise ValueError("receipt divisor differs from its admitted workers")
        workers = []
        for entry in admitted:
            raw = (Path(updates_dir) / f"{entry['worker_id']}.factors").read_bytes()
            if commitment(raw, hash_fn).hex() != entry["commitment"]:
                raise ValueError(f"factors of {entry['worker_id']} do not match their commitment")
            workers.append(decode(raw))
        scales = {scale for scale, _ in workers}
        counts = {len(layers) for _, layers in workers}
        if len(scales) != 1 or len(counts) != 1:
            raise ValueError("workers disagree on scale or layer count")
        self.scale_log2 = scales.pop()
        self._parts = list(zip(*(layers for _, layers in workers), strict=True))
        self._digests = [self._layer_digest(i, layer_sum(p)) for i, p in enumerate(self._parts)]
        head = struct.pack("<IQI", self.scale_log2, self.divisor, len(self._parts))
        total = hash_fn(b"neo.v4.full_merge\0" + head + b"".join(self._digests))
        if total.hex() != claim["sum_digest"]:
            raise ValueError("recomputed merge differs from the receipt")

    def _layer_digest(self, idx: int, total: np.ndarray) -> bytes:
        head = struct.pack("<QQQ", idx, *total.shape)
        return self._hash(b"neo.v4.full_merge.layer\0" + head + total.tobytes())

    def layers(self) -> Iterator[np.ndarray]:
        """Yield each layer's averaged update as float64, from the sums that were checked."""
        for idx, parts in enumerate(self._parts):
            total = layer_sum(parts)
            if self._layer_digest(idx, total) != self._digests[idx]:
                raise ValueError(f"layer {idx} changed after it was checked")
            yield total.astype(np.float64) * 2.0**-self.scale_log2 / self.divisor
