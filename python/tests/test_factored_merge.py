"""Factored updates end to end: Python factors, live Rust mesh, archive check, Python merge."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from neo_worker.factored_delta import (
    FactoredLayer,
    VerifiedMerge,
    decode,
    encode,
    layer_sum,
    quantize,
)
from neo_worker.protocol import blake3_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES = [(12, 20), (10, 16), (12, 20)]
K, RANK, B_SCALE, A_SCALE, Q_SCALE = 3, 2, 14, 14, 20


def rust_bin(name: str) -> str:
    for profile in ("release", "debug"):
        path = REPO_ROOT / "target" / profile / name
        if path.exists():
            path.chmod(0o755)
            return str(path)
    pytest.fail(f"{name} binary not found under target/release or target/debug")


def make_worker(seed: int, bases: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = []
    for (d_out, d_in), q in zip(SHAPES, bases, strict=True):
        a = rng.normal(size=(RANK, d_in)) * 0.05
        out.append((rng.normal(size=(d_out, RANK)) * 0.1, a - (a @ q) @ q.T))
    return out


def run_epoch(ws: Path, workers: list[list[tuple[np.ndarray, np.ndarray]]], bases) -> None:
    raw_q = b"".join(np.rint(q * 2**Q_SCALE).astype("<i4").tobytes() for q in bases)
    (ws / "q.bin").write_bytes(raw_q)
    compact_q, _ = np.linalg.qr(bases[-1][:8, :2])
    spec = {
        "epoch_id": 700,
        "d_out": 4,
        "d_in": 8,
        "basis_rank_k": 2,
        "q_row_major": compact_q.reshape(-1).tolist(),
        "wiregate_ref_centroid": [0.05] * 64,
        "leak_bound_b": 1e-2,
        "wire_bound_b": 0.5,
        "worker_seeds": [21, 22, 23],
        "factored_delta": {
            "layer_shapes": [{"d_out": o, "d_in": i, "basis_rank_k": K} for o, i in SHAPES],
            "q_file": "q.bin",
            "q_blake3_hex": blake3_hash(raw_q).hex(),
            "scale_log2": B_SCALE + A_SCALE,
            "q_scale_log2": Q_SCALE,
            "max_rank": RANK,
            "max_layer_leak_sq": 1e-8,
            "max_layer_norm_sq": 1.0,
            "compact_layer": 2,
        },
    }
    (ws / "spec.json").write_text(json.dumps(spec))
    coord = subprocess.Popen(
        [rust_bin("neo_mesh_coordinator"), "--spec", str(ws / "spec.json"),
         "--bind", "127.0.0.1:0", "--out", str(ws / "receipt.json")],
        stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
    )
    try:
        port = re.search(r"listening on 127\.0\.0\.1:(\d+)", coord.stderr.readline())[1]
        for i, factors in enumerate(workers):
            layers = [
                FactoredLayer(quantize(b, B_SCALE), quantize(a, A_SCALE)) for b, a in factors
            ]
            (ws / f"w{i}.factors").write_bytes(encode(layers, B_SCALE + A_SCALE))
            submission = {
                "worker_seed": 21 + i,
                "nonce_byte": i + 1,
                "coordinator_addr": f"127.0.0.1:{port}",
                "factored_delta_file": str(ws / f"w{i}.factors"),
                "wiregate_vec": [0.05] * 64,
                "measured_leak_sq": 1e-4,
                "measured_wire_drift": 0.04,
            }
            (ws / f"sub{i}.json").write_text(json.dumps(submission))
            done = subprocess.run(
                [rust_bin("neo_mesh_worker"), "--spec", str(ws / "spec.json"),
                 "--submission", str(ws / f"sub{i}.json")],
                capture_output=True, text=True, timeout=60,
            )
            assert done.returncode == 0, done.stderr
            reply = json.loads(done.stdout.splitlines()[-1])
            assert reply["accepted"], reply
        assert coord.wait(timeout=60) == 0, coord.stderr.read()
    finally:
        coord.kill()
        coord.wait()


def full_merge(ws: Path, updates: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [rust_bin("neo_full_merge"), str(ws / "spec.json"), str(ws / "receipt.json"),
         str(updates)],
        capture_output=True, text=True, timeout=60,
    )


def test_epoch_merge_is_exact_and_tampering_is_refused_by_both_checkers(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    bases = [np.linalg.qr(rng.normal(size=(d_in, K)))[0] for _, d_in in SHAPES]
    workers = [make_worker(seed, bases) for seed in (1, 2, 3)]
    run_epoch(tmp_path, workers, bases)
    updates = tmp_path / "receipt.updates"

    done = full_merge(tmp_path, updates)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["verified"] is True

    merged = list(VerifiedMerge(tmp_path / "receipt.json", updates).layers())
    for li, got in enumerate(merged):
        want = sum(b[li][0] @ b[li][1] for b in workers) / len(workers)
        assert np.abs(got - want).max() < 2**-14
        assert np.square(got @ bases[li]).sum() < 1e-8

    for victim in sorted(updates.glob("*.factors")):
        bad = tmp_path / f"bad-{victim.stem}"
        shutil.copytree(updates, bad)
        raw = bytearray(victim.read_bytes())
        raw[-1] ^= 1
        (bad / victim.name).write_bytes(raw)
        assert full_merge(tmp_path, bad).returncode != 0
        with pytest.raises(ValueError, match="commitment"):
            VerifiedMerge(tmp_path / "receipt.json", bad)

    receipt = json.loads((tmp_path / "receipt.json").read_text())
    receipt["admitted_full_deltas"].pop()
    receipt["full_merge"]["divisor"] -= 1
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    assert "differs from the receipt" in full_merge(tmp_path, updates).stderr
    with pytest.raises(ValueError, match="differs from the receipt"):
        VerifiedMerge(tmp_path / "receipt.json", updates)


def test_factors_round_trip_and_sums_are_exact_at_the_extremes() -> None:
    b = np.full((3, 4096), -32768, dtype=np.int16)
    a = np.full((4096, 2), -32768, dtype=np.int16)
    a[0, 0] = 1
    layer = FactoredLayer(b, a)
    exact = b.astype(object) @ a.astype(object)
    assert (layer_sum([layer]).astype(object) == exact).all()
    scale, back = decode(encode([layer], 28))
    assert scale == 28
    assert (back[0].a == a).all() and (back[0].b == b).all()
    with pytest.raises(ValueError):
        layer_sum([layer, layer])
    with pytest.raises(ValueError):
        quantize(np.array([2.0]), 14)
    with pytest.raises(ValueError):
        quantize(np.array([np.nan]), 14)
