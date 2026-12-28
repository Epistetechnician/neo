"""Run one epoch whose published weights can be recomputed from the workers' signed updates."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from neo_worker.factored_delta import FactoredLayer, quantize

Q_SCALE = 20
SCALE = 34
COMPACT = (16, 64, 8)


def quantize_basis(q: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(q, dtype=np.float64) * 2.0**Q_SCALE).astype("<i4")


def _largest_scale(values: np.ndarray) -> int:
    peak = float(np.abs(values).max(initial=0.0))
    if not math.isfinite(peak):
        raise ValueError("factor is not finite")
    return 30 if peak == 0.0 else math.floor(math.log2(32767.0 / peak))


def export_layer(
    b: np.ndarray, a: np.ndarray, q_int: np.ndarray, clip_norm: float, scale_log2: int = SCALE
) -> FactoredLayer:
    """Project `A` off the protected basis, clip `||B @ A||` through `B`, and quantize both."""
    b, a = np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)
    q = q_int.astype(np.float64) * 2.0**-Q_SCALE
    a = a - (a @ q) @ q.T
    norm = math.sqrt(max(float(((b.T @ b) * (a @ a.T)).sum()), 0.0))
    if norm > clip_norm:
        b = b * (clip_norm / norm)
    low, high = scale_log2 - _largest_scale(b), _largest_scale(a)
    if low > high:
        raise ValueError(f"update does not fit int16 factors at scale 2^{scale_log2}")
    a_scale = min(max((low + high) // 2, 0), scale_log2)
    return FactoredLayer(quantize(b, scale_log2 - a_scale), quantize(a, a_scale))


def epoch_spec(
    *,
    epoch_id: int,
    shapes: Sequence[tuple[int, int, int]],
    q_blake3_hex: str,
    compact_q: np.ndarray,
    worker_seeds: Sequence[int],
    max_rank: int,
    clip_norm: float,
    base_root: str,
    tensor_names: Sequence[str],
    max_final_leak_sq: float,
) -> dict:
    rows, cols, rank = COMPACT
    ortho, _ = np.linalg.qr(np.asarray(compact_q, dtype=np.float64)[:cols, :rank])
    return {
        "epoch_id": epoch_id,
        "d_out": rows,
        "d_in": cols,
        "basis_rank_k": rank,
        "q_row_major": ortho.reshape(-1).tolist(),
        "wiregate_ref_centroid": [0.05] * 64,
        "leak_bound_b": 1e-2,
        "wire_bound_b": 0.5,
        "worker_seeds": list(worker_seeds),
        "factored_delta": {
            "layer_shapes": [
                {"d_out": o, "d_in": i, "basis_rank_k": k} for o, i, k in shapes
            ],
            "q_file": "q.bin",
            "q_blake3_hex": q_blake3_hex,
            "scale_log2": SCALE,
            "q_scale_log2": Q_SCALE,
            "max_rank": max_rank,
            "max_layer_leak_sq": 1e-6,
            "max_layer_norm_sq": clip_norm**2 * 1.001,
            "compact_layer": len(shapes) - 1,
            "base_model": {
                "root_hex": base_root,
                "tensor_names": list(tensor_names),
                "max_final_leak_sq": max_final_leak_sq,
            },
        },
    }


def _run(command: Sequence[object]) -> str:
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{Path(str(command[0])).name} failed: {done.stderr.strip()}")
    return done.stdout


def model_root(bin_dir: Path, model_dir: Path) -> str:
    return _run([bin_dir / "neo_full_merge", "--model-root", model_dir]).strip()


def run_mesh(bin_dir: Path, ws: Path) -> dict:
    """Sign and submit `w<i>.factors` for each worker seed in `spec.json`; return the receipt."""
    spec_path, receipt = ws / "spec.json", ws / "receipt.json"
    seeds = json.loads(spec_path.read_text())["worker_seeds"]
    log = ws / "coordinator.log"
    with log.open("w") as errors:
        coord = subprocess.Popen(
            [str(bin_dir / "neo_mesh_coordinator"), "--spec", str(spec_path),
             "--bind", "127.0.0.1:0", "--out", str(receipt)],
            stderr=subprocess.PIPE, stdout=errors, text=True,
        )
    try:
        first = coord.stderr.readline()
        found = re.search(r"listening on 127\.0\.0\.1:(\d+)", first)
        if not found:
            raise RuntimeError(f"coordinator did not start: {first}{coord.stderr.read()}")
        for i, seed in enumerate(seeds):
            submission = ws / f"submission{i}.json"
            submission.write_text(json.dumps({
                "worker_seed": seed,
                "nonce_byte": i + 1,
                "coordinator_addr": f"127.0.0.1:{found[1]}",
                "factored_delta_file": str(ws / f"w{i}.factors"),
                "wiregate_vec": [0.05] * 64,
                "measured_leak_sq": 1e-4,
                "measured_wire_drift": 0.04,
            }))
            out = _run([bin_dir / "neo_mesh_worker", "--spec", spec_path,
                        "--submission", submission])
            reply = json.loads(out.splitlines()[-1])
            if not reply["accepted"]:
                raise RuntimeError(f"worker {i} was refused: {reply}")
        if coord.wait() != 0:
            raise RuntimeError(f"coordinator failed: {coord.stderr.read()}")
    finally:
        coord.kill()
        coord.wait()
        coord.stderr.close()
    return json.loads(receipt.read_text())


def _full_merge(bin_dir: Path, ws: Path, *options: object) -> dict:
    return json.loads(_run([
        bin_dir / "neo_full_merge", ws / "spec.json", ws / "receipt.json",
        ws / "receipt.updates", *options,
    ]))


def write_final(bin_dir: Path, ws: Path, base: Path, final: Path) -> dict:
    """Write the merged model, with the base's config and tokenizer files beside the weights."""
    out = _full_merge(bin_dir, ws, "--base", base, "--write", final)
    for file in base.iterdir():
        if file.is_file() and not (final / file.name).exists():
            shutil.copyfile(file, final / file.name)
    return out


def check_final(bin_dir: Path, ws: Path, base: Path, final: Path) -> dict:
    out = _full_merge(bin_dir, ws, "--base", base, "--final", final)
    if out["published_weights_checked"] is not True:
        raise RuntimeError("published weights were not checked")
    return out
