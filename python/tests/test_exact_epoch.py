"""Trained LoRA factors through export, signing, merge and the published-weights check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from neo_worker import exact_epoch as epoch
from neo_worker.factored_delta import encode
from neo_worker.protocol import blake3_hash
from test_factored_merge import load_model, rust_bin, save_model, to_bf16

SHAPES = [(20, 70, 9), (16, 80, 9)]
CLIP = 0.05


def trained(seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    shared = np.random.default_rng(99)
    return [
        (rng.normal(size=(d_out, 4)) * 0.2,
         0.25 * np.linalg.qr(shared.normal(size=(d_in, 4)))[0].T)
        for d_out, d_in, _ in SHAPES
    ]


def test_trained_factors_reach_checked_published_weights(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    bases = [np.linalg.qr(rng.normal(size=(d_in, k)))[0] for _, d_in, k in SHAPES]
    ints = [epoch.quantize_basis(q) for q in bases]
    raw_q = b"".join(q.tobytes() for q in ints)
    (tmp_path / "q.bin").write_bytes(raw_q)
    names = [f"layers.{i}.down" for i in range(len(SHAPES))]
    start = {n: to_bf16(rng.normal(size=s[:2]) * 0.02) for n, s in zip(names, SHAPES, strict=True)}
    base, final = tmp_path / "base", tmp_path / "final"
    base.mkdir()
    save_model(base / "model.safetensors", start)
    (base / "config.json").write_text("{}")
    bins = Path(rust_bin("neo_full_merge")).parent
    spec = epoch.epoch_spec(
        epoch_id=9, shapes=SHAPES, q_blake3_hex=blake3_hash(raw_q).hex(), compact_q=bases[-1],
        worker_seeds=[5, 6], max_rank=4, clip_norm=CLIP, base_root=epoch.model_root(bins, base),
        tensor_names=names, max_final_leak_sq=1e-3,
    )
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    for i in range(2):
        layers = [epoch.export_layer(b, a, q, CLIP)
                  for (b, a), q in zip(trained(i), ints, strict=True)]
        (tmp_path / f"w{i}.factors").write_bytes(encode(layers, epoch.SCALE))
    assert len(epoch.run_mesh(bins, tmp_path)["admitted_full_deltas"]) == 2
    out = epoch.write_final(bins, tmp_path, base, final)
    assert out["final_root"] == epoch.model_root(bins, final) != out["base_root"]
    assert (final / "config.json").read_text() == "{}"
    checked = epoch.check_final(bins, tmp_path, base, final)
    assert checked["final_root"] == out["final_root"]

    got = load_model(final / "model.safetensors")
    got[names[0]].flat[0] ^= 1
    save_model(final / "model.safetensors", got)
    with pytest.raises(RuntimeError, match="is not base plus merge"):
        epoch.check_final(bins, tmp_path, base, final)


def test_export_projects_clips_and_picks_a_scale_that_fits() -> None:
    rng = np.random.default_rng(1)
    q = np.linalg.qr(rng.normal(size=(64, 8)))[0]
    q_int = epoch.quantize_basis(q)
    a = np.zeros((2, 64))
    a[0, 0], a[1, 1] = 0.25, 0.25
    b = rng.normal(size=(16, 2))
    layer = epoch.export_layer(b, a, q_int, CLIP)
    update = layer.b.astype(float) @ layer.a.astype(float) * 2.0**-epoch.SCALE
    want = b @ (a - (a @ q) @ q.T)
    want *= CLIP / np.linalg.norm(want)
    assert np.linalg.norm(update) == pytest.approx(CLIP, rel=1e-4)
    assert np.abs(update - want).max() < 1e-4
    assert np.square(update @ q).sum() < 1e-7
    small = epoch.export_layer(b * 1e-3, a, q_int, CLIP)
    assert np.linalg.norm(small.b.astype(float) @ small.a) * 2.0**-epoch.SCALE < CLIP / 10
    zero = epoch.export_layer(b * 0, a, q_int, CLIP)
    assert not zero.b.any()
    with pytest.raises(ValueError, match="does not fit"):
        epoch.export_layer(b * 100, a * 100, q_int, 1e9)
    with pytest.raises(ValueError, match="not finite"):
        epoch.export_layer(b * np.nan, a, q_int, CLIP)
