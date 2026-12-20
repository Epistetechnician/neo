"""Unit tests for B12 spectral tail and spectrum helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B11_DIR = HERE.parent / "b11_spectral_merge"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(B11_DIR))

import spectral_extrap_ops as ex  # noqa: E402
import spectral_ops as sp  # noqa: E402


def test_tail_orthogonal_and_reconstructs() -> None:
    rng = np.random.default_rng(1201)
    mats = [rng.normal(size=(64, 16)).astype(np.float32) for _ in range(4)]
    r1, d_r1 = sp.svd_topk_layers(mats, 1)
    tail, d_tail = ex.svd_tail_layers(mats, 1)

    cos = sp.flat_cosine(r1, tail)
    assert abs(cos) < 1e-5, f"expected orthogonality, got cos={cos}"
    assert abs(d_r1["kept_energy_frac"] + d_tail["kept_energy_frac"] - 1.0) < 1e-5
    max_err = max(float(np.max(np.abs((a + b) - m))) for a, b, m in zip(r1, tail, mats))
    assert max_err < 1e-5, f"reconstruction error {max_err}"

    n_full = sp.flat_norm(mats)
    n_pyth = math.sqrt(d_r1["norm_f"] ** 2 + d_tail["norm_f"] ** 2)
    assert abs(n_full - n_pyth) < 1e-4


def test_spectrum_summary_sums_to_one() -> None:
    rng = np.random.default_rng(1202)
    mats = [rng.normal(size=(32, 8)).astype(np.float32) for _ in range(3)]
    summ = ex.sv_spectrum_summary(mats, n_top=8)
    assert len(summ["mean_sv_top"]) == 8
    assert abs(sum(summ["energy_frac_top"]) - 1.0) < 1e-3


def test_nullspace_preserved_under_tail_and_r1() -> None:
    rng = np.random.default_rng(1203)
    q, _ = np.linalg.qr(rng.normal(size=(48, 8)))
    raw_a = rng.normal(size=(6, 48))
    raw_a = raw_a - (raw_a @ q) @ q.T
    a, _ = np.linalg.qr(raw_a.T)
    lora_a = [a.T.astype(np.float32)]
    bs = [rng.normal(size=(32, 6)).astype(np.float32)]
    tail, _ = ex.svd_tail_layers(bs, 1)
    r1, _ = sp.svd_topk_layers(bs, 1)
    assert sp.max_nullspace_leak_sq(tail, lora_a, [q.astype(np.float32)]) < 1e-12
    assert sp.max_nullspace_leak_sq(r1, lora_a, [q.astype(np.float32)]) < 1e-12


if __name__ == "__main__":
    test_tail_orthogonal_and_reconstructs()
    test_spectrum_summary_sums_to_one()
    test_nullspace_preserved_under_tail_and_r1()
    print("OK: all B12 spectral_extrap_ops unit tests passed")
