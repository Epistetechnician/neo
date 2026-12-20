"""Unit tests for B11 pure spectral consensus merge operators."""

from __future__ import annotations

import math

import numpy as np
from spectral_ops import (
    flat_cosine,
    flat_norm,
    max_nullspace_leak_sq,
    mean_layers,
    mp_wiener_iso_layers,
    svd_topk_layers,
)


def test_svd_topk_energy_and_rank():
    rng = np.random.default_rng(7)
    u, _ = np.linalg.qr(rng.normal(size=(64, 16)))
    v, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    s = np.array([10.0, 4.0, 1.0] + [0.1] * 13, dtype=np.float32)
    m = (u * s) @ v.T
    r1, d1 = svd_topk_layers([m], 1)
    r4, d4 = svd_topk_layers([m], 4)
    assert np.linalg.matrix_rank(r1[0]) == 1
    assert math.isclose(d1["norm_f"], 10.0, rel_tol=1e-4)
    assert d4["kept_energy_frac"] > d1["kept_energy_frac"]
    assert d4["kept_energy_frac"] > 0.998


def test_mp_wiener_recovers_rank1_signal_and_cancels_domain():
    rng = np.random.default_rng(42)
    d_out, r = 128, 32
    sig_u, _ = np.linalg.qr(rng.normal(size=(d_out, 1)))
    sig_v, _ = np.linalg.qr(rng.normal(size=(r, 1)))
    signal = 5.0 * (sig_u @ sig_v.T)
    # Two seeds × 4 zero-mean domains: domain vectors cancel identically in pair-matched null
    raw_doms = [rng.normal(scale=0.8, size=(d_out, r)) for _ in range(4)]
    dom_mean = sum(raw_doms) / 4.0
    doms = [d - dom_mean for d in raw_doms]
    w_s1 = [
        [(signal + doms[i] + rng.normal(scale=0.4, size=(d_out, r))).astype(np.float32)]
        for i in range(4)
    ]
    w_s2 = [
        [(signal + doms[i] + rng.normal(scale=0.4, size=(d_out, r))).astype(np.float32)]
        for i in range(4)
    ]
    w8 = [w_s1[i] for i in range(4)] + [w_s2[i] for i in range(4)]
    signs = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    mp8, diag = mp_wiener_iso_layers(w8, null_signs=signs)
    avg8 = mean_layers(w8)
    assert flat_cosine(mp8, [signal]) > flat_cosine(avg8, [signal])
    assert diag["mean_gain_first8"][0] > 0.7
    assert diag["mean_gain_last8"][-1] < 0.1
    assert flat_norm(mp8) < flat_norm(avg8)


def test_nullspace_leak_remains_machine_zero():
    rng = np.random.default_rng(99)
    q, _ = np.linalg.qr(rng.normal(size=(64, 16)), mode="reduced")
    raw_a = rng.normal(size=(8, 64))
    raw_a = raw_a - (raw_a @ q) @ q.T
    a_t, _ = np.linalg.qr(raw_a.T, mode="reduced")
    a = a_t.T.astype(np.float32)
    ws = [[rng.normal(size=(32, 8)).astype(np.float32)] for _ in range(4)]
    avg = mean_layers(ws)
    r1, _ = svd_topk_layers(avg, 1)
    mp, _ = mp_wiener_iso_layers(ws)
    assert max_nullspace_leak_sq(avg, [a], [q]) < 1e-13
    assert max_nullspace_leak_sq(r1, [a], [q]) < 1e-13
    assert max_nullspace_leak_sq(mp, [a], [q]) < 1e-13


if __name__ == "__main__":
    test_svd_topk_energy_and_rank()
    test_mp_wiener_recovers_rank1_signal_and_cancels_domain()
    test_nullspace_leak_remains_machine_zero()
    print("ALL B11 SPECTRAL OPS TESTS PASSED")
