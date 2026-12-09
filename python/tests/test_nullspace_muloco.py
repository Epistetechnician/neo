"""Unit tests for NullSpace-MuLoCo, Ozaki-RNS projection, SparseLoCo EF, and WireGate."""

from __future__ import annotations

import numpy as np
from neo_worker import (
    NullSpaceMuLoCoConfig,
    NullSpaceMuLoCoWorker,
    RightNullSpaceBasis,
    SparseLoCoErrorFeedback,
    WireGateMonitor,
    newton_schulz_orthogonalize,
    ozaki_rns_project,
)


def test_right_nullspace_qr_absorption_and_exact_orthogonality() -> None:
    rng = np.random.default_rng(7)
    basis = RightNullSpaceBasis(d_in=16)
    basis.absorb(rng.standard_normal((16, 3)))
    basis.absorb(rng.standard_normal((16, 2)))
    assert basis.rank_k == 5
    gram = basis.q.T @ basis.q
    assert np.allclose(gram, np.eye(5), atol=1e-12)

    m = rng.standard_normal((8, 16))
    m_perp = basis.project(m)
    assert basis.orth_leak_sq(m_perp) < 1e-26


def test_ozaki_rns_projection_is_bit_exact_and_ultra_low_leak() -> None:
    rng = np.random.default_rng(11)
    basis = RightNullSpaceBasis(d_in=16, q_init=rng.standard_normal((16, 4)))
    m = rng.standard_normal((6, 16))

    p1 = ozaki_rns_project(m, basis.q)
    p2 = ozaki_rns_project(m, basis.q)
    assert np.array_equal(p1, p2)  # Bit-exact determinism
    assert basis.orth_leak_sq(p1) < 1e-10


def test_newton_schulz_polar_orthogonalization() -> None:
    rng = np.random.default_rng(19)
    g = rng.standard_normal((8, 16))
    orth = newton_schulz_orthogonalize(g, steps=5)
    svals = np.linalg.svd(orth, compute_uv=False)
    assert float(np.min(svals)) > 0.65
    assert float(np.max(svals)) < 1.35


def test_sparseloco_ef_preserves_nullspace_invariant() -> None:
    rng = np.random.default_rng(23)
    basis = RightNullSpaceBasis(d_in=16, q_init=rng.standard_normal((16, 4)))
    ef = SparseLoCoErrorFeedback(shape=(8, 16), keep_frac=0.25, beta=0.95)

    for _ in range(5):
        delta = basis.project(rng.standard_normal((8, 16)))
        comp = ef.compress(delta, basis=basis)
        assert basis.orth_leak_sq(comp) < 1e-24
        assert basis.orth_leak_sq(ef.residual) < 1e-24


def test_nullspace_muloco_worker_learns_without_forgetting_protected_task() -> None:
    rng = np.random.default_rng(31)
    d_in, d_out = 24, 6
    # Protected Task A lives strictly in span(Q_A)
    q_a_raw = rng.standard_normal((d_in, 6))
    basis = RightNullSpaceBasis(d_in=d_in, q_init=q_a_raw)
    x_a = (rng.standard_normal((64, 6)) @ basis.q.T)
    w_init = rng.standard_normal((d_out, d_in)) * 0.5
    y_a_before = x_a @ w_init.T

    # New Task B lives in orthogonal complement
    x_b_raw = rng.standard_normal((64, d_in))
    x_b = x_b_raw - (x_b_raw @ basis.q) @ basis.q.T
    w_target = w_init + basis.project(rng.standard_normal((d_out, d_in)) * 0.4)
    y_b = x_b @ w_target.T

    worker = NullSpaceMuLoCoWorker(
        worker_id=1,
        shape=(d_out, d_in),
        cfg=NullSpaceMuLoCoConfig(local_steps_k=12, inner_lr=0.05, use_ozaki_rns=True),
    )
    loss_before = float(np.mean((x_b @ w_init.T - y_b) ** 2))
    delta, leak_sq = worker.local_train_epoch(w_init, x_b, y_b, basis=basis)
    w_after = w_init + delta
    loss_after = float(np.mean((x_b @ w_after.T - y_b) ** 2))
    task_a_drift = float(np.mean((x_a @ w_after.T - y_a_before) ** 2))

    assert leak_sq < 1e-20
    assert task_a_drift < 1e-18
    assert loss_after < loss_before


def test_wiregate_detects_poisoned_activations() -> None:
    rng = np.random.default_rng(41)
    wg = WireGateMonitor(d_hidden=32, seed=99)
    h_clean = rng.standard_normal((32, 32)) + 1.5
    ref = wg.summarize(h_clean)
    honest = wg.summarize(h_clean + 0.05 * rng.standard_normal((32, 32)))
    poisoned = wg.summarize(-h_clean)

    assert wg.cosine_similarity(ref, honest) > 0.98
    assert wg.cosine_similarity(ref, poisoned) < -0.95
    q31 = wg.quantize_q31(honest)
    assert len(q31) == 64
    assert all(0 <= v < ((1 << 31) - 1) for v in q31)
