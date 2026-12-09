"""Smoke test for B3 Asynchronous Stale-Peer Churn & Arrival-Order Invariance."""

from __future__ import annotations

from benchmarks.b3_async_churn.runner import run_b3_async_churn


def test_b3_async_churn_converges_and_is_arrival_order_invariant() -> None:
    res = run_b3_async_churn(seed=303, n_epochs=10, n_workers=8, tau_max=2, dropout_rate=0.25)
    assert res.passed, f"B3 failed: {res}"
    assert res.stale_rejected >= 1
    assert res.order_invariance_max_diff < 1e-13
    assert res.final_orth_leak_sq < 1e-20
    assert res.converged_loss_ratio < 0.25
