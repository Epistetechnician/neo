"""Smoke test for B4 Cross-Platform Determinism & End-to-End Verification Gate."""

from __future__ import annotations

from benchmarks.b4_determinism_proof.runner import run_b4_determinism_benchmark


def test_b4_determinism_and_proof_overhead_smoke() -> None:
    res = run_b4_determinism_benchmark(seed=404)
    assert res.passed, f"B4 failed: {res}"
    assert res.ozaki_bit_exact
    assert res.quantization_bit_exact
    assert res.tamper_rejected
    assert res.post_merge_orth_leak_sq < 1e-18
