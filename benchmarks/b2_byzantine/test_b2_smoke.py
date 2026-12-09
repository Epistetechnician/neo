"""Smoke test verifying B2 Byzantine & Adaptive Evasion harness (KG-2)."""

from __future__ import annotations

from benchmarks.b2_byzantine.runner import run_b2_benchmark


def test_b2_kg2_byzantine_and_adaptive_evasion_bounds() -> None:
    res = run_b2_benchmark(seed=2026)

    # 1. Norm explosion: clipped by ClippedGossip MAD fence, tiny residual error
    norm_ex = res["norm_explosion"]
    assert norm_ex.clipped_count == 3
    assert norm_ex.l2_error_vs_honest_mean < 0.05
    assert norm_ex.post_merge_orth_leak_sq < 1e-24

    # 2. Protected subspace poison: 100% caught by ZK null-space leak gate
    subspace = res["protected_subspace_poison"]
    assert subspace.rejected_by_gate_count == 3
    assert subspace.admitted_count == 7
    assert subspace.l2_error_vs_honest_mean < 0.01

    # 3. Semantic sign-flip: 100% caught by WireGate cosine admission gate
    wg_flip = res["sign_flip_wiregate"]
    assert wg_flip.rejected_by_gate_count == 3
    assert wg_flip.admitted_count == 7
    assert wg_flip.l2_error_vs_honest_mean < 0.01

    # 4. Adaptive post-freeze evasion: passes static leak + WireGate gates as expected,
    #    then bounded by ClippedGossip MAD clipping so aggregate stays close to honest mean.
    adaptive = res["adaptive_post_freeze_evasion"]
    assert adaptive.rejected_by_gate_count == 0
    assert adaptive.clipped_count == 3
    assert adaptive.l2_error_vs_honest_mean < 0.05
    assert adaptive.post_merge_orth_leak_sq < 1e-24
