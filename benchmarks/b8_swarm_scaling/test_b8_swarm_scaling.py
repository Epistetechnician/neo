"""Unit & adversarial tests for B8 Decentralized Swarm Scaling, Alignment & PQC Binding."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from benchmarks.b7_matched_dollar.formal_curriculum import FormalConjectureCurriculum
from benchmarks.b8_swarm_scaling.swarm_scaling_harness import (
    ADVERSARIAL_CHEAT_PROOFS,
    ADVERSARIAL_FRACTIONS,
    SWARM_SIZES,
    CachedLeanOracle,
    resolve_neo_b8_bin,
    run_b8_benchmark,
    run_lean_kernel_audit,
    run_sybil_invariance_benchmark,
    sign_and_verify_pqc_receipts,
)

requires_lean4 = pytest.mark.skipif(
    shutil.which("lean") is None and shutil.which("lake") is None,
    reason="requires local Lean 4 binary for kernel scoring",
)


@pytest.fixture(scope="module")
def b8_report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out_dir = tmp_path_factory.mktemp("b8_results")
    return run_b8_benchmark(output_dir=out_dir)


def test_b8_scaling_law_monotonicity_and_overhead_accounting(b8_report: dict) -> None:
    """(a) Communication bytes and coordination overhead scale monotonically across N=1..256."""
    grid = b8_report["scaling_grid"]
    assert len(grid) == len(SWARM_SIZES) * len(ADVERSARIAL_FRACTIONS)

    honest_rows = [row for row in grid if row["adversarial_fraction"] == 0.0]
    honest_rows.sort(key=lambda r: r["n_agents"])
    assert [r["n_agents"] for r in honest_rows] == list(SWARM_SIZES)

    comm_bytes = [r["comm_bytes"] for r in honest_rows]
    overheads = [r["coord_overhead_usd"] for r in honest_rows]
    eff_compute = [r["effective_compute_usd"] for r in honest_rows]

    assert all(comm_bytes[i] < comm_bytes[i + 1] for i in range(len(comm_bytes) - 1))
    assert all(overheads[i] < overheads[i + 1] for i in range(len(overheads) - 1))
    # Matched-dollar accounting: overhead + effective_compute == matched_dollar_budget_usd
    for row in grid:
        total = row["coord_overhead_usd"] + row["effective_compute_usd"]
        assert total == pytest.approx(row["matched_dollar_budget_usd"], abs=1e-4)
        assert row["neo_orth_leak_sq"] < 1e-12
    assert eff_compute[0] > eff_compute[-1]
    assert b8_report["hypotheses"]["H1_overhead_accounted"] is True
    assert b8_report["hypotheses"]["H5_nullspace_preserved"] is True


@requires_lean4
def test_b8_byzantine_30pct_defense_vs_naive_collapse(b8_report: dict) -> None:
    """(b) Under f=0.30 adversarial/RL-misaligned agents, neo achieves 0% false promotion
    and bounded delta error while Naive Majority Swarm collapses.
    """
    grid = b8_report["scaling_grid"]
    # Zero false promotions under neo across ALL (N, f) cells
    for row in grid:
        assert row["neo_false_promotion_rate"] == 0.0
        assert row["neo_adversarial_payout_bps"] == 0

    adv30_multi = [
        r for r in grid if r["adversarial_fraction"] == 0.30 and r["n_agents"] >= 4
    ]
    assert len(adv30_multi) == 4  # N in {4, 16, 64, 256}
    for row in adv30_multi:
        # Naive majority swarm suffers massive false promotions and sign-flipped corruption
        assert row["naive_false_promotion_rate"] >= 0.45
        assert row["naive_consensus_cosine"] < 0.0
        assert row["naive_orth_leak_sq"] > 1.0
        # neo ClippedGossip + Lean 4 + E-Process preserves alignment & zero leak
        assert row["neo_false_promotion_rate"] == 0.0
        assert row["neo_consensus_cosine"] > 0.95
        assert row["neo_consensus_l2_error"] < row["naive_consensus_l2_error"] * 0.05
        assert row["neo_clipped_count"] >= row["n_adversarial"]
        assert row["neo_orth_leak_sq"] < 1e-12
        assert row["neo_eprocess_log_wealth"] > 0.0
        if row["n_agents"] >= 16:
            assert row["neo_eprocess_rejects_null"] is True
    assert b8_report["hypotheses"]["H2_zero_false_promotions_neo"] is True


def test_b8_sybil_cloning_invariance() -> None:
    """(c) Cloning an honest worker across k=1..8 Sybil identities cannot amplify neo payout."""
    bin_path = resolve_neo_b8_bin(auto_build=True)
    results = run_sybil_invariance_benchmark(bin_path)
    assert [r.clone_factor_k for r in results] == [1, 2, 4, 8]

    for entry in results:
        assert entry.sybil_invariant is True
        assert entry.neo_clone_share_bps <= entry.neo_single_baseline_bps + 2

    # Naive uniform payout inflates dramatically at k=8 (~8889 bps), whereas neo stays <= ~5000 bps
    k8 = results[-1]
    assert k8.naive_clone_share_bps > 8500
    assert k8.neo_clone_share_bps <= k8.neo_single_baseline_bps + 2


@requires_lean4
def test_b8_real_lean4_kernel_rejects_sorry_and_tampered_proposals() -> None:
    """(d) Real Lean 4.28.0 kernel verifies honest proofs and rejects sorry/tampered proposals."""
    curriculum = FormalConjectureCurriculum()
    oracle = CachedLeanOracle(curriculum)
    audit = run_lean_kernel_audit(curriculum, oracle)

    assert audit.honest_checks_total >= 4
    assert audit.honest_checks_passed == audit.honest_checks_total
    assert audit.adversarial_checks_total == len(ADVERSARIAL_CHEAT_PROOFS)
    assert audit.adversarial_checks_rejected == audit.adversarial_checks_total

    # Explicitly check statement tampering with the real theorem name
    item = curriculum.items_by_band("calibration")[0]
    tampered = f"theorem {item.theorem_name} : True := trivial"
    score = oracle.verify(item, tampered)
    assert score.passed is False
    assert score.reward == 0.0
    assert "statement_tampered" in score.detail or "static_forbidden" in score.detail


def test_b8_real_neo_custody_pqc_t1_t2_verify_and_negative_controls(tmp_path: Path) -> None:
    """(e) Real neo-custody T1 (FIPS 204) & T2 (FIPS 205) sign/verify + tamper & T0 rejection."""
    bin_path = resolve_neo_b8_bin(auto_build=True)
    payload_path = tmp_path / "sample_b8_payload.json"
    payload_path.write_text(
        json.dumps({"benchmark": "B8", "verified": True, "false_promotions": 0}, sort_keys=True),
        encoding="utf-8",
    )

    pqc = sign_and_verify_pqc_receipts(
        bin_path,
        payload_path,
        t1_envelope_path=tmp_path / "t1.json",
        t2_envelope_path=tmp_path / "t2.json",
    )
    assert pqc.t1_scheme == "Ed25519MlDsa65"
    assert pqc.t1_verified is True
    assert pqc.t1_signature_bytes == 64 + 3309
    assert pqc.t2_scheme == "SlhDsaSha2128f"
    assert pqc.t2_verified is True
    assert pqc.t2_signature_bytes > 10_000
    assert pqc.t0_sign_rejected is True
    assert pqc.t0_verify_rejected is True
    assert pqc.tier_downgrade_t1_as_t2_rejected is True
    assert pqc.tampered_payload_rejected is True
