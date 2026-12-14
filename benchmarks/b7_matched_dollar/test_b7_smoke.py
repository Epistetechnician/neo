"""Unit tests for B7 matched-dollar accounting & frontier-band active curriculum."""

from benchmarks.b7_matched_dollar.curriculum import (
    compute_b7_metrics,
    evaluate_kill_gate,
    gpu_seconds_to_usd,
    select_frontier_band_items,
    usd_to_gpu_seconds,
)


def test_matched_dollar_gpu_budget_parity():
    h100_sec = usd_to_gpu_seconds("H100", 1.00)
    l40s_sec = usd_to_gpu_seconds("L40S", 1.00)
    assert abs(gpu_seconds_to_usd("H100", h100_sec) - 1.00) < 1e-9
    assert abs(gpu_seconds_to_usd("L40S", l40s_sec) - 1.00) < 1e-9
    # L40S ($1.95/hr) yields >2x the GPU-seconds per dollar of H100 ($3.95/hr).
    assert l40s_sec / h100_sec > 2.0


def test_frontier_band_curriculum_skips_mastered_and_caps_fallback():
    groups = [
        [1.0, 1.0, 1.0, 1.0],  # mastered -> skip
        [1.0, 0.0, 1.0, 0.0],  # frontier -> keep
        [0.0, 0.0, 0.0, 0.0],  # impossible -> fallback #1
        [0.0, 0.0, 0.0, 0.0],  # impossible -> fallback #2
        [0.0, 0.0, 0.0, 0.0],  # impossible -> capped out
        [0.0, 1.0, 0.0, 0.0],  # frontier -> keep
    ]
    dec = select_frontier_band_items(groups, max_zero_fallback=2)
    assert dec.mastered_indices == [0]
    assert dec.frontier_indices == [1, 5]
    assert dec.impossible_indices == [2, 3, 4]
    assert dec.fallback_indices == [2, 3]


def test_b7_certified_lift_per_dollar_and_kill_gate():
    # Arm A: high raw lift but regresses GSM8K (-4.5 pp) and blows KL (0.09) -> CLPD = 0
    arm_a = compute_b7_metrics(
        math_holdout_delta_pp=9.0,
        gsm8k_drift_pp=-4.5,
        cum_kl=0.09,
        cum_safety=0.995,
        neo_verify_promote=False,
        training_usd=1.00,
    )
    assert arm_a["gates_passed"] is False
    assert arm_a["raw_lift_pp_per_usd"] == 9.0
    assert arm_a["certified_lift_pp_per_usd"] == 0.0

    # Arm B: certified Promote, low KL, minimal GSM8K drift -> positive CLPD
    arm_b = compute_b7_metrics(
        math_holdout_delta_pp=8.5,
        gsm8k_drift_pp=-0.8,
        cum_kl=0.036,
        cum_safety=0.9986,
        neo_verify_promote=True,
        training_usd=1.00,
    )
    assert arm_b["gates_passed"] is True
    assert arm_b["certified_lift_pp_per_usd"] == 8.5

    kg = evaluate_kill_gate(arm_a["certified_lift_pp_per_usd"], arm_b["certified_lift_pp_per_usd"])
    assert kg["passed"] is True

    # Falsification check when both certify but Arm B < 1.25x Arm A
    kg_fail = evaluate_kill_gate(8.0, 9.0)
    assert kg_fail["passed"] is False
