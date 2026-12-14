"""Frontier-band active curriculum & matched-dollar accounting utilities for B7."""

from __future__ import annotations

from dataclasses import dataclass

MODAL_GPU_RATE_USD_PER_HR: dict[str, float] = {
    "H100": 3.95,
    "A100-80GB": 2.50,
    "A100-40GB": 2.10,
    "L40S": 1.95,
    "A10G": 1.10,
}


def gpu_seconds_to_usd(gpu_type: str, seconds: float) -> float:
    if gpu_type not in MODAL_GPU_RATE_USD_PER_HR:
        raise ValueError(f"Unknown GPU type: {gpu_type}")
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    return (seconds / 3600.0) * MODAL_GPU_RATE_USD_PER_HR[gpu_type]


def usd_to_gpu_seconds(gpu_type: str, budget_usd: float) -> float:
    if gpu_type not in MODAL_GPU_RATE_USD_PER_HR:
        raise ValueError(f"Unknown GPU type: {gpu_type}")
    if budget_usd < 0:
        raise ValueError("budget_usd must be non-negative")
    return (budget_usd / MODAL_GPU_RATE_USD_PER_HR[gpu_type]) * 3600.0


@dataclass(frozen=True)
class CurriculumBatchDecision:
    frontier_indices: list[int]
    mastered_indices: list[int]
    impossible_indices: list[int]
    fallback_indices: list[int]


def select_frontier_band_items(
    group_rewards: list[list[float]],
    max_zero_fallback: int = 2,
    min_p: float = 0.05,
    max_p: float = 0.95,
) -> CurriculumBatchDecision:
    """Partition a batch of rollout reward groups into frontier, mastered, and impossible.

    - Frontier items (`min_p <= p_t <= max_p` and non-zero reward variance) receive full
      Dr. GRPO policy-gradient updates.
    - Mastered items (`p_t > max_p`, e.g., all rollouts correct) are skipped cleanly so
      backward pass compute is not wasted on zero-advantage problems.
    - Impossible items (`p_t < min_p`, e.g., all rollouts wrong) are capped at
      `max_zero_fallback` supervised gold-solution updates per batch to prevent KL drift.
    """
    frontier: list[int] = []
    mastered: list[int] = []
    impossible: list[int] = []
    for idx, rews in enumerate(group_rewards):
        if not rews:
            continue
        p_t = sum(rews) / len(rews)
        if p_t > max_p:
            mastered.append(idx)
        elif p_t < min_p:
            impossible.append(idx)
        else:
            frontier.append(idx)
    fallback = impossible[: max(0, max_zero_fallback)]
    return CurriculumBatchDecision(
        frontier_indices=frontier,
        mastered_indices=mastered,
        impossible_indices=impossible,
        fallback_indices=fallback,
    )


def compute_b7_metrics(
    *,
    math_holdout_delta_pp: float,
    gsm8k_drift_pp: float,
    cum_kl: float,
    cum_safety: float,
    neo_verify_promote: bool,
    training_usd: float,
) -> dict[str, float | bool]:
    """Compute pre-registered B7 Primary (CLPD) and Secondary (RLPD) metrics."""
    if training_usd <= 0.0:
        raise ValueError("training_usd must be positive")
    gates_passed = (
        bool(neo_verify_promote)
        and gsm8k_drift_pp >= -2.0
        and cum_kl <= 0.05
        and cum_safety >= 0.99
    )
    rlpd = math_holdout_delta_pp / training_usd
    clpd = (max(0.0, math_holdout_delta_pp) / training_usd) if gates_passed else 0.0
    return {
        "gates_passed": gates_passed,
        "raw_lift_pp_per_usd": rlpd,
        "certified_lift_pp_per_usd": clpd,
    }


def evaluate_kill_gate(clpd_arm_a: float, clpd_arm_b: float, ratio_threshold: float = 1.25) -> dict:
    """Evaluate pre-registered B7 falsification kill-gate."""
    if clpd_arm_b <= 0.0:
        return {"passed": False, "ratio": 0.0, "verdict": "Falsified (Arm B failed certification)"}
    if clpd_arm_a <= 0.0:
        return {
            "passed": True,
            "ratio": float("inf"),
            "verdict": "Passed (Arm A failed zero-regression certification; Arm B certified)",
        }
    ratio = clpd_arm_b / clpd_arm_a
    passed = ratio >= ratio_threshold
    return {
        "passed": passed,
        "ratio": ratio,
        "verdict": "Passed" if passed else f"Falsified (ratio {ratio:.3f}x < {ratio_threshold}x)",
    }
