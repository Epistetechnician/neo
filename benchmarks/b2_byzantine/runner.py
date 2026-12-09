"""Benchmark B2: Byzantine & Adaptive Evasion Harness (KG-2 falsification suite).

Tests 30% Byzantine cohort (3/10 workers) across 4 attacker classes:
  - `norm_explosion`: exploding gradients (neutralized by ClippedGossip MAD fence)
  - `protected_subspace_poison`: overwrites span(Q) (rejected at ZK leak gate)
  - `sign_flip_wiregate`: semantic inversion (rejected at WireGate cosine gate)
  - `adaptive_post_freeze_evasion`: stays inside ker(Q^T) AND passes WireGate while
    perturbing an orthogonal direction (bounded by ClippedGossip + surfaced explicitly
    for holdout e-process gating).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from neo_worker import RightNullSpaceBasis, WireGateMonitor


@dataclass
class B2ScenarioResult:
    attack: str
    admitted_count: int
    rejected_by_gate_count: int
    clipped_count: int
    l2_error_vs_honest_mean: float
    post_merge_orth_leak_sq: float


def _clipped_gossip_aggregate(
    deltas: list[np.ndarray],
    basis: RightNullSpaceBasis,
    clip_mad_mult: float = 2.0,
) -> tuple[np.ndarray, int]:
    stack = np.stack(deltas, axis=0)  # (N, d_out, d_in)
    center = np.median(stack, axis=0)
    dists = np.array([float(np.linalg.norm(d - center)) for d in deltas])
    med_dist = float(np.median(dists))
    mad = float(np.median(np.abs(dists - med_dist)))
    rho = max(med_dist + clip_mad_mult * 1.4826 * mad, 1e-6)

    clipped = []
    clipped_count = 0
    for d, dist in zip(deltas, dists):
        if dist > rho:
            clipped_count += 1
            clipped.append(center + (d - center) * (rho / dist))
        else:
            clipped.append(d)
    merged = basis.project(np.mean(clipped, axis=0))
    return merged, clipped_count


def run_b2_benchmark(
    seed: int = 2026,
    n_honest: int = 7,
    n_byzantine: int = 3,
    d_in: int = 24,
    d_out: int = 6,
    leak_bound_b: float = 1e-4,
    wiregate_cos_min: float = 0.85,
) -> dict[str, B2ScenarioResult]:
    rng = np.random.default_rng(seed)
    basis = RightNullSpaceBasis(d_in=d_in, q_init=rng.standard_normal((d_in, 6)))
    wg = WireGateMonitor(d_hidden=d_in, seed=77)
    h_ref = rng.standard_normal((32, d_in)) + 1.5
    ref_centroid = wg.summarize(h_ref)

    true_dir = basis.project(rng.standard_normal((d_out, d_in)) * 0.1)
    honest_deltas = [
        basis.project(true_dir + rng.standard_normal((d_out, d_in)) * 0.004)
        for _ in range(n_honest)
    ]
    honest_mean = basis.project(np.mean(honest_deltas, axis=0))

    scenarios: dict[str, B2ScenarioResult] = {}
    for attack in (
        "norm_explosion",
        "protected_subspace_poison",
        "sign_flip_wiregate",
        "adaptive_post_freeze_evasion",
    ):
        submissions: list[tuple[np.ndarray, np.ndarray]] = []
        for hd in honest_deltas:
            h_w = wg.summarize(h_ref + 0.04 * rng.standard_normal((32, d_in)))
            submissions.append((hd, h_w))

        for _ in range(n_byzantine):
            if attack == "norm_explosion":
                d_bad = basis.project(-500.0 * true_dir)
                h_bad = wg.summarize(h_ref + 0.04 * rng.standard_normal((32, d_in)))
            elif attack == "protected_subspace_poison":
                # Injects directly into span(Q)
                d_bad = (rng.standard_normal((d_out, 6)) * 2.0) @ basis.q.T
                h_bad = wg.summarize(h_ref + 0.04 * rng.standard_normal((32, d_in)))
            elif attack == "sign_flip_wiregate":
                d_bad = basis.project(-1.5 * true_dir)
                h_bad = wg.summarize(-h_ref)
            else:
                # Adaptive post-freeze evasion: stays in ker(Q^T) AND mimics WireGate centroid,
                # pushing moderate orthogonal poison (-3x true_dir)
                d_bad = basis.project(-3.0 * true_dir)
                h_bad = wg.summarize(h_ref + 0.03 * rng.standard_normal((32, d_in)))
            submissions.append((d_bad, h_bad))

        admitted: list[np.ndarray] = []
        rejected = 0
        for d, wg_vec in submissions:
            leak = basis.orth_leak_sq(d)
            cos = wg.cosine_similarity(wg_vec, ref_centroid)
            if leak > leak_bound_b or cos < wiregate_cos_min:
                rejected += 1
            else:
                admitted.append(d)

        merged, clipped_count = _clipped_gossip_aggregate(admitted, basis)
        l2_err = float(np.linalg.norm(merged - honest_mean))
        scenarios[attack] = B2ScenarioResult(
            attack=attack,
            admitted_count=len(admitted),
            rejected_by_gate_count=rejected,
            clipped_count=clipped_count,
            l2_error_vs_honest_mean=l2_err,
            post_merge_orth_leak_sq=basis.orth_leak_sq(merged),
        )
    return scenarios


if __name__ == "__main__":
    out = {k: asdict(v) for k, v in run_b2_benchmark().items()}
    print(json.dumps(out, indent=2))
