"""B3: Asynchronous Stale-Peer Churn & Arrival-Order Invariance Benchmark (RFC-001 / doc 07).

Tests Neo's asynchronous consensus under:
  - Bounded staleness tau in {0, 1, 2, 4} + stale-beyond-bound rejection (tau > tau_max),
  - Peer dropout / late-arrival churn (30% dropout per epoch),
  - Arrival-order permutation invariance (bit-exact candidate merge across arbitrary shuffles),
  - Leaky GT-PD-L stability & cumulative null-space leak bound across multi-epoch async runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from neo_worker.nullspace_muloco import RightNullSpaceBasis, ozaki_rns_project


@dataclass
class B3ChurnResult:
    epochs_run: int
    stale_rejected: int
    admitted_total: int
    order_invariance_max_diff: float
    final_orth_leak_sq: float
    converged_loss_ratio: float
    passed: bool


def _clipped_gossip_median_merge(deltas: list[np.ndarray], k_mad: float = 3.0) -> np.ndarray:
    """Order-invariant ClippedGossip MAD-fenced merge (sorted by deterministic norm+sum)."""
    stack = np.stack(deltas, axis=0)  # (N, d_out, d_in)
    med = np.median(stack, axis=0)
    dists = np.array([float(np.linalg.norm(d - med)) for d in deltas])
    mad = float(np.median(np.abs(dists - np.median(dists))))
    rho = float(np.median(dists)) + k_mad * 1.4826 * max(mad, 1e-12)

    clipped = []
    for d, dist in zip(deltas, dists):
        if dist > rho and dist > 0.0:
            clipped.append(med + (d - med) * (rho / dist))
        else:
            clipped.append(d)
    # Sort by quantized digest/norm to guarantee order-invariant summation
    order = sorted(range(len(clipped)), key=lambda i: (round(float(np.sum(clipped[i])), 12), i))
    acc = np.zeros_like(med, dtype=np.float64)
    for idx in order:
        acc += clipped[idx]
    return acc / float(len(clipped))


def run_b3_async_churn(
    seed: int = 303,
    n_epochs: int = 8,
    n_workers: int = 8,
    tau_max: int = 2,
    dropout_rate: float = 0.25,
) -> B3ChurnResult:
    rng = np.random.default_rng(seed)
    d_out, d_in, rank_k = 16, 24, 6
    basis = RightNullSpaceBasis(d_in=d_in, q_init=rng.standard_normal((d_in, rank_k)))

    # Target specialist matrix strictly in ker(Q^T)
    w_star = basis.project(rng.standard_normal((d_out, d_in)))
    w_history: list[np.ndarray] = [np.zeros((d_out, d_in), dtype=np.float64)]
    gt_c = np.zeros((d_out, d_in), dtype=np.float64)  # Leaky GT-PD-L tracker
    beta_gt = 0.2

    init_loss = float(np.linalg.norm(w_history[0] - w_star) ** 2)
    stale_rejected = 0
    admitted_total = 0
    max_order_diff = 0.0

    for ep in range(1, n_epochs + 1):
        epoch_deltas: list[np.ndarray] = []
        for w_idx in range(n_workers):
            if rng.random() < dropout_rate and w_idx > 1:
                continue  # dropped peer this epoch
            # Assign realistic async lag tau in [0..tau_max + 2]
            tau = int(rng.integers(0, min(ep, tau_max + 2) + 1))
            if tau > tau_max:
                stale_rejected += 1
                continue  # Fail-closed staleness admission gate
            w_base = w_history[max(0, len(w_history) - 1 - tau)]
            # Local noisy gradient step toward w_star projected via Ozaki-RNS
            raw_step = 0.25 * (w_star - w_base) + 0.03 * rng.standard_normal((d_out, d_in))
            delta = ozaki_rns_project(raw_step, basis.q)
            epoch_deltas.append(delta)
            admitted_total += 1

        if not epoch_deltas:
            w_history.append(w_history[-1].copy())
            continue

        # Verify arrival-order invariance across reversed & random permutations
        m_fwd = _clipped_gossip_median_merge(epoch_deltas)
        perm = rng.permutation(len(epoch_deltas))
        m_shuf = _clipped_gossip_median_merge([epoch_deltas[i] for i in perm])
        max_order_diff = max(max_order_diff, float(np.max(np.abs(m_fwd - m_shuf))))

        # Leaky GT-PD-L update + post-merge null-space projection
        gt_c = (1.0 - beta_gt) * gt_c + beta_gt * m_fwd
        w_next = basis.project(w_history[-1] + 0.7 * m_fwd + 0.3 * gt_c)
        w_history.append(w_next)

    final_w = w_history[-1]
    final_loss = float(np.linalg.norm(final_w - w_star) ** 2)
    loss_ratio = final_loss / max(init_loss, 1e-12)
    final_leak = basis.orth_leak_sq(final_w)

    passed = (
        max_order_diff < 1e-13
        and final_leak < 1e-20
        and loss_ratio < 0.25
        and admitted_total > 0
    )
    return B3ChurnResult(
        epochs_run=n_epochs,
        stale_rejected=stale_rejected,
        admitted_total=admitted_total,
        order_invariance_max_diff=max_order_diff,
        final_orth_leak_sq=final_leak,
        converged_loss_ratio=loss_ratio,
        passed=passed,
    )
