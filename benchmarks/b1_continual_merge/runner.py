"""Benchmark B1: Continual Non-IID Multi-Node Merge (KG-1 falsification harness).

Compares four pre-registered arms under identical compute & communication budget:
  1. `nullspace_muloco`: Exact right null-space projection against true protected basis Q_A.
  2. `random_basis_control`: Rank-matched random orthonormal basis Q_rand (falsifies projection-only
     norm shrinkage!).
  3. `vanilla_diloco_l2`: Isotropic proximal pull (lambda ||W - W_global||^2) without null-space.
  4. `unconstrained_muloco`: MuLoCo without null-space protection.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from neo_worker import NullSpaceMuLoCoConfig, NullSpaceMuLoCoWorker, RightNullSpaceBasis


@dataclass
class B1ArmResult:
    arm: str
    task_a_forgetting_mse: float
    specialist_loss_before: float
    specialist_loss_after: float
    specialist_loss_reduction_pct: float
    max_orth_leak_sq: float


def run_b1_benchmark(
    seed: int = 2026,
    n_workers: int = 4,
    epochs: int = 4,
    d_in: int = 32,
    d_out: int = 8,
    protected_rank: int = 8,
) -> dict[str, B1ArmResult]:
    rng = np.random.default_rng(seed)

    # Protected Task A subspace (rank = protected_rank)
    true_basis = RightNullSpaceBasis(d_in=d_in, q_init=rng.standard_normal((d_in, protected_rank)))
    # Rank-matched random basis control (mandatory falsification control from docs/07)
    rand_basis = RightNullSpaceBasis(d_in=d_in, q_init=rng.standard_normal((d_in, protected_rank)))

    w0 = rng.standard_normal((d_out, d_in)) * 0.5
    x_a = rng.standard_normal((128, protected_rank)) @ true_basis.q.T
    y_a_ref = x_a @ w0.T

    # Non-IID specialist tasks B_0 .. B_{n-1} with overlapping input energy onto span(Q_A)
    # so unconstrained updates actively overwrite Task A unless projected into ker(Q_A^T).
    w_true_delta = true_basis.project(rng.standard_normal((d_out, d_in)) * 0.6)
    w_star = w0 + w_true_delta
    worker_data = []
    for _ in range(n_workers):
        x_spec = rng.standard_normal((64, d_in))
        # Conflicting labels on span(Q_A) to stress-test catastrophic forgetting
        y_spec = x_spec @ w_star.T + 0.8 * ((x_spec @ true_basis.q) @ true_basis.q.T) @ (
            rng.standard_normal((d_in, d_out)) * 0.4
        )
        worker_data.append((x_spec, y_spec))

    # Clean held-out specialist eval strictly in orthogonal complement
    x_eval_raw = rng.standard_normal((128, d_in))
    x_eval = x_eval_raw - (x_eval_raw @ true_basis.q) @ true_basis.q.T
    y_eval = x_eval @ w_star.T
    loss_before = float(np.mean((x_eval @ w0.T - y_eval) ** 2))

    arm_specs: list[tuple[str, RightNullSpaceBasis | None, NullSpaceMuLoCoConfig]] = [
        (
            "nullspace_muloco",
            true_basis,
            NullSpaceMuLoCoConfig(
                local_steps_k=8,
                inner_lr=0.05,
                prox_lambda=0.05,
                use_muon=True,
                use_ozaki_rns=True,
                use_nullspace=True,
                keep_frac=0.5,
            ),
        ),
        (
            "random_basis_control",
            rand_basis,
            NullSpaceMuLoCoConfig(
                local_steps_k=8,
                inner_lr=0.05,
                prox_lambda=0.05,
                use_muon=True,
                use_ozaki_rns=True,
                use_nullspace=True,
                keep_frac=0.5,
            ),
        ),
        (
            "vanilla_diloco_l2",
            None,
            NullSpaceMuLoCoConfig(
                local_steps_k=8,
                inner_lr=0.05,
                prox_lambda=0.5,
                use_muon=False,
                use_ozaki_rns=False,
                use_nullspace=False,
                keep_frac=0.5,
            ),
        ),
        (
            "unconstrained_muloco",
            None,
            NullSpaceMuLoCoConfig(
                local_steps_k=8,
                inner_lr=0.05,
                prox_lambda=0.05,
                use_muon=True,
                use_ozaki_rns=False,
                use_nullspace=False,
                keep_frac=0.5,
            ),
        ),
    ]

    results: dict[str, B1ArmResult] = {}
    for arm_name, active_basis, cfg in arm_specs:
        w = w0.copy()
        workers = [NullSpaceMuLoCoWorker(i, (d_out, d_in), cfg) for i in range(n_workers)]
        global_gt = np.zeros_like(w)
        max_leak = 0.0

        for _ in range(epochs):
            deltas = []
            for i, worker in enumerate(workers):
                x_b, y_b = worker_data[i]
                delta, _ = worker.local_train_epoch(
                    w, x_b, y_b, basis=active_basis, global_gt_tracker=global_gt
                )
                deltas.append(delta)
            mean_delta = np.mean(deltas, axis=0)
            if active_basis is not None and cfg.use_nullspace:
                mean_delta = active_basis.project(mean_delta)
            max_leak = max(max_leak, true_basis.orth_leak_sq(mean_delta))
            global_gt = 0.75 * global_gt + 0.25 * mean_delta
            w = w + 0.8 * mean_delta

        forgetting = float(np.mean((x_a @ w.T - y_a_ref) ** 2))
        loss_after = float(np.mean((x_eval @ w.T - y_eval) ** 2))
        reduction_pct = 100.0 * (loss_before - loss_after) / max(loss_before, 1e-12)
        results[arm_name] = B1ArmResult(
            arm=arm_name,
            task_a_forgetting_mse=forgetting,
            specialist_loss_before=loss_before,
            specialist_loss_after=loss_after,
            specialist_loss_reduction_pct=reduction_pct,
            max_orth_leak_sq=max_leak,
        )

    return results


if __name__ == "__main__":
    out = {k: asdict(v) for k, v in run_b1_benchmark().items()}
    print(json.dumps(out, indent=2))
