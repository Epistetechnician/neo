"""Smoke test verifying B1 Continual Merge harness & KG-1 falsification controls."""

from __future__ import annotations

from benchmarks.b1_continual_merge.runner import run_b1_benchmark


def test_b1_kg1_nullspace_beats_random_basis_and_vanilla_diloco() -> None:
    res = run_b1_benchmark(seed=2026, n_workers=4, epochs=4)
    ns = res["nullspace_muloco"]
    rand_ctrl = res["random_basis_control"]
    diloco = res["vanilla_diloco_l2"]
    uncon = res["unconstrained_muloco"]

    # NullSpace-MuLoCo preserves Task A to numerical precision while reducing specialist loss
    assert ns.task_a_forgetting_mse < 1e-18
    assert ns.max_orth_leak_sq < 1e-18
    assert ns.specialist_loss_reduction_pct > 25.0

    # Falsification control: random basis and unconstrained arms suffer substantial forgetting
    assert rand_ctrl.task_a_forgetting_mse > 1e-3
    assert diloco.task_a_forgetting_mse > 1e-4
    assert uncon.task_a_forgetting_mse > 1e-3
    assert ns.task_a_forgetting_mse < 1e-10 * rand_ctrl.task_a_forgetting_mse
