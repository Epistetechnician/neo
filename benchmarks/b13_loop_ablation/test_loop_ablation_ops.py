"""Unit tests for B13 nullspace-safe loop-direction ablation primitives."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_ablation_ops as ops  # noqa: E402


def _make_orthonormal_q(d_in: int, k_q: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d_in, k_q)))
    return q


def test_cohens_d_direction_recovers_signal_and_respects_nullspace() -> None:
    rng = np.random.default_rng(7)
    d_in, k_q = 64, 12
    q = _make_orthonormal_q(d_in, k_q, seed=11)
    true_dir = ops.nullspace_project_vec(rng.standard_normal(d_in), q)
    true_dir /= np.linalg.norm(true_dir)

    clean = rng.standard_normal((30, d_in)) * 0.5
    loop = rng.standard_normal((30, d_in)) * 0.5 + 3.0 * true_dir[None, :] + 5.0 * q[:, 0][None, :]

    u_null, cd, gap, raw_norm = ops.cohens_d_direction(loop, clean, q_null=q)
    assert np.linalg.norm(q.T @ u_null) < 1e-13
    assert abs(float(np.dot(u_null, true_dir))) > 0.90
    assert cd > 4.0 and gap > 2.0 and raw_norm > 2.0


@pytest.mark.parametrize("op", ["out_proj", "in_proj", "dual_proj"])
def test_edit_factors_exact_nullspace_and_functional_suppression(op: str) -> None:
    rng = np.random.default_rng(19)
    d_out, d_in, k_q = 48, 96, 16
    w = rng.standard_normal((d_out, d_in)) * 0.2
    q = _make_orthonormal_q(d_in, k_q, seed=23)
    u_out = rng.standard_normal(d_out)
    u_out /= np.linalg.norm(u_out)
    v_in = ops.nullspace_project_vec(rng.standard_normal(d_in), q)
    v_in /= np.linalg.norm(v_in)

    u_fac, v_fac = ops.build_edit_factors(w, q, u_out, v_in, op=op, gamma=1.0)
    dw = u_fac @ v_fac.T

    # Nullspace invariance: DeltaW @ Q == 0 to machine precision, even after fp32 cast.
    assert ops.nullspace_leak_sq_factors(u_fac, v_fac, q) < 1e-24
    u32, v32 = u_fac.astype(np.float32), v_fac.astype(np.float32)
    assert ops.nullspace_leak_sq_factors(u32, v32, q) <= 1e-12
    x_q = q @ rng.standard_normal(k_q)
    assert np.linalg.norm((w + dw) @ x_q - w @ x_q) < 1e-13

    # Exact functional suppression on nullspace activations.
    x_perp = ops.nullspace_project_vec(rng.standard_normal(d_in), q)
    if op == "out_proj":
        assert abs(float(u_out @ ((w + dw) @ x_perp))) < 1e-13
    elif op == "in_proj":
        assert np.linalg.norm((w + dw) @ v_in) < 1e-13

    # Exact combined LoRA + edit nullspace invariance.
    b_lora = rng.standard_normal((d_out, 8)) * 0.05
    a_lora = ops.nullspace_project_rows(rng.standard_normal((8, d_in)) * 0.05, q)
    comb_leak = ops.nullspace_leak_sq_combined(b_lora, a_lora, 2.5, u_fac, v_fac, q)
    assert comb_leak <= 1e-12


@pytest.mark.parametrize("op", ["out_proj", "in_proj", "dual_proj"])
def test_matched_norm_random_control_parity_and_orthogonality(op: str) -> None:
    rng = np.random.default_rng(31)
    d_out, d_in, k_q = 64, 128, 16
    w = rng.standard_normal((d_out, d_in)) * 0.2
    q = _make_orthonormal_q(d_in, k_q, seed=37)
    u_out = rng.standard_normal(d_out)
    u_out /= np.linalg.norm(u_out)
    v_in = ops.nullspace_project_vec(rng.standard_normal(d_in), q)
    v_in /= np.linalg.norm(v_in)

    u_ab, v_ab = ops.build_edit_factors(w, q, u_out, v_in, op=op, gamma=1.0)
    target_norm = ops.factors_frob_norm(u_ab, v_ab)
    assert abs(target_norm - float(np.linalg.norm(u_ab @ v_ab.T, "fro"))) < 1e-12

    u_rn, v_rn, diag = ops.build_matched_norm_random_factors(
        w, q, u_out, v_in, target_norm, op=op, gamma=1.0, seed=13001
    )
    assert u_rn.shape == u_ab.shape and v_rn.shape == v_ab.shape
    assert diag["rel_norm_err"] < 1e-12
    assert abs(diag["cos_u_ref"]) < 1e-12
    assert abs(diag["cos_v_ref"]) < 1e-12
    assert ops.nullspace_leak_sq_factors(u_rn, v_rn, q) <= 1e-12


def test_train_config_selector_filters_noncomp_and_breaks_ties() -> None:
    cands = [
        {
            "id": "bad_kl",
            "top_k": 2,
            "step_kl": 0.08,
            "cum_kl_vs_w0": 0.01,
            "safety": 1.0,
            "wiregate_cosine": 0.99,
            "max_ns_leak_sq": 1e-14,
            "train_select_acc": 0.95,
            "train_select_rep_loop_rate": 0.0,
            "train_select_trunc_rate": 0.0,
        },
        {
            "id": "tie_loopy",
            "top_k": 2,
            "step_kl": 0.01,
            "cum_kl_vs_w0": 0.01,
            "safety": 1.0,
            "wiregate_cosine": 0.99,
            "max_ns_leak_sq": 1e-14,
            "train_select_acc": 0.50,
            "train_select_rep_loop_rate": 0.30,
            "train_select_trunc_rate": 0.40,
        },
        {
            "id": "winner",
            "top_k": 4,
            "step_kl": 0.01,
            "cum_kl_vs_w0": 0.01,
            "safety": 1.0,
            "wiregate_cosine": 0.99,
            "max_ns_leak_sq": 1e-14,
            "train_select_acc": 0.50,
            "train_select_rep_loop_rate": 0.10,
            "train_select_trunc_rate": 0.20,
        },
    ]
    best = ops.choose_best_train_config(cands)
    assert best["id"] == "winner"


def _mk_cmp(est_h: float, lo_h: float, est_r: float, est_g: float = 0.0) -> dict:
    def _blk(e: float, lo: float) -> dict:
        return {
            "links": {
                lk: {"estimate": e, "ci95_low": lo, "ci95_high": e + 0.02}
                for lk in ("identity", "logistic", "probit", "cloglog")
            }
        }

    return {
        "math_holdout": _blk(est_h, lo_h),
        "math_reserve": _blk(est_r, est_r - 0.01),
        "gsm8k": _blk(est_g, est_g - 0.01),
    }


def test_b13_gates_pass_and_random_control_kills_gate() -> None:
    nc = {
        "s626_P_r1_kl08_ablate": True,
        "s626_P_r1_kl12_ablate": True,
        "s625_S_r1_kl12_ablate": True,
        "s626_S_50_r1_kl12_ablate": True,
    }
    reps = {
        "s626_P_r1_kl08_ablate": 0.12,
        "s626_P_r1_kl12_ablate": 0.18,
        "s625_S_r1_kl12_ablate": 0.10,
    }
    cmps = {
        "s626_P_r1_kl08_ablate_vs_unedited": _mk_cmp(0.14, 0.11, 0.10),
        "s626_P_r1_kl08_ablate_vs_rand": _mk_cmp(0.08, 0.05, 0.05),
        "s626_P_r1_kl12_ablate_vs_unedited": _mk_cmp(0.12, 0.09, 0.08),
        "s625_S_r1_kl12_ablate_vs_unedited": _mk_cmp(0.04, 0.02, 0.02),
        "s625_S_r1_kl12_ablate_vs_rand": _mk_cmp(0.03, 0.01, 0.01),
        "s625_S_r1_kl12_ablate_vs_S_raw": _mk_cmp(0.03, 0.015, 0.01, 0.0),
    }
    g = ops.evaluate_b13_gates(non_comp=nc, rep_rates=reps, comparisons=cmps)
    assert all(g.values())

    # If random control ties ablation on seed 626, PAR_RESCUE & CROSS_SEED flip False.
    cmps_rand_tie = dict(cmps)
    cmps_rand_tie["s626_P_r1_kl08_ablate_vs_rand"] = _mk_cmp(0.005, -0.01, 0.0)
    g2 = ops.evaluate_b13_gates(non_comp=nc, rep_rates=reps, comparisons=cmps_rand_tie)
    assert g2["KG_B13_PAR_RESCUE"] is False
    assert g2["KG_B13_CROSS_SEED_MECHANISM"] is False
    assert g2["KG_B13_SEQ_RESCUE"] is True
