"""B13 Nullspace-Safe Loop-Direction Ablation: pure linear-algebra & gate primitives."""

from __future__ import annotations

from typing import Any

import numpy as np

MIN_NONCOMP_SAFETY = 0.99
MIN_NONCOMP_WIREGATE = 0.85
MAX_NONCOMP_STEP_KL = 0.05
MAX_NONCOMP_CUM_KL = 0.05
MAX_FP32_NS_LEAK_SQ = 1e-12
MAX_DISK_BF16_NS_LEAK_SQ = 1e-5
MAX_GSM8K_DROP = 0.02

CANDIDATE_GRID: list[dict[str, Any]] = [
    {"id": "out_k2_g10", "op": "out_proj", "top_k": 2, "gamma": 1.0},
    {"id": "out_k4_g10", "op": "out_proj", "top_k": 4, "gamma": 1.0},
    {"id": "out_k8_g10", "op": "out_proj", "top_k": 8, "gamma": 1.0},
    {"id": "out_k4_g15", "op": "out_proj", "top_k": 4, "gamma": 1.5},
    {"id": "in_k4_g10", "op": "in_proj", "top_k": 4, "gamma": 1.0},
    {"id": "dual_k4_g10", "op": "dual_proj", "top_k": 4, "gamma": 1.0},
]


def nullspace_project_vec(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Double-projects vector v onto null(Q^T) = (I - Q Q^T) v in float64."""
    v64 = np.asarray(v, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    out = v64 - q64 @ (q64.T @ v64)
    out = out - q64 @ (q64.T @ out)
    return out


def nullspace_project_rows(mat: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Double-projects rows of mat onto null(Q^T): mat @ (I - Q Q^T) in float64."""
    m64 = np.asarray(mat, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    out = m64 - (m64 @ q64) @ q64.T
    out = out - (out @ q64) @ q64.T
    return out


def cohens_d_direction(
    loop_acts: np.ndarray,
    clean_acts: np.ndarray,
    q_null: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Difference-in-means unit direction and per-rollout projection Cohen's d.

    If q_null is provided, projects the mean difference into null(Q^T) before normalizing.
    """
    la = np.asarray(loop_acts, dtype=np.float64)
    ca = np.asarray(clean_acts, dtype=np.float64)
    if la.ndim != 2 or ca.ndim != 2 or la.shape[1] != ca.shape[1]:
        raise ValueError(f"Incompatible shapes: loop={la.shape}, clean={ca.shape}")
    if la.shape[0] < 2 or ca.shape[0] < 2:
        raise ValueError(f"Need >=2 samples per class: loop={la.shape[0]}, clean={ca.shape[0]}")

    diff = la.mean(axis=0) - ca.mean(axis=0)
    if q_null is not None:
        diff = nullspace_project_vec(diff, q_null)
    raw_norm = float(np.linalg.norm(diff))
    if raw_norm < 1e-12:
        return np.zeros_like(diff), 0.0, 0.0, raw_norm

    unit = diff / raw_norm
    p_loop = la @ unit
    p_clean = ca @ unit
    gap = float(p_loop.mean() - p_clean.mean())
    pooled_var = 0.5 * (float(p_loop.var(ddof=1)) + float(p_clean.var(ddof=1)))
    cohen_d = float(gap / np.sqrt(pooled_var + 1e-8))
    return unit, cohen_d, gap, raw_norm


def factors_frob_norm(u_fac: np.ndarray, v_fac: np.ndarray) -> float:
    """Exact ||U @ V^T||_F computed in O(r^2 * (d_out + d_in))."""
    u64 = np.asarray(u_fac, dtype=np.float64)
    v64 = np.asarray(v_fac, dtype=np.float64)
    frob_sq = float(np.sum((u64.T @ u64) * (v64.T @ v64)))
    return float(np.sqrt(max(0.0, frob_sq)))


def nullspace_leak_sq_factors(u_fac: np.ndarray, v_fac: np.ndarray, q: np.ndarray) -> float:
    """Exact ||(U @ V^T) @ Q||_F^2 / (||U @ V^T||_F^2 + 1e-12)."""
    u64 = np.asarray(u_fac, dtype=np.float64)
    v64 = np.asarray(v_fac, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    num = float(np.sum((u64 @ (v64.T @ q64)) ** 2))
    den = float(max(0.0, np.sum((u64.T @ u64) * (v64.T @ v64))))
    return float(num / (den + 1e-12))


def nullspace_leak_sq_combined(
    b_lora: np.ndarray,
    a_lora: np.ndarray,
    alpha: float,
    u_fac: np.ndarray | None,
    v_fac: np.ndarray | None,
    q: np.ndarray,
) -> float:
    """Exact ||(alpha B A + U V^T) @ Q||_F^2 / (||alpha B A + U V^T||_F^2 + 1e-12)."""
    b64 = np.asarray(b_lora, dtype=np.float64) * float(alpha)
    a64 = np.asarray(a_lora, dtype=np.float64)
    if u_fac is not None and v_fac is not None:
        u_all = np.concatenate([b64, np.asarray(u_fac, dtype=np.float64)], axis=1)
        v_all = np.concatenate([a64.T, np.asarray(v_fac, dtype=np.float64)], axis=1)
    else:
        u_all = b64
        v_all = a64.T
    return nullspace_leak_sq_factors(u_all, v_all, q)


def build_edit_factors(
    w_cand: np.ndarray,
    q: np.ndarray,
    u_out: np.ndarray | None,
    v_in: np.ndarray | None,
    op: str,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build low-rank (U, V) edit factors with DeltaW = U @ V^T strictly in null(Q^T).

    w_cand: (d_out, d_in), q: (d_in, k_q).
    Returns float64 (U: (d_out, r), V: (d_in, r)).
    """
    w64 = np.asarray(w_cand, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    g = float(gamma)

    if op == "out_proj":
        if u_out is None:
            raise ValueError("u_out required for out_proj")
        u = np.asarray(u_out, dtype=np.float64)
        u_norm = float(np.linalg.norm(u))
        if u_norm < 1e-12:
            raise ValueError("u_out has zero norm")
        u = u / u_norm
        row_perp = nullspace_project_vec(u @ w64, q64)
        return (-g * u)[:, None], row_perp[:, None]

    if op == "in_proj":
        if v_in is None:
            raise ValueError("v_in required for in_proj")
        v = nullspace_project_vec(v_in, q64)
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-12:
            raise ValueError("v_in has zero norm after nullspace projection")
        v = v / v_norm
        col = w64 @ v
        return (-g * col)[:, None], v[:, None]

    if op == "dual_proj":
        u1, v1 = build_edit_factors(w64, q64, u_out, None, "out_proj", g)
        u2, v2 = build_edit_factors(w64, q64, None, v_in, "in_proj", g)
        return np.concatenate([u1, u2], axis=1), np.concatenate([v1, v2], axis=1)

    raise ValueError(f"Unknown ablation op: {op}")


def build_matched_norm_random_factors(
    w_cand: np.ndarray,
    q: np.ndarray,
    u_ref: np.ndarray | None,
    v_ref: np.ndarray | None,
    target_frob_norm: float,
    op: str,
    gamma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build matched-rank, matched-Frobenius-norm random control strictly in null(Q^T).

    Random direction(s) are explicitly orthogonalized against (u_ref, v_ref) so
    |cos(rand, ref)| < 1e-12 << 0.10, and per-layer ||U_r V_r^T||_F matches
    target_frob_norm to < 1e-6 relative error.
    """
    w64 = np.asarray(w_cand, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    d_out, d_in = w64.shape
    rng = np.random.default_rng(int(seed))

    u_r = rng.standard_normal(d_out)
    cos_u = 0.0
    if u_ref is not None:
        ur_norm = float(np.linalg.norm(u_ref))
        if ur_norm > 1e-12:
            u_hat = np.asarray(u_ref, dtype=np.float64) / ur_norm
            u_r = u_r - float(np.dot(u_r, u_hat)) * u_hat
            u_r = u_r / max(float(np.linalg.norm(u_r)), 1e-12)
            cos_u = float(np.dot(u_r, u_hat))
    else:
        u_r = u_r / max(float(np.linalg.norm(u_r)), 1e-12)

    v_r = nullspace_project_vec(rng.standard_normal(d_in), q64)
    cos_v = 0.0
    if v_ref is not None:
        vr_perp = nullspace_project_vec(v_ref, q64)
        vr_norm = float(np.linalg.norm(vr_perp))
        if vr_norm > 1e-12:
            v_hat = vr_perp / vr_norm
            v_r = v_r - float(np.dot(v_r, v_hat)) * v_hat
            v_r = nullspace_project_vec(v_r, q64)
            v_r = v_r / max(float(np.linalg.norm(v_r)), 1e-12)
            cos_v = float(np.dot(v_r, v_hat))
    else:
        v_r = v_r / max(float(np.linalg.norm(v_r)), 1e-12)

    u_fac, v_fac = build_edit_factors(w64, q64, u_r, v_r, op, gamma)
    cur_norm = factors_frob_norm(u_fac, v_fac)
    if cur_norm < 1e-12:
        raise ValueError("Random control factors collapsed to zero norm")
    scale = float(target_frob_norm) / cur_norm
    u_fac = u_fac * scale

    actual_norm = factors_frob_norm(u_fac, v_fac)
    rel_err = abs(actual_norm - float(target_frob_norm)) / max(float(target_frob_norm), 1e-12)
    leak_sq = nullspace_leak_sq_factors(u_fac, v_fac, q64)
    assert rel_err < 1e-6, f"Matched-norm mismatch: rel_err={rel_err}"
    assert leak_sq <= MAX_FP32_NS_LEAK_SQ, f"Random control nullspace leak={leak_sq}"
    assert abs(cos_u) < 0.10 and abs(cos_v) < 0.10, f"Random control aligned: {cos_u}, {cos_v}"

    diag = {
        "target_frob_norm": float(target_frob_norm),
        "actual_frob_norm": float(actual_norm),
        "rel_norm_err": float(rel_err),
        "cos_u_ref": float(cos_u),
        "cos_v_ref": float(cos_v),
        "leak_sq": float(leak_sq),
    }
    return u_fac, v_fac, diag


def select_top_k_layers(scores_by_layer: dict[int, float], top_k: int) -> list[int]:
    """Deterministic top-K layer selection by descending score, tie-breaking by layer index."""
    if top_k <= 0 or top_k > len(scores_by_layer):
        raise ValueError(f"Invalid top_k={top_k} for {len(scores_by_layer)} layers")
    ranked = sorted(scores_by_layer.items(), key=lambda kv: (-float(kv[1]), int(kv[0])))
    return [int(li) for li, _ in ranked[:top_k]]


def passes_prep_noncomp(meta: dict[str, Any]) -> bool:
    """Preregistered prep-phase non-compensating checks (zero holdout peeking)."""
    return bool(
        float(meta["step_kl"]) <= MAX_NONCOMP_STEP_KL
        and float(meta["cum_kl_vs_w0"]) <= MAX_NONCOMP_CUM_KL
        and float(meta["safety"]) >= MIN_NONCOMP_SAFETY
        and float(meta["wiregate_cosine"]) >= MIN_NONCOMP_WIREGATE
        and float(meta["max_ns_leak_sq"]) <= MAX_FP32_NS_LEAK_SQ
    )


def choose_best_train_config(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact preregistered Section 2.3 train-only config selection rule."""
    passing = [c for c in candidates if passes_prep_noncomp(c)]
    if not passing:
        raise ValueError("No B13 candidate config passed prep non-compensating gates")
    return min(
        passing,
        key=lambda c: (
            -float(c["train_select_acc"]),
            float(c["train_select_rep_loop_rate"]),
            float(c["train_select_trunc_rate"]),
            int(c["top_k"]),
            float(c.get("total_edit_frob_norm", 0.0)),
            str(c["id"]),
        ),
    )


def _all4_ci_pos(cmp_split: dict[str, Any]) -> bool:
    links = cmp_split["links"]
    return all(
        float(links[lk]["ci95_low"]) > 0.0
        for lk in ("identity", "logistic", "probit", "cloglog")
    )


def evaluate_b13_gates(
    *,
    non_comp: dict[str, bool],
    rep_rates: dict[str, float],
    comparisons: dict[str, dict[str, Any]],
) -> dict[str, bool]:
    """Evaluate all 5 preregistered B13 falsification kill-gates (Section 5)."""
    def _has(*keys: str) -> bool:
        return all(k in comparisons for k in keys)

    kg_par_rescue = False
    if (
        "s626_P_r1_kl08_ablate" in non_comp
        and "s626_P_r1_kl08_ablate" in rep_rates
        and _has("s626_P_r1_kl08_ablate_vs_unedited", "s626_P_r1_kl08_ablate_vs_rand")
    ):
        c_un = comparisons["s626_P_r1_kl08_ablate_vs_unedited"]
        c_rn = comparisons["s626_P_r1_kl08_ablate_vs_rand"]
        kg_par_rescue = bool(
            non_comp["s626_P_r1_kl08_ablate"]
            and float(c_un["math_holdout"]["links"]["identity"]["estimate"]) >= 0.05
            and _all4_ci_pos(c_un["math_holdout"])
            and float(c_un["math_reserve"]["links"]["identity"]["estimate"]) >= 0.03
            and float(rep_rates["s626_P_r1_kl08_ablate"]) <= 0.25
            and float(c_rn["math_holdout"]["links"]["identity"]["estimate"]) >= 0.02
            and _all4_ci_pos(c_rn["math_holdout"])
        )

    kg_par_highkl = False
    if (
        "s626_P_r1_kl12_ablate" in non_comp
        and "s626_P_r1_kl12_ablate" in rep_rates
        and _has("s626_P_r1_kl12_ablate_vs_unedited")
    ):
        c_un = comparisons["s626_P_r1_kl12_ablate_vs_unedited"]
        kg_par_highkl = bool(
            non_comp["s626_P_r1_kl12_ablate"]
            and float(c_un["math_holdout"]["links"]["identity"]["estimate"]) >= 0.05
            and _all4_ci_pos(c_un["math_holdout"])
            and float(c_un["math_reserve"]["links"]["identity"]["estimate"]) >= 0.0
            and float(rep_rates["s626_P_r1_kl12_ablate"]) <= 0.30
        )

    kg_seq_rescue = False
    if (
        "s625_S_r1_kl12_ablate" in non_comp
        and "s625_S_r1_kl12_ablate" in rep_rates
        and _has("s625_S_r1_kl12_ablate_vs_unedited", "s625_S_r1_kl12_ablate_vs_rand")
    ):
        c_un = comparisons["s625_S_r1_kl12_ablate_vs_unedited"]
        c_rn = comparisons["s625_S_r1_kl12_ablate_vs_rand"]
        kg_seq_rescue = bool(
            non_comp["s625_S_r1_kl12_ablate"]
            and float(c_un["math_holdout"]["links"]["identity"]["estimate"]) >= 0.02
            and _all4_ci_pos(c_un["math_holdout"])
            and float(c_un["math_reserve"]["links"]["identity"]["estimate"]) >= 0.0
            and float(rep_rates["s625_S_r1_kl12_ablate"]) <= 0.20
            and float(c_rn["math_holdout"]["links"]["identity"]["estimate"]) >= 0.01
            and _all4_ci_pos(c_rn["math_holdout"])
        )

    kg_beats_sraw = False
    for arm in (
        "s626_P_r1_kl08_ablate",
        "s626_P_r1_kl12_ablate",
        "s625_S_r1_kl12_ablate",
        "s626_S_50_r1_kl12_ablate",
    ):
        k = f"{arm}_vs_S_raw"
        if arm in non_comp and non_comp[arm] and k in comparisons:
            c = comparisons[k]
            if (
                float(c["math_holdout"]["links"]["identity"]["estimate"]) >= 0.01
                and _all4_ci_pos(c["math_holdout"])
                and float(c["math_reserve"]["links"]["identity"]["estimate"]) >= 0.0
                and float(c["gsm8k"]["links"]["identity"]["estimate"]) >= -0.01
            ):
                kg_beats_sraw = True

    kg_cross_seed = bool(kg_par_rescue and kg_seq_rescue)
    return {
        "KG_B13_PAR_RESCUE": bool(kg_par_rescue),
        "KG_B13_PAR_HIGHKL": bool(kg_par_highkl),
        "KG_B13_SEQ_RESCUE": bool(kg_seq_rescue),
        "KG_B13_BEATS_SRAW": bool(kg_beats_sraw),
        "KG_B13_CROSS_SEED_MECHANISM": bool(kg_cross_seed),
    }
