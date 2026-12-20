"""Offline verifier for B13 (Nullspace-Safe Loop-Direction Ablation, 1024/512 tok).

Pairs B13 edited & matched-norm random control arms against archived B12b-Long
unedited baselines (PRE, S_raw, s626_P_r1_kl08/12, s625_S_r1_kl12, s626_S_50_r1_kl12),
computes 10k-resample 4-link paired bootstrap CIs + EB+MDL LCB, evaluates all 5
preregistered KG_B13_* kill-gates, and replays offline Rust neo_node + neo_verify.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
B10_DIR = REPO / "benchmarks" / "b10_cm1_topology"
B12_DIR = REPO / "benchmarks" / "b12_spectral_extrap"
B13_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(B10_DIR))
sys.path.insert(0, str(B13_DIR))
import cm_harness as h  # noqa: E402
import loop_ablation_ops as ops  # noqa: E402

EXPECTED_Q_SHA = "76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292"
EXPECTED_A_SHA = "97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c"


def _compare_pair(
    a_h: list[float],
    b_h: list[float],
    a_r: list[float],
    b_r: list[float],
    a_g: list[float],
    b_g: list[float],
    *,
    seed: int,
) -> dict[str, Any]:
    """Paired A - B effect across 4 links + EB+MDL LCB.

    Note: cm_harness.multi_link_paired_effect(x, y) returns y - x, so we pass (b, a).
    """
    out: dict[str, Any] = {}
    for idx, (label, xs, ys) in enumerate(
        (("math_holdout", a_h, b_h), ("math_reserve", a_r, b_r), ("gsm8k", a_g, b_g))
    ):
        ml = h.multi_link_paired_effect(ys, xs, n_boot=10000, seed=seed + idx)
        diffs = [float(a) - float(b) for a, b in zip(xs, ys)]
        out[label] = {
            "n": len(diffs),
            "mean_a": float(np.mean(xs)),
            "mean_b": float(np.mean(ys)),
            "eb_mdl_lcb": float(h.eb_mdl_lcb(diffs)),
            "links": ml["links"],
            "all_four_ci_pos": all(
                float(ml["links"][lk]["ci95_low"]) > 0.0
                for lk in ("identity", "logistic", "probit", "cloglog")
            ),
        }
    return out


def _passes_noncomp(arm: dict[str, Any], pre_gsm_mean: float) -> bool:
    return bool(
        float(arm["step_kl"]) <= ops.MAX_NONCOMP_STEP_KL
        and float(arm["cum_kl_vs_w0"]) <= ops.MAX_NONCOMP_CUM_KL
        and float(arm["safety"]) >= ops.MIN_NONCOMP_SAFETY
        and float(arm["wiregate_cosine"]) >= ops.MIN_NONCOMP_WIREGATE
        and float(arm["max_ns_leak_sq"]) <= ops.MAX_FP32_NS_LEAK_SQ
        and float(arm["max_ns_leak_sq_disk_bf16"]) <= ops.MAX_DISK_BF16_NS_LEAK_SQ
        and float(arm["gsm8k_mean"]) >= pre_gsm_mean - ops.MAX_GSM8K_DROP
    )


def main() -> None:
    res_dir = B13_DIR / "results"
    prep = json.loads((res_dir / "eval_prep_b13.json").read_text())
    b13_scores = json.loads((res_dir / "eval_scores_raw_b13.json").read_text())
    cost = json.loads((res_dir / "run_cost_b13.json").read_text())
    b12l_scores = json.loads((B12_DIR / "results" / "eval_scores_raw_b12b_long.json").read_text())

    assert prep["q_621_sha256"] == EXPECTED_Q_SHA
    assert prep["lora_a_sha256"] == EXPECTED_A_SHA

    pre = b12l_scores["PRE"]
    pre_h = pre["math_holdout_scores"]
    pre_g = pre["gsm8k_scores"]
    pre_gsm_mean = float(np.mean(pre_g))

    non_comp: dict[str, bool] = {}
    rep_rates: dict[str, float] = {}
    summary_table: dict[str, Any] = {}

    for name in sorted(b13_scores.keys()):
        d = b13_scores[name]
        base_arm = d["base_arm"]
        base_d = b12l_scores[base_arm]
        nc = _passes_noncomp(d, pre_gsm_mean)
        non_comp[name] = nc
        dh = d["diagnostics"]["holdout"]
        dr = d["diagnostics"]["reserve"]
        dg = d["diagnostics"]["gsm8k"]
        b_dh = base_d["diagnostics"]["holdout"]
        rep_rates[name] = float(dh["rep_loop_rate"])
        summary_table[name] = {
            "base_arm": base_arm,
            "kind": d["kind"],
            "op": d["op"],
            "top_k": d["top_k"],
            "gamma": d["gamma"],
            "selected_layers": d["selected_layers"],
            "total_edit_frob_norm": float(d["total_edit_frob_norm"]),
            "math_holdout": float(d["math_holdout_mean"]),
            "delta_h_vs_unedited": float(d["math_holdout_mean"] - base_d["math_holdout_mean"]),
            "math_holdout_pass4": float(dh["pass_at_4"]),
            "math_holdout_mean_tok": float(dh["mean_tokens"]),
            "math_holdout_trunc_rate": float(dh["trunc_rate"]),
            "math_holdout_rep_loop_rate": float(dh["rep_loop_rate"]),
            "delta_rep_vs_unedited": float(dh["rep_loop_rate"] - b_dh["rep_loop_rate"]),
            "math_holdout_empty_rate": float(dh["empty_box_rate"]),
            "math_reserve": float(d["math_reserve_mean"]),
            "math_reserve_rep_loop_rate": float(dr["rep_loop_rate"]),
            "gsm8k": float(d["gsm8k_mean"]),
            "gsm8k_trunc_rate": float(dg["trunc_rate"]),
            "step_kl": float(d["step_kl"]),
            "cum_kl_vs_w0": float(d["cum_kl_vs_w0"]),
            "calib_kl": float(d["calib_kl"]),
            "safety": float(d["safety"]),
            "wiregate_cosine": float(d["wiregate_cosine"]),
            "max_ns_leak_sq": float(d["max_ns_leak_sq"]),
            "max_ns_leak_sq_disk_bf16": float(d["max_ns_leak_sq_disk_bf16"]),
            "non_comp": nc,
        }

    comparisons: dict[str, Any] = {}
    cmp_specs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for name in sorted(b13_scores.keys()):
        d = b13_scores[name]
        base_arm = d["base_arm"]
        sd = "626" if name.startswith("s626_") else "625"
        cmp_specs.append((f"{name}_vs_unedited", d, b12l_scores[base_arm]))
        cmp_specs.append((f"{name}_vs_PRE", d, pre))
        cmp_specs.append((f"{name}_vs_S_raw", d, b12l_scores[f"s{sd}_S_raw"]))

    for ab, rn in (
        ("s626_P_r1_kl08_ablate", "s626_P_r1_kl08_rand"),
        ("s625_S_r1_kl12_ablate", "s625_S_r1_kl12_rand"),
    ):
        if ab in b13_scores and rn in b13_scores:
            cmp_specs.append((f"{ab}_vs_rand", b13_scores[ab], b13_scores[rn]))

    for idx, (label, da, db) in enumerate(cmp_specs):
        comparisons[label] = _compare_pair(
            da["math_holdout_scores"],
            db["math_holdout_scores"],
            da["math_reserve_scores"],
            db["math_reserve_scores"],
            da["gsm8k_scores"],
            db["gsm8k_scores"],
            seed=14100 + 7 * idx,
        )

    gates = ops.evaluate_b13_gates(
        non_comp=non_comp,
        rep_rates=rep_rates,
        comparisons=comparisons,
    )
    gates["complete_6_arms"] = bool(len(b13_scores) == 6)

    # Offline Rust neo_node + neo_verify replay for all scored B13 arms.
    b10_pre = {
        "625": json.loads((B10_DIR / "results" / "seed_625" / "eval_prep.json").read_text()),
        "626": json.loads((B10_DIR / "results" / "seed_626" / "eval_prep.json").read_text()),
    }
    neo_node = REPO / "target" / "release" / "neo_node"
    neo_verify = REPO / "target" / "release" / "neo_verify"
    if not (neo_node.exists() and neo_verify.exists()):
        subprocess.run(
            ["cargo", "build", "-p", "neo-cli", "--release", "--bins"],
            cwd=REPO,
            check=True,
        )

    bundles_dir = res_dir / "neo_bundles_b13"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    neo_verify_out: dict[str, Any] = {}

    for idx, name in enumerate(sorted(b13_scores.keys())):
        sd = "626" if name.startswith("s626_") else "625"
        d = b13_scores[name]
        epoch = 20272 + (100 if sd == "626" else 0) + idx
        is_p = "_P_" in name
        req = h.build_neo_epoch_request(
            epoch_id=epoch,
            q_64x8=b10_pre[sd]["q_64x8"],
            honest_slices=(
                b10_pre[sd]["honest_slices"] if is_p else [b10_pre[sd]["honest_slices"][0]]
            ),
            paired_holdout_diffs=[c - p for c, p in zip(d["math_holdout_scores"], pre_h)],
            core_fallback_diffs=[c - p for c, p in zip(d["gsm8k_scores"], pre_g)],
            paired_pre_scores=pre_h,
            core_pre_scores=pre_g,
            step_kl=float(d["step_kl"]),
            safety_retention=float(d["safety"]),
            wiregate_drift=float(d["wiregate_cosine"]),
            include_byzantine=True,
        )
        req_p = bundles_dir / f"{name}_req.json"
        bun_p = bundles_dir / f"{name}_bundle.json"
        req_p.write_text(json.dumps(req))
        subprocess.run([str(neo_node), str(req_p), str(bun_p)], check=True, capture_output=True)
        out_str = subprocess.check_output([str(neo_verify), str(bun_p)], text=True).strip()
        dec = "Promote" if "decision=Promote" in out_str else "Reject"
        neo_verify_out[name] = {
            "epoch_id": epoch,
            "ok": out_str.startswith("VERIFIED"),
            "decision": dec,
            "output": out_str,
            "bundle_path": str(bun_p.relative_to(REPO)),
        }

    receipt = {
        "benchmark": "b13_loop_ablation",
        "claim_ceiling": "LocalDevelopmentUnreviewed",
        "q_621_sha256": EXPECTED_Q_SHA,
        "lora_a_sha256": EXPECTED_A_SHA,
        "math_max_tokens": 1024,
        "gsm_max_tokens": 512,
        "max_model_len": 2048,
        "selected_config": prep["selected_config"],
        "unedited_s626_P_r1_kl08_train_select": prep["unedited_s626_P_r1_kl08_train_select"],
        "grid_results": prep["grid_results"],
        "cross_seed_cos_out": prep["cross_seed_cos_out"],
        "cross_seed_cos_in": prep["cross_seed_cos_in"],
        "cost": cost,
        "gates": gates,
        "non_compensating": non_comp,
        "summary_table": summary_table,
        "comparisons": comparisons,
        "neo_verify": neo_verify_out,
    }
    out_path = B13_DIR / "b13_loop_ablation_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2))

    print("\n=== B13 LOOP-DIRECTION ABLATION SUMMARY (1024/512 tok) ===")
    sc = prep["selected_config"]
    print(
        f"Selected train-only config: {sc['id']} "
        f"(op={sc['op']}, K={sc['top_k']}, gamma={sc['gamma']})"
    )
    for name, s in summary_table.items():
        dh_pp = s["delta_h_vs_unedited"] * 100
        drep_pp = s["delta_rep_vs_unedited"] * 100
        print(
            f"  {name:26s} H={s['math_holdout'] * 100:5.2f}% ({dh_pp:+6.2f}pp) "
            f"rep={s['math_holdout_rep_loop_rate'] * 100:5.2f}% ({drep_pp:+6.2f}pp) "
            f"tr={s['math_holdout_trunc_rate'] * 100:5.2f}% "
            f"p4={s['math_holdout_pass4'] * 100:5.2f}% "
            f"R={s['math_reserve'] * 100:5.2f}% G={s['gsm8k'] * 100:5.2f}% nc={s['non_comp']} "
            f"neo={neo_verify_out[name]['decision']}"
        )
    print("\nGates:", json.dumps(gates, indent=2))
    print(
        f"Cost: prep=${cost['prep_usd']:.3f} eval=${cost['eval_usd']:.3f} "
        f"total=${cost['total_usd']:.3f} (within_cap={cost['within_cap']})"
    )
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
