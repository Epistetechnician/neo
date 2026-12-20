"""Offline B11 aggregator, 4-link bootstrap stats, kill-gates & Rust neo_verify runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
B10_DIR = HERE.parent / "b10_cm1_topology"
RESULTS = HERE / "results"

sys.path.insert(0, str(B10_DIR))
import cm_harness as h  # noqa: E402

NEO_NODE = REPO / "target" / "release" / "neo_node"
NEO_VERIFY = REPO / "target" / "release" / "neo_verify"


def run_neo_arm(out_dir: Path, arm: str, req: dict[str, Any]) -> dict[str, Any]:
    req_path = out_dir / f"neo_req_{arm}.json"
    bundle_path = out_dir / f"neo_bundle_{arm}.json"
    req_path.write_text(json.dumps(req))

    np_proc = subprocess.run(
        [str(NEO_NODE), str(req_path), str(bundle_path)], capture_output=True, text=True
    )
    if np_proc.returncode != 0:
        return {"arm": arm, "ok": False, "stage": "neo_node", "stderr": np_proc.stderr.strip()}

    vp_proc = subprocess.run([str(NEO_VERIFY), str(bundle_path)], capture_output=True, text=True)
    v_out = vp_proc.stdout.strip()
    decision = (
        "Promote"
        if "decision=Promote" in v_out
        else ("Reject" if "decision=Reject" in v_out else None)
    )
    bundle = json.loads(bundle_path.read_text()) if bundle_path.exists() else {}
    return {
        "arm": arm,
        "ok": vp_proc.returncode == 0 and v_out.startswith("VERIFIED"),
        "stdout": v_out,
        "decision": decision,
        "admitted_workers": bundle.get("admitted_workers")
        or bundle.get("receipt", {}).get("admitted_workers"),
        "rejected_workers": bundle.get("rejected_workers")
        or bundle.get("receipt", {}).get("rejected_workers"),
        "bundle_path": str(bundle_path.relative_to(REPO)),
    }


def pair_stats(a: dict[str, Any], b: dict[str, Any], seed: int = 1100) -> dict[str, Any]:
    return {
        "math_holdout": h.multi_link_paired_effect(
            a["math_holdout_scores"], b["math_holdout_scores"], seed=seed
        ),
        "math_reserve": h.multi_link_paired_effect(
            a["math_reserve_scores"], b["math_reserve_scores"], seed=seed
        ),
        "gsm8k": h.multi_link_paired_effect(a["gsm8k_scores"], b["gsm8k_scores"], seed=seed),
        "eb_mdl_lcb_holdout": h.eb_mdl_lcb(
            [y - x for x, y in zip(a["math_holdout_scores"], b["math_holdout_scores"])]
        ),
    }


def pool_arms(a625: dict[str, Any], a626: dict[str, Any]) -> dict[str, Any]:
    mh = a625["math_holdout_scores"] + a626["math_holdout_scores"]
    mr = a625["math_reserve_scores"] + a626["math_reserve_scores"]
    gs = a625["gsm8k_scores"] + a626["gsm8k_scores"]
    return {
        "math_holdout_scores": mh,
        "math_reserve_scores": mr,
        "gsm8k_scores": gs,
        "math_holdout_mean": sum(mh) / len(mh),
        "math_reserve_mean": sum(mr) / len(mr),
        "gsm8k_mean": sum(gs) / len(gs),
    }


def non_comp_ok(arm: dict[str, Any], pre_gsm: float) -> bool:
    return (
        arm["step_kl"] <= 0.05
        and arm["cum_kl_vs_w0"] <= 0.05
        and (arm["gsm8k_mean"] - pre_gsm) >= -0.02
        and arm["safety"] >= 0.99
        and arm["wiregate_cosine"] >= 0.85
    )


def main() -> int:
    b10_625 = json.loads((B10_DIR / "results/seed_625/eval_scores_raw.json").read_text())
    b10_626 = json.loads((B10_DIR / "results/seed_626/eval_scores_raw.json").read_text())
    prep_625 = json.loads((B10_DIR / "results/seed_625/eval_prep.json").read_text())
    prep_626 = json.loads((B10_DIR / "results/seed_626/eval_prep.json").read_text())
    b11 = json.loads((RESULTS / "eval_scores_raw_b11.json").read_text())
    run_cost = json.loads((RESULTS / "run_cost.json").read_text())
    prep_b11 = json.loads((RESULTS / "eval_prep_b11.json").read_text())

    # Assemble per-seed dicts combining cached B10 baselines and new B11 spectral arms
    by_seed: dict[int, dict[str, Any]] = {625: dict(b10_625), 626: dict(b10_626)}
    for sd in (625, 626):
        for short in ("P_r1_isoKL", "P_r4_isoKL", "P_mp_isoKL", "S_r1_isoKL", "S_r4_isoKL"):
            by_seed[sd][short] = b11[f"s{sd}_{short}"]

    pooled: dict[str, Any] = {}
    for k in (
        "PRE",
        "S_raw",
        "S_isoKL",
        "P_avg_raw",
        "P_avg_isoKL",
        "P_ns_raw",
        "P_ns_isoKL",
        "P_r1_isoKL",
        "P_r4_isoKL",
        "P_mp_isoKL",
        "S_r1_isoKL",
        "S_r4_isoKL",
    ):
        pooled[k] = pool_arms(by_seed[625][k], by_seed[626][k])

    pre_gsm = b10_625["PRE"]["gsm8k_mean"]

    comparisons_pooled: dict[str, Any] = {}
    for cand, s_match in (
        ("P_mp_isoKL", "S_r1_isoKL"),
        ("P_r1_isoKL", "S_r1_isoKL"),
        ("P_r4_isoKL", "S_r4_isoKL"),
    ):
        comparisons_pooled[f"{cand}_vs_PRE"] = pair_stats(pooled["PRE"], pooled[cand])
        comparisons_pooled[f"{cand}_vs_S_isoKL"] = pair_stats(pooled["S_isoKL"], pooled[cand])
        comparisons_pooled[f"{cand}_vs_{s_match}"] = pair_stats(pooled[s_match], pooled[cand])
        comparisons_pooled[f"{cand}_vs_P_avg_isoKL"] = pair_stats(
            pooled["P_avg_isoKL"], pooled[cand]
        )
        comparisons_pooled[f"{cand}_vs_P_ns_isoKL"] = pair_stats(pooled["P_ns_isoKL"], pooled[cand])
        comparisons_pooled[f"{cand}_vs_S_raw"] = pair_stats(pooled["S_raw"], pooled[cand])
    comparisons_pooled["S_r1_isoKL_vs_S_isoKL"] = pair_stats(
        pooled["S_isoKL"], pooled["S_r1_isoKL"]
    )
    comparisons_pooled["S_r4_isoKL_vs_S_isoKL"] = pair_stats(
        pooled["S_isoKL"], pooled["S_r4_isoKL"]
    )
    comparisons_pooled["S_r1_isoKL_vs_PRE"] = pair_stats(pooled["PRE"], pooled["S_r1_isoKL"])
    comparisons_pooled["S_r4_isoKL_vs_PRE"] = pair_stats(pooled["PRE"], pooled["S_r4_isoKL"])

    # K=8 out-of-budget comparisons vs single-seed PRE and pooled K=4 (matched item indices)
    p8_comparisons = {
        "P8_mp_vs_P8_avg": pair_stats(b11["P8_avg_isoKL"], b11["P8_mp_isoKL"]),
        "P8_mp_vs_PRE": pair_stats(b10_625["PRE"], b11["P8_mp_isoKL"]),
        "P8_avg_vs_PRE": pair_stats(b10_625["PRE"], b11["P8_avg_isoKL"]),
        "P8_mp_vs_s625_P_mp": pair_stats(by_seed[625]["P_mp_isoKL"], b11["P8_mp_isoKL"]),
        "P8_mp_vs_s626_P_mp": pair_stats(by_seed[626]["P_mp_isoKL"], b11["P8_mp_isoKL"]),
        "P8_mp_vs_s625_S_isoKL": pair_stats(by_seed[625]["S_isoKL"], b11["P8_mp_isoKL"]),
        "P8_mp_vs_s626_S_isoKL": pair_stats(by_seed[626]["S_isoKL"], b11["P8_mp_isoKL"]),
    }

    # Evaluate preregistered kill-gates
    gates: dict[str, Any] = {}
    for cand, s_match in (
        ("P_mp_isoKL", "S_r1_isoKL"),
        ("P_r1_isoKL", "S_r1_isoKL"),
        ("P_r4_isoKL", "S_r4_isoKL"),
    ):
        a_ok_seeds = {}
        nc_seeds = {}
        for sd in (625, 626):
            d_ns_h = (
                by_seed[sd][cand]["math_holdout_mean"]
                - by_seed[sd]["P_ns_isoKL"]["math_holdout_mean"]
            )
            d_ns_r = (
                by_seed[sd][cand]["math_reserve_mean"]
                - by_seed[sd]["P_ns_isoKL"]["math_reserve_mean"]
            )
            d_avg_h = (
                by_seed[sd][cand]["math_holdout_mean"]
                - by_seed[sd]["P_avg_isoKL"]["math_holdout_mean"]
            )
            nc = non_comp_ok(by_seed[sd][cand], pre_gsm)
            nc_seeds[str(sd)] = nc
            a_ok_seeds[str(sd)] = bool(d_ns_h > 0.0 and d_ns_r > 0.0 and d_avg_h > 0.0 and nc)

        cmp_s = comparisons_pooled[f"{cand}_vs_S_isoKL"]
        cmp_sm = comparisons_pooled[f"{cand}_vs_{s_match}"]
        id_h = cmp_s["math_holdout"]["links"]["identity"]
        id_r = cmp_s["math_reserve"]["links"]["identity"]
        all_4_pos = all(
            cmp_s["math_holdout"]["links"][lk]["estimate"] > 0.0
            for lk in ("identity", "logistic", "probit", "cloglog")
        )
        kg_b = bool(
            id_h["estimate"] > 0.01
            and id_h["ci95_low"] > 0.0
            and id_r["estimate"] > 0.0
            and cmp_sm["math_holdout"]["links"]["identity"]["estimate"] > 0.0
            and all_4_pos
            and all(nc_seeds.values())
        )
        gates[cand] = {
            "KG_B11_A_pass": all(a_ok_seeds.values()),
            "KG_B11_A_per_seed": a_ok_seeds,
            "KG_B11_B_pass": kg_b,
            "non_compensating_per_seed": nc_seeds,
            "pooled_vs_S_isoKL_holdout": id_h,
            "pooled_vs_S_isoKL_reserve": id_r,
            "pooled_vs_S_match_holdout": cmp_sm["math_holdout"]["links"]["identity"],
            "all_4_links_pos_vs_S_isoKL": all_4_pos,
        }

    p8_h = b11["P8_mp_isoKL"]["math_holdout_mean"]
    p8_r = b11["P8_mp_isoKL"]["math_reserve_mean"]
    k4_mp_h = pooled["P_mp_isoKL"]["math_holdout_mean"]
    k4_mp_r = pooled["P_mp_isoKL"]["math_reserve_mean"]
    kg_c = bool(
        p8_h > b11["P8_avg_isoKL"]["math_holdout_mean"]
        and p8_r > b11["P8_avg_isoKL"]["math_reserve_mean"]
        and p8_h > k4_mp_h
        and p8_r > k4_mp_r
    )

    # Offline Rust neo_node/neo_verify checks (with synthetic Byzantine worker 4)
    neo_results: dict[str, Any] = {}
    if NEO_NODE.exists() and NEO_VERIFY.exists():
        neo_dir = RESULTS / "neo_bundles"
        neo_dir.mkdir(parents=True, exist_ok=True)
        for sd, prep_sd in ((625, prep_625), (626, prep_626)):
            pre_h = by_seed[sd]["PRE"]["math_holdout_scores"]
            pre_g = by_seed[sd]["PRE"]["gsm8k_scores"]
            q_flat = prep_sd["q_64x8"]
            for idx, short in enumerate(
                ("P_mp_isoKL", "P_r1_isoKL", "P_r4_isoKL", "S_r1_isoKL", "S_r4_isoKL")
            ):
                arm = by_seed[sd][short]
                req = h.build_neo_epoch_request(
                    epoch_id=sd * 100 + idx + 1,
                    q_64x8=q_flat,
                    honest_slices=prep_sd["honest_slices"]
                    if short.startswith("P_")
                    else [prep_sd["honest_slices"][0]],
                    paired_holdout_diffs=[c - p for c, p in zip(arm["math_holdout_scores"], pre_h)],
                    core_fallback_diffs=[c - p for c, p in zip(arm["gsm8k_scores"], pre_g)],
                    paired_pre_scores=pre_h,
                    core_pre_scores=pre_g,
                    step_kl=arm["step_kl"],
                    safety_retention=arm["safety"],
                    wiregate_drift=arm["wiregate_cosine"],
                    include_byzantine=True,
                )
                neo_results[f"s{sd}_{short}"] = run_neo_arm(neo_dir, f"s{sd}_{short}", req)

    summary_table = {}
    for k, v in pooled.items():
        summary_table[k] = {
            "pooled_H": v["math_holdout_mean"],
            "pooled_R": v["math_reserve_mean"],
            "pooled_G": v["gsm8k_mean"],
            "s625_H": by_seed[625][k]["math_holdout_mean"],
            "s626_H": by_seed[626][k]["math_holdout_mean"],
            "s625_R": by_seed[625][k]["math_reserve_mean"],
            "s626_R": by_seed[626][k]["math_reserve_mean"],
            "s625_G": by_seed[625][k]["gsm8k_mean"],
            "s626_G": by_seed[626][k]["gsm8k_mean"],
        }
    for k in ("P8_avg_isoKL", "P8_mp_isoKL"):
        summary_table[k] = {
            "H": b11[k]["math_holdout_mean"],
            "R": b11[k]["math_reserve_mean"],
            "G": b11[k]["gsm8k_mean"],
            "alpha": b11[k]["alpha"],
            "step_kl": b11[k]["step_kl"],
            "cum_kl_vs_w0": b11[k]["cum_kl_vs_w0"],
            "safety": b11[k]["safety"],
            "wiregate_cosine": b11[k]["wiregate_cosine"],
        }

    receipt = {
        "benchmark": "b11_spectral_merge",
        "q_621_sha256": prep_b11["q_621_sha256"],
        "lora_a_sha256": prep_b11["lora_a_sha256"],
        "cost": run_cost,
        "kg_b11_a_any_pass": any(g["KG_B11_A_pass"] for g in gates.values()),
        "kg_b11_b_any_pass": any(g["KG_B11_B_pass"] for g in gates.values()),
        "kg_b11_c_pass": kg_c,
        "gates": gates,
        "summary_table": summary_table,
        "comparisons_pooled": comparisons_pooled,
        "p8_comparisons": p8_comparisons,
        "arms_prep": prep_b11["arms"],
        "neo_verify": neo_results,
    }
    out_path = HERE / "b11_spectral_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"WROTE {out_path}")
    print(
        f"KG-B11-A any={receipt['kg_b11_a_any_pass']} | "
        f"KG-B11-B any={receipt['kg_b11_b_any_pass']} | KG-B11-C={kg_c}"
    )
    for k, row in summary_table.items():
        if "pooled_H" in row:
            print(
                f"  {k:12s}: H={100 * row['pooled_H']:5.2f}% "
                f"(625:{100 * row['s625_H']:5.2f} 626:{100 * row['s626_H']:5.2f}) "
                f"R={100 * row['pooled_R']:5.2f}% G={100 * row['pooled_G']:5.2f}%"
            )
        else:
            print(
                f"  {k:12s}: H={100 * row['H']:5.2f}% R={100 * row['R']:5.2f}% "
                f"G={100 * row['G']:5.2f}% alpha={row['alpha']:.3f} "
                f"stepKL={row['step_kl']:.5f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
