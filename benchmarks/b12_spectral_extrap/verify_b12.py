"""Offline B12a aggregator, 4-link bootstrap stats, kill-gates & Rust neo_verify runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
B10_DIR = HERE.parent / "b10_cm1_topology"
B11_DIR = HERE.parent / "b11_spectral_merge"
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


def pair_stats(a: dict[str, Any], b: dict[str, Any], seed: int = 1200) -> dict[str, Any]:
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


def _all_4_pos(cmp_obj: dict[str, Any]) -> bool:
    return all(
        cmp_obj["math_holdout"]["links"][lk]["estimate"] > 0.0
        for lk in ("identity", "logistic", "probit", "cloglog")
    )


def main() -> int:
    b10_625 = json.loads((B10_DIR / "results/seed_625/eval_scores_raw.json").read_text())
    b10_626 = json.loads((B10_DIR / "results/seed_626/eval_scores_raw.json").read_text())
    prep_625 = json.loads((B10_DIR / "results/seed_625/eval_prep.json").read_text())
    prep_626 = json.loads((B10_DIR / "results/seed_626/eval_prep.json").read_text())
    b11 = json.loads((B11_DIR / "results/eval_scores_raw_b11.json").read_text())
    b12 = json.loads((RESULTS / "eval_scores_raw_b12a.json").read_text())
    prep_b12 = json.loads((RESULTS / "eval_prep_b12a.json").read_text())
    run_cost = json.loads((RESULTS / "run_cost_b12a.json").read_text())

    by_seed: dict[int, dict[str, Any]] = {625: dict(b10_625), 626: dict(b10_626)}
    for sd in (625, 626):
        for short in ("P_r1_isoKL", "P_r4_isoKL", "P_mp_isoKL", "S_r1_isoKL", "S_r4_isoKL"):
            by_seed[sd][short] = b11[f"s{sd}_{short}"]
        for short in (
            "S_tail_kl04",
            "P_tail_kl04",
            "S_kl12",
            "P_avg_kl12",
            "S_r1_kl12",
            "P_r1_kl12",
            "S_enorm",
        ):
            by_seed[sd][short] = b12[f"s{sd}_{short}"]

    pooled_keys = (
        "PRE",
        "S_raw",
        "S_isoKL",
        "P_avg_isoKL",
        "P_ns_isoKL",
        "P_r1_isoKL",
        "S_r1_isoKL",
        "S_tail_kl04",
        "P_tail_kl04",
        "S_kl12",
        "P_avg_kl12",
        "S_r1_kl12",
        "P_r1_kl12",
        "S_enorm",
    )
    pooled = {k: pool_arms(by_seed[625][k], by_seed[626][k]) for k in pooled_keys}
    pre_gsm = b10_625["PRE"]["gsm8k_mean"]

    pairs = [
        ("S_r1_kl04_vs_S_tail_kl04", "S_tail_kl04", "S_r1_isoKL"),
        ("P_r1_kl04_vs_P_tail_kl04", "P_tail_kl04", "P_r1_isoKL"),
        ("S_r1_kl12_vs_S_kl12", "S_kl12", "S_r1_kl12"),
        ("P_r1_kl12_vs_P_avg_kl12", "P_avg_kl12", "P_r1_kl12"),
        ("P_r1_kl12_vs_S_r1_kl12", "S_r1_kl12", "P_r1_kl12"),
        ("S_r1_kl04_vs_S_enorm", "S_enorm", "S_r1_isoKL"),
        ("S_kl12_vs_S_isoKL", "S_isoKL", "S_kl12"),
        ("P_avg_kl12_vs_P_avg_isoKL", "P_avg_isoKL", "P_avg_kl12"),
        ("S_r1_kl12_vs_S_r1_kl04", "S_r1_isoKL", "S_r1_kl12"),
        ("P_r1_kl12_vs_P_r1_kl04", "P_r1_isoKL", "P_r1_kl12"),
        ("S_tail_kl04_vs_S_isoKL", "S_isoKL", "S_tail_kl04"),
        ("P_tail_kl04_vs_P_avg_isoKL", "P_avg_isoKL", "P_tail_kl04"),
        ("S_r1_kl12_vs_PRE", "PRE", "S_r1_kl12"),
        ("P_r1_kl12_vs_PRE", "PRE", "P_r1_kl12"),
        ("S_kl12_vs_PRE", "PRE", "S_kl12"),
        ("P_avg_kl12_vs_PRE", "PRE", "P_avg_kl12"),
        ("S_enorm_vs_PRE", "PRE", "S_enorm"),
        ("S_tail_kl04_vs_PRE", "PRE", "S_tail_kl04"),
        ("P_tail_kl04_vs_PRE", "PRE", "P_tail_kl04"),
    ]
    comparisons_pooled = {lbl: pair_stats(pooled[a], pooled[b]) for lbl, a, b in pairs}
    comparisons_per_seed = {
        str(sd): {lbl: pair_stats(by_seed[sd][a], by_seed[sd][b]) for lbl, a, b in pairs[:6]}
        for sd in (625, 626)
    }

    p8_comparisons = {
        "P8_r1_kl04_vs_P8_mp_kl04": pair_stats(b11["P8_mp_isoKL"], b12["P8_r1_kl04"]),
        "P8_r1_kl04_vs_P8_avg_kl04": pair_stats(b11["P8_avg_isoKL"], b12["P8_r1_kl04"]),
        "P8_r1_kl12_vs_P8_r1_kl04": pair_stats(b12["P8_r1_kl04"], b12["P8_r1_kl12"]),
        "P8_r1_kl04_vs_PRE": pair_stats(b10_625["PRE"], b12["P8_r1_kl04"]),
        "P8_r1_kl12_vs_PRE": pair_stats(b10_625["PRE"], b12["P8_r1_kl12"]),
        "P8_r1_kl12_vs_s625_S_r1_kl12": pair_stats(by_seed[625]["S_r1_kl12"], b12["P8_r1_kl12"]),
        "P8_r1_kl12_vs_s626_S_r1_kl12": pair_stats(by_seed[626]["S_r1_kl12"], b12["P8_r1_kl12"]),
    }

    nc_all = {
        f"s{sd}_{k}": non_comp_ok(by_seed[sd][k], pre_gsm)
        for sd in (625, 626)
        for k in (
            "S_r1_isoKL",
            "P_r1_isoKL",
            "S_tail_kl04",
            "P_tail_kl04",
            "S_kl12",
            "P_avg_kl12",
            "S_r1_kl12",
            "P_r1_kl12",
            "S_enorm",
        )
    }
    nc_all["P8_r1_kl04"] = non_comp_ok(b12["P8_r1_kl04"], pre_gsm)
    nc_all["P8_r1_kl12"] = non_comp_ok(b12["P8_r1_kl12"], pre_gsm)

    def _kg_spec(lbl: str) -> bool:
        c = comparisons_pooled[lbl]
        id_h = c["math_holdout"]["links"]["identity"]
        id_r = c["math_reserve"]["links"]["identity"]
        s625_h = comparisons_per_seed["625"][lbl]["math_holdout"]["links"]["identity"]["estimate"]
        s626_h = comparisons_per_seed["626"][lbl]["math_holdout"]["links"]["identity"]["estimate"]
        return bool(
            id_h["estimate"] > 0.01
            and id_h["ci95_low"] > 0.0
            and id_r["estimate"] > 0.0
            and _all_4_pos(c)
            and s625_h > 0.0
            and s626_h > 0.0
        )

    def _kg_highkl(lbl: str, arm_a: str, arm_b: str) -> bool:
        c = comparisons_pooled[lbl]
        id_h = c["math_holdout"]["links"]["identity"]
        id_r = c["math_reserve"]["links"]["identity"]
        nc_ok = all(nc_all[f"s{sd}_{x}"] for sd in (625, 626) for x in (arm_a, arm_b))
        return bool(
            id_h["estimate"] > 0.01
            and id_h["ci95_low"] > 0.0
            and id_r["estimate"] > 0.0
            and _all_4_pos(c)
            and nc_ok
        )

    kg_spec_s = _kg_spec("S_r1_kl04_vs_S_tail_kl04")
    kg_spec_p = _kg_spec("P_r1_kl04_vs_P_tail_kl04")
    kg_highkl_s = _kg_highkl("S_r1_kl12_vs_S_kl12", "S_r1_kl12", "S_kl12")
    kg_highkl_p = _kg_highkl("P_r1_kl12_vs_P_avg_kl12", "P_r1_kl12", "P_avg_kl12")
    s_enorm_beats_r1 = (
        comparisons_pooled["S_r1_kl04_vs_S_enorm"]["math_holdout"]["links"]["identity"]["estimate"]
        <= 0.0
    )
    s_enorm_nc_fail = not (nc_all["s625_S_enorm"] and nc_all["s626_S_enorm"])
    sr1_nc_ok = nc_all["s625_S_r1_isoKL"] and nc_all["s626_S_r1_isoKL"]
    kg_norm = bool((not s_enorm_beats_r1) or (s_enorm_nc_fail and sr1_nc_ok))
    kg_p8 = bool(
        b12["P8_r1_kl04"]["math_holdout_mean"] > b11["P8_mp_isoKL"]["math_holdout_mean"]
        and b12["P8_r1_kl04"]["math_reserve_mean"] > b11["P8_mp_isoKL"]["math_reserve_mean"]
        and b12["P8_r1_kl04"]["math_holdout_mean"] > b11["P8_avg_isoKL"]["math_holdout_mean"]
        and b12["P8_r1_kl04"]["math_reserve_mean"] > b11["P8_avg_isoKL"]["math_reserve_mean"]
    )
    advance_to_b12b = bool((kg_spec_s or kg_spec_p) and (kg_highkl_s or kg_highkl_p or kg_norm))

    neo_results: dict[str, Any] = {}
    if NEO_NODE.exists() and NEO_VERIFY.exists():
        neo_dir = RESULTS / "neo_bundles"
        neo_dir.mkdir(parents=True, exist_ok=True)
        for sd, prep_sd in ((625, prep_625), (626, prep_626)):
            pre_h = by_seed[sd]["PRE"]["math_holdout_scores"]
            pre_g = by_seed[sd]["PRE"]["gsm8k_scores"]
            q_flat = prep_sd["q_64x8"]
            for idx, short in enumerate(
                (
                    "S_tail_kl04",
                    "P_tail_kl04",
                    "S_kl12",
                    "P_avg_kl12",
                    "S_r1_kl12",
                    "P_r1_kl12",
                    "S_enorm",
                )
            ):
                arm = by_seed[sd][short]
                req = h.build_neo_epoch_request(
                    epoch_id=12000 + sd * 10 + idx,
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
    for k in pooled_keys:
        v = pooled[k]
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
    for k in ("P8_r1_kl04", "P8_r1_kl12"):
        summary_table[k] = {
            "H": b12[k]["math_holdout_mean"],
            "R": b12[k]["math_reserve_mean"],
            "G": b12[k]["gsm8k_mean"],
            "alpha": b12[k]["alpha"],
            "calKL": b12[k]["iso_calib_kl"],
            "step_kl": b12[k]["step_kl"],
            "cum_kl_vs_w0": b12[k]["cum_kl_vs_w0"],
            "safety": b12[k]["safety"],
            "wiregate_cosine": b12[k]["wiregate_cosine"],
        }

    receipt = {
        "benchmark": "b12a_spectral_extrap",
        "q_621_sha256": prep_b12["q_621_sha256"],
        "lora_a_sha256": prep_b12["lora_a_sha256"],
        "cost": run_cost,
        "gates": {
            "KG_B12_SPEC_S": kg_spec_s,
            "KG_B12_SPEC_P": kg_spec_p,
            "KG_B12_HIGHKL_S": kg_highkl_s,
            "KG_B12_HIGHKL_P": kg_highkl_p,
            "KG_B12_NORM": kg_norm,
            "KG_B12_P8": kg_p8,
            "advance_to_b12b": advance_to_b12b,
        },
        "non_compensating": nc_all,
        "summary_table": summary_table,
        "comparisons_pooled": comparisons_pooled,
        "comparisons_per_seed": comparisons_per_seed,
        "p8_comparisons": p8_comparisons,
        "spectra": prep_b12.get("spectra", {}),
        "arms_prep": prep_b12["arms"],
        "neo_verify": neo_results,
    }
    out_path = HERE / "b12a_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"WROTE {out_path}")
    print(json.dumps(receipt["gates"], indent=2))
    for k, row in summary_table.items():
        if "pooled_H" in row:
            print(
                f"  {k:14s}: H={100 * row['pooled_H']:5.2f}% "
                f"(625:{100 * row['s625_H']:5.2f} 626:{100 * row['s626_H']:5.2f}) "
                f"R={100 * row['pooled_R']:5.2f}% G={100 * row['pooled_G']:5.2f}%"
            )
        else:
            print(
                f"  {k:14s}: H={100 * row['H']:5.2f}% R={100 * row['R']:5.2f}% "
                f"G={100 * row['G']:5.2f}% alpha={row['alpha']:.3f} stepKL={row['step_kl']:.5f}"
            )
    print("\nKEY PAIRED COMPARISONS (pooled H / R / G):")
    for lbl in (
        "S_r1_kl04_vs_S_tail_kl04",
        "P_r1_kl04_vs_P_tail_kl04",
        "S_r1_kl12_vs_S_kl12",
        "P_r1_kl12_vs_P_avg_kl12",
        "P_r1_kl12_vs_S_r1_kl12",
        "S_r1_kl04_vs_S_enorm",
        "S_kl12_vs_S_isoKL",
        "P_avg_kl12_vs_P_avg_isoKL",
        "S_r1_kl12_vs_S_r1_kl04",
        "P_r1_kl12_vs_P_r1_kl04",
        "S_r1_kl12_vs_PRE",
        "P_r1_kl12_vs_PRE",
        "S_kl12_vs_PRE",
        "P_avg_kl12_vs_PRE",
    ):
        c = comparisons_pooled[lbl]
        ih = c["math_holdout"]["links"]["identity"]
        ir = c["math_reserve"]["links"]["identity"]
        ig = c["gsm8k"]["links"]["identity"]
        print(
            f"  {lbl:28s}: H={100 * ih['estimate']:+5.2f}pp [{100 * ih['ci95_low']:+5.2f}, "
            f"{100 * ih['ci95_high']:+5.2f}] | R={100 * ir['estimate']:+5.2f}pp | "
            f"G={100 * ig['estimate']:+5.2f}pp | lcb={c['eb_mdl_lcb_holdout']:+.4f}"
        )
    print("\nP8 COMPARISONS (2x FLOPs):")
    for lbl, c in p8_comparisons.items():
        ih = c["math_holdout"]["links"]["identity"]
        ir = c["math_reserve"]["links"]["identity"]
        ig = c["gsm8k"]["links"]["identity"]
        print(
            f"  {lbl:30s}: H={100 * ih['estimate']:+5.2f}pp [{100 * ih['ci95_low']:+5.2f}, "
            f"{100 * ih['ci95_high']:+5.2f}] | R={100 * ir['estimate']:+5.2f}pp | "
            f"G={100 * ig['estimate']:+5.2f}pp"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
