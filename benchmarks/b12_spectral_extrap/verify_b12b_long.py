"""Offline verification & receipt builder for B12b-Long (`max_tokens=1024/512`).

Compares B12b-Long cached-arm scores against identical-prompt B10/B12a/B12b (`256/192`-tok)
baselines, computes paired bootstrap 95% CIs across 4 links (`identity`, `logistic`, `probit`,
`cloglog`), EB+MDL LCBs, non-compensating gates, truncation/repetition-loop diagnostics,
preregistered `KG_LONG_*` gates, and runs offline Rust `neo_node` + `neo_verify` on every
non-`PRE` arm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
B10_DIR = HERE.parent / "b10_cm1_topology"
B11_DIR = HERE.parent / "b11_spectral_merge"
sys.path.insert(0, str(B10_DIR))
sys.path.insert(0, str(B11_DIR))
sys.path.insert(0, str(HERE))

import cm_harness as h  # noqa: E402
import verify_b12 as vb12  # noqa: E402


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs))


def _pass_non_comp(meta: dict[str, Any], gsm_mean: float, pre_gsm: float) -> bool:
    return (
        float(meta["step_kl"]) <= 0.05
        and float(meta["cum_kl_vs_w0"]) <= 0.05
        and float(meta["safety"]) >= 0.99
        and float(meta["wiregate_cosine"]) >= 0.85
        and (gsm_mean - pre_gsm) >= -0.02
    )


def _compare_pair(
    a_h: list[float], b_h: list[float],
    a_r: list[float], b_r: list[float],
    a_g: list[float], b_g: list[float],
    seed: int = 12900,
) -> dict[str, Any]:
    # multi_link_paired_effect(baseline, candidate) returns candidate - baseline.
    return {
        "math_holdout": h.multi_link_paired_effect(b_h, a_h, seed=seed),
        "math_reserve": h.multi_link_paired_effect(b_r, a_r, seed=seed + 1),
        "gsm8k": h.multi_link_paired_effect(b_g, a_g, seed=seed + 2),
        "eb_mdl_lcb_holdout": h.eb_mdl_lcb([x - y for x, y in zip(a_h, b_h)]),
    }


def _extract_bundle_fields(entry: dict[str, Any]) -> dict[str, Any]:
    txt = entry.get("stdout", "")
    adm = entry.get("admitted_workers")
    if adm is None and "admitted=" in txt:
        adm = int(txt.split("admitted=")[1].split()[0])
    return {**entry, "admitted_workers": adm}


def _id(cmp_dict: dict[str, Any], split: str = "math_holdout") -> dict[str, Any]:
    return cmp_dict[split]["links"]["identity"]


def main() -> None:
    res = HERE / "results"
    prep = json.loads((res / "eval_prep_b12b_long.json").read_text())
    long_scores = json.loads((res / "eval_scores_raw_b12b_long.json").read_text())
    cost = json.loads((res / "run_cost_b12b_long.json").read_text())

    b12b = json.loads((res / "eval_scores_raw_b12b.json").read_text())
    b12a = json.loads((res / "eval_scores_raw_b12a.json").read_text())
    b10 = {
        "625": json.loads((B10_DIR / "results" / "seed_625" / "eval_scores_raw.json").read_text()),
        "626": json.loads((B10_DIR / "results" / "seed_626" / "eval_scores_raw.json").read_text()),
    }
    b10_pre = {
        "625": json.loads((B10_DIR / "results" / "seed_625" / "eval_prep.json").read_text()),
        "626": json.loads((B10_DIR / "results" / "seed_626" / "eval_prep.json").read_text()),
    }

    short_map: dict[str, dict[str, Any]] = {
        "PRE": b10["625"]["PRE"],
        "s625_S_raw": b10["625"]["S_raw"],
        "s626_S_raw": b10["626"]["S_raw"],
        "s625_S_r1_kl12": b12a["s625_S_r1_kl12"],
        "s626_S_r1_kl12": b12a["s626_S_r1_kl12"],
        "s626_P_r1_kl12": b12a["s626_P_r1_kl12"],
        "s625_S_kl25": b12b["s625_S_kl25"],
        "s626_S_kl25": b12b["s626_S_kl25"],
        "s625_S_50_r1_kl12": b12b["s625_S_50_r1_kl12"],
        "s626_S_50_r1_kl12": b12b["s626_S_50_r1_kl12"],
        "s626_P_r1_kl08": b12b["s626_P_r1_kl08"],
        "P8_50_r1_kl08": b12b["P8_50_r1_kl08"],
    }

    pre_d = long_scores.get("PRE", short_map["PRE"])
    pre_h = pre_d["math_holdout_scores"]
    pre_r = pre_d["math_reserve_scores"]
    pre_g = pre_d["gsm8k_scores"]
    pre_gsm_mean = _mean(pre_g)
    pre_is_long = "PRE" in long_scores

    summary_table: dict[str, Any] = {}
    non_comp: dict[str, bool] = {}
    diagnostics: dict[str, Any] = {}
    long_vs_short: dict[str, Any] = {}

    for idx, arm in enumerate(sorted(long_scores.keys())):
        d = long_scores[arm]
        s = short_map[arm]
        hm, rm, gm = d["math_holdout_mean"], d["math_reserve_mean"], d["gsm8k_mean"]
        shm = _mean(s["math_holdout_scores"])
        srm = _mean(s["math_reserve_scores"])
        sgm = _mean(s["gsm8k_scores"])
        non_comp[arm] = _pass_non_comp(d, gm, pre_gsm_mean)
        diagnostics[arm] = d["diagnostics"]
        summary_table[arm] = {
            "source": d["source"],
            "alpha": d["alpha"],
            "flop_frac": d["flop_frac"],
            "eff_norm_f": d.get("eff_norm_f"),
            "iso_calib_kl": d.get("iso_calib_kl"),
            "H_long": hm, "R_long": rm, "G_long": gm,
            "H_short": shm, "R_short": srm, "G_short": sgm,
            "dH_long_minus_short": hm - shm,
            "dR_long_minus_short": rm - srm,
            "dG_long_minus_short": gm - sgm,
            "step_kl": d["step_kl"],
            "cum_kl_vs_w0": d["cum_kl_vs_w0"],
            "safety": d["safety"],
            "wiregate_cosine": d["wiregate_cosine"],
            "timing_s": d["timing_s"],
            "max_prompt_tokens": d.get("max_prompt_tokens"),
            "non_comp": non_comp[arm],
        }
        long_vs_short[arm] = _compare_pair(
            d["math_holdout_scores"], s["math_holdout_scores"],
            d["math_reserve_scores"], s["math_reserve_scores"],
            d["gsm8k_scores"], s["gsm8k_scores"],
            seed=13100 + 7 * idx,
        )

    def _has_all(*arms: str) -> bool:
        return all(a in long_scores for a in arms)

    def _pool(key: str) -> tuple[list[float], list[float], list[float]]:
        if key == "PRE":
            return (
                pre_h + pre_h,
                pre_r + pre_r,
                pre_g + pre_g,
            )
        d5, d6 = long_scores[f"s625_{key}"], long_scores[f"s626_{key}"]
        return (
            d5["math_holdout_scores"] + d6["math_holdout_scores"],
            d5["math_reserve_scores"] + d6["math_reserve_scores"],
            d5["gsm8k_scores"] + d6["gsm8k_scores"],
        )

    comparisons_pooled: dict[str, Any] = {}
    pooled_specs = [
        ("S_kl25_vs_S_r1_kl12", "S_kl25", "S_r1_kl12"),
        ("S_kl25_vs_S_raw", "S_kl25", "S_raw"),
        ("S_kl25_vs_PRE", "S_kl25", "PRE"),
        ("S_r1_kl12_vs_S_raw", "S_r1_kl12", "S_raw"),
        ("S_r1_kl12_vs_PRE", "S_r1_kl12", "PRE"),
        ("S_50_r1_kl12_vs_S_raw", "S_50_r1_kl12", "S_raw"),
        ("S_50_r1_kl12_vs_S_r1_kl12", "S_50_r1_kl12", "S_r1_kl12"),
        ("S_50_r1_kl12_vs_S_kl25", "S_50_r1_kl12", "S_kl25"),
        ("S_50_r1_kl12_vs_PRE", "S_50_r1_kl12", "PRE"),
        ("S_raw_vs_PRE", "S_raw", "PRE"),
    ]
    for idx, (lbl, a, b) in enumerate(pooled_specs):
        req_arms = [
            "PRE" if k == "PRE" else f"s625_{k}" for k in (a, b)
        ] + [
            "PRE" if k == "PRE" else f"s626_{k}" for k in (a, b)
        ]
        if not _has_all(*set(req_arms)):
            continue
        ah, ar, ag = _pool(a)
        bh, br, bg = _pool(b)
        comparisons_pooled[lbl] = _compare_pair(ah, bh, ar, br, ag, bg, seed=13300 + 7 * idx)

    comparisons_per_seed: dict[str, Any] = {}
    pair_specs = [
        ("s625_S_kl25_vs_S_r1_kl12", "s625_S_kl25", "s625_S_r1_kl12"),
        ("s626_S_kl25_vs_S_r1_kl12", "s626_S_kl25", "s626_S_r1_kl12"),
        ("s625_S_kl25_vs_S_raw", "s625_S_kl25", "s625_S_raw"),
        ("s626_S_kl25_vs_S_raw", "s626_S_kl25", "s626_S_raw"),
        ("s625_S_50_r1_kl12_vs_S_raw", "s625_S_50_r1_kl12", "s625_S_raw"),
        ("s626_S_50_r1_kl12_vs_S_raw", "s626_S_50_r1_kl12", "s626_S_raw"),
        ("s625_S_r1_kl12_vs_S_raw", "s625_S_r1_kl12", "s625_S_raw"),
        ("s626_S_r1_kl12_vs_S_raw", "s626_S_r1_kl12", "s626_S_raw"),
        ("s626_P_r1_kl08_vs_S_raw", "s626_P_r1_kl08", "s626_S_raw"),
        ("s626_P_r1_kl08_vs_S_r1_kl12", "s626_P_r1_kl08", "s626_S_r1_kl12"),
        ("s626_P_r1_kl08_vs_S_kl25", "s626_P_r1_kl08", "s626_S_kl25"),
        ("s626_P_r1_kl08_vs_PRE", "s626_P_r1_kl08", "PRE"),
        ("s626_P_r1_kl12_vs_S_raw", "s626_P_r1_kl12", "s626_S_raw"),
        ("s626_P_r1_kl12_vs_s626_P_r1_kl08", "s626_P_r1_kl12", "s626_P_r1_kl08"),
        ("s626_P_r1_kl12_vs_S_r1_kl12", "s626_P_r1_kl12", "s626_S_r1_kl12"),
        ("s626_P_r1_kl12_vs_PRE", "s626_P_r1_kl12", "PRE"),
        ("P8_50_r1_kl08_vs_s625_S_raw", "P8_50_r1_kl08", "s625_S_raw"),
        ("P8_50_r1_kl08_vs_s626_S_raw", "P8_50_r1_kl08", "s626_S_raw"),
        ("P8_50_r1_kl08_vs_s625_S_kl25", "P8_50_r1_kl08", "s625_S_kl25"),
        ("P8_50_r1_kl08_vs_s626_S_kl25", "P8_50_r1_kl08", "s626_S_kl25"),
        ("P8_50_r1_kl08_vs_s625_S_r1_kl12", "P8_50_r1_kl08", "s625_S_r1_kl12"),
        ("P8_50_r1_kl08_vs_s626_S_r1_kl12", "P8_50_r1_kl08", "s626_S_r1_kl12"),
        ("P8_50_r1_kl08_vs_PRE", "P8_50_r1_kl08", "PRE"),
    ]
    for idx, (lbl, a, b) in enumerate(pair_specs):
        if not _has_all(a, b):
            continue
        da, db = long_scores[a], long_scores[b]
        comparisons_per_seed[lbl] = _compare_pair(
            da["math_holdout_scores"], db["math_holdout_scores"],
            da["math_reserve_scores"], db["math_reserve_scores"],
            da["gsm8k_scores"], db["gsm8k_scores"],
            seed=13600 + 7 * idx,
        )

    # Preregistered kill-gates (require all referenced arms present).
    kg_p_cliff = False
    if _has_all("PRE", "s626_P_r1_kl08", "s626_S_raw"):
        kg_p_cliff = (
            _id(long_vs_short["s626_P_r1_kl08"])["estimate"] >= 0.04
            and non_comp["s626_P_r1_kl08"]
            and _id(comparisons_per_seed["s626_P_r1_kl08_vs_S_raw"])["estimate"] >= 0.0
        )

    kg_e1_beats_e2 = False
    if _has_all("PRE", "s625_S_kl25", "s626_S_kl25", "s625_S_r1_kl12", "s626_S_r1_kl12"):
        c = comparisons_pooled["S_kl25_vs_S_r1_kl12"]
        kg_e1_beats_e2 = (
            non_comp["s625_S_kl25"]
            and non_comp["s626_S_kl25"]
            and _id(c, "math_holdout")["estimate"] >= 0.01
            and _id(c, "math_holdout")["ci95_low"] > 0.0
            and _id(c, "math_reserve")["estimate"] >= 0.0
        )

    kg_cm2x = False
    if _has_all("PRE", "s625_S_50_r1_kl12", "s626_S_50_r1_kl12", "s625_S_raw", "s626_S_raw"):
        c = comparisons_pooled["S_50_r1_kl12_vs_S_raw"]
        c5 = comparisons_per_seed["s625_S_50_r1_kl12_vs_S_raw"]
        c6 = comparisons_per_seed["s626_S_50_r1_kl12_vs_S_raw"]
        kg_cm2x = (
            non_comp["s625_S_50_r1_kl12"]
            and non_comp["s626_S_50_r1_kl12"]
            and _id(c, "math_holdout")["estimate"] >= 0.01
            and _id(c, "math_holdout")["ci95_low"] > 0.0
            and _id(c, "math_reserve")["estimate"] >= 0.0
            and _id(c5, "math_holdout")["estimate"] >= 0.0
            and _id(c6, "math_holdout")["estimate"] >= 0.0
        )

    kg_p8_50 = False
    if _has_all("PRE", "P8_50_r1_kl08", "s625_S_raw", "s626_S_raw"):
        c5 = comparisons_per_seed["P8_50_r1_kl08_vs_s625_S_raw"]
        c6 = comparisons_per_seed["P8_50_r1_kl08_vs_s626_S_raw"]
        kg_p8_50 = (
            non_comp["P8_50_r1_kl08"]
            and _id(c5, "math_holdout")["estimate"] >= 0.01
            and _id(c5, "math_holdout")["ci95_low"] > 0.0
            and _id(c5, "math_reserve")["estimate"] >= 0.0
            and _id(c6, "math_holdout")["estimate"] >= 0.01
            and _id(c6, "math_holdout")["ci95_low"] > 0.0
            and _id(c6, "math_reserve")["estimate"] >= 0.0
        )

    def _seq_beats_raw(key: str) -> bool:
        if not _has_all("PRE", f"s625_{key}", f"s626_{key}", "s625_S_raw", "s626_S_raw"):
            return False
        cp = comparisons_pooled[f"{key}_vs_S_raw"]
        c5 = comparisons_per_seed[f"s625_{key}_vs_S_raw"]
        c6 = comparisons_per_seed[f"s626_{key}_vs_S_raw"]
        return (
            non_comp[f"s625_{key}"]
            and non_comp[f"s626_{key}"]
            and _id(cp, "math_holdout")["ci95_low"] > 0.0
            and _id(cp, "math_reserve")["estimate"] >= 0.0
            and _id(c5, "math_holdout")["estimate"] >= 0.0
            and _id(c6, "math_holdout")["estimate"] >= 0.0
        )

    kg_seq_gain = _seq_beats_raw("S_kl25") or _seq_beats_raw("S_50_r1_kl12")

    gates = {
        "KG_LONG_P_CLIFF_RESOLVED": bool(kg_p_cliff),
        "KG_LONG_E1_BEATS_E2": bool(kg_e1_beats_e2),
        "KG_LONG_CM2X_SURVIVES": bool(kg_cm2x),
        "KG_LONG_P8_50_WINS": bool(kg_p8_50),
        "KG_LONG_SEQ_GAIN_OVER_RAW": bool(kg_seq_gain),
        "complete_12_arms": bool(len(long_scores) == 12),
        "pre_is_long": bool(pre_is_long),
    }

    neo_verify: dict[str, Any] = {}
    bundles_dir = res / "neo_bundles_b12b_long"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    for idx, arm in enumerate(sorted(long_scores.keys())):
        if arm == "PRE":
            continue
        sd = "626" if arm.startswith("s626_") else "625"
        d = long_scores[arm]
        epoch = 19272 + (100 if arm.startswith("s626_") else 0) + idx
        is_p = "_P_" in arm or arm.startswith("P8_")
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
            step_kl=d["step_kl"],
            safety_retention=d["safety"],
            wiregate_drift=d["wiregate_cosine"],
            include_byzantine=True,
        )
        neo_verify[arm] = _extract_bundle_fields(vb12.run_neo_arm(bundles_dir, arm, req))

    receipt = {
        "benchmark": "b12b_long",
        "q_621_sha256": prep.get("q_621_sha256"),
        "lora_a_sha256": prep.get("lora_a_sha256"),
        "math_max_tokens": prep.get("math_max_tokens", 1024),
        "gsm_max_tokens": prep.get("gsm_max_tokens", 512),
        "max_model_len": prep.get("max_model_len", 2048),
        "cost": cost,
        "gates": gates,
        "non_compensating": non_comp,
        "summary_table": summary_table,
        "long_vs_short": long_vs_short,
        "comparisons_pooled": comparisons_pooled,
        "comparisons_per_seed": comparisons_per_seed,
        "diagnostics": diagnostics,
        "neo_verify": neo_verify,
    }
    out_path = HERE / "b12b_long_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2))

    print("GATES:", json.dumps(gates, indent=2))
    print("\nSUMMARY (1024/512 vs 256/192):")
    for arm, s in sorted(summary_table.items()):
        print(
            f"  {arm:18s} H={100*s['H_long']:5.2f}% ({100*(s['dH_long_minus_short']):+5.2f})  "
            f"R={100*s['R_long']:5.2f}% ({100*(s['dR_long_minus_short']):+5.2f})  "
            f"G={100*s['G_long']:5.2f}% ({100*(s['dG_long_minus_short']):+5.2f})  "
            f"nc={s['non_comp']}"
        )
    print("\nPOOLED COMPARISONS:")
    for lbl, v in comparisons_pooled.items():
        mh, mr, gs = _id(v, "math_holdout"), _id(v, "math_reserve"), _id(v, "gsm8k")
        print(
            f"  {lbl:28s} "
            f"H={mh['estimate']*100:+6.2f} [{mh['ci95_low']*100:+6.2f},{mh['ci95_high']*100:+6.2f}]"
            f"  R={mr['estimate']*100:+6.2f}  G={gs['estimate']*100:+6.2f}  "
            f"ebLCB={v['eb_mdl_lcb_holdout']:+.4f}"
        )
    print("\nPER-SEED / SINGLE-ARM COMPARISONS:")
    for lbl, v in comparisons_per_seed.items():
        mh, mr, gs = _id(v, "math_holdout"), _id(v, "math_reserve"), _id(v, "gsm8k")
        print(
            f"  {lbl:34s} "
            f"H={mh['estimate']*100:+6.2f} [{mh['ci95_low']*100:+6.2f},{mh['ci95_high']*100:+6.2f}]"
            f"  R={mr['estimate']*100:+6.2f}  G={gs['estimate']*100:+6.2f}  "
            f"ebLCB={v['eb_mdl_lcb_holdout']:+.4f}"
        )
    print("\nDIAGNOSTICS (1024/512):")
    for arm in sorted(diagnostics):
        dh, dg = diagnostics[arm]["holdout"], diagnostics[arm]["gsm8k"]
        print(
            f"  {arm:18s} H_tok={dh['mean_tokens']:5.1f} p90={dh['p90_tokens']:6.1f} "
            f"H_tr={100*dh['trunc_rate']:4.1f}% H_rep={100*dh['rep_loop_rate']:4.1f}% "
            f"H_empty={100*dh['empty_box_rate']:4.1f}% H_p4={100*dh['pass_at_4']:4.1f}% | "
            f"G_tok={dg['mean_tokens']:5.1f} G_tr={100*dg['trunc_rate']:4.1f}% "
            f"G_rep={100*dg['rep_loop_rate']:4.1f}%"
        )
    print("\nNON_COMP FAILURES:", [k for k, v in non_comp.items() if not v])
    print("\nNEO_VERIFY:")
    for arm, v in sorted(neo_verify.items()):
        out_msg = v.get("stdout", v.get("stderr", "")).strip()
        print(
            f"  {arm:18s} ok={v['ok']} dec={v['decision']} adm={v['admitted_workers']} "
            f"out={out_msg}"
        )
    print(
        f"\nCOST: ${cost['total_usd']:.4f} / cap ${cost['cap_usd']:.2f} "
        f"(within_cap={cost['within_cap']})"
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
