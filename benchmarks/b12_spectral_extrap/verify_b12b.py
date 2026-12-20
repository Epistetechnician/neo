"""Offline verification & receipt builder for B12b (`b12b_scaling`).

Aggregates B12b raw scores alongside B10/B11/B12a reference baselines on identical prompt
splits, computes paired bootstrap 95% CIs across 4 links, EB+MDL LCBs, non-compensating
gates, token/truncation/pass@4 cliff diagnostics, preregistered KG_B12B_* kill-gates, and
runs Rust `neo_node` + `neo_verify` on every B12b arm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
B10_DIR = HERE.parent / "b10_cm1_topology"
B11_DIR = HERE.parent / "b11_spectral_merge"
REPO_ROOT = HERE.parents[1]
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
    seed: int = 1202,
) -> dict[str, Any]:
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


def main() -> None:
    res = HERE / "results"
    prep = json.loads((res / "eval_prep_b12b.json").read_text())
    b12b = json.loads((res / "eval_scores_raw_b12b.json").read_text())
    cost = json.loads((res / "run_cost_b12b.json").read_text())
    b12a = json.loads((res / "eval_scores_raw_b12a.json").read_text())
    b11 = json.loads((B11_DIR / "results" / "eval_scores_raw_b11.json").read_text())
    b10 = {
        "625": json.loads((B10_DIR / "results" / "seed_625" / "eval_scores_raw.json").read_text()),
        "626": json.loads((B10_DIR / "results" / "seed_626" / "eval_scores_raw.json").read_text()),
    }
    b10_pre = {
        "625": json.loads((B10_DIR / "results" / "seed_625" / "eval_prep.json").read_text()),
        "626": json.loads((B10_DIR / "results" / "seed_626" / "eval_prep.json").read_text()),
    }

    pre_h = b10["625"]["PRE"]["math_holdout_scores"]
    pre_g = b10["625"]["PRE"]["gsm8k_scores"]
    pre_gsm_mean = _mean(pre_g)

    def _get(sd: str, key: str) -> dict[str, Any]:
        if key == "PRE":
            return b10["625"]["PRE"]
        if key in ("S_raw", "S_isoKL", "P_avg_isoKL", "P_ns_isoKL"):
            return b10[sd][key]
        if key in ("S_r1_isoKL", "P_r1_isoKL"):
            return b11[f"s{sd}_{key}"]
        if key in ("S_kl12", "S_r1_kl12", "S_enorm", "P_r1_kl12"):
            return b12a[f"s{sd}_{key}"]
        return b12b[f"s{sd}_{key}"]

    def _pool(key: str) -> tuple[list[float], list[float], list[float]]:
        d5, d6 = _get("625", key), _get("626", key)
        return (
            d5["math_holdout_scores"] + d6["math_holdout_scores"],
            d5["math_reserve_scores"] + d6["math_reserve_scores"],
            d5["gsm8k_scores"] + d6["gsm8k_scores"],
        )

    pooled_keys = [
        "PRE", "S_raw", "S_isoKL", "S_r1_isoKL", "S_kl12", "S_r1_kl12", "S_enorm",
        "P_r1_isoKL", "P_r1_kl12",
        "S_enorm12", "S_kl25", "S_r1_kl20", "S_50_kl12", "S_50_r1_kl12", "S_25_kl12", "P_r1_kl08",
    ]
    pooled = {k: _pool(k) for k in pooled_keys}

    summary_table: dict[str, Any] = {}
    for k in pooled_keys:
        d5, d6 = _get("625", k), _get("626", k)
        hh, rr, gg = pooled[k]
        row: dict[str, Any] = {
            "pooled_H": _mean(hh), "pooled_R": _mean(rr), "pooled_G": _mean(gg),
            "s625_H": _mean(d5["math_holdout_scores"]), "s626_H": _mean(d6["math_holdout_scores"]),
            "s625_R": _mean(d5["math_reserve_scores"]), "s626_R": _mean(d6["math_reserve_scores"]),
            "s625_G": _mean(d5["gsm8k_scores"]), "s626_G": _mean(d6["gsm8k_scores"]),
        }
        if f"s625_{k}" in b12b:
            row["s625_alpha"] = b12b[f"s625_{k}"]["alpha"]
            row["s626_alpha"] = b12b[f"s626_{k}"]["alpha"]
            row["s625_effN"] = b12b[f"s625_{k}"]["eff_norm_f"]
            row["s626_effN"] = b12b[f"s626_{k}"]["eff_norm_f"]
            row["s625_calKL"] = b12b[f"s625_{k}"]["iso_calib_kl"]
            row["s626_calKL"] = b12b[f"s626_{k}"]["iso_calib_kl"]
        summary_table[k] = row

    p8_keys = [
        ("P8_r1_kl04", b12a),
        ("P8_r1_kl12", b12a),
        ("P8_50_r1_kl04", b12b),
        ("P8_50_r1_kl08", b12b),
    ]
    for pk, src in p8_keys:
        d = src[pk]
        summary_table[pk] = {
            "H": _mean(d["math_holdout_scores"]),
            "R": _mean(d["math_reserve_scores"]),
            "G": _mean(d["gsm8k_scores"]),
            "alpha": d["alpha"],
            "effN": d["eff_norm_f"],
            "calKL": d["iso_calib_kl"],
            "step_kl": d["step_kl"],
            "cum_kl_vs_w0": d["cum_kl_vs_w0"],
            "safety": d["safety"],
            "wiregate_cosine": d["wiregate_cosine"],
        }

    pairs_pooled = [
        ("S_r1_kl12_vs_S_enorm12", "S_r1_kl12", "S_enorm12"),
        ("S_enorm12_vs_PRE", "S_enorm12", "PRE"),
        ("S_enorm12_vs_S_kl12", "S_enorm12", "S_kl12"),
        ("S_kl25_vs_S_kl12", "S_kl25", "S_kl12"),
        ("S_kl25_vs_S_r1_kl20", "S_kl25", "S_r1_kl20"),
        ("S_r1_kl20_vs_S_r1_kl12", "S_r1_kl20", "S_r1_kl12"),
        ("S_r1_kl20_vs_PRE", "S_r1_kl20", "PRE"),
        ("S_kl25_vs_PRE", "S_kl25", "PRE"),
        ("S_50_kl12_vs_S_raw", "S_50_kl12", "S_raw"),
        ("S_50_kl12_vs_S_kl12", "S_50_kl12", "S_kl12"),
        ("S_50_kl12_vs_PRE", "S_50_kl12", "PRE"),
        ("S_50_r1_kl12_vs_S_raw", "S_50_r1_kl12", "S_raw"),
        ("S_50_r1_kl12_vs_S_kl12", "S_50_r1_kl12", "S_kl12"),
        ("S_50_r1_kl12_vs_S_r1_kl12", "S_50_r1_kl12", "S_r1_kl12"),
        ("S_50_r1_kl12_vs_S_50_kl12", "S_50_r1_kl12", "S_50_kl12"),
        ("S_50_r1_kl12_vs_PRE", "S_50_r1_kl12", "PRE"),
        ("S_25_kl12_vs_S_raw", "S_25_kl12", "S_raw"),
        ("S_25_kl12_vs_S_kl12", "S_25_kl12", "S_kl12"),
        ("S_25_kl12_vs_PRE", "S_25_kl12", "PRE"),
        ("P_r1_kl08_vs_P_r1_isoKL", "P_r1_kl08", "P_r1_isoKL"),
        ("P_r1_kl12_vs_P_r1_kl08", "P_r1_kl12", "P_r1_kl08"),
        ("P_r1_kl08_vs_S_isoKL", "P_r1_kl08", "S_isoKL"),
    ]
    comparisons_pooled: dict[str, Any] = {}
    for idx, (lbl, a, b) in enumerate(pairs_pooled):
        ah, ar, ag = pooled[a]
        bh, br, bg = pooled[b]
        comparisons_pooled[lbl] = _compare_pair(ah, bh, ar, br, ag, bg, seed=12200 + 7 * idx)

    comparisons_per_seed: dict[str, Any] = {"625": {}, "626": {}}
    seed_pairs = [
        ("S_r1_kl12_vs_S_enorm12", "S_r1_kl12", "S_enorm12"),
        ("S_kl25_vs_S_kl12", "S_kl25", "S_kl12"),
        ("S_r1_kl20_vs_S_r1_kl12", "S_r1_kl20", "S_r1_kl12"),
        ("S_50_kl12_vs_S_raw", "S_50_kl12", "S_raw"),
        ("S_50_r1_kl12_vs_S_raw", "S_50_r1_kl12", "S_raw"),
        ("S_25_kl12_vs_S_raw", "S_25_kl12", "S_raw"),
        ("P_r1_kl08_vs_P_r1_isoKL", "P_r1_kl08", "P_r1_isoKL"),
    ]
    for sd in ("625", "626"):
        for idx, (lbl, a, b) in enumerate(seed_pairs):
            da, db = _get(sd, a), _get(sd, b)
            comparisons_per_seed[sd][lbl] = _compare_pair(
                da["math_holdout_scores"], db["math_holdout_scores"],
                da["math_reserve_scores"], db["math_reserve_scores"],
                da["gsm8k_scores"], db["gsm8k_scores"],
                seed=12500 + int(sd) + 5 * idx,
            )

    p8_comparisons: dict[str, Any] = {}
    for pk in ("P8_50_r1_kl04", "P8_50_r1_kl08"):
        dp = b12b[pk]
        for ref_k in ("PRE", "S_isoKL", "S_raw", "S_r1_isoKL", "S_r1_kl12"):
            for sd in ("625", "626"):
                dr = _get(sd, ref_k)
                lbl = f"{pk}_vs_s{sd}_{ref_k}"
                p8_comparisons[lbl] = _compare_pair(
                    dp["math_holdout_scores"], dr["math_holdout_scores"],
                    dp["math_reserve_scores"], dr["math_reserve_scores"],
                    dp["gsm8k_scores"], dr["gsm8k_scores"],
                    seed=12800 + int(sd) + 17 * len(p8_comparisons),
                )

    non_comp: dict[str, bool] = {}
    for arm, d in sorted(b12b.items()):
        non_comp[arm] = _pass_non_comp(d, _mean(d["gsm8k_scores"]), pre_gsm_mean)

    def _both_nc(key: str) -> bool:
        return non_comp.get(f"s625_{key}", False) and non_comp.get(f"s626_{key}", False)

    def _id(cmp_dict: dict[str, Any], split: str = "math_holdout") -> dict[str, Any]:
        return cmp_dict[split]["links"]["identity"]

    # Preregistered kill-gates
    c_e2 = comparisons_pooled["S_r1_kl12_vs_S_enorm12"]
    s5 = _id(comparisons_per_seed["625"]["S_r1_kl12_vs_S_enorm12"])["estimate"]
    s6 = _id(comparisons_per_seed["626"]["S_r1_kl12_vs_S_enorm12"])["estimate"]
    r1_nc = _pass_non_comp(
        b12a["s625_S_r1_kl12"], _mean(b12a["s625_S_r1_kl12"]["gsm8k_scores"]), pre_gsm_mean
    ) and _pass_non_comp(
        b12a["s626_S_r1_kl12"], _mean(b12a["s626_S_r1_kl12"]["gsm8k_scores"]), pre_gsm_mean
    )
    kg_e2 = (
        (_id(c_e2)["estimate"] >= 0.015 and _id(c_e2)["ci95_low"] > 0.0 and s5 > 0.0 and s6 > 0.0)
        or (not _both_nc("S_enorm12") and r1_nc and _id(c_e2)["estimate"] >= 0.0)
    )

    def _cm_ok(key: str) -> bool:
        cr = comparisons_pooled[f"{key}_vs_S_raw"]
        ck = comparisons_pooled[f"{key}_vs_S_kl12"]
        return (
            _both_nc(key)
            and _id(cr, "math_holdout")["estimate"] >= 0.0
            and _id(cr, "math_reserve")["estimate"] >= 0.0
            and _id(ck, "math_holdout")["estimate"] >= -0.01
        )

    kg_cm_2x = _cm_ok("S_50_kl12") or _cm_ok("S_50_r1_kl12")
    kg_cm_4x = _cm_ok("S_25_kl12")

    def _expo_ok(key: str, cmp_key: str) -> bool:
        c = comparisons_pooled[cmp_key]
        return (
            _both_nc(key)
            and _id(c, "math_holdout")["estimate"] >= 0.01
            and _id(c, "math_holdout")["ci95_low"] > 0.0
            and _id(c, "math_reserve")["estimate"] >= 0.0
        )

    kg_expo_peak = _expo_ok("S_kl25", "S_kl25_vs_S_kl12") or _expo_ok(
        "S_r1_kl20", "S_r1_kl20_vs_S_r1_kl12"
    )

    def _p8_ok(pk: str) -> bool:
        if not non_comp.get(pk, False):
            return False
        for sd in ("625", "626"):
            ci = _id(p8_comparisons[f"{pk}_vs_s{sd}_S_isoKL"], "math_holdout")
            cr_h = _id(p8_comparisons[f"{pk}_vs_s{sd}_S_raw"], "math_holdout")
            cr_r = _id(p8_comparisons[f"{pk}_vs_s{sd}_S_raw"], "math_reserve")
            ok = (
                ci["estimate"] >= 0.01
                and ci["ci95_low"] > 0.0
                and cr_h["estimate"] >= 0.0
                and cr_r["estimate"] >= 0.0
            )
            if not ok:
                return False
        return True

    kg_p8_50 = _p8_ok("P8_50_r1_kl04") or _p8_ok("P8_50_r1_kl08")

    gates = {
        "KG_B12B_E2_DENOISE": bool(kg_e2),
        "KG_B12B_CM_2X": bool(kg_cm_2x),
        "KG_B12B_CM_4X": bool(kg_cm_4x),
        "KG_B12B_EXPO_PEAK": bool(kg_expo_peak),
        "KG_B12B_P8_50": bool(kg_p8_50),
        "advance_to_b12c": bool(kg_e2 or kg_cm_2x or kg_cm_4x or kg_expo_peak or kg_p8_50),
    }

    # Offline Rust neo_node / neo_verify for every B12b arm
    neo_verify: dict[str, Any] = {}
    bundles_dir = res / "neo_bundles_b12b"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    for idx, arm in enumerate(sorted(b12b.keys())):
        sd = "626" if arm.startswith("s626_") else "625"
        d = b12b[arm]
        epoch = 18272 + (100 if arm.startswith("s626_") else 0) + idx
        is_p = "_P_" in arm or arm.startswith("P8_")
        honest_slices = (
            b10_pre[sd]["honest_slices"] if is_p else [b10_pre[sd]["honest_slices"][0]]
        )
        req = h.build_neo_epoch_request(
            epoch_id=epoch,
            q_64x8=b10_pre[sd]["q_64x8"],
            honest_slices=honest_slices,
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

    diagnostics = {arm: b12b[arm].get("diagnostics") for arm in sorted(b12b.keys())}

    receipt = {
        "benchmark": "b12b_scaling",
        "q_621_sha256": prep["q_621_sha256"],
        "lora_a_sha256": prep["lora_a_sha256"],
        "ckpt_cos": prep["ckpt_cos"],
        "cost": cost,
        "gates": gates,
        "non_compensating": non_comp,
        "summary_table": summary_table,
        "comparisons_pooled": comparisons_pooled,
        "comparisons_per_seed": comparisons_per_seed,
        "p8_comparisons": p8_comparisons,
        "diagnostics": diagnostics,
        "arms_prep": prep["arms"],
        "neo_verify": neo_verify,
    }
    out_path = HERE / "b12b_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2))

    print("GATES:", json.dumps(gates, indent=2))
    print("\nSUMMARY (pooled 2-seed):")
    for k in pooled_keys:
        s = summary_table[k]
        extra = ""
        if "s625_effN" in s:
            extra = (
                f"  effN={s['s625_effN']:.2f}/{s['s626_effN']:.2f}"
                f" calKL={s['s625_calKL']:.3f}/{s['s626_calKL']:.3f}"
            )
        print(
            f"  {k:14s} H={100*s['pooled_H']:5.2f}%"
            f" ({100*s['s625_H']:5.2f}/{100*s['s626_H']:5.2f})"
            f"  R={100*s['pooled_R']:5.2f}%  G={100*s['pooled_G']:5.2f}%{extra}"
        )
    for pk, _ in p8_keys:
        s = summary_table[pk]
        print(
            f"  {pk:14s} H={100*s['H']:5.2f}%  R={100*s['R']:5.2f}%"
            f"  G={100*s['G']:5.2f}%  effN={s['effN']:.2f} calKL={s['calKL']:.3f}"
        )
    print("\nKEY COMPARISONS:")
    for lbl, v in comparisons_pooled.items():
        mh = _id(v, "math_holdout")
        mr = _id(v, "math_reserve")
        gs = _id(v, "gsm8k")
        print(
            f"  {lbl:28s} H={mh['estimate']*100:+6.2f}"
            f" [{mh['ci95_low']*100:+6.2f},{mh['ci95_high']*100:+6.2f}]"
            f"  R={mr['estimate']*100:+6.2f}  G={gs['estimate']*100:+6.2f}"
            f"  ebLCB={v['eb_mdl_lcb_holdout']:+.4f}"
        )
    print("\nCLIFF / LENGTH DIAGNOSTICS:")
    for arm in sorted(diagnostics):
        dh = diagnostics[arm]["holdout"]
        dg = diagnostics[arm]["gsm8k"]
        print(
            f"  {arm:18s} H_tok={dh['mean_tokens']:5.1f} H_tr={100*dh['trunc_rate']:4.1f}%"
            f" H_empty={100*dh['empty_box_rate']:4.1f}% H_p4={100*dh['pass_at_4']:4.1f}%"
            f" | G_tok={dg['mean_tokens']:5.1f} G_tr={100*dg['trunc_rate']:4.1f}%"
        )
    print("\nNON_COMP FAILURES:", [k for k, v in non_comp.items() if not v])
    print("\nNEO_VERIFY:")
    for arm, v in sorted(neo_verify.items()):
        out = v.get("stdout", v.get("stderr", "")).strip()
        print(f"  {arm:18s} ok={v['ok']} dec={v['decision']} adm={v['admitted_workers']} out={out}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
