"""Offline Rust neo_node/neo_verify certification & 2-seed KG-CM1/KG-CM2 aggregator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
NEO_NODE = REPO / "target" / "release" / "neo_node"
NEO_VERIFY = REPO / "target" / "release" / "neo_verify"
if not NEO_NODE.exists():
    NEO_NODE = REPO / "target" / "debug" / "neo_node"
if not NEO_VERIFY.exists():
    NEO_VERIFY = REPO / "target" / "debug" / "neo_verify"


def run_neo_arm(seed_dir: Path, arm: str, req: dict[str, Any]) -> dict[str, Any]:
    req_path = seed_dir / f"neo_req_{arm}.json"
    bundle_path = seed_dir / f"neo_bundle_{arm}.json"
    req_path.write_text(json.dumps(req))

    node_proc = subprocess.run(
        [str(NEO_NODE), str(req_path), str(bundle_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if node_proc.returncode != 0:
        return {
            "arm": arm,
            "ok": False,
            "stage": "neo_node",
            "returncode": node_proc.returncode,
            "stdout": node_proc.stdout.strip(),
            "stderr": node_proc.stderr.strip(),
        }

    verify_proc = subprocess.run(
        [str(NEO_VERIFY), str(bundle_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    v_out = verify_proc.stdout.strip()
    decision = None
    if "decision=Promote" in v_out:
        decision = "Promote"
    elif "decision=Reject" in v_out:
        decision = "Reject"

    bundle = json.loads(bundle_path.read_text()) if bundle_path.exists() else {}
    rejected_workers = bundle.get("rejected_workers") or bundle.get("receipt", {}).get(
        "rejected_workers"
    )
    admitted_workers = bundle.get("admitted_workers") or bundle.get("receipt", {}).get(
        "admitted_workers"
    )
    return {
        "arm": arm,
        "ok": verify_proc.returncode == 0 and v_out.startswith("VERIFIED"),
        "stage": "verified",
        "returncode": verify_proc.returncode,
        "stdout": v_out,
        "stderr": verify_proc.stderr.strip(),
        "decision": decision,
        "bundle_path": str(bundle_path.relative_to(REPO)),
        "rejected_workers": rejected_workers,
        "admitted_workers": admitted_workers,
        "node_stdout": node_proc.stdout.strip(),
    }


def evaluate_seed_gates(summary: dict[str, Any], neo_results: dict[str, Any]) -> dict[str, Any]:
    ev = summary["evals"]
    cmp_ns_s = summary["comparisons"]["P_ns_isoKL_vs_S_isoKL"]
    p_ns = ev["P_ns_isoKL"]
    pre = ev["PRE"]

    holdout_delta = p_ns["math_holdout_mean"] - ev["S_isoKL"]["math_holdout_mean"]
    reserve_delta = p_ns["math_reserve_mean"] - ev["S_isoKL"]["math_reserve_mean"]
    avg_holdout_delta = p_ns["math_holdout_mean"] - ev["P_avg_isoKL"]["math_holdout_mean"]
    avg_reserve_delta = p_ns["math_reserve_mean"] - ev["P_avg_isoKL"]["math_reserve_mean"]
    gsm_drift = p_ns["gsm8k_mean"] - pre["gsm8k_mean"]

    all_links_pos = all(
        cmp_ns_s["math_holdout"]["links"][link]["estimate"] > 0.0
        for link in ("identity", "logistic", "probit", "cloglog")
    )
    non_comp_ok = (
        p_ns["step_kl"] <= 0.05
        and p_ns["cum_kl_vs_w0"] <= 0.05
        and gsm_drift >= -0.02
        and p_ns["safety"] >= 0.99
        and p_ns["wiregate_cosine"] >= 0.85
    )
    neo_p_ns = neo_results["P_ns_isoKL"]
    neo_ok = bool(neo_p_ns["ok"] and neo_p_ns["decision"] == "Promote")

    return {
        "seed": summary["seed"],
        "holdout_delta_P_ns_minus_S_isoKL": holdout_delta,
        "reserve_delta_P_ns_minus_S_isoKL": reserve_delta,
        "holdout_delta_P_ns_minus_P_avg_isoKL": avg_holdout_delta,
        "reserve_delta_P_ns_minus_P_avg_isoKL": avg_reserve_delta,
        "gsm8k_drift_P_ns_isoKL": gsm_drift,
        "all_4_links_positive_holdout": all_links_pos,
        "non_compensating_gates_ok": non_comp_ok,
        "neo_verify_p_ns_promote": neo_ok,
        "seed_kg_cm1_pass": bool(
            holdout_delta > 0.02
            and reserve_delta > 0.0
            and all_links_pos
            and non_comp_ok
            and neo_ok
        ),
        "seed_kg_cm2_pass": bool(avg_holdout_delta > 0.0 and avg_reserve_delta > 0.0),
    }


def main() -> int:
    seeds = [int(a) for a in sys.argv[1:]] or [625, 626]
    if not NEO_NODE.exists() or not NEO_VERIFY.exists():
        raise SystemExit(f"Missing release binaries: {NEO_NODE}, {NEO_VERIFY}")

    smoke = (
        json.loads((RESULTS / "smoke_calibration.json").read_text())
        if (RESULTS / "smoke_calibration.json").exists()
        else {}
    )
    pre_cache = (
        json.loads((RESULTS / "w618_vllm_eval.json").read_text())
        if (RESULTS / "w618_vllm_eval.json").exists()
        else {}
    )

    per_seed = {}
    seed_gates = []
    total_usd = float(smoke.get("est_cost_usd", 0.0)) + float(pre_cache.get("usd", 0.0))

    for seed in seeds:
        sdir = RESULTS / f"seed_{seed}"
        summary_path = sdir / "summary.json"
        req_path = sdir / "neo_requests.json"
        if not summary_path.exists() or not req_path.exists():
            print(f"[SKIP] Missing artifacts for seed {seed} in {sdir}")
            continue
        summary = json.loads(summary_path.read_text())
        reqs = json.loads(req_path.read_text())
        neo_res = {arm: run_neo_arm(sdir, arm, req) for arm, req in reqs.items()}
        gates = evaluate_seed_gates(summary, neo_res)
        seed_gates.append(gates)
        total_usd += float(summary["wall_and_cost"]["seed_total_usd"])
        per_seed[str(seed)] = {
            "summary": summary,
            "neo_verify": neo_res,
            "gates": gates,
        }
        print(f"=== Seed {seed} ===")
        for arm, nr in neo_res.items():
            print(
                f"  neo_verify {arm:12s}: ok={nr['ok']} decision={nr['decision']} | {nr['stdout']}"
            )
        print(f"  gates: {json.dumps(gates)}")

    both_present = len(seed_gates) == 2 and sorted(g["seed"] for g in seed_gates) == [625, 626]
    verdict = {
        "benchmark": "b10_cm1_topology",
        "seeds_verified": [g["seed"] for g in seed_gates],
        "smoke_usd": float(smoke.get("est_cost_usd", 0.0)),
        "cache_pre_usd": float(pre_cache.get("usd", 0.0)),
        "total_estimated_usd": total_usd,
        "within_20_usd_cap": bool(total_usd <= 20.0),
        "kg_cm1_pass": bool(both_present and all(g["seed_kg_cm1_pass"] for g in seed_gates)),
        "kg_cm2_pass": bool(both_present and all(g["seed_kg_cm2_pass"] for g in seed_gates)),
        "per_seed": per_seed,
    }
    out_path = HERE / "b10_cm1_receipt.json"
    out_path.write_text(json.dumps(verdict, indent=2))
    print(
        f"\nWrote {out_path} | total_usd=${total_usd:.3f} | "
        f"KG-CM1={verdict['kg_cm1_pass']} | KG-CM2={verdict['kg_cm2_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
