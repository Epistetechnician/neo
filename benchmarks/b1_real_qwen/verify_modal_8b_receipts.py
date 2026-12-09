"""Pipe Modal Qwen3-8B-Base 10-task benchmark payloads through local Rust neo_node + neo_verify.

Verifies every epoch with:
  - T2 post-quantum SLH-DSA-SHA2-128f signatures
  - 102-bit FRI STARK + FULL-MATRIX 16x64 Fiat-Shamir Freivalds STARK proofs
  - Adaptive Byzantine & sketch-evasion (rows 8..16, lying scalar) rejection
  - Anytime-valid EB+MDL holdout-ledger promotion gating
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "benchmarks/b1_real_qwen/modal_qwen3_8b_10task_raw.json"
OUT_RECEIPT = ROOT / "benchmarks/b1_real_qwen/modal_qwen3_8b_10task_receipt.json"
NEO_NODE = ROOT / "target/debug/neo_node"
NEO_VERIFY = ROOT / "target/debug/neo_verify"


def main() -> None:
    raw = json.loads(RAW_PATH.read_text())
    payloads = raw["neo_epoch_payloads"]

    verified_epochs = []
    promoted_epochs = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for item in payloads:
            ep = item["epoch_id"]
            req_path = tmp / f"ep_{ep}_req.json"
            bundle_path = tmp / f"ep_{ep}_bundle.json"
            req_path.write_text(json.dumps(item["neo_node_request"]))

            node_proc = subprocess.run(
                [str(NEO_NODE), str(req_path), str(bundle_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            verify_proc = subprocess.run(
                [str(NEO_VERIFY), str(bundle_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            bundle = json.loads(bundle_path.read_text())

            # Inspect Worker 4 (Byzantine / sketch-evasion attacker)
            w4 = next(w for w in bundle["worker_records"] if w["worker_index"] == 4)
            admitted_fproofs = [
                w["freivalds_proof"]
                for w in bundle["worker_records"]
                if w["admitted"] and w.get("freivalds_proof") is not None
            ]
            assert len(admitted_fproofs) == bundle["admitted_count"], "Missing Freivalds proof!"
            assert not w4["admitted"], f"Byzantine worker 4 was NOT rejected on epoch {ep}!"

            verdict = bundle["promotion_verdict"]
            rec = {
                "epoch_id": ep,
                "task": item["task"],
                "attack_mode": item["attack_mode"],
                "admitted_count": bundle["admitted_count"],
                "rejected_count": len(bundle["worker_records"]) - bundle["admitted_count"],
                "worker4_rejected": not w4["admitted"],
                "worker4_reject_reason": w4["reject_reason"],
                "freivalds_matrix_dims": [
                    bundle["freivalds_d_out"],
                    bundle["freivalds_d_in"],
                    bundle["freivalds_rank_k"],
                ],
                "freivalds_epoch_root_hex": bytes(bundle["freivalds_epoch_root"]).hex(),
                "candidate_weights_root_hex": bytes(bundle["candidate_weights_root"]).hex(),
                "holdout_ledger_head_hex": bytes(
                    bundle["holdout_receipts"][-1]["entry_hash"]
                ).hex(),
                "bundle_digest_hex": bytes(bundle["bundle_digest"]).hex(),
                "post_merge_orth_leak_sq": bundle["post_merge_orth_leak_sq"],
                "decision": verdict["decision"],
                "eb_lcb": verdict.get("eb_lcb"),
                "core_lcb": verdict.get("core_lcb"),
                "payouts_bps": [p["share_bps"] for p in bundle["payouts"]],
                "neo_node_stdout": node_proc.stdout.strip(),
                "neo_verify_stdout": verify_proc.stdout.strip(),
            }
            verified_epochs.append(rec)
            if verdict["decision"] == "Promote":
                promoted_epochs.append(rec)
            print(
                f"[rust-verify] ep={ep} ({item['task']:22s}) atk={item['attack_mode']:38s} | "
                f"admitted={rec['admitted_count']} w4_rej={rec['worker4_rejected']} "
                f"decision={rec['decision']:7s} | {rec['neo_verify_stdout']}"
            )

    # Save clean compact receipt (without multi-MB raw matrix payloads)
    summary_receipt = {
        "model_id": raw["model_id"],
        "gpu_name": raw["gpu_name"],
        "n_layers_adapted": raw["n_layers_adapted"],
        "layer_shape": raw["layer_shape"],
        "total_adapted_params": raw["total_adapted_params"],
        "elapsed_seconds": raw["elapsed_seconds"],
        "peak_vram_gib": raw["peak_vram_gib"],
        "base_anchor_subjects": raw["base_anchor_subjects"],
        "base_anchor_count": raw["base_anchor_count"],
        "base_anchor_acc": raw["base_anchor_acc"],
        "base_anchor_nll": raw["base_anchor_nll"],
        "task_catalog": raw["task_catalog"],
        "ten_task_results": raw["ten_task_results"],
        "pareto_curves": raw["pareto_curves"],
        "rust_verified_epochs": verified_epochs,
        "promoted_epoch_count": len(promoted_epochs),
        "selected_settlement_epoch": promoted_epochs[-1]
        if promoted_epochs
        else verified_epochs[-1],
    }
    OUT_RECEIPT.write_text(json.dumps(summary_receipt, indent=2))
    print(f"\nWrote verified 8B 10-task receipt to {OUT_RECEIPT}")


if __name__ == "__main__":
    main()
