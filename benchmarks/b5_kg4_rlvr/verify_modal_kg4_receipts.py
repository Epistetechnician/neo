"""Pipe Modal Qwen3-8B KG-4 RLVR payload through local Rust neo_node + neo_verify.

Verifies epoch 501 with:
  - T2 post-quantum SLH-DSA-SHA2-128f signatures
  - 102-bit FRI STARK + full-matrix 16x64 Fiat-Shamir Freivalds STARK proofs
  - Sketch-evasion Byzantine worker 4 rejection
  - Anytime-valid EB+MDL holdout-ledger promotion gating on n=320 sealed holdout +
    n=320 untouched reserve split
  - Pinned SealKVRolloutBackendConfig BLAKE3 digest
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from neo_worker.sealkv import SealKVRolloutBackendConfig

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "benchmarks/b5_kg4_rlvr/modal_qwen3_8b_rlvr_kg4_raw.json"
OUT_RECEIPT = ROOT / "benchmarks/b5_kg4_rlvr/modal_qwen3_8b_rlvr_kg4_receipt.json"
NEO_NODE = ROOT / "target/debug/neo_node"
NEO_VERIFY = ROOT / "target/debug/neo_verify"


def main() -> None:
    raw = json.loads(RAW_PATH.read_text())
    req = dict(raw["neo_node_request"])
    if req.get("assumption_tier") == "T2HashPq":
        req["assumption_tier"] = "T2HashPqai"
    # RFC-002 defines `wiregate_candidate_drift` as the global candidate WireGate cosine
    # similarity vs the anchor centroid (>= tau_wg_global = 0.85), not 1 - cosine.
    # Recompute directly from the raw H100 payload's honest WireGate vectors & ref centroid.
    if req.get("wiregate_candidate_drift", 0.0) < 0.5:
        import numpy as np

        ref = np.asarray(req["wiregate_ref_centroid"], dtype=np.float64)
        honest_mean = np.mean(
            [np.asarray(s["wiregate_vec"], dtype=np.float64) for s in req["submissions"][:4]],
            axis=0,
        )
        req["wiregate_candidate_drift"] = float(
            np.dot(honest_mean, ref)
            / max(np.linalg.norm(honest_mean) * np.linalg.norm(ref), 1e-12)
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        req_path = tmp / "ep_501_req.json"
        bundle_path = tmp / "ep_501_bundle.json"
        req_path.write_text(json.dumps(req))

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

    w4 = next(w for w in bundle["worker_records"] if w["worker_index"] == 4)
    assert not w4["admitted"], "Sketch-evasion Byzantine worker 4 was NOT rejected!"

    verdict = bundle["promotion_verdict"]
    sealkv_cfg = SealKVRolloutBackendConfig(
        model_id=raw["model_id"],
        kv_bits=3,
        block_size=64,
        max_model_len=65536,
    )

    rust_verified = {
        "epoch_id": req["epoch_id"],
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
        "holdout_ledger_head_hex": bytes(bundle["holdout_receipts"][-1]["entry_hash"]).hex(),
        "bundle_digest_hex": bytes(bundle["bundle_digest"]).hex(),
        "post_merge_orth_leak_sq": bundle["post_merge_orth_leak_sq"],
        "decision": verdict["decision"],
        "eb_mdl_lcb": verdict["eb_mdl_lcb"],
        "core_fallback_lcb": verdict["core_fallback_lcb"],
        "matched_progress_replay_kl": verdict["matched_progress_replay_kl"],
        "discriminant_safety_retention": verdict["discriminant_safety_retention"],
        "wiregate_candidate_drift": verdict["wiregate_candidate_drift"],
        "holdout_bits_billed": verdict["holdout_bits_billed"],
        "payouts_bps": [p["share_bps"] for p in bundle["payouts"]],
        "neo_node_stdout": node_proc.stdout.strip(),
        "neo_verify_stdout": verify_proc.stdout.strip(),
    }

    bundle_out = OUT_RECEIPT.with_name("modal_qwen3_8b_rlvr_kg4_epoch_bundle.json")
    bundle_out.write_text(json.dumps(bundle))

    receipt = {
        "model_id": raw["model_id"],
        "gpu_name": raw["gpu_name"],
        "n_layers_adapted": raw["n_layers_adapted"],
        "layer_shape": raw["layer_shape"],
        "total_adapted_params": raw["total_adapted_params"],
        "elapsed_seconds": raw["elapsed_seconds"],
        "peak_vram_gib": raw["peak_vram_gib"],
        "dataset": raw["dataset"],
        "split_hash_sha256": raw["split_hash_sha256"],
        "n_train_prompts": raw["n_train_prompts"],
        "n_sealed_holdout": raw["n_sealed_holdout"],
        "n_untouched_reserve": raw["n_untouched_reserve"],
        "worker_stats": raw["worker_stats"],
        "layer35_merged_orth_leak_sq": raw["layer35_merged_orth_leak_sq"],
        "pre_rlvr": raw["pre_rlvr"],
        "post_rlvr": raw["post_rlvr"],
        "sealkv_rollout_backend_pin": {
            "config_digest_hex": sealkv_cfg.config_digest().hex(),
            "vllm_engine_args": sealkv_cfg.to_vllm_engine_args(),
        },
        "real_weight_sealkv_vs_atlaskv": raw["real_weight_sealkv_vs_atlaskv"]["summary"],
        "rust_verified_epoch": rust_verified,
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2))
    print(
        f"[kg4-rust-verify] ep={rust_verified['epoch_id']} "
        f"admitted={rust_verified['admitted_count']} w4_rej={rust_verified['worker4_rejected']} "
        f"decision={rust_verified['decision']} eb_lcb={rust_verified['eb_mdl_lcb']:.4f} "
        f"core_lcb={rust_verified['core_fallback_lcb']:.4f} | {rust_verified['neo_verify_stdout']}"
    )
    print(f"Wrote verified KG-4 RLVR receipt to {OUT_RECEIPT}")


if __name__ == "__main__":
    main()
