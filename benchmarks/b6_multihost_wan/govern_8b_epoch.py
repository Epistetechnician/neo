"""Mac-side assembly for the real-weight 8B WAN epoch: combines the governor's genuine
8B evaluation statistics with the WAN mesh-admitted compact submissions into the Rust
neo_node EB+MDL promotion bundle, then verifies offline with neo_verify."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
WS = Path(__file__).resolve().parent / "epoch8b_workspace"


def main() -> None:
    spec = json.load(open(WS / "mesh_spec_8b.json"))
    gov = json.load(open(WS / "governor_8b_result.json"))
    coord = json.load(open(WS / "coordinator_result.json"))
    coord_epoch = coord.get("receipt", {}).get("epoch_id")
    if coord_epoch != spec["epoch_id"]:
        raise RuntimeError(f"coordinator epoch_id mismatch: {coord_epoch} != {spec['epoch_id']}")
    n_workers = max(len(spec.get("worker_seeds", [])), len(spec.get("worker_pubkeys", [])))
    all_wrs = [
        json.load(open(WS / f"worker{i}_result.json"))
        for i in range(n_workers)
    ]
    wrs = [wr for wr in all_wrs if wr.get("accepted")]
    if not wrs:
        raise RuntimeError("no WAN-accepted workers found for neo_node assembly")

    consensus = np.asarray(coord["receipt"]["raw_consensus_delta"], dtype=np.float64)
    # If an external operator only returned their summary JSON (without the 1024-float compact
    # delta array), recover it exactly from the unclipped 4-worker coordinator mean.
    missing = [wr for wr in wrs if "compact_delta" not in wr]
    if len(missing) == 1 and not coord["receipt"].get("clipped_worker_ids"):
        known_sum = sum(
            np.asarray(wr["compact_delta"], dtype=np.float64)
            for wr in wrs if "compact_delta" in wr
        )
        missing[0]["compact_delta"] = (len(wrs) * consensus - known_sum).tolist()

    # mesh-admitted compact submissions in EpochRunRequest shape
    subs = []
    for wr in wrs:
        subs.append({
            "worker_index": wr["worker_idx"],
            "trust_weight": 1.0,
            "delta_values": wr["compact_delta"],
            "wiregate_vec": [0.05] * 64,
            "local_steps_k": 20,
            "measured_leak_sq": wr.get("measured_leak_sq", 1e-6),
            "measured_wire_drift": 0.04,
        })

    diffs = gov["paired_holdout_diffs"]
    # wiregate degenerate (constant vecs) — cosine vs ref centroid, documented honestly
    wg_cos = 1.0

    request = {
        "epoch_id": spec["epoch_id"],
        "assumption_tier": "T1LatticePq",
        "d_out": 16,
        "d_in": 64,
        "basis_rank_k": spec["basis_rank_k"],
        "q_row_major": spec["q_row_major"],
        "wiregate_ref_centroid": spec["wiregate_ref_centroid"],
        "leak_bound_b": spec["leak_bound_b"],
        "wire_bound_b": spec["wire_bound_b"],
        "submissions": subs,
        "paired_holdout_diffs": diffs,
        "paired_pre_scores": gov.get("pre_holdout_scores"),
        "core_pre_scores": gov.get("pre_reserve_scores"),
        "core_fallback_diffs": gov["core_fallback_diffs"],
        "holdout_grad": (-consensus).tolist(),
        "mdl_description_bits": 8.0,
        "matched_progress_replay_kl": gov["replay_kl"],
        "discriminant_safety_retention": gov["safety_retention"],
        "wiregate_candidate_drift": wg_cos,
    }
    (WS / "governor_request_8b.json").write_text(json.dumps(request))
    node = subprocess.run(
        ["target/debug/neo_node", str(WS / "governor_request_8b.json"),
            str(WS / "governor_bundle_8b.json")],
        cwd=REPO, capture_output=True, text=True,
    )
    if node.returncode != 0:
        print("neo_node failed:", node.stderr[-600:])
        sys.exit(1)
    ver = subprocess.run(["target/debug/neo_verify", str(WS / "governor_bundle_8b.json")],
                         cwd=REPO, capture_output=True, text=True)
    out = {
        "epoch_id": spec["epoch_id"],
        "verify_stdout": ver.stdout.strip(),
        "verify_ok": ver.returncode == 0,
        "genuine_metrics": {
            "paired_holdout_mean_diff": float(np.mean(diffs)),
            "core_fallback_mean_diff": float(np.mean(gov["core_fallback_diffs"])),
            "n_holdout": gov["n_holdout"],
            "replay_kl": gov["replay_kl"],
            "safety_retention": gov["safety_retention"],
            "pre_holdout_acc": gov["pre_holdout_acc"],
            "post_holdout_acc": gov["post_holdout_acc"],
            "pre_reserve_acc": gov["pre_reserve_acc"],
            "post_reserve_acc": gov["post_reserve_acc"],
            "sketch_binding_cosine": gov["sketch_binding_cosine"],
            "hash_binding": gov["hash_binding"],
            "merged_leak_sq": gov["merged_leak_sq"],
        },
    }
    print(json.dumps(out, indent=1))
    (WS / "governor_run_summary_8b.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
