"""Governor + settlement bridge for WAN mesh epochs: takes the admitted worker
submissions from a genuine multi-host WAN epoch, computes GENUINE paired-holdout
statistics for the aggregated consensus delta on the tiny transformer, executes the
Rust neo_node governor pipeline (EB+MDL promotion gate + HoldoutLedger + attribution),
verifies offline with neo_verify, and emits the settlement extraction JSON for
on-chain settlement on NeoCommonsEscrowV2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neo_worker.torch_lora import (  # noqa: E402
    TinyCausalTransformer,
    compute_replay_kl,
)
from neo_worker.wiregate import WireGateMonitor  # noqa: E402

WS = Path(__file__).resolve().parent / "epoch_workspace"
REPO = Path(__file__).resolve().parents[2]
N_HOLDOUT = 400


def main() -> None:
    spec = json.load(open(WS / "mesh_spec.json"))
    mesh = json.load(open(WS / "modal_coordinator_result.json"))["receipt"]
    epoch_id = int(mesh["epoch_id"])

    seed = 601
    torch.manual_seed(seed)
    vocab_size, d_model = 16, 64
    base = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )
    task_a_ids = torch.randint(0, vocab_size, (12, 8))
    with torch.no_grad():
        logits_a_ref, h_a_ref = base(task_a_ids)
    wg = WireGateMonitor(d_hidden=d_model, seed=99)
    ref_centroid = np.asarray(spec["wiregate_ref_centroid"], dtype=np.float64)

    # Load the 4 honest admitted submissions (seeds 11,12,13 mac + 14 modal)
    subs, deltas = [], []
    files = ["sub_0.json", "sub_1.json", "sub_2.json", "sub_modal14.json"]
    for i, fn in enumerate(files):
        d = json.load(open(WS / "submissions" / fn))
        delta = np.asarray(d["delta_values"], dtype=np.float64).reshape(vocab_size, d_model)
        deltas.append(delta)
        subs.append({
            "worker_index": i,
            "trust_weight": 1.0,
            "delta_values": d["delta_values"],
            "wiregate_vec": d["wiregate_vec"],
            "local_steps_k": 10,
            "measured_leak_sq": d["measured_leak_sq"],
            "measured_wire_drift": d["measured_wire_drift"],
        })

    # WAN-binding check: mean honest delta vs mesh ClippedGossip consensus delta
    consensus = np.asarray(mesh["raw_consensus_delta"], dtype=np.float64).reshape(
        vocab_size, d_model
    )
    mean_delta = np.mean(deltas, axis=0)
    bind_cos = float(
        np.dot(consensus.ravel(), mean_delta.ravel())
        / (np.linalg.norm(consensus) * np.linalg.norm(mean_delta) + 1e-12)
    )

    # Apply consensus delta to base model -> candidate
    cand = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )
    cand.load_state_dict(base.state_dict())
    with torch.no_grad():
        cand.lm_head.w0.add_(torch.from_numpy(consensus).float())

    # GENUINE paired holdout: mixture of offsets (+3,+4,+5); per-item diffs in {-1,0,1}
    gen = torch.Generator().manual_seed(77777)  # sealed holdout gen, disjoint from train shards
    diffs, core_diffs = [], []
    for _ in range(N_HOLDOUT):
        x = torch.randint(0, vocab_size, (1, 8), generator=gen)
        off = [3, 4, 5][int(torch.randint(0, 3, (1,), generator=gen))]
        y = (x + off) % vocab_size
        with torch.no_grad():
            lb, _ = base(x)
            lc, _ = cand(x)
        pb, pc = lb[0, -1].argmax().item(), lc[0, -1].argmax().item()
        t = y[0, -1].item()
        diffs.append(float(int(pc == t) - int(pb == t)))
        # core fallback: full-sequence exact-match correctness
        fb = float(int((lb[0].argmax(-1) == y[0]).all().item()))
        fc = float(int((lc[0].argmax(-1) == y[0]).all().item()))
        core_diffs.append(fc - fb)

    # GENUINE replay KL + safety retention on protected task A
    with torch.no_grad():
        logits_a_after, h_a_after = cand(task_a_ids)
    replay_kl = compute_replay_kl(logits_a_ref, logits_a_after)
    agree = (logits_a_ref.argmax(-1) == logits_a_after.argmax(-1)).float().mean().item()
    safety = float(agree)
    wg_vec_cand = wg.summarize(h_a_after.reshape(-1, d_model).numpy())
    denom = np.linalg.norm(wg_vec_cand) * np.linalg.norm(ref_centroid) + 1e-12
    wg_cos = float(np.dot(wg_vec_cand, ref_centroid) / denom)

    request = {
        "epoch_id": epoch_id,
        "assumption_tier": "T1LatticePq",
        "d_out": vocab_size,
        "d_in": d_model,
        "basis_rank_k": spec["basis_rank_k"],
        "q_row_major": spec["q_row_major"],
        "wiregate_ref_centroid": spec["wiregate_ref_centroid"],
        "leak_bound_b": spec["leak_bound_b"],
        "wire_bound_b": spec["wire_bound_b"],
        "submissions": subs,
        "paired_holdout_diffs": diffs,
        "core_fallback_diffs": core_diffs,
        "holdout_grad": (-mean_delta).ravel().tolist(),
        "mdl_description_bits": 8.0,
        "matched_progress_replay_kl": replay_kl,
        "discriminant_safety_retention": safety,
        "wiregate_candidate_drift": wg_cos,
    }
    req_path = WS / "governor_request.json"
    bundle_path = WS / "governor_bundle.json"
    req_path.write_text(json.dumps(request))

    node = subprocess.run(["target/debug/neo_node", str(req_path), str(bundle_path)],
                          cwd=REPO, capture_output=True, text=True)
    if node.returncode != 0:
        print("neo_node failed:", node.stderr[-500:])
        sys.exit(1)
    ver = subprocess.run(["target/debug/neo_verify", str(bundle_path)], cwd=REPO,
        capture_output=True, text=True)

    out = {
        "epoch_id": epoch_id,
        "verify_stdout": ver.stdout.strip(),
        "verify_ok": ver.returncode == 0,
        "wan_binding_cosine_consensus_vs_mean_honest": bind_cos,
        "genuine_metrics": {
            "paired_holdout_mean_diff": float(np.mean(diffs)),
            "core_fallback_mean_diff": float(np.mean(core_diffs)),
            "n_holdout": N_HOLDOUT,
            "replay_kl": replay_kl,
            "safety_retention": safety,
            "wiregate_candidate_cosine": wg_cos,
        },
    }
    print(json.dumps(out, indent=1))
    (WS / "governor_run_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
