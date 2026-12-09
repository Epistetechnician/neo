"""Live Python -> Rust end-to-end epoch orchestrator (`neo_node` + `neo_verify`).

Trains real PyTorch Transformer LoRA workers locally, computes WireGate summaries and
Ozaki-RNS leak metrics, serializes an `EpochRunRequest` JSON, invokes the compiled Rust
`neo_node` binary to execute PQ custody + 7-stage admission + ClippedGossip + HoldoutLedger
EB+MDL promotion + anti-Sybil attribution, and independently verifies the signed receipt
bundle using the standalone offline `neo_verify` binary.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from neo_worker.torch_lora import (
    TinyCausalTransformer,
    compute_replay_kl,
    train_lora_head_nullspace_epoch,
)
from neo_worker.wiregate import WireGateMonitor

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cargo_bin(name: str) -> list[str]:
    debug_bin = REPO_ROOT / "target" / "debug" / name
    if debug_bin.exists():
        return [str(debug_bin)]
    return ["cargo", "run", "--quiet", "-p", "neo-cli", "--bin", name, "--"]


def run_live_python_rust_epoch(
    seed: int = 2026,
    n_honest: int = 4,
    include_byzantine: bool = True,
) -> dict:
    """Execute a complete cross-language Python (PyTorch LoRA) -> Rust (neo_node/neo_verify) run."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    vocab_size = 16
    d_model = 16
    model_base = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )

    # Protected Task A inputs (fixed prompt tokens)
    task_a_ids = torch.randint(0, vocab_size, (12, 8))
    basis = model_base.extract_head_basis(task_a_ids, rank_k=4)
    with torch.no_grad():
        logits_a_ref, h_a_ref = model_base(task_a_ids)

    wg = WireGateMonitor(d_hidden=d_model, seed=99)
    ref_centroid = wg.summarize(h_a_ref.reshape(-1, d_model).numpy())

    submissions = []
    honest_deltas = []

    for i in range(n_honest):
        worker_model = TinyCausalTransformer(
            vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
        )
        worker_model.load_state_dict(model_base.state_dict())

        # Local specialist Task B data
        x_b = torch.randint(0, vocab_size, (16, 8))
        y_b = (x_b + 3 + (i % 2)) % vocab_size
        delta, _fp = train_lora_head_nullspace_epoch(
            worker_model, x_b, y_b, basis=basis, steps=10, lr=0.1, use_muon=True
        )
        with torch.no_grad():
            _, h_w = worker_model(task_a_ids)
        wg_vec = wg.summarize(h_w.reshape(-1, d_model).numpy())
        leak = basis.orth_leak_sq(delta)
        drift = float(np.linalg.norm(wg_vec - ref_centroid))
        honest_deltas.append(delta)
        submissions.append(
            {
                "worker_index": i,
                "trust_weight": 1.0,
                "delta_values": delta.ravel().tolist(),
                "wiregate_vec": wg_vec.tolist(),
                "local_steps_k": 10,
                "measured_leak_sq": leak,
                "measured_wire_drift": drift,
            }
        )

    if include_byzantine:
        # Byzantine worker injecting energy directly into span(Q)
        poison = (rng.standard_normal((vocab_size, basis.rank_k)) * 3.0) @ basis.q.T
        submissions.append(
            {
                "worker_index": n_honest,
                "trust_weight": 1.0,
                "delta_values": poison.ravel().tolist(),
                "wiregate_vec": ref_centroid.tolist(),
                "local_steps_k": 10,
                "measured_leak_sq": basis.orth_leak_sq(poison),
                "measured_wire_drift": 0.0,
            }
        )

    # Measure Task A replay_kl after applying the mean honest null-space delta
    mean_delta = np.mean(honest_deltas, axis=0)
    merged_model = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )
    merged_model.load_state_dict(model_base.state_dict())
    with torch.no_grad():
        merged_model.lm_head.w0.add_(torch.from_numpy(mean_delta).float())
        logits_a_after, _ = merged_model(task_a_ids)
    replay_kl = compute_replay_kl(logits_a_ref, logits_a_after)

    # Negative holdout gradient aligned with honest mean delta for attribution scoring
    holdout_grad = (-mean_delta).ravel().tolist()

    request = {
        "epoch_id": 1,
        "assumption_tier": "T1LatticePq",
        "d_out": vocab_size,
        "d_in": d_model,
        "basis_rank_k": basis.rank_k,
        "q_row_major": basis.q.ravel().tolist(),
        "wiregate_ref_centroid": ref_centroid.tolist(),
        "leak_bound_b": 1e-4,
        "wire_bound_b": 5e-1,
        "submissions": submissions,
        "paired_holdout_diffs": [0.28] * 400,
        "core_fallback_diffs": [0.22] * 400,
        "holdout_grad": holdout_grad,
        "mdl_description_bits": 8.0,
        "matched_progress_replay_kl": replay_kl,
        "discriminant_safety_retention": 0.999,
        "wiregate_candidate_drift": 0.98,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        req_path = Path(tmpdir) / "request.json"
        bundle_path = Path(tmpdir) / "receipt_bundle.json"
        req_path.write_text(json.dumps(request))

        node_proc = subprocess.run(
            [*_cargo_bin("neo_node"), str(req_path), str(bundle_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        verify_proc = subprocess.run(
            [*_cargo_bin("neo_verify"), str(bundle_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        bundle = json.loads(bundle_path.read_text())

        # Also prove neo_verify rejects a tampered bundle!
        tampered = json.loads(bundle_path.read_text())
        tampered["candidate_weights_root"][0] ^= 0xFF
        tampered_path = Path(tmpdir) / "tampered.json"
        tampered_path.write_text(json.dumps(tampered))
        tamper_proc = subprocess.run(
            [*_cargo_bin("neo_verify"), str(tampered_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    return {
        "replay_kl": replay_kl,
        "request": request,
        "bundle": bundle,
        "node_stdout": node_proc.stdout.strip(),
        "verify_stdout": verify_proc.stdout.strip(),
        "tamper_rejected": tamper_proc.returncode != 0,
    }
