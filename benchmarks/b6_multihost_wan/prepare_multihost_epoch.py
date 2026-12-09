"""Prepare a genuine multi-host WAN epoch: train real PyTorch LoRA workers locally,
emit the shared mesh spec + per-worker submission JSONs. Workers then submit their
deltas to a remote coordinator (rpi5) over real TCP with PQ commit-reveal + FRI STARK.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from neo_worker.torch_lora import (  # noqa: E402
    TinyCausalTransformer,
    train_lora_head_nullspace_epoch,
)
from neo_worker.wiregate import WireGateMonitor  # noqa: E402

OUT = Path(__file__).resolve().parent / "epoch_workspace"


def main() -> None:
    seed = 601
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    vocab_size, d_model, rank_k = 16, 64, 16
    base = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )
    task_a_ids = torch.randint(0, vocab_size, (12, 8))
    basis = base.extract_head_basis(task_a_ids, rank_k=rank_k)
    with torch.no_grad():
        _, h_a_ref = base(task_a_ids)

    wg = WireGateMonitor(d_hidden=d_model, seed=99)
    ref_centroid = wg.summarize(h_a_ref.reshape(-1, d_model).numpy())
    assert len(ref_centroid) == 64, f"wiregate dim {len(ref_centroid)} != 64"

    worker_seeds = [11, 12, 13, 14, 15]
    spec = {
        "epoch_id": 606,
        "d_out": vocab_size,
        "d_in": d_model,
        "basis_rank_k": rank_k,
        "q_row_major": basis.q.ravel().tolist(),
        "wiregate_ref_centroid": ref_centroid.tolist(),
        "leak_bound_b": 1e-4,
        "wire_bound_b": 5e-1,
        "worker_seeds": worker_seeds,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "submissions").mkdir(exist_ok=True)
    (OUT / "mesh_spec.json").write_text(json.dumps(spec))

    cosines = []
    for i, wseed in enumerate(worker_seeds):
        m = TinyCausalTransformer(
            vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
        )
        m.load_state_dict(base.state_dict())
        x_b = torch.randint(0, vocab_size, (16, 8))
        y_b = (x_b + 3) % vocab_size  # shared objective across all honest workers
        delta, _ = train_lora_head_nullspace_epoch(
            m, x_b, y_b, basis=basis, steps=30, lr=0.1, use_muon=True
        )
        with torch.no_grad():
            _, h_w = m(task_a_ids)
        wg_vec = wg.summarize(h_w.reshape(-1, d_model).numpy())
        leak = basis.orth_leak_sq(delta)
        denom = np.linalg.norm(wg_vec) * np.linalg.norm(ref_centroid) + 1e-12
        cos = float(np.dot(wg_vec, ref_centroid) / denom)
        cosines.append(cos)
        drift = float(np.linalg.norm(wg_vec - ref_centroid))

        if i == 4:
            # Byzantine worker: energy injected directly into span(Q), lying about leak.
            poison = (rng.standard_normal((vocab_size, rank_k)) * 3.0) @ basis.q.T
            delta_out = poison
            leak_reported = 0.0  # lying scalar
            wg_out = (-np.asarray(wg_vec) * 5.0).tolist()  # poisoned activations
        else:
            delta_out = delta
            leak_reported = leak
            wg_out = wg_vec.tolist()

        sub = {
            "worker_seed": wseed,
            "nonce_byte": int(wseed) + 10,
            "coordinator_addr": "192.168.4.27:9401",
            "delta_values": np.asarray(delta_out).ravel().tolist(),
            "wiregate_vec": wg_out,
            "measured_leak_sq": float(leak_reported),
            "measured_wire_drift": drift,
        }
        (OUT / "submissions" / f"sub_{i}.json").write_text(json.dumps(sub))

    print(f"spec + 5 submissions written to {OUT}")
    print(f"honest wiregate cosines vs ref centroid: {[round(c, 4) for c in cosines[:4]]}")


if __name__ == "__main__":
    main()
