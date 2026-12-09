"""Train a genuine rpi5-resident worker (runs ON the Raspberry Pi 5, aarch64 CPU torch):
independent seed/data shard, produces submission JSON for the mesh epoch."""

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

OUT = Path("benchmarks/b6_multihost_wan/epoch_workspace")


def main() -> None:
    spec = json.loads((OUT / "mesh_spec.json").read_text())
    seed = 601
    torch.manual_seed(seed)
    vocab_size, d_model, rank_k = 16, 64, 4
    base = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )
    task_a_ids = torch.randint(0, vocab_size, (12, 8))
    q = torch.tensor(spec["q_row_major"], dtype=torch.float64).reshape(d_model, rank_k)
    from neo_worker.nullspace_muloco import RightNullSpaceBasis

    basis = RightNullSpaceBasis(d_in=d_model, q_init=q.numpy())
    wg = WireGateMonitor(d_hidden=d_model, seed=99)
    ref_centroid = np.asarray(spec["wiregate_ref_centroid"], dtype=np.float32)

    m = TinyCausalTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed
    )
    m.load_state_dict(base.state_dict())
    # rpi5 worker gets its own local data shard (distinct offset from Mac workers).
    gen = torch.Generator().manual_seed(9701)
    x_b = torch.randint(0, vocab_size, (16, 8), generator=gen)
    y_b = (x_b + 7) % vocab_size
    delta, _ = train_lora_head_nullspace_epoch(
        m, x_b, y_b, basis=basis, steps=10, lr=0.1, use_muon=True
    )
    with torch.no_grad():
        _, h_w = m(task_a_ids)
    wg_vec = wg.summarize(h_w.reshape(-1, d_model).numpy())
    leak = basis.orth_leak_sq(delta)
    drift = float(np.linalg.norm(wg_vec - ref_centroid))

    sub = {
        "worker_seed": 21,
        "nonce_byte": 31,
        "coordinator_addr": "192.168.4.27:9401",
        "delta_values": np.asarray(delta).ravel().tolist(),
        "wiregate_vec": wg_vec.tolist(),
        "measured_leak_sq": float(leak),
        "measured_wire_drift": drift,
    }
    out = OUT / "submissions" / "sub_rpi5.json"
    out.write_text(json.dumps(sub))
    print(f"rpi5 worker submission written: {out} leak={leak:.3e}")


if __name__ == "__main__":
    main()
