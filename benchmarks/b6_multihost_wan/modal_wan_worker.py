"""Modal cloud mesh worker: trains a tiny-transformer LoRA delta in a Modal datacenter
and submits it over the public internet through the Tailscale funnel TCP ingress
(tcp://727gh7r39q55gs.r502.modal.host:443) to the neo_mesh_coordinator on the home rpi5.
This is the genuine geographically-distributed WAN leg of the L3 epoch."""

from __future__ import annotations

import modal

app = modal.App("neo-mesh-wan-worker")

rust_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "build-essential", "pkg-config", "libssl-dev")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
    )
    .pip_install("torch==2.5.1", "numpy>=1.26.0", "scipy>=1.11.0")
    .add_local_dir("crates", "/opt/neo/crates", copy=True)
    .add_local_file("Cargo.toml", "/opt/neo/Cargo.toml", copy=True)
    .add_local_file("Cargo.lock", "/opt/neo/Cargo.lock", copy=True)
    .add_local_dir("python/neo_worker", "/opt/neo/python/neo_worker", copy=True)
    .run_commands(
        "cd /opt/neo && /root/.cargo/bin/cargo build -p neo-cli --release --bin neo_mesh_worker"
    )
)


@app.function(image=rust_image, timeout=1800, cpu=2.0)
def train_and_submit(spec: dict, worker_seed: int, nonce_byte: int, coordinator_addr: str) -> dict:
    import json
    import subprocess
    import sys

    sys.path.insert(0, "/opt/neo/python")
    import numpy as np
    import torch
    from neo_worker.nullspace_muloco import RightNullSpaceBasis
    from neo_worker.torch_lora import TinyCausalTransformer, train_lora_head_nullspace_epoch
    from neo_worker.wiregate import WireGateMonitor

    seed = 601  # must match the base model genesis seed used by all other workers
    torch.manual_seed(seed)
    vocab_size, d_model = 16, 64
    rank_k = spec["basis_rank_k"]
    kw = dict(vocab_size=vocab_size, d_model=d_model, n_heads=2, lora_rank=4, seed=seed)
    base = TinyCausalTransformer(**kw)
    task_a_ids = torch.randint(0, vocab_size, (12, 8))
    q = torch.tensor(spec["q_row_major"], dtype=torch.float64).reshape(d_model, rank_k)
    basis = RightNullSpaceBasis(d_in=d_model, q_init=q.numpy())
    wg = WireGateMonitor(d_hidden=d_model, seed=99)
    ref_centroid = np.asarray(spec["wiregate_ref_centroid"], dtype=np.float32)

    m = TinyCausalTransformer(**kw)
    m.load_state_dict(base.state_dict())
    gen = torch.Generator().manual_seed(5501)  # Modal worker's own data shard
    x_b = torch.randint(0, vocab_size, (16, 8), generator=gen)
    y_b = (x_b + 3) % vocab_size  # shared objective, own data shard
    delta, _ = train_lora_head_nullspace_epoch(
        m, x_b, y_b, basis=basis, steps=30, lr=0.1, use_muon=True
    )
    with torch.no_grad():
        _, h_w = m(task_a_ids)
    wg_vec = wg.summarize(h_w.reshape(-1, d_model).numpy())
    leak = basis.orth_leak_sq(delta)
    drift = float(np.linalg.norm(wg_vec - ref_centroid))

    sub = {
        "worker_seed": worker_seed,
        "nonce_byte": nonce_byte,
        "coordinator_addr": coordinator_addr,
        "delta_values": np.asarray(delta).ravel().tolist(),
        "wiregate_vec": wg_vec.tolist(),
        "measured_leak_sq": float(leak),
        "measured_wire_drift": drift,
    }
    with open("/tmp/sub_modal.json", "w") as f:
        json.dump(sub, f)
    with open("/tmp/spec.json", "w") as f:
        json.dump(spec, f)

    proc = subprocess.run(
        [
            "/opt/neo/target/release/neo_mesh_worker",
            "--spec", "/tmp/spec.json",
            "--submission", "/tmp/sub_modal.json",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    return {
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip()[-500:],
        "returncode": proc.returncode,
        "leak": float(leak),
        "submission": sub,
    }


@app.local_entrypoint()
def main() -> None:
    import json

    spec = json.load(open("benchmarks/b6_multihost_wan/epoch_workspace/mesh_spec.json"))
    result = train_and_submit.remote(
        spec, worker_seed=14, nonce_byte=24,
        coordinator_addr="ljlyreqq4k94ne.r488.modal.host:443",
    )
    print(result["stdout"])
    if result["returncode"] != 0:
        raise SystemExit(f"modal worker failed: {result['stderr']}")
    out = "benchmarks/b6_multihost_wan/epoch_workspace/submissions/sub_modal14.json"
    with open(out, "w") as f:
        json.dump(result["submission"], f)
    print(f"modal submission saved to {out}")
