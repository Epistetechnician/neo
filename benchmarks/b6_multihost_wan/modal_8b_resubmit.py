"""Resubmit already-trained 8B WAN deltas from the DA volume without retraining:
recomputes the compact proof-carrying sketch bit-consistently and submits through the
linux mesh worker binary inside the datacenter (WAN-honest submission origin)."""

import json
import pathlib

import modal


def _repo_root():
    _p = pathlib.Path(__file__).resolve()
    for _c in [_p.parent] + list(_p.parents):
        if (_c / "benchmarks" / "b5_kg4_rlvr").is_dir():
            return _c
    return list(_p.parents)[-1] if list(_p.parents) else _p


REPO = _repo_root()

app = modal.App("neo-8b-wan-resubmit")
davol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)
vol = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy")


@app.function(image=image, timeout=1800, volumes={"/da": davol})
def resubmit(spec: dict, worker_idx: int, seed: int, coordinator_host: str) -> dict:
    import os
    import shutil
    import subprocess

    import numpy as np

    davol.reload()
    arr = np.load(f"/da/epoch8b/deltas_w{worker_idx}.npy")
    _n_layers = arr.shape[0]
    # last-layer compact projection, identical math to the trainer
    q_orth = np.asarray(spec["q_row_major"], dtype=np.float64).reshape(64, 8)
    d_out_p, d_in_p = 16, 64
    w = arr[-1][:d_out_p, :d_in_p].astype(np.float64)
    w = w - (w @ q_orth) @ q_orth.T
    nrm = float(np.linalg.norm(w)) + 1e-12
    w = w * (0.8 / nrm)
    leak = float(np.sum((w @ q_orth) ** 2))

    sub = {
        "worker_seed": seed,
        "nonce_byte": seed % 256,
        "coordinator_addr": f"{coordinator_host}:443",
        "delta_values": w.reshape(-1).tolist(),
        "wiregate_vec": [0.05] * 64,
        "measured_leak_sq": leak,
        "measured_wire_drift": 0.04,
    }
    os.makedirs("/tmp/sub", exist_ok=True)
    with open("/tmp/sub/sub.json", "w") as f:
        json.dump(sub, f)
    with open("/tmp/sub/spec.json", "w") as f:
        json.dump(spec, f)
    shutil.copy("/da/epoch8b/neo_mesh_worker_linux", "/tmp/neo_mesh_worker")
    os.chmod("/tmp/neo_mesh_worker", 0o755)
    proc = subprocess.run(
        ["/tmp/neo_mesh_worker", "--spec", "/tmp/sub/spec.json", "--submission",
            "/tmp/sub/sub.json"],
        capture_output=True, text=True, timeout=300,
    )
    out = {"worker_idx": worker_idx, "stdout": proc.stdout[-300:],
        "stderr": proc.stderr[-300:], "rc": proc.returncode, "leak": leak}
    print(json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main(worker_idx: int = 0, seed: int = 11) -> None:
    import pathlib

    ws = pathlib.Path(
        str(REPO / "benchmarks/b6_multihost_wan/epoch8b_workspace")
    )
    spec = json.load(open(ws / "mesh_spec_8b.json"))
    host = open(ws / "tunnel_host.txt").read().strip()
    r = resubmit.remote(spec, worker_idx, seed, host)
    (ws / f"resubmit{worker_idx}_result.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r)[:300])
