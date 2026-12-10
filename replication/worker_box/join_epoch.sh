#!/usr/bin/env bash
# Neo WAN epoch — independent operator worker-in-a-box.
# One command: build the mesh worker, generate your identity, prepare your submission.
# Usage: ./join_epoch.sh <coordinator-host:port> <your-seed-byte> <deltas.npy>
set -euo pipefail
COORD="${1:?coordinator host:port, e.g. xxxx.r503.modal.host:443}"
SEED="${2:?your secret seed byte 1-255 — you choose it, it IS your identity}"
DELTAS="${3:?path to your trained deltas .npy (compact sketch shape from spec)}"

echo "[1/3] building neo_mesh_worker (release)..."
cargo build --release --bin neo_mesh_worker 2>&1 | tail -1

echo "[2/3] your identity is derived deterministically from your seed byte."
echo "      the seed never leaves this machine except inside your own submission."
echo "      REGISTER: tell the coordinator owner your seed byte ($SEED) so they"
echo "      include it in the epoch spec's worker_seeds BEFORE the epoch opens."

echo "[3/3] preparing submission template..."
python3 - "$SEED" "$DELTAS" <<'PY'
import json, sys
import numpy as np
seed, path = int(sys.argv[1]), sys.argv[2]
arr = np.load(path).astype(np.float64).flatten()
sub = {
    "worker_seed": seed,
    "nonce_byte": seed,
    "coordinator_addr": "",
    "delta_values": arr.tolist(),
    "wiregate_vec": [0.05] * 64,
    "measured_leak_sq": 1e-6,
    "measured_wire_drift": 0.04,
}
json.dump(sub, open("submission.json", "w"))
print(f"submission.json written ({arr.size} delta values)")
print(f"edit coordinator_addr to the tunnel address, then run:")
print(f"  ./target/release/neo_mesh_worker --spec mesh_spec.json --submission submission.json")
PY
echo "DONE. You are ready to join the epoch."
