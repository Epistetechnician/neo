#!/usr/bin/env bash
# Neo WAN epoch — independent operator worker-in-a-box (v2 operator-held PQ keys).
# Step 1 (before epoch opens):
#   ./replication/worker_box/join_epoch.sh keygen [keyfile] [pubkey_out]
#   Share ONLY pubkey_out with the coordinator owner (never share keyfile).
# Step 2 (once epoch is live):
#   ./replication/worker_box/join_epoch.sh submit <coordinator-host:port> <mesh_spec.json> <deltas.npy> [keyfile]
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD="${1:-help}"
KEYFILE="${2:-$HOME/.neo_worker.key.json}"

build_worker() {
  if [ ! -x target/release/neo_mesh_worker ]; then
    echo "[build] compiling neo_mesh_worker (release)..."
    cargo build --release -p neo-cli --bin neo_mesh_worker 2>&1 | tail -1
  fi
}

case "$CMD" in
  keygen)
    PUBOUT="${3:-worker_pubkey.json}"
    build_worker
    ./target/release/neo_mesh_worker --keygen "$KEYFILE" --pubkey-out "$PUBOUT"
    echo "[ok] private key saved (0600): $KEYFILE"
    echo "[ok] send ONLY this public identity to the coordinator: $PUBOUT"
    ;;
  submit)
    COORD="${2:?coordinator host:port, e.g. xxxx.r503.modal.host:443}"
    SPEC="${3:?path to mesh_spec.json}"
    DELTAS="${4:?path to your trained deltas .npy (compact sketch shape from spec)}"
    KEY="${5:-$HOME/.neo_worker.key.json}"
    build_worker
    python3 - "$COORD" "$DELTAS" <<'PY'
import json, os, sys
import numpy as np
coord, path = sys.argv[1], sys.argv[2]
arr = np.load(path).astype(np.float64).flatten()
sub = {
    "worker_seed": 0,
    "nonce_byte": os.urandom(1)[0] or 1,
    "coordinator_addr": coord,
    "delta_values": arr.tolist(),
    "wiregate_vec": [0.05] * 64,
    "measured_leak_sq": 1e-6,
    "measured_wire_drift": 0.04,
}
with open("submission.json", "w") as f:
    json.dump(sub, f)
print(f"[ok] submission.json written ({arr.size} delta values, target={coord})")
PY
    ./target/release/neo_mesh_worker --spec "$SPEC" --submission submission.json --keyfile "$KEY"
    ;;
  *)
    echo "Usage:"
    echo "  $0 keygen [keyfile] [pubkey_out]"
    echo "  $0 submit <coordinator-host:port> <mesh_spec.json> <deltas.npy> [keyfile]"
    exit 1
    ;;
esac
