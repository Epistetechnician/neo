#!/usr/bin/env bash
# Neo independent replication / audit harness (host-native path).
# For the hermetic path, see replication/Dockerfile.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> [1/5] Building Rust verification binaries (neo_node, neo_verify)"
if [ ! -x target/debug/neo_verify ]; then
  cargo build -p neo-cli --bins
fi

echo "==> [2/5] Regenerating canonical epoch from scratch (real PyTorch LoRA workers)"
PYTHONPATH=python python3 replication/generate_canonical_epoch.py

echo "==> [3/5] Offline-verifying the canonical signed epoch bundle"
target/debug/neo_verify replication/artifacts/canonical_epoch_bundle.json || \
  cargo run --quiet -p neo-cli --bin neo_verify -- replication/artifacts/canonical_epoch_bundle.json

echo "==> [4/5] Verifying committed real-weight H100 receipts are structurally intact"
python3 - <<'PY'
import json
for path in (
    "benchmarks/b1_real_qwen/modal_qwen3_8b_10task_receipt.json",
    "benchmarks/b5_kg4_rlvr/modal_qwen3_8b_rlvr_kg4_receipt.json",
):
    r = json.load(open(path))
    print(f"[ok] {path}: keys={len(r)} present")
kg4 = json.load(open("benchmarks/b5_kg4_rlvr/modal_qwen3_8b_rlvr_kg4_receipt.json"))
rv = kg4["rust_verified_epoch"]
assert rv["decision"] == "Promote", rv["decision"]
assert rv["worker4_rejected"] is True
assert rv["admitted_count"] == 4
print("[ok] KG-4 receipt: decision=Promote, 4/4 honest admitted, Byzantine worker rejected")
PY

echo "==> [5/5] Checking live on-chain settlement evidence (read-only public RPC)"
python3 replication/check_onchain.py

echo "==> REPLICATION AUDIT PASSED"
