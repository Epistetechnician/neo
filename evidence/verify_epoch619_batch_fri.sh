#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVIDENCE="${ROOT_DIR}/evidence/epoch619_abzu_batched_circle_fri_evidence.json"
SOURCE_RECEIPT="${ROOT_DIR}/benchmarks/b6_multihost_wan/wan_epoch619_math_8b_promote_receipt.json"

python3 - "${EVIDENCE}" "${SOURCE_RECEIPT}" <<'PY'
import json, sys

ev = json.load(open(sys.argv[1]))
src = json.load(open(sys.argv[2]))

assert ev["schema"] == "neo.evidence.batch_epoch_circle_fri.v1"
assert ev["epoch_id"] == src["epoch_id"] == 619
assert ev["worker_count"] == len(src["workers"]) == 4
assert ev["positive_verified"] is True

for w_ev, w_src in zip(ev["workers"], src["workers"]):
    assert w_ev["worker_idx"] == w_src["worker_idx"]
    assert w_ev["factors_sha256"] == w_src["factors_sha256"]

neg = ev["negative_checks_fail_closed"]
for k in (
    "tampered_worker_digest_rejected",
    "reordered_workers_rejected",
    "epoch_id_mismatch_rejected",
    "corrupted_stark_proof_bytes_rejected",
):
    assert neg.get(k) is True, f"negative check failed: {k}"

print(
    f"EVIDENCE_CHECKS_OK: epoch={ev['epoch_id']} N={ev['worker_count']} "
    f"root={ev['batch_transcript_root_hex']} proof_bytes={ev['proof_bytes_len']} "
    f"verify_ms={ev['timings_ms']['verify_wall_ms']}"
)
PY

echo "Running neo-custody BatchEpochProofEngine unit tests..."
cargo test --manifest-path "${ROOT_DIR}/Cargo.toml" -p neo-custody
