#!/usr/bin/env bash
# Env-var-driven cross-repository verification smoke test for Neo.
#
# Exercises `neo_node --pq-agg-prover-cmd` (proving a real two-level recursive
# Keccak-WOTS Circle-STARK aggregation receipt over the actual admitted worker
# envelopes) -> local Apple Silicon Secure Enclave signer/verifier
# (`NEO_SEP_SIGNER_CMD`, `NEO_SEP_VERIFIER_CMD`) over the final `bundle_digest`
# -> single unified `neo_verify` with fail-closed tamper-rejection checks.
# Zero hardcoded sibling/machine paths and zero TCB duplication inside `neo`.
#
# Environment variables (all optional; missing lanes are skipped unless
# `--require-all` is passed):
#   NEO_PQ_AGG_VERIFIER_CMD  Path to external PQ-agg bridge binary supporting
#                            `prove-statements` and `verify` (stdin JSON).
#   NEO_PQ_AGG_REGIME        Optional security regime (default: FullProvenJohnson128).
#   NEO_SEP_SIGNER_CMD       Path to Apple Silicon SEP signer script/binary
#                            (`--payload-digest-hex`, `--nonce-hex`, `--counter`).
#   NEO_SEP_VERIFIER_CMD     Path to external SEP anchor verifier binary (stdin JSON).
#   NEO_EPOCH_REQUEST        Optional EpochRunRequest JSON path
#                            (defaults to replication/artifacts/canonical_epoch_request.json).
#   NEO_EPOCH_BUNDLE         Optional existing EpochReceiptBundle JSON path
#                            (defaults to replication/artifacts/canonical_epoch_bundle.json).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

REQUIRE_ALL=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --require-all)
      REQUIRE_ALL=1
      shift
      ;;
    -h|--help)
      sed -n '2,23p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/neo_cross_repo_e2e.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "==> [1/4] Building neo_node and neo_verify"
cargo build -p neo-cli --bins
NEO_NODE="$ROOT_DIR/target/debug/neo_node"
NEO_VERIFY="$ROOT_DIR/target/debug/neo_verify"

REQUEST_PATH="${NEO_EPOCH_REQUEST:-$ROOT_DIR/replication/artifacts/canonical_epoch_request.json}"
BUNDLE_PATH="${NEO_EPOCH_BUNDLE:-$ROOT_DIR/replication/artifacts/canonical_epoch_bundle.json}"
if [ ! -f "$BUNDLE_PATH" ] || [ ! -f "$REQUEST_PATH" ]; then
  echo "==> Regenerating canonical epoch request and bundle via neo_node"
  PYTHONPATH=python python3 replication/generate_canonical_epoch.py
fi

echo "==> [2/4] Baseline offline neo_verify check"
BASE_OUT="$("$NEO_VERIFY" "$BUNDLE_PATH")"
echo "[ok] baseline: $BASE_OUT"

PQ_CMD="${NEO_PQ_AGG_VERIFIER_CMD:-}"
PQ_REGIME="${NEO_PQ_AGG_REGIME:-FullProvenJohnson128}"
SEP_SIGNER="${NEO_SEP_SIGNER_CMD:-}"
SEP_VERIFIER="${NEO_SEP_VERIFIER_CMD:-}"

if [ "$REQUIRE_ALL" -eq 1 ]; then
  if [ -z "$PQ_CMD" ] || [ -z "$SEP_SIGNER" ] || [ -z "$SEP_VERIFIER" ]; then
    echo "ERROR: --require-all requires NEO_PQ_AGG_VERIFIER_CMD, NEO_SEP_SIGNER_CMD, and NEO_SEP_VERIFIER_CMD" >&2
    exit 2
  fi
fi

ACTIVE_BUNDLE="$BUNDLE_PATH"
UNIFIED_PQ_ARGS=()

echo "==> [3/4] Real admitted-envelope Circle-STARK PQ-aggregation proving, verification & tamper checks"
if [ -n "$PQ_CMD" ]; then
  if [ ! -x "$PQ_CMD" ]; then
    echo "ERROR: NEO_PQ_AGG_VERIFIER_CMD is not executable: $PQ_CMD" >&2
    exit 1
  fi
  BOUND_BUNDLE="$TMP_DIR/epoch_bundle_pq_agg.json"
  "$NEO_NODE" "$REQUEST_PATH" "$BOUND_BUNDLE" \
    --pq-agg-prover-cmd "$PQ_CMD" \
    --pq-agg-regime "$PQ_REGIME"

  PQ_VERIFY_OUT="$("$NEO_VERIFY" "$BOUND_BUNDLE" --pq-agg-verifier-cmd "$PQ_CMD" --pq-agg-allow-small-batch)"
  echo "[ok] admitted-envelope PQ-agg neo_verify: $PQ_VERIFY_OUT"

  python3 - "$NEO_VERIFY" "$BOUND_BUNDLE" "$PQ_CMD" "$TMP_DIR" "$PQ_VERIFY_OUT" "$PQ_REGIME" <<'PY'
import copy, json, os, subprocess, sys

neo_verify, bundle_path, pq_cmd, tmp_dir, ok_out, regime = sys.argv[1:7]
assert "VERIFIED" in ok_out and f"pq_agg=verified(n=4,regime={regime}," in ok_out, ok_out

bundle = json.load(open(bundle_path))
assert bundle["pq_sig_agg_receipt"] is not None
admitted = [r for r in bundle["worker_records"] if r["admitted"]]
assert len(admitted) == 4
assert all(r.get("keccak_wots_pk_root") is not None for r in admitted)

def write_and_reject(mutated, name, extra_args=None):
    p = os.path.join(tmp_dir, f"{name}.json")
    with open(p, "w") as f:
        json.dump(mutated, f)
    cmd = [neo_verify, p, "--pq-agg-verifier-cmd", pq_cmd]
    if extra_args is None:
        cmd.append("--pq-agg-allow-small-batch")
    else:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    assert proc.returncode != 0, f"{name}: expected rejection, got 0 ({proc.stdout})"
    print(f"[ok] rejected {name}: {(proc.stderr or proc.stdout).strip().splitlines()[0]}")

# Tamper class 1: 1-bit flip inside FRI proof body
t1 = copy.deepcopy(bundle)
mid = len(t1["pq_sig_agg_receipt"]["proof_bytes"]) // 2
t1["pq_sig_agg_receipt"]["proof_bytes"][mid] ^= 0x01
write_and_reject(t1, "pq_1bit_proof_bytes_tamper")

# Tamper class 2: 1-bit flip in statement_root
t2 = copy.deepcopy(bundle)
t2["pq_sig_agg_receipt"]["statement_root"][0] ^= 0x01
write_and_reject(t2, "pq_1bit_statement_root_tamper")

# Tamper class 3: 1-bit flip in an admitted worker's keccak_wots_pk_root
t3 = copy.deepcopy(bundle)
for r in t3["worker_records"]:
    if r["admitted"]:
        r["keccak_wots_pk_root"][0] ^= 0x01
        break
write_and_reject(t3, "pq_1bit_worker_pk_root_tamper")

# Tamper class 4: security regime downgrade to Conjectured128
t4 = copy.deepcopy(bundle)
t4["pq_sig_agg_receipt"]["regime"] = "Conjectured128"
write_and_reject(t4, "pq_regime_downgrade_conjectured128")

# Tamper class 5: default ML-DSA-65 wire-size gate rejects N=4 small batch without explicit opt-in
write_and_reject(bundle, "pq_default_mldsa65_crossover_gate", extra_args=[])
PY

  ACTIVE_BUNDLE="$BOUND_BUNDLE"
  UNIFIED_PQ_ARGS=(--pq-agg-verifier-cmd "$PQ_CMD" --pq-agg-allow-small-batch)
else
  echo "SKIP: NEO_PQ_AGG_VERIFIER_CMD not set"
fi

echo "==> [4/4] Unified neo_verify (consensus + Freivalds + PQ-agg + Apple Silicon SEP) & tamper checks"
if [ -n "$SEP_SIGNER" ] && [ -n "$SEP_VERIFIER" ]; then
  if [ ! -f "$SEP_SIGNER" ]; then
    echo "ERROR: NEO_SEP_SIGNER_CMD not found: $SEP_SIGNER" >&2
    exit 1
  fi
  if [ ! -x "$SEP_VERIFIER" ]; then
    echo "ERROR: NEO_SEP_VERIFIER_CMD is not executable: $SEP_VERIFIER" >&2
    exit 1
  fi

  BUNDLE_DIGEST="$(python3 -c 'import json, sys; b = json.load(open(sys.argv[1])); print(bytes(b["bundle_digest"]).hex())' "$ACTIVE_BUNDLE")"
  NONCE_HEX="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
  SEP_ANCHOR="$TMP_DIR/sep_anchor.json"

  if [[ "$SEP_SIGNER" == *.swift ]]; then
    swift "$SEP_SIGNER" \
      --payload-digest-hex "$BUNDLE_DIGEST" \
      --nonce-hex "$NONCE_HEX" \
      --counter 1 > "$SEP_ANCHOR"
  else
    "$SEP_SIGNER" \
      --payload-digest-hex "$BUNDLE_DIGEST" \
      --nonce-hex "$NONCE_HEX" \
      --counter 1 > "$SEP_ANCHOR"
  fi

  UNIFIED_ARGS=("$ACTIVE_BUNDLE" "${UNIFIED_PQ_ARGS[@]}" --sep-anchor "$SEP_ANCHOR" --sep-verifier-cmd "$SEP_VERIFIER")
  UNIFIED_OUT="$("$NEO_VERIFY" "${UNIFIED_ARGS[@]}")"
  echo "[ok] unified neo_verify: $UNIFIED_OUT"

  python3 - "$NEO_VERIFY" "$ACTIVE_BUNDLE" "$BUNDLE_PATH" "$SEP_ANCHOR" "$SEP_VERIFIER" "$TMP_DIR" "$UNIFIED_OUT" "${PQ_CMD:-}" <<'PY'
import copy, json, os, subprocess, sys

neo_verify, active_bundle, baseline_bundle, anchor_path, sep_cmd, tmp_dir, ok_out, pq_cmd = sys.argv[1:9]
assert "VERIFIED" in ok_out and "sep_model=" in ok_out and "sep_counter=1" in ok_out, ok_out
if pq_cmd:
    assert "pq_agg=verified(" in ok_out, ok_out

anchor = json.load(open(anchor_path))

def write_and_reject(mutated, name, bundle_override=None, extra_args=None):
    p = os.path.join(tmp_dir, f"{name}.json")
    with open(p, "w") as f:
        json.dump(mutated, f)
    cmd = [neo_verify, bundle_override or active_bundle, "--sep-anchor", p]
    if extra_args is not None:
        cmd.extend(extra_args)
    else:
        if pq_cmd:
            cmd.extend(["--pq-agg-verifier-cmd", pq_cmd, "--pq-agg-allow-small-batch"])
        cmd.extend(["--sep-verifier-cmd", sep_cmd])
    proc = subprocess.run(cmd, text=True, capture_output=True)
    assert proc.returncode != 0, f"{name}: expected rejection, got 0 ({proc.stdout})"
    print(f"[ok] rejected {name}: {(proc.stderr or proc.stdout).strip().splitlines()[0]}")

# Tamper class 1: 1-bit DER signature flip
t_sig = copy.deepcopy(anchor)
sig = bytearray.fromhex(t_sig["assertion"]["signature_der_hex"])
sig[-1] ^= 0x01
t_sig["assertion"]["signature_der_hex"] = sig.hex()
write_and_reject(t_sig, "sep_1bit_der_tamper")

# Tamper class 2: hardware_backed downgrade
t_hw = copy.deepcopy(anchor)
t_hw["assertion"]["hardware_backed"] = False
write_and_reject(t_hw, "sep_hardware_backed_false")

# Tamper class 3: payload digest mismatch
t_dig = copy.deepcopy(anchor)
dig = bytearray.fromhex(t_dig["assertion"]["payload_digest_hex"])
dig[0] ^= 0xFF
t_dig["assertion"]["payload_digest_hex"] = dig.hex()
write_and_reject(t_dig, "sep_payload_digest_mismatch")

# Tamper class 4: unpaired --sep-anchor without --sep-verifier-cmd
write_and_reject(anchor, "sep_unpaired_flag", extra_args=[])

# Tamper class 5: stripping PQ-agg receipt (replaying baseline bundle against SEP anchor)
if pq_cmd and active_bundle != baseline_bundle:
    write_and_reject(anchor, "sep_pq_receipt_stripped_bundle_swap", bundle_override=baseline_bundle)
PY
else
  echo "SKIP: NEO_SEP_SIGNER_CMD and/or NEO_SEP_VERIFIER_CMD not set"
fi

echo "==> CROSS-REPO E2E VERIFICATION PASSED"
