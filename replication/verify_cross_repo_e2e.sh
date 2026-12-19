#!/usr/bin/env bash
# Env-var-driven cross-repository verification smoke test for Neo.
#
# Exercises `neo_node` -> external Circle-STARK PQ-aggregation bridge
# (`NEO_PQ_AGG_VERIFIER_CMD`) + local Apple Silicon Secure Enclave signer/verifier
# (`NEO_SEP_SIGNER_CMD`, `NEO_SEP_VERIFIER_CMD`) -> unified `neo_verify` with
# fail-closed tamper-rejection checks. Zero hardcoded sibling/machine paths and
# zero TCB duplication inside `neo`.
#
# Environment variables (all optional; missing lanes are skipped unless
# `--require-all` is passed):
#   NEO_PQ_AGG_VERIFIER_CMD  Path to external PQ-agg verifier binary supporting
#                            `prove-demo <out.json>` and `verify` (stdin JSON).
#   NEO_SEP_SIGNER_CMD       Path to Apple Silicon SEP signer script/binary
#                            (`--payload-digest-hex`, `--nonce-hex`, `--counter`).
#   NEO_SEP_VERIFIER_CMD     Path to external SEP anchor verifier binary (stdin JSON).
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
      sed -n '2,18p' "$0"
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
if [ ! -x target/debug/neo_verify ] || [ ! -x target/debug/neo_node ]; then
  cargo build -p neo-cli --bins
fi
NEO_VERIFY="$ROOT_DIR/target/debug/neo_verify"

BUNDLE_PATH="${NEO_EPOCH_BUNDLE:-$ROOT_DIR/replication/artifacts/canonical_epoch_bundle.json}"
if [ ! -f "$BUNDLE_PATH" ]; then
  echo "==> Regenerating canonical epoch bundle via neo_node"
  PYTHONPATH=python python3 replication/generate_canonical_epoch.py
fi

echo "==> [2/4] Baseline offline neo_verify check"
BASE_OUT="$("$NEO_VERIFY" "$BUNDLE_PATH")"
echo "[ok] baseline: $BASE_OUT"

PQ_CMD="${NEO_PQ_AGG_VERIFIER_CMD:-}"
SEP_SIGNER="${NEO_SEP_SIGNER_CMD:-}"
SEP_VERIFIER="${NEO_SEP_VERIFIER_CMD:-}"

if [ "$REQUIRE_ALL" -eq 1 ]; then
  if [ -z "$PQ_CMD" ] || [ -z "$SEP_SIGNER" ] || [ -z "$SEP_VERIFIER" ]; then
    echo "ERROR: --require-all requires NEO_PQ_AGG_VERIFIER_CMD, NEO_SEP_SIGNER_CMD, and NEO_SEP_VERIFIER_CMD" >&2
    exit 2
  fi
fi

echo "==> [3/4] External Circle-STARK PQ-aggregation bridge verification & tamper checks"
if [ -n "$PQ_CMD" ]; then
  if [ ! -x "$PQ_CMD" ]; then
    echo "ERROR: NEO_PQ_AGG_VERIFIER_CMD is not executable: $PQ_CMD" >&2
    exit 1
  fi
  PQ_REQ="$TMP_DIR/pq_agg_req.json"
  "$PQ_CMD" prove-demo "$PQ_REQ"
  PQ_RESP="$("$PQ_CMD" verify < "$PQ_REQ")"
  echo "[ok] external PQ-agg verify: $PQ_RESP"
  python3 - "$PQ_REQ" "$PQ_CMD" "$PQ_RESP" <<'PY'
import copy, json, subprocess, sys

req_path, pq_cmd, ok_resp = sys.argv[1], sys.argv[2], sys.argv[3]
parsed_ok = json.loads(ok_resp)
assert parsed_ok.get("verified") is True, parsed_ok

req = json.load(open(req_path))

def must_reject(mutated, label):
    proc = subprocess.run(
        [pq_cmd, "verify"],
        input=json.dumps(mutated),
        text=True,
        capture_output=True,
    )
    assert proc.returncode != 0, f"{label}: expected non-zero exit, got 0 ({proc.stdout})"
    body = json.loads(proc.stdout)
    assert body.get("verified") is False, f"{label}: expected verified=false, got {body}"
    print(f"[ok] rejected {label}: {body.get('error')}")

# Tamper class 1: 1-bit flip inside FRI proof body (deterministic; avoids 50% pow_bits=1 coin flip on trailing PoW nonce)
t1 = copy.deepcopy(req)
mid = len(t1["receipt"]["proof_bytes"]) // 2
t1["receipt"]["proof_bytes"][mid] ^= 0x01
must_reject(t1, "1-bit proof_bytes tamper")

# Tamper class 2: 1-bit flip in statement_root
t2 = copy.deepcopy(req)
t2["receipt"]["statement_root"][0] ^= 0x01
must_reject(t2, "1-bit statement_root tamper")
PY
else
  echo "SKIP: NEO_PQ_AGG_VERIFIER_CMD not set"
fi

echo "==> [4/4] Unified neo_verify + Apple Silicon SEP hardware custody anchor & tamper checks"
if [ -n "$SEP_SIGNER" ] && [ -n "$SEP_VERIFIER" ]; then
  if [ ! -f "$SEP_SIGNER" ]; then
    echo "ERROR: NEO_SEP_SIGNER_CMD not found: $SEP_SIGNER" >&2
    exit 1
  fi
  if [ ! -x "$SEP_VERIFIER" ]; then
    echo "ERROR: NEO_SEP_VERIFIER_CMD is not executable: $SEP_VERIFIER" >&2
    exit 1
  fi

  BUNDLE_DIGEST="$(python3 -c 'import json, sys; b = json.load(open(sys.argv[1])); print(bytes(b["bundle_digest"]).hex())' "$BUNDLE_PATH")"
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

  UNIFIED_ARGS=("$BUNDLE_PATH" --sep-anchor "$SEP_ANCHOR" --sep-verifier-cmd "$SEP_VERIFIER")
  if [ -n "$PQ_CMD" ]; then
    UNIFIED_ARGS+=(--pq-agg-verifier-cmd "$PQ_CMD")
  fi

  UNIFIED_OUT="$("$NEO_VERIFY" "${UNIFIED_ARGS[@]}")"
  echo "[ok] unified neo_verify: $UNIFIED_OUT"

  python3 - "$NEO_VERIFY" "$BUNDLE_PATH" "$SEP_ANCHOR" "$SEP_VERIFIER" "$TMP_DIR" "$UNIFIED_OUT" <<'PY'
import copy, json, os, subprocess, sys

neo_verify, bundle_path, anchor_path, sep_cmd, tmp_dir, ok_out = sys.argv[1:7]
assert "VERIFIED" in ok_out and "sep_model=" in ok_out and "sep_counter=1" in ok_out, ok_out

anchor = json.load(open(anchor_path))

def write_and_reject(mutated, name, extra_args=None):
    p = os.path.join(tmp_dir, f"{name}.json")
    with open(p, "w") as f:
        json.dump(mutated, f)
    cmd = [neo_verify, bundle_path, "--sep-anchor", p]
    if extra_args is not None:
        cmd.extend(extra_args)
    else:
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
PY
else
  echo "SKIP: NEO_SEP_SIGNER_CMD and/or NEO_SEP_VERIFIER_CMD not set"
fi

echo "==> CROSS-REPO E2E VERIFICATION PASSED"
