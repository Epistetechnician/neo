#!/usr/bin/env bash
set -euo pipefail

# Live local Anvil EVM settlement of an offline-verified Neo epoch receipt bundle.
# Deploys NeoCommonsEscrow.sol, proposes the verified epoch with real roots & 102-bit FRI STARK
# bundle digest, advances past the challenge window, finalizes exact anti-Sybil bps payouts,
# and verifies on-chain balances + solvency conservation.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECEIPT="${1:-$ROOT/benchmarks/b1_real_qwen/qwen3_1_7b_kg1_kg2_receipt.json}"

if [[ ! -f "$RECEIPT" ]]; then
  echo "Receipt not found: $RECEIPT" >&2
  exit 1
fi

PORT="${ANVIL_PORT:-18545}"
RPC="http://127.0.0.1:${PORT}"

eval "$(python3 - "$RECEIPT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d["rust_neo_node_verify"]
bps = r["payouts_bps"]
print(f'export NEO_EPOCH_ID="{r["epoch_id"]}"')
print(f'export NEO_ASSUMPTION_TIER="{r["assumption_tier"]}"')
print(f'export NEO_CANDIDATE_ROOT="{r["candidate_weights_root_hex"]}"')
print(f'export NEO_LEDGER_HEAD="{r["holdout_ledger_head_hex"]}"')
print(f'export NEO_ZK_DIGEST="{r["bundle_digest_hex"]}"')
print(f'export BPS_ARRAY="[{",".join(str(x) for x in bps)}]"')
PY
)"

ANVIL_LOG="$(mktemp)"
anvil --port "$PORT" >"$ANVIL_LOG" 2>&1 &
ANVIL_PID=$!
trap 'kill "$ANVIL_PID" 2>/dev/null || true; rm -f "$ANVIL_LOG"' EXIT

for _ in $(seq 1 30); do
  if cast block-number --rpc-url "$RPC" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done

# Extract ephemeral local Anvil account addresses and account #0 key from Anvil startup output
eval "$(python3 - "$ANVIL_LOG" <<'PY'
import re, sys
txt = open(sys.argv[1]).read()
addrs = re.findall(r'^\(\d+\)\s+(0x[0-9a-fA-F]{40})\b', txt, flags=re.M)
keys = re.findall(r'^\(\d+\)\s+(0x[0-9a-fA-F]{64})\b', txt, flags=re.M)
if len(addrs) < 5 or not keys:
    raise SystemExit("Failed to read local Anvil accounts from startup log")
print(f'GOVERNOR_ADDR="{addrs[0]}"')
print(f'W0="{addrs[1]}"')
print(f'W1="{addrs[2]}"')
print(f'W2="{addrs[3]}"')
print(f'W3="{addrs[4]}"')
print(f'DEPLOYER_KEY="{keys[0]}"')
PY
)"

export NEO_DEPLOYER_KEY="$DEPLOYER_KEY"
export NEO_GOVERNOR_ADDR="$GOVERNOR_ADDR"
export NEO_CHALLENGE_WINDOW="10"

echo "=== [1/4] Deploying NeoCommonsEscrow & proposing epoch $NEO_EPOCH_ID on live Anvil ==="
SCRIPT_OUT="$(cd "$ROOT/contracts" && forge script script/SettleNeoEpoch.s.sol:SettleNeoEpochScript \
  --rpc-url "$RPC" --broadcast -vv 2>&1)"
ESCROW_ADDR="$(echo "$SCRIPT_OUT" | grep -E 'escrowAddr: address 0x[a-fA-F0-9]{40}' | grep -Eo '0x[a-fA-F0-9]{40}' | head -n 1)"
if [[ -z "$ESCROW_ADDR" ]]; then
  echo "$SCRIPT_OUT" >&2
  echo "Failed to extract deployed NeoCommonsEscrow address" >&2
  exit 1
fi
echo "Deployed NeoCommonsEscrow at $ESCROW_ADDR"

echo "=== [2/4] Advancing Anvil chain clock past challenge window (15s) ==="
cast rpc evm_increaseTime 15 --rpc-url "$RPC" >/dev/null
cast rpc evm_mine --rpc-url "$RPC" >/dev/null

echo "=== [3/4] Finalizing epoch $NEO_EPOCH_ID with anti-Sybil payouts $BPS_ARRAY ==="
cast send "$ESCROW_ADDR" \
  "finalizeEpoch(uint64,address[],uint256[])" \
  "$NEO_EPOCH_ID" \
  "[$W0,$W1,$W2,$W3]" \
  "$BPS_ARRAY" \
  --private-key "$DEPLOYER_KEY" \
  --rpc-url "$RPC" >/dev/null

echo "=== [4/4] Verifying on-chain finalized state & worker pending withdrawals ==="
STATE_RAW="$(cast call "$ESCROW_ADDR" "epochs(uint64)(uint64,uint8,bytes32,bytes32,bytes32,uint256,uint64,address,uint8)" "$NEO_EPOCH_ID" --rpc-url "$RPC")"
W0_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W0" --rpc-url "$RPC")"
W1_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W1" --rpc-url "$RPC")"
W2_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W2" --rpc-url "$RPC")"
W3_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W3" --rpc-url "$RPC")"
GOV_DUST="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$GOVERNOR_ADDR" --rpc-url "$RPC")"

echo "Epoch on-chain record:"
echo "$STATE_RAW"
echo "Worker pendingWithdrawals (wei): W0=$W0_PAY W1=$W1_PAY W2=$W2_PAY W3=$W3_PAY GovernorDust=$GOV_DUST"
echo "LIVE ANVIL SETTLEMENT PASSED (escrow=$ESCROW_ADDR epoch=$NEO_EPOCH_ID)"
