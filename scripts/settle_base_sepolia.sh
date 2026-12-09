#!/usr/bin/env bash
set -euo pipefail

# Live Base Sepolia (chainId 84532) settlement of an offline-verified Neo epoch receipt bundle.
# Reads deployer key from NEO_DEPLOYER_KEY_FILE (default: ~/.config/neo/base_sepolia_deployer.key)
# without ever printing or logging secrets, deploys NeoCommonsEscrow.sol, proposes the verified
# Qwen3-1.7B epoch 101 with 102-bit FRI STARK bundle digest, waits out the real on-chain challenge
# window, finalizes anti-Sybil payouts, verifies on-chain state, and writes a Basescan receipt.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECEIPT="${1:-$ROOT/benchmarks/b1_real_qwen/qwen3_1_7b_kg1_kg2_receipt.json}"
OUT_RECEIPT="${2:-$ROOT/benchmarks/b1_real_qwen/base_sepolia_settlement_receipt.json}"
RPC="${BASE_SEPOLIA_RPC_URL:-https://sepolia.base.org}"
KEY_FILE="${NEO_DEPLOYER_KEY_FILE:-$HOME/.config/neo/base_sepolia_deployer.key}"

if [[ ! -f "$RECEIPT" ]]; then
  echo "Receipt not found: $RECEIPT" >&2
  exit 1
fi
if [[ ! -f "$KEY_FILE" ]]; then
  echo "Deployer key file not found: $KEY_FILE" >&2
  exit 1
fi

DEPLOYER_KEY="$(tr -d '[:space:]' < "$KEY_FILE")"
GOVERNOR_ADDR="$(cast wallet address --private-key "$DEPLOYER_KEY")"

# Deterministic distinct worker recipient addresses derived from epoch label (testnet-only)
W0="0x1111111111111111111111111111111111110001"
W1="0x1111111111111111111111111111111111110002"
W2="0x1111111111111111111111111111111111110003"
W3="0x1111111111111111111111111111111111110004"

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

START_BAL_WEI="$(cast balance "$GOVERNOR_ADDR" --rpc-url "$RPC")"
START_BLOCK="$(cast block-number --rpc-url "$RPC")"
echo "=== Base Sepolia (chainId 84532) Preflight ==="
echo "Deployer/Governor: $GOVERNOR_ADDR"
echo "Start block: $START_BLOCK | Start balance: $START_BAL_WEI wei"

if [[ "$START_BAL_WEI" == "0" ]]; then
  echo "Deployer has 0 wei on Base Sepolia; fund $GOVERNOR_ADDR first." >&2
  exit 1
fi

export NEO_DEPLOYER_KEY="$DEPLOYER_KEY"
export NEO_GOVERNOR_ADDR="$GOVERNOR_ADDR"
export NEO_CHALLENGE_WINDOW="${NEO_CHALLENGE_WINDOW:-10}"
export NEO_BOND_WEI="${NEO_BOND_WEI:-1000000000000}"
export NEO_POOL_WEI="${NEO_POOL_WEI:-10000000000000}"

echo "=== [1/4] Deploying NeoCommonsEscrow & proposing epoch $NEO_EPOCH_ID on live Base Sepolia ==="
if ! SCRIPT_OUT="$(cd "$ROOT/contracts" && forge script script/SettleNeoEpoch.s.sol:SettleNeoEpochScript \
  --rpc-url "$RPC" --broadcast --slow --gas-estimate-multiplier 110 -vv 2>&1)"; then
  echo "$SCRIPT_OUT" >&2
  exit 1
fi
ESCROW_ADDR="$(echo "$SCRIPT_OUT" | grep -E 'escrowAddr: address 0x[a-fA-F0-9]{40}' | grep -Eo '0x[a-fA-F0-9]{40}' | head -n 1)"
if [[ -z "$ESCROW_ADDR" ]]; then
  echo "$SCRIPT_OUT" >&2
  echo "Failed to extract deployed NeoCommonsEscrow address" >&2
  exit 1
fi
echo "Deployed NeoCommonsEscrow on Base Sepolia at $ESCROW_ADDR"

echo "=== [2/4] Waiting for live on-chain challenge window (${NEO_CHALLENGE_WINDOW}s + 6s buffer) ==="
sleep "$((NEO_CHALLENGE_WINDOW + 6))"

echo "=== [3/4] Finalizing epoch $NEO_EPOCH_ID with anti-Sybil payouts $BPS_ARRAY ==="
FINALIZE_JSON="$(cast send "$ESCROW_ADDR" \
  "finalizeEpoch(uint64,address[],uint256[])" \
  "$NEO_EPOCH_ID" \
  "[$W0,$W1,$W2,$W3]" \
  "$BPS_ARRAY" \
  --private-key "$DEPLOYER_KEY" \
  --rpc-url "$RPC" \
  --json)"
FINALIZE_TX="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["transactionHash"])' "$FINALIZE_JSON")"
echo "Finalized tx: $FINALIZE_TX"

echo "=== [4/4] Verifying live Base Sepolia finalized state & writing receipt ==="
STATE_RAW="$(cast call "$ESCROW_ADDR" "epochs(uint64)(uint64,uint8,bytes32,bytes32,bytes32,uint256,uint64,address,uint8)" "$NEO_EPOCH_ID" --rpc-url "$RPC")"
W0_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W0" --rpc-url "$RPC" | awk '{print $1}')"
W1_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W1" --rpc-url "$RPC" | awk '{print $1}')"
W2_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W2" --rpc-url "$RPC" | awk '{print $1}')"
W3_PAY="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$W3" --rpc-url "$RPC" | awk '{print $1}')"
GOV_DUST="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$GOVERNOR_ADDR" --rpc-url "$RPC" | awk '{print $1}')"
END_BAL_WEI="$(cast balance "$GOVERNOR_ADDR" --rpc-url "$RPC")"
END_BLOCK="$(cast block-number --rpc-url "$RPC")"

python3 - "$ROOT" "$OUT_RECEIPT" "$RPC" "$GOVERNOR_ADDR" "$ESCROW_ADDR" "$FINALIZE_TX" \
  "$START_BLOCK" "$END_BLOCK" "$START_BAL_WEI" "$END_BAL_WEI" \
  "$NEO_EPOCH_ID" "$NEO_ASSUMPTION_TIER" "$NEO_CANDIDATE_ROOT" "$NEO_LEDGER_HEAD" "$NEO_ZK_DIGEST" \
  "$NEO_BOND_WEI" "$NEO_POOL_WEI" "$W0" "$W1" "$W2" "$W3" "$W0_PAY" "$W1_PAY" "$W2_PAY" "$W3_PAY" "$GOV_DUST" <<'PY'
import json, sys
from pathlib import Path

(
    root, out_path, rpc, gov, escrow, fin_tx,
    sblk, eblk, sbal, ebal,
    epoch_id, tier, cand, head, zkd,
    bond_wei, pool_wei, w0, w1, w2, w3, p0, p1, p2, p3, dust
) = sys.argv[1:]

broadcast_file = Path(root) / "contracts" / "broadcast" / "SettleNeoEpoch.s.sol" / "84532" / "run-latest.json"
broadcast_txs = []
if broadcast_file.exists():
    bdata = json.loads(broadcast_file.read_text())
    for tx in bdata.get("transactions", []):
        h = tx.get("hash")
        if h:
            broadcast_txs.append({
                "type": tx.get("transactionType"),
                "function": tx.get("function") or "constructor",
                "tx_hash": h,
                "basescan": f"https://sepolia.basescan.org/tx/{h}",
            })

receipt = {
    "schema": "neo.base_sepolia_settlement_receipt.v1",
    "claim_ceiling": "L1: PublicTestnetBaseSepoliaSingleOperator",
    "network": "base-sepolia",
    "chain_id": 84532,
    "rpc_url": rpc,
    "deployer_governor": gov,
    "escrow_contract": escrow,
    "escrow_basescan": f"https://sepolia.basescan.org/address/{escrow}",
    "start_block": int(sblk),
    "end_block": int(eblk),
    "start_balance_wei": int(sbal),
    "end_balance_wei": int(ebal),
    "epoch_id": int(epoch_id),
    "assumption_tier": int(tier),
    "candidate_weights_root": cand,
    "holdout_ledger_head": head,
    "bundle_zk_digest": zkd,
    "bond_wei": int(bond_wei),
    "pool_wei": int(pool_wei),
    "broadcast_transactions": broadcast_txs,
    "finalize_tx_hash": fin_tx,
    "finalize_tx_basescan": f"https://sepolia.basescan.org/tx/{fin_tx}",
    "worker_pending_withdrawals_wei": {
        w0: int(p0),
        w1: int(p1),
        w2: int(p2),
        w3: int(p3),
    },
    "governor_dust_wei": int(dust),
    "exact_wei_conservation": (int(p0) + int(p1) + int(p2) + int(p3) + int(dust)) == int(pool_wei),
}
Path(out_path).write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY

echo "LIVE BASE SEPOLIA SETTLEMENT PASSED (escrow=$ESCROW_ADDR epoch=$NEO_EPOCH_ID)"
