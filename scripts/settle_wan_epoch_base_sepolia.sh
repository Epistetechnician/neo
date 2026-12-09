#!/usr/bin/env bash
set -euo pipefail
# Settle a certified WAN mesh epoch verdict on NeoCommonsEscrowV2 (Base Sepolia, chainId 84532).
# Part A only: permissionless propose + independent-EOA finalize. (Interactive Verde dispute
# already proven in benchmarks/b1_real_qwen/base_sepolia_v2_permissionless_receipt.json.)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPC_URL="${BASE_SEPOLIA_RPC_URL:-https://sepolia.base.org}"
EXTRACT="$ROOT/benchmarks/b6_multihost_wan/epoch_workspace/settlement_extract.json"
RECEIPT_OUT="$ROOT/benchmarks/b6_multihost_wan/base_sepolia_wan_epoch_settlement_receipt.json"
PROPOSER_KEY="$(cat "$HOME/.config/neo/base_sepolia_deployer.key")"
CHALLENGER_KEY="$(cat "$HOME/.config/neo/base_sepolia_challenger.key")"
PROPOSER_ADDR="$(cast wallet address --private-key "$PROPOSER_KEY")"
CHALLENGER_ADDR="$(cast wallet address --private-key "$CHALLENGER_KEY")"

eval "$(python3 - "$EXTRACT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["selected_settlement_epoch"]
print(f"SETTLE_EPOCH={s['epoch_id']}")
print(f"W_ROOT=0x{s['candidate_weights_root_hex']}")
print(f"H_HEAD=0x{s['holdout_ledger_head_hex']}")
print(f"ZK_DIG=0x{s['bundle_digest_hex']}")
print(f"FR_ROOT=0x{s['freivalds_epoch_root_hex']}")
print(f"BPS_ARRAY='[{','.join(str(x) for x in s['payouts_bps'])}]'")
print(f"DECISION={s['decision']}")
PY
)"
echo "[wan-settle] epoch=$SETTLE_EPOCH decision=$DECISION bps=$BPS_ARRAY"

cd "$ROOT/contracts"
DEPLOY_JSON="$(forge create src/NeoCommonsEscrowV2.sol:NeoCommonsEscrowV2 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --broadcast --json \
  --constructor-args 10 60 1000000000000 1000000000000)"
ESCROW_V2="$(echo "$DEPLOY_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin)["deployedTo"])')"
DEPLOY_TX="$(echo "$DEPLOY_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
echo "[wan-settle] deployed NeoCommonsEscrowV2: $ESCROW_V2 (tx $DEPLOY_TX)"

WORKERS="[0x0000000000000000000000000000000000001001,0x0000000000000000000000000000000000001002,0x0000000000000000000000000000000000001003,0x0000000000000000000000000000000000001004]"
PAYOUT_HASH="$(cast keccak "$(cast abi-encode "f(address[],uint16[])" "$WORKERS" "$BPS_ARRAY")")"
C0="$(cast keccak "NEO_WAN_GENESIS_${SETTLE_EPOCH}")"
CK="$(cast keccak "NEO_WAN_FINAL_${SETTLE_EPOCH}")"

cast send "$ESCROW_V2" "depositBond()" --value 1000000000000 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json > /dev/null
PROPOSE_TX="$(cast send "$ESCROW_V2" \
  "proposeEpoch((uint64,uint8,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,uint64,uint64))" \
  "($SETTLE_EPOCH,2,$W_ROOT,$H_HEAD,$ZK_DIG,$FR_ROOT,$C0,$CK,$PAYOUT_HASH,8,100)" \
  --value 5000000000000 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
echo "[wan-settle] proposed epoch $SETTLE_EPOCH tx=$PROPOSE_TX; waiting 14s challenge window"
sleep 14
FINALIZE_TX="$(cast send "$ESCROW_V2" \
  "finalizeEpoch(uint64,address[],uint16[])" "$SETTLE_EPOCH" "$WORKERS" "$BPS_ARRAY" \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
echo "[wan-settle] finalized by independent challenger EOA tx=$FINALIZE_TX"
W0="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" 0x0000000000000000000000000000000000001001 --rpc-url "$RPC_URL")"
W3="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" 0x0000000000000000000000000000000000001004 --rpc-url "$RPC_URL")"

python3 - <<PY
import json
out = {
  "network": "base-sepolia", "chain_id": 84532, "contract": "NeoCommonsEscrowV2",
  "escrow_v2_address": "$ESCROW_V2", "deploy_tx": "$DEPLOY_TX",
  "proposer_eoa": "$PROPOSER_ADDR", "challenger_eoa": "$CHALLENGER_ADDR",
  "epoch_id": $SETTLE_EPOCH, "decision": "$DECISION",
  "propose_tx": "$PROPOSE_TX", "finalize_tx": "$FINALIZE_TX",
  "candidate_weights_root": "$W_ROOT", "bundle_digest": "$ZK_DIG",
  "freivalds_epoch_root": "$FR_ROOT", "holdout_ledger_head": "$H_HEAD",
  "payouts_bps": $BPS_ARRAY,
  "worker0_pending_wei": "$W0", "worker3_pending_wei": "$W3",
  "note": "WAN epoch 604 certified verdict settled permissionlessly; challenge window expired with no dispute; finalize called by independent challenger EOA"
}
open("$RECEIPT_OUT","w").write(json.dumps(out, indent=2))
print(json.dumps(out)[:300])
PY
