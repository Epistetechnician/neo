#!/usr/bin/env bash
set -euo pipefail

# Live Two-Party Permissionless Settlement + Interactive Verde O(log K) Fraud-Proof Slash
# on Base Sepolia (chainId 84532) using NeoCommonsEscrowV2.sol (ZERO onlyGovernor!).
#
# Uses TWO DISTINCT EOAs:
#   1. Proposer EOA (~/.config/neo/base_sepolia_deployer.key)
#   2. Independent Challenger EOA (~/.config/neo/base_sepolia_challenger.key)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPC_URL="${BASE_SEPOLIA_RPC_URL:-https://sepolia.base.org}"
RECEIPT_IN="$ROOT/benchmarks/b1_real_qwen/modal_qwen3_8b_10task_receipt.json"
RECEIPT_OUT="$ROOT/benchmarks/b1_real_qwen/base_sepolia_v2_permissionless_receipt.json"

PROPOSER_KEY_FILE="$HOME/.config/neo/base_sepolia_deployer.key"
CHALLENGER_KEY_FILE="$HOME/.config/neo/base_sepolia_challenger.key"
CHALLENGER_ADDR_FILE="$HOME/.config/neo/base_sepolia_challenger.addr"

if [[ ! -f "$PROPOSER_KEY_FILE" ]]; then
  echo "ERROR: Proposer key not found at $PROPOSER_KEY_FILE" >&2
  exit 1
fi
if [[ ! -f "$RECEIPT_IN" ]]; then
  echo "ERROR: Verified 8B receipt not found at $RECEIPT_IN" >&2
  exit 1
fi

PROPOSER_KEY="$(cat "$PROPOSER_KEY_FILE")"
PROPOSER_ADDR="$(cast wallet address --private-key "$PROPOSER_KEY")"

# Provision a distinct second EOA for the independent Challenger if not present
if [[ ! -f "$CHALLENGER_KEY_FILE" ]]; then
  echo "[v2-sepolia] Provisioning fresh independent Challenger EOA..."
  NEW_OUT="$(cast wallet new)"
  C_ADDR="$(echo "$NEW_OUT" | awk '/Address:/ {print $2}')"
  C_KEY="$(echo "$NEW_OUT" | awk '/Private key:/ {print $3}')"
  umask 077
  printf '%s' "$C_KEY" > "$CHALLENGER_KEY_FILE"
  printf '%s' "$C_ADDR" > "$CHALLENGER_ADDR_FILE"
fi

CHALLENGER_KEY="$(cat "$CHALLENGER_KEY_FILE")"
CHALLENGER_ADDR="$(cast wallet address --private-key "$CHALLENGER_KEY")"

if [[ "$PROPOSER_ADDR" == "$CHALLENGER_ADDR" ]]; then
  echo "ERROR: Proposer and Challenger must be distinct EOAs!" >&2
  exit 1
fi

echo "[v2-sepolia] Proposer EOA   : $PROPOSER_ADDR"
echo "[v2-sepolia] Challenger EOA : $CHALLENGER_ADDR"

PROP_BAL="$(cast balance "$PROPOSER_ADDR" --rpc-url "$RPC_URL")"
CHAL_BAL="$(cast balance "$CHALLENGER_ADDR" --rpc-url "$RPC_URL")"
echo "[v2-sepolia] Balances before: Proposer=$PROP_BAL wei | Challenger=$CHAL_BAL wei"

# Fund independent Challenger with 15,000,000,000,000 wei (0.000015 ETH) if low
FUND_TX="already_funded"
if [[ "$CHAL_BAL" -lt 10000000000000 ]]; then
  echo "[v2-sepolia] Funding independent Challenger EOA with 15e12 wei..."
  FUND_TX="$(cast send "$CHALLENGER_ADDR" --value 15000000000000 \
    --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
  echo "[v2-sepolia] Challenger fund tx: $FUND_TX"
fi

# 1. Deploy NeoCommonsEscrowV2 (challengeWindow=10s, turnTimeout=60s, minWorkerBond=1e12, minChallengerBond=1e12)
echo "[v2-sepolia] Deploying governor-free NeoCommonsEscrowV2 to Base Sepolia..."
cd "$ROOT/contracts"
DEPLOY_JSON="$(forge create src/NeoCommonsEscrowV2.sol:NeoCommonsEscrowV2 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --broadcast --json \
  --constructor-args 10 60 1000000000000 1000000000000)"
ESCROW_V2="$(echo "$DEPLOY_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin)["deployedTo"])')"
DEPLOY_TX="$(echo "$DEPLOY_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
echo "[v2-sepolia] Deployed NeoCommonsEscrowV2 at: $ESCROW_V2 (tx: $DEPLOY_TX)"

# 2. Extract exact verified Qwen3-8B epoch digests & payout schedule
eval "$(python3 - "$RECEIPT_IN" <<'PY'
import json, sys
r = json.loads(open(sys.argv[1]).read())
s = r["selected_settlement_epoch"]
bps = s["payouts_bps"]
if not bps or sum(bps) == 0:
    bps = [2500, 2500, 2500, 2500]
print(f"SETTLE_EPOCH={s['epoch_id']}")
print(f"W_ROOT=0x{s['candidate_weights_root_hex']}")
print(f"H_HEAD=0x{s['holdout_ledger_head_hex']}")
print(f"ZK_DIG=0x{s['bundle_digest_hex']}")
print(f"FR_ROOT=0x{s['freivalds_epoch_root_hex']}")
print(f"BPS_ARRAY='[{','.join(str(x) for x in bps)}]'")
PY
)"

WORKERS="[0x0000000000000000000000000000000000001001,0x0000000000000000000000000000000000001002,0x0000000000000000000000000000000000001003,0x0000000000000000000000000000000000001004]"
PAYOUT_HASH="$(cast keccak "$(cast abi-encode "f(address[],uint16[])" "$WORKERS" "$BPS_ARRAY")")"
C0_HAPPY="$(cast keccak "NEO_8B_GENESIS_${SETTLE_EPOCH}")"
CK_HAPPY="$(cast keccak "NEO_8B_FINAL_${SETTLE_EPOCH}")"

# 3. Proposer deposits reusable bond (2e12 wei: 1e12 for happy epoch + 1e12 for disputed epoch)
echo "[v2-sepolia] Proposer depositing 2e12 wei bond..."
BOND_TX="$(cast send "$ESCROW_V2" "depositBond()" --value 2000000000000 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

# 4. PART A: Permissionless Proposal (Proposer EOA) + Permissionless Finalization by UNRELATED Challenger EOA!
echo "[v2-sepolia] Part A: Proposer EOA proposing verified Qwen3-8B epoch $SETTLE_EPOCH (pool=5e12 wei)..."
PROPOSE_A_TX="$(cast send "$ESCROW_V2" \
  "proposeEpoch((uint64,uint8,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,uint64,uint64))" \
  "($SETTLE_EPOCH,2,$W_ROOT,$H_HEAD,$ZK_DIG,$FR_ROOT,$C0_HAPPY,$CK_HAPPY,$PAYOUT_HASH,8,100)" \
  --value 5000000000000 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

echo "[v2-sepolia] Waiting 14s for live Base Sepolia challenge window to expire..."
sleep 14

echo "[v2-sepolia] Independent Challenger EOA permissionlessly calling finalizeEpoch($SETTLE_EPOCH)..."
FINALIZE_A_TX="$(cast send "$ESCROW_V2" \
  "finalizeEpoch(uint64,address[],uint16[])" "$SETTLE_EPOCH" "$WORKERS" "$BPS_ARRAY" \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

W0_PAYOUT="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" 0x0000000000000000000000000000000000001001 --rpc-url "$RPC_URL")"
W1_PAYOUT="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" 0x0000000000000000000000000000000000001002 --rpc-url "$RPC_URL")"
W2_PAYOUT="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" 0x0000000000000000000000000000000000001003 --rpc-url "$RPC_URL")"
W3_PAYOUT="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" 0x0000000000000000000000000000000000001004 --rpc-url "$RPC_URL")"
echo "[v2-sepolia] Part A Finalized! Payouts: W0=$W0_PAYOUT W1=$W1_PAYOUT W2=$W2_PAYOUT W3=$W3_PAYOUT"

# 5. PART B: True Two-Party Interactive Verde O(log K) Bisection & Instant On-Chain Fraud-Proof Slash!
DISPUTE_EPOCH=$((SETTLE_EPOCH + 100))
echo "[v2-sepolia] Part B: Building K=8 deterministic step trace for Byzantine epoch $DISPUTE_EPOCH (fault at step 5: leakSq=9999 > maxLeakSq=100)..."

# Compute exact hashes using on-chain view function `computeStepHash` so every hash matches EVM bit-for-bit!
declare -a H
declare -a D
declare -a L
H[0]="$(cast keccak "NEO_V2_BYZ_GENESIS_${DISPUTE_EPOCH}")"
for s in 0 1 2 3 4 5 6 7; do
  D[$s]="$(cast keccak "NEO_V2_STEP_DATA_${DISPUTE_EPOCH}_${s}")"
  if [[ "$s" -eq 5 ]]; then
    L[$s]=9999
  else
    L[$s]=0
  fi
  H[$((s+1))]="$(cast call "$ESCROW_V2" \
    "computeStepHash(uint64,uint64,bytes32,bytes32,uint64,uint64)(bytes32)" \
    "$DISPUTE_EPOCH" "$s" "${H[$s]}" "${D[$s]}" "${L[$s]}" 100 --rpc-url "$RPC_URL")"
done

echo "[v2-sepolia] Proposer EOA proposing Byzantine epoch $DISPUTE_EPOCH..."
PROPOSE_B_TX="$(cast send "$ESCROW_V2" \
  "proposeEpoch((uint64,uint8,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,uint64,uint64))" \
  "($DISPUTE_EPOCH,2,$W_ROOT,$H_HEAD,$ZK_DIG,$FR_ROOT,${H[0]},${H[8]},$PAYOUT_HASH,8,100)" \
  --value 2000000000000 \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

echo "[v2-sepolia] Independent Challenger EOA opening Verde dispute (bond=1e12 wei)..."
OPEN_D_TX="$(cast send "$ESCROW_V2" "openDispute(uint64)" "$DISPUTE_EPOCH" --value 1000000000000 \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

# Round 1: mid=4 (Proposer -> H[4], Challenger agrees -> [4,8])
R1_P_TX="$(cast send "$ESCROW_V2" "proposerSubmitMid(uint64,bytes32)" "$DISPUTE_EPOCH" "${H[4]}" \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
R1_C_TX="$(cast send "$ESCROW_V2" "challengerSelectHalf(uint64,bool)" "$DISPUTE_EPOCH" true \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

# Round 2: mid=6 (Proposer -> H[6], Challenger disagrees -> [4,6])
R2_P_TX="$(cast send "$ESCROW_V2" "proposerSubmitMid(uint64,bytes32)" "$DISPUTE_EPOCH" "${H[6]}" \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
R2_C_TX="$(cast send "$ESCROW_V2" "challengerSelectHalf(uint64,bool)" "$DISPUTE_EPOCH" false \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

# Round 3: mid=5 (Proposer -> H[5], Challenger agrees -> [5,6])
R3_P_TX="$(cast send "$ESCROW_V2" "proposerSubmitMid(uint64,bytes32)" "$DISPUTE_EPOCH" "${H[5]}" \
  --rpc-url "$RPC_URL" --private-key "$PROPOSER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
R3_C_TX="$(cast send "$ESCROW_V2" "challengerSelectHalf(uint64,bool)" "$DISPUTE_EPOCH" true \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

# Instant Trustless On-Chain Fraud Proof by Challenger at [5,6]: leakSq=9999 > maxLeakSq=100!
echo "[v2-sepolia] Challenger EOA submitting deterministic on-chain fraud proof proveFinalStepFault([5,6])..."
FRAUD_TX="$(cast send "$ESCROW_V2" "proveFinalStepFault(uint64,bytes32,uint64,uint64)" \
  "$DISPUTE_EPOCH" "${D[5]}" 9999 100 \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"

CHAL_REWARD="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" "$CHALLENGER_ADDR" --rpc-url "$RPC_URL")"
echo "[v2-sepolia] Challenger reward pendingWithdrawals = $CHAL_REWARD wei (expected 2000000000000)"

echo "[v2-sepolia] Challenger EOA withdrawing slashed proposer bond + own bond..."
CHAL_WD_TX="$(cast send "$ESCROW_V2" "withdraw()" \
  --rpc-url "$RPC_URL" --private-key "$CHALLENGER_KEY" --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["transactionHash"])')"
CHAL_AFTER="$(cast call "$ESCROW_V2" "pendingWithdrawals(address)(uint256)" "$CHALLENGER_ADDR" --rpc-url "$RPC_URL")"

python3 - "$RECEIPT_OUT" <<PY
import json, sys
out = {
    "network": "base-sepolia",
    "chain_id": 84532,
    "contract": "NeoCommonsEscrowV2",
    "governor_free": True,
    "escrow_v2_address": "$ESCROW_V2",
    "deploy_tx": "$DEPLOY_TX",
    "proposer_eoa": "$PROPOSER_ADDR",
    "challenger_eoa": "$CHALLENGER_ADDR",
    "distinct_eoas_verified": "$PROPOSER_ADDR" != "$CHALLENGER_ADDR",
    "challenger_fund_tx": "$FUND_TX",
    "proposer_bond_tx": "$BOND_TX",
    "part_a_permissionless_settlement": {
        "epoch_id": int("$SETTLE_EPOCH"),
        "propose_tx_by_proposer": "$PROPOSE_A_TX",
        "finalize_tx_by_independent_challenger": "$FINALIZE_A_TX",
        "candidate_weights_root": "$W_ROOT",
        "holdout_ledger_head": "$H_HEAD",
        "bundle_zk_digest": "$ZK_DIG",
        "freivalds_epoch_root": "$FR_ROOT",
        "worker_payouts_wei": [int("$W0_PAYOUT".split()[0]), int("$W1_PAYOUT".split()[0]), int("$W2_PAYOUT".split()[0]), int("$W3_PAYOUT".split()[0])],
    },
    "part_b_two_party_interactive_verde_slash": {
        "epoch_id": int("$DISPUTE_EPOCH"),
        "total_steps_k": 8,
        "fault_step": 5,
        "fault_leak_sq": 9999,
        "max_leak_sq": 100,
        "propose_tx_by_proposer": "$PROPOSE_B_TX",
        "open_dispute_tx_by_challenger": "$OPEN_D_TX",
        "bisection_rounds": [
            {"round": 1, "mid": 4, "proposer_tx": "$R1_P_TX", "challenger_tx": "$R1_C_TX", "next_bracket": [4, 8]},
            {"round": 2, "mid": 6, "proposer_tx": "$R2_P_TX", "challenger_tx": "$R2_C_TX", "next_bracket": [4, 6]},
            {"round": 3, "mid": 5, "proposer_tx": "$R3_P_TX", "challenger_tx": "$R3_C_TX", "next_bracket": [5, 6]},
        ],
        "onchain_fraud_proof_tx_by_challenger": "$FRAUD_TX",
        "challenger_reward_wei": int("$CHAL_REWARD".split()[0]),
        "challenger_withdraw_tx": "$CHAL_WD_TX",
        "challenger_pending_after_withdraw": int("$CHAL_AFTER".split()[0]),
    },
}
open(sys.argv[1], "w").write(json.dumps(out, indent=2))
print("Wrote", sys.argv[1])
PY
