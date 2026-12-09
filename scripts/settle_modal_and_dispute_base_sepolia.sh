#!/usr/bin/env bash
set -euo pipefail

# Live Base Sepolia (chainId 84532) execution against the deployed NeoCommonsEscrow:
#   Part A — Settle promoted Modal A10G all-28-layer Qwen3-1.7B epoch 205 (propose -> challenge window -> finalize).
#   Part B — Execute a full live on-chain Verde O(log K) bisection dispute & proposer bond slash on epoch 206
#            (propose -> openDispute(K=8) -> 3x submitBisectionStep [0,8]->[4,8]->[4,6]->[5,6] -> resolveDispute(true) -> withdraw).
# Reads deployer key from NEO_DEPLOYER_KEY_FILE (default: ~/.config/neo/base_sepolia_deployer.key) without ever printing it.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODAL_RECEIPT="${1:-$ROOT/benchmarks/b1_real_qwen/modal_qwen3_28layer_5epoch_receipt.json}"
OUT_RECEIPT="${2:-$ROOT/benchmarks/b1_real_qwen/base_sepolia_modal_and_dispute_receipt.json}"
ESCROW_ADDR="${NEO_ESCROW_ADDR:-0x52e9C616039D6e98665552D08D82bB5C46C7959b}"
RPC="${BASE_SEPOLIA_RPC_URL:-https://sepolia.base.org}"
KEY_FILE="${NEO_DEPLOYER_KEY_FILE:-$HOME/.config/neo/base_sepolia_deployer.key}"

if [[ ! -f "$MODAL_RECEIPT" ]]; then
  echo "Modal receipt not found: $MODAL_RECEIPT" >&2
  exit 1
fi
if [[ ! -f "$KEY_FILE" ]]; then
  echo "Deployer key file not found: $KEY_FILE" >&2
  exit 1
fi

DEPLOYER_KEY="$(tr -d '[:space:]' < "$KEY_FILE")"
GOVERNOR_ADDR="$(cast wallet address --private-key "$DEPLOYER_KEY")"

W0="0x1111111111111111111111111111111111110001"
W1="0x1111111111111111111111111111111111110002"
W2="0x1111111111111111111111111111111111110003"
W3="0x1111111111111111111111111111111111110004"

eval "$(python3 - "$MODAL_RECEIPT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
v205 = [v for v in d["local_rust_wan_verifications"] if v["epoch_id"] == 205][0]
ep205 = [e for e in d["epochs"] if e["epoch_id"] == 205][0]
byz = [w for w in ep205["workers"] if w["is_byzantine"]][0]
bps = v205["payouts_bps"]
assert v205["promotion_verdict"]["decision"] == "Promote", "Epoch 205 must be promoted"
print(f'export E205_TIER="{v205["assumption_tier"]}"')
print(f'export E205_ROOT="{v205["candidate_weights_root_hex"]}"')
print(f'export E205_HEAD="{v205["holdout_ledger_head_hex"]}"')
print(f'export E205_DIGEST="{v205["bundle_digest_hex"]}"')
print(f'export E205_BPS="[{",".join(str(x) for x in bps)}]"')
print(f'export E206_BYZ_TRACE="0x{byz["toploc_digest"]}"')
PY
)"

START_BAL="$(cast balance "$GOVERNOR_ADDR" --rpc-url "$RPC")"
START_BLOCK="$(cast block-number --rpc-url "$RPC")"
POOL_205="10000000000000"
POOL_206="5000000000000"
BOND_WEI="1000000000000"

echo "=== Base Sepolia Live Modal Settlement (205) + Verde Dispute Slash (206) ==="
echo "Escrow: $ESCROW_ADDR | Governor: $GOVERNOR_ADDR"
echo "Start block: $START_BLOCK | Start balance: $START_BAL wei"

echo "=== [1/6] Proposing promoted Modal A10G all-28-layer Epoch 205 ==="
TX_PROPOSE_205="$(cast send "$ESCROW_ADDR" \
  "proposeEpoch(uint64,uint8,bytes32,bytes32,bytes32,address)" \
  205 "$E205_TIER" "$E205_ROOT" "$E205_HEAD" "$E205_DIGEST" "$GOVERNOR_ADDR" \
  --value "$POOL_205" \
  --private-key "$DEPLOYER_KEY" \
  --rpc-url "$RPC" \
  --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "proposeEpoch(205) tx: $TX_PROPOSE_205"

echo "=== [2/6] Waiting out live 10s challenge window (+6s buffer) ==="
sleep 16

echo "=== [3/6] Finalizing Epoch 205 with anti-Sybil payouts $E205_BPS ==="
TX_FINALIZE_205="$(cast send "$ESCROW_ADDR" \
  "finalizeEpoch(uint64,address[],uint256[])" \
  205 "[$W0,$W1,$W2,$W3]" "$E205_BPS" \
  --private-key "$DEPLOYER_KEY" \
  --rpc-url "$RPC" \
  --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "finalizeEpoch(205) tx: $TX_FINALIZE_205"

echo "=== [4/6] Proposing disputed Byzantine Epoch 206 & immediately opening Verde dispute (K=8) ==="
TX_PROPOSE_206="$(cast send "$ESCROW_ADDR" \
  "proposeEpoch(uint64,uint8,bytes32,bytes32,bytes32,address)" \
  206 2 "$E206_BYZ_TRACE" "$E205_HEAD" "$E205_DIGEST" "$GOVERNOR_ADDR" \
  --value "$POOL_206" \
  --private-key "$DEPLOYER_KEY" \
  --rpc-url "$RPC" \
  --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "proposeEpoch(206) tx: $TX_PROPOSE_206"

TX_OPEN_206="$(cast send "$ESCROW_ADDR" \
  "openDispute(uint64,uint64,bytes32)" \
  206 8 "$E206_BYZ_TRACE" \
  --value "$BOND_WEI" \
  --private-key "$DEPLOYER_KEY" \
  --rpc-url "$RPC" \
  --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "openDispute(206, K=8) tx: $TX_OPEN_206"

echo "=== [5/6] Executing 3 Verde O(log K) bisection steps: [0,8] -> [4,8] -> [4,6] -> [5,6] ==="
TX_BISECT_1="$(cast send "$ESCROW_ADDR" \
  "submitBisectionStep(uint64,bool)" 206 true \
  --private-key "$DEPLOYER_KEY" --rpc-url "$RPC" --json \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "bisect step 1 (agreeAtMid=true  -> [4,8]) tx: $TX_BISECT_1"

TX_BISECT_2="$(cast send "$ESCROW_ADDR" \
  "submitBisectionStep(uint64,bool)" 206 false \
  --private-key "$DEPLOYER_KEY" --rpc-url "$RPC" --json \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "bisect step 2 (agreeAtMid=false -> [4,6]) tx: $TX_BISECT_2"

TX_BISECT_3="$(cast send "$ESCROW_ADDR" \
  "submitBisectionStep(uint64,bool)" 206 true \
  --private-key "$DEPLOYER_KEY" --rpc-url "$RPC" --json \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "bisect step 3 (agreeAtMid=true  -> [5,6]) tx: $TX_BISECT_3"

echo "=== [6/6] Resolving Epoch 206 dispute (proposerFault=true -> SLASH) & verifying pull withdraw ==="
TX_RESOLVE_206="$(cast send "$ESCROW_ADDR" \
  "resolveDispute(uint64,bool)" 206 true \
  --private-key "$DEPLOYER_KEY" --rpc-url "$RPC" --json \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "resolveDispute(206, proposerFault=true) tx: $TX_RESOLVE_206"

TX_WITHDRAW="$(cast send "$ESCROW_ADDR" \
  "withdraw()" \
  --private-key "$DEPLOYER_KEY" --rpc-url "$RPC" --json \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["transactionHash"])')"
echo "withdraw() pull-payment tx: $TX_WITHDRAW"

# Verify live on-chain readbacks
E205_RAW="$(cast call "$ESCROW_ADDR" "epochs(uint64)(uint64,uint8,bytes32,bytes32,bytes32,uint256,uint64,address,uint8)" 205 --rpc-url "$RPC")"
E206_RAW="$(cast call "$ESCROW_ADDR" "epochs(uint64)(uint64,uint8,bytes32,bytes32,bytes32,uint256,uint64,address,uint8)" 206 --rpc-url "$RPC")"
D206_RAW="$(cast call "$ESCROW_ADDR" "disputes(uint64)(address,uint256,uint64,uint64,bytes32,bool,bool)" 206 --rpc-url "$RPC")"
C205_0="$(cast call "$ESCROW_ADDR" "claimableWei(uint64,address)(uint256)" 205 "$W0" --rpc-url "$RPC" | awk '{print $1}')"
C205_1="$(cast call "$ESCROW_ADDR" "claimableWei(uint64,address)(uint256)" 205 "$W1" --rpc-url "$RPC" | awk '{print $1}')"
C205_2="$(cast call "$ESCROW_ADDR" "claimableWei(uint64,address)(uint256)" 205 "$W2" --rpc-url "$RPC" | awk '{print $1}')"
C205_3="$(cast call "$ESCROW_ADDR" "claimableWei(uint64,address)(uint256)" 205 "$W3" --rpc-url "$RPC" | awk '{print $1}')"
BOND_AFTER="$(cast call "$ESCROW_ADDR" "workerBond(address)(uint256)" "$GOVERNOR_ADDR" --rpc-url "$RPC" | awk '{print $1}')"
PENDING_AFTER="$(cast call "$ESCROW_ADDR" "pendingWithdrawals(address)(uint256)" "$GOVERNOR_ADDR" --rpc-url "$RPC" | awk '{print $1}')"
END_BAL="$(cast balance "$GOVERNOR_ADDR" --rpc-url "$RPC")"
END_BLOCK="$(cast block-number --rpc-url "$RPC")"

python3 - "$OUT_RECEIPT" <<PY
import json, sys

e205_lines = """$E205_RAW""".strip().splitlines()
e206_lines = """$E206_RAW""".strip().splitlines()
d206_lines = """$D206_RAW""".strip().splitlines()

c205 = [int("$C205_0"), int("$C205_1"), int("$C205_2"), int("$C205_3")]
assert sum(c205) == int("$POOL_205"), f"Epoch 205 wei conservation mismatch: {c205}"
assert int(e205_lines[8].split()[0]) == 3, f"Epoch 205 not Finalized: {e205_lines}"
assert int(e206_lines[8].split()[0]) == 4, f"Epoch 206 not Slashed: {e206_lines}"
assert int(d206_lines[2].split()[0]) == 5 and int(d206_lines[3].split()[0]) == 6, f"Bad bisection bracket: {d206_lines}"
assert d206_lines[5].strip().lower() == "true" and d206_lines[6].strip().lower() == "true", f"Dispute not resolved/slashed: {d206_lines}"
assert int("$BOND_AFTER") == 0, f"Proposer bond not slashed to 0: $BOND_AFTER"
assert int("$PENDING_AFTER") == 0, f"Pending withdrawal not cleared to 0: $PENDING_AFTER"

base_tx = "https://sepolia.basescan.org/tx/"
receipt = {
    "schema": "neo.base_sepolia_modal_settlement_and_verde_slash_receipt.v1",
    "claim_ceiling": "L2: RemoteModalCudaMultiLayerSingleOperator + LiveBaseSepoliaSettlementAndVerdeSlash",
    "network": "base-sepolia",
    "chain_id": 84532,
    "rpc_url": "$RPC",
    "escrow_contract": "$ESCROW_ADDR",
    "governor_wallet": "$GOVERNOR_ADDR",
    "start_block": int("$START_BLOCK"),
    "end_block": int("$END_BLOCK"),
    "start_balance_wei": int("$START_BAL"),
    "end_balance_wei": int("$END_BAL"),
    "epoch_205_modal_settlement": {
        "epoch_id": 205,
        "source_receipt": "benchmarks/b1_real_qwen/modal_qwen3_28layer_5epoch_receipt.json",
        "assumption_tier": int("$E205_TIER"),
        "candidate_weights_root": "$E205_ROOT",
        "holdout_ledger_head": "$E205_HEAD",
        "zk_proof_digest": "$E205_DIGEST",
        "pool_wei": int("$POOL_205"),
        "onchain_status": 3,
        "onchain_status_label": "Finalized",
        "claimable_wei": {
            "$W0": c205[0],
            "$W1": c205[1],
            "$W2": c205[2],
            "$W3": c205[3],
        },
        "exact_wei_conservation": True,
        "tx_propose": "$TX_PROPOSE_205",
        "tx_propose_url": base_tx + "$TX_PROPOSE_205",
        "tx_finalize": "$TX_FINALIZE_205",
        "tx_finalize_url": base_tx + "$TX_FINALIZE_205",
    },
    "epoch_206_verde_bisection_slash": {
        "epoch_id": 206,
        "total_steps_k": 8,
        "bisection_rounds": 3,
        "narrowed_bracket": [5, 6],
        "committed_byzantine_toploc_root": "$E206_BYZ_TRACE",
        "pool_returned_wei": int("$POOL_206"),
        "challenger_bond_wei": int("$BOND_WEI"),
        "proposer_bond_slashed_wei": int("$BOND_WEI"),
        "proposer_bond_after_wei": int("$BOND_AFTER"),
        "onchain_status": 4,
        "onchain_status_label": "Slashed",
        "proposer_slashed": True,
        "pull_withdraw_cleared_to_zero": True,
        "tx_propose": "$TX_PROPOSE_206",
        "tx_propose_url": base_tx + "$TX_PROPOSE_206",
        "tx_open_dispute": "$TX_OPEN_206",
        "tx_open_dispute_url": base_tx + "$TX_OPEN_206",
        "tx_bisect_steps": [
            {"round": 1, "agree_at_mid": True, "bracket": [4, 8], "tx": "$TX_BISECT_1", "url": base_tx + "$TX_BISECT_1"},
            {"round": 2, "agree_at_mid": False, "bracket": [4, 6], "tx": "$TX_BISECT_2", "url": base_tx + "$TX_BISECT_2"},
            {"round": 3, "agree_at_mid": True, "bracket": [5, 6], "tx": "$TX_BISECT_3", "url": base_tx + "$TX_BISECT_3"},
        ],
        "tx_resolve_slash": "$TX_RESOLVE_206",
        "tx_resolve_slash_url": base_tx + "$TX_RESOLVE_206",
        "tx_withdraw": "$TX_WITHDRAW",
        "tx_withdraw_url": base_tx + "$TX_WITHDRAW",
    },
}
with open(sys.argv[1], "w") as f:
    json.dump(receipt, f, indent=2)
    f.write("\n")
print("Wrote verified Base Sepolia Modal+Dispute receipt to", sys.argv[1])
PY
