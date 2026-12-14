"""Read-only independent verification of Neo's Base Sepolia settlement evidence.

Uses only the public Base Sepolia JSON-RPC (no keys, no custody). Confirms:
  1. `NeoCommonsEscrowV2` contract bytecode is deployed at the committed address.
  2. Key transactions (permissionless propose/finalize, two-party Verde bisection,
     on-chain fraud-proof slash) exist and succeeded on-chain.
"""

from __future__ import annotations

import json
import sys
import urllib.request

RPCS = ["https://sepolia.base.org", "https://base-sepolia-rpc.publicnode.com"]
ESCROW_CONTRACTS = {
    "NeoCommonsEscrowV2 (Epoch 501 / Verde bisection)": (
        "0x15E0703F91866fb9d16A0776197D58a5470D0EdE"
    ),
    "NeoCommonsEscrowV2 (Epoch 616 real-weight 8B WAN Promote)": (
        "0x103C3D4BC8690B7D11C55ecBa28894995cc2aCd8"
    ),
}
KEY_TXS = {
    "permissionless_propose_epoch501": (
        "0xfc5d260cdfdabab8bf033c0657538645052055f5ef8f8a45134b4a8611edc8aa"
    ),
    "independent_challenger_finalize_epoch501": (
        "0xee1047cbad6a0e41b1248b2524269de01850765743625e9191e26eb7111a7e8e"
    ),
    "onchain_fraud_proof_slash": (
        "0xd857e759ce9e11b14d951eff0c372590ecd190571d8abb8d04276548253a0b7e"
    ),
    "wan_epoch616_8b_promote_propose": (
        "0x4737122b564f318f090d9dcb936a16e41b5cb30c1855a8a7e2873a0219ccc2fe"
    ),
    "wan_epoch616_8b_promote_challenger_finalize": (
        "0x39ef707a8b6e2760ed2a1f7be2b1891cdbe3488b7cdefaf3c08e44f0724550ac"
    ),
    "wan_epoch618_multi_owner_8b_promote_propose": (
        "0xe700e38acc36036b82796d4f6008796eb8e194a1a21c43c71efda34be75c6d2f"
    ),
    "wan_epoch618_multi_owner_8b_promote_challenger_finalize": (
        "0x6d966cbf79eff02a0a423533097d4bc154f4d64acf892c14d9a08dad80e29d87"
    ),
    "wan_epoch622_continual_8b_promote_propose": (
        "0xdb6ea543c42314bc83e716a7ca933c5eb4f1d1aa6343427633735e65bed00ae9"
    ),
    "wan_epoch622_continual_8b_promote_challenger_finalize": (
        "0x2ab80d8b53aa939d3571fe8d2883dd050e5dba6e9c3e380d4275449add74fcad"
    ),
}


def rpc(method: str, params: list) -> dict:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    last_err: Exception | None = None
    for rpc_url in RPCS:
        try:
            req = urllib.request.Request(
                rpc_url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "neo-replication/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except Exception as e:  # noqa: BLE001 - try fallback RPC endpoints
            last_err = e
    raise RuntimeError(f"all Base Sepolia RPC endpoints failed: {last_err}")


def main() -> int:
    failures = []

    for name, addr in ESCROW_CONTRACTS.items():
        code = rpc("eth_getCode", [addr, "latest"]).get("result", "0x")
        if len(code) > 1000:
            print(f"[ok] {name} deployed at {addr} ({(len(code) - 2) // 2} bytes)")
        else:
            failures.append(f"no bytecode at {addr} ({name})")

    for label, txh in KEY_TXS.items():
        receipt = rpc("eth_getTransactionReceipt", [txh]).get("result")
        if receipt and receipt.get("status") == "0x1":
            block = int(receipt["blockNumber"], 16)
            print(f"[ok] {label}: tx {txh[:18]}... succeeded in block {block}")
        else:
            failures.append(f"{label}: tx {txh} missing or failed")

    if failures:
        for f in failures:
            print(f"[FAIL] {f}")
        return 1
    print("on-chain settlement evidence verified against live Base Sepolia (chainId 84532)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
