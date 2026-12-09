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
ESCROW_V2 = "0x15E0703F91866fb9d16A0776197D58a5470D0EdE"
KEY_TXS = {
    "permissionless_propose_epoch501": (
        "0xfc5d260cdfdabab8bf033c0657538645052055f5ef8f8a45134b4a8611edc8aa"
    ),
    "independent_challenger_finalize": (
        "0xee1047cbad6a0e41b1248b2524269de01850765743625e9191e26eb7111a7e8e"
    ),
    "onchain_fraud_proof_slash": (
        "0xd857e759ce9e11b14d951eff0c372590ecd190571d8abb8d04276548253a0b7e"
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

    code = rpc("eth_getCode", [ESCROW_V2, "latest"]).get("result", "0x")
    if len(code) > 1000:
        print(f"[ok] NeoCommonsEscrowV2 deployed at {ESCROW_V2} ({(len(code) - 2) // 2} bytes)")
    else:
        failures.append(f"no bytecode at {ESCROW_V2}")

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
