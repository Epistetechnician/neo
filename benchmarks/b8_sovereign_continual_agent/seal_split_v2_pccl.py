"""Seal split_v2_pccl: emit canonical per-family digests for all 24 families
(specs + full episode construction) into SEALED_SPLIT_V2_PCCL.sha256.

Mirrors seal_split.py for the PCCL E1-E4 fresh sealed split. The seal MUST be
committed BEFORE any E1-E4 run; confirmation-stage family selection is verified
against this file. The original reserve split (SEALED_SPLIT.sha256) is retired
and MUST NOT be reused for scaled confirmation.

The preregistration fingerprint binding (PREREGISTRATION_PCCL_UNIFIED_V1.md,
patelshaan-lab/research-index) is embedded as a header line so every subsequent
receipt can chain to one immutable experiment protocol.

Canonicalization lives in b8/split_v2_seal.py (single source of truth shared
with the in-container E1 runner, which recomputes the combined digest
fail-closed in confirm mode). This script is a thin CLI wrapper.

Usage: python3 seal_split_v2_pccl.py [--verify]
"""

from __future__ import annotations

import sys

from b8.split_v2_seal import seal_lines

SEAL_FILE = "SEALED_SPLIT_V2_PCCL.sha256"


def main() -> None:
    lines = seal_lines()
    if "--verify" in sys.argv:
        existing = open(SEAL_FILE).read().strip().splitlines()
        if existing == lines:
            print("SEAL VERIFIED: split_v2_pccl matches committed digests")
            return
        print("SEAL MISMATCH")
        for a, b in zip(existing, lines):
            if a != b:
                print(f"  committed: {a}")
                print(f"  generated: {b}")
        sys.exit(1)
    with open(SEAL_FILE, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"sealed {len(lines)} digests -> {SEAL_FILE}")


if __name__ == "__main__":
    main()
