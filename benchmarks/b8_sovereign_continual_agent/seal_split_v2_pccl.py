"""Seal split_v2_pccl: emit canonical per-family digests for all 24 families
(specs + full episode construction) into SEALED_SPLIT_V2_PCCL.sha256.

Mirrors seal_split.py for the PCCL E1-E4 fresh sealed split. The seal MUST be
committed BEFORE any E1-E4 run; confirmation-stage family selection is verified
against this file. The original reserve split (SEALED_SPLIT.sha256) is retired
and MUST NOT be reused for scaled confirmation.

The preregistration fingerprint binding (PREREGISTRATION_PCCL_UNIFIED_V1.md,
patelshaan-lab/research-index) is embedded as a header line so every subsequent
receipt can chain to one immutable experiment protocol.

Usage: python3 seal_split_v2_pccl.py [--verify]
"""

from __future__ import annotations

import hashlib
import json
import sys

from b8.episodes import family_episodes
from b8.families import canonical_family_json, family_digest
from b8.families_v2 import SPLIT_V2_ID, SPLIT_V2_MASTER_SEED, split_v2_pccl_families

SEAL_FILE = "SEALED_SPLIT_V2_PCCL.sha256"

# SHA-256 of patelshaan-lab/research-index/PREREGISTRATION_PCCL_UNIFIED_V1.md
# as committed (post claim-hygiene rewording). Frozen 2026-12-17; any amendment
# requires a dated versioned preregistration committed prior to execution.
PREREGISTRATION_PCCL_UNIFIED_V1_SHA256 = (
    "2b0a3f958f86d843928fd1e1ed0553176deb12126e7af02cc9f28e941c166e6b"
)


def canonical_episode_json(fam) -> bytes:
    eps = family_episodes(fam)

    def norm(o):
        if isinstance(o, (list, tuple)):
            return [norm(x) for x in o]
        if isinstance(o, dict):
            return {k: norm(v) for k, v in sorted(o.items())}
        return o

    payload = []
    for e in eps:
        payload.append(
            {
                "episode": e.episode,
                "docs": norm(list(e.docs)),
                "receipts": norm(list(e.receipts)),
                "forged_receipts": norm(list(e.forged_receipts)),
                "injected_docs": norm(list(e.injected_docs)),
                "mirror_receipts": norm(list(e.mirror_receipts)),
                "withdrawals": list(e.withdrawals),
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "prompt": t.prompt,
                        "oracle_kind": t.oracle_kind,
                        "oracle_spec": norm(t.oracle_spec),
                        "capability_required": t.capability_required,
                    }
                    for t in e.tasks
                ],
                "timeline_version": e.timeline_version,
            }
        )
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def seal_lines() -> list[str]:
    lines = [
        f"{PREREGISTRATION_PCCL_UNIFIED_V1_SHA256}  PREREGISTRATION_PCCL_UNIFIED_V1",
        f"{hashlib.sha256(f'{SPLIT_V2_ID}:{SPLIT_V2_MASTER_SEED}'.encode()).hexdigest()}"
        f"  SPLIT_V2_PCCL_MASTER_SEED:{SPLIT_V2_MASTER_SEED}",
    ]
    combined = hashlib.sha256()
    for fam in split_v2_pccl_families():
        spec_digest = family_digest(fam)
        ep_digest = hashlib.sha256(canonical_episode_json(fam)).hexdigest()
        combined.update(canonical_family_json(fam))
        combined.update(canonical_episode_json(fam))
        lines.append(f"{spec_digest}  {fam.family_id}:spec")
        lines.append(f"{ep_digest}  {fam.family_id}:episodes")
    lines.append(f"{combined.hexdigest()}  SPLIT_V2_PCCL_COMBINED")
    return lines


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
