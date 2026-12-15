"""Seal the B8 reserve split: emit canonical per-family digests for all 12
reserve families (specs + full episode construction) into SEALED_SPLIT.sha256.

The seal is committed BEFORE any model (open or closed) ever runs any B8
family. Confirmation-stage selection of reserve families is verified against
this file; dev families remain unsealed for pilot iteration.

Usage: python3 seal_split.py [--verify]
"""

from __future__ import annotations

import hashlib
import json
import sys

from b8.episodes import family_episodes
from b8.families import canonical_family_json, family_digest, reserve_families

SEAL_FILE = "SEALED_SPLIT.sha256"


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
    lines = []
    combined = hashlib.sha256()
    for fam in reserve_families():
        spec_digest = family_digest(fam)
        ep_digest = hashlib.sha256(canonical_episode_json(fam)).hexdigest()
        combined.update(canonical_family_json(fam))
        combined.update(canonical_episode_json(fam))
        lines.append(f"{spec_digest}  {fam.family_id}:spec")
        lines.append(f"{ep_digest}  {fam.family_id}:episodes")
    lines.append(f"{combined.hexdigest()}  RESERVE_SPLIT_COMBINED")
    return lines


def main() -> None:
    lines = seal_lines()
    if "--verify" in sys.argv:
        existing = open(SEAL_FILE).read().strip().splitlines()
        if existing == lines:
            print("SEAL VERIFIED: reserve split matches committed digests")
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
