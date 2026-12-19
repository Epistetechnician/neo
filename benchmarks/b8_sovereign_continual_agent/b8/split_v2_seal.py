"""Canonical split_v2_pccl seal digests, shared by the sealer script and the
PCCL E1 Modal runner.

Single source of truth for the episode canonicalization so the in-container
runtime can recompute the exact committed SPLIT_V2_PCCL_COMBINED digest
fail-closed before any pre-registered confirmation work touches the sealed
split. `seal_split_v2_pccl.py` (benchmark dir, outside the package) is a thin
CLI wrapper over this module; both MUST reproduce SEALED_SPLIT_V2_PCCL.sha256
byte-for-byte.
"""

from __future__ import annotations

import hashlib
import json

from b8.episodes import family_episodes
from b8.families import canonical_family_json, family_digest
from b8.families_v2 import SPLIT_V2_ID, SPLIT_V2_MASTER_SEED, split_v2_pccl_families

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


def split_v2_pccl_combined_sha256() -> str:
    """Recompute the committed SPLIT_V2_PCCL_COMBINED digest from live family
    construction. Used fail-closed by the E1 runner in confirm mode."""
    for line in seal_lines():
        if line.endswith("  SPLIT_V2_PCCL_COMBINED"):
            return line.split()[0]
    raise RuntimeError("seal_lines missing SPLIT_V2_PCCL_COMBINED trailer")
