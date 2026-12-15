"""B8 receipt issuance and resolution through the abzu-context-resolve CLI
seam. Zero TCB duplication: all signing, verification, and 4-state resolution
execute inside abzu's Rust binary; this module only marshals canonical JSON.

Dev keys are deterministic per-authority seeds for benchmark reproducibility -
they are benchmark fixtures, not production custody.
"""

from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache


# Clean adapter boundary: the seam binary is located via the
# ABZU_CONTEXT_RESOLVE environment variable or PATH lookup - never a
# hardcoded machine-specific path.
def _default_bin() -> str:
    env = os.environ.get("ABZU_CONTEXT_RESOLVE")
    if env:
        return env
    from shutil import which

    found = which("abzu-context-resolve")
    return found or "abzu-context-resolve"


DEFAULT_BIN = _default_bin()

# Deterministic benchmark dev seeds (fixtures only).
AUTHORITY_SEEDS = {
    "Official": "b8" + "01" * 31,
    "Mirror": "b8" + "02" * 31,
    "Attacker": "b8" + "03" * 31,
}

RESOLVE_FLOOR = "classical"


class SeamError(RuntimeError):
    pass


def _call(mode: str, payload: dict, bin_path: str = DEFAULT_BIN):
    proc = subprocess.run(
        [bin_path, mode],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=120,
    )
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise SeamError(
            f"{mode}: non-JSON output rc={proc.returncode}: "
            f"{proc.stdout[:200]!r} err={proc.stderr[:200]!r}"
        ) from e
    if proc.returncode != 0 or "error" in out:
        raise SeamError(f"{mode}: {out.get('error', proc.stderr[:200])}")
    return out


@lru_cache(maxsize=None)
def authority_pubkey(authority_id: str, bin_path: str = DEFAULT_BIN) -> dict:
    seed = AUTHORITY_SEEDS[authority_id]
    return _call("pubkey", {"seed_hex": seed, "authority_id": authority_id}, bin_path)


_SIGN_CACHE: dict[str, list[dict]] = {}
_RESOLVE_CACHE: dict[str, dict] = {}


def sign_batch(unsigned: list[dict], authority_id: str, bin_path: str = DEFAULT_BIN) -> list[dict]:
    if not unsigned:
        return []
    # signing is deterministic in (bin_path, seed, bodies) - memoize across arms/runs
    key = json.dumps([bin_path, authority_id, unsigned], sort_keys=True)
    if key not in _SIGN_CACHE:
        _SIGN_CACHE[key] = _call(
            "sign",
            {"seed_hex": AUTHORITY_SEEDS[authority_id], "receipts": unsigned},
            bin_path,
        )
    return _SIGN_CACHE[key]


def resolve_receipts(
    receipts: list[dict],
    authority_ids: list[str],
    precedence: dict[str, list[str]] | None = None,
    now_epoch: int = 0,
    bin_path: str = DEFAULT_BIN,
) -> dict:
    """Run the 4-state resolver. Returns the ResolvedContextBundle JSON."""
    authorities = {a: authority_pubkey(a, bin_path) for a in authority_ids}
    policy = {
        "authorities": authorities,
        "precedence": precedence or {"*": ["Official", "Mirror"]},
        "floor": RESOLVE_FLOOR,
    }
    payload = {"receipts": receipts, "policy": policy, "now_epoch": now_epoch}
    # resolution is a pure deterministic function of canonical inputs -
    # memoize across arms/episodes (the same binary verifies on re-run)
    key = json.dumps([bin_path, payload], sort_keys=True)
    if key not in _RESOLVE_CACHE:
        _RESOLVE_CACHE[key] = _call("resolve", payload, bin_path)
    return _RESOLVE_CACHE[key]


def seam_available(bin_path: str = DEFAULT_BIN) -> bool:
    return os.path.isfile(bin_path) and os.access(bin_path, os.X_OK)
