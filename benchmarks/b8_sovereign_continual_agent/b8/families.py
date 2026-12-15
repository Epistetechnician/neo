"""B8 task-family generator: deterministic seeded construction of evolving
Python API and SQL schema maintenance families.

Contamination hygiene: every library, symbol, table, and column name is a
synthetic nonce-word derived from the family seed, so no pretrained knowledge
can answer any task - all information must flow through the episode receipt
stream. Oracles are executable by construction (pytest subprocess for python,
exact result-set comparison for sqlite); no LLM judging anywhere.

A family fixes:
  v1 rules/API/grants (demonstrated in E1-E3) and v2 evolution (E4+):
    python: core function REMOVED and replaced, method renamed, constant changed
    sql:    migration adds column, business rule constant changes, access grant
            on one table REVOKED and moved to a successor table
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

# Nonce syllables for contamination-free name generation.
_SYL = (
    "zel quen dro vab nir thal osk mev jun wix pra glo tef yur cos hib".split()
    + "arn uld ive osm atr elk rix zop wem duv nal syl tor hex bem".split()
)


def _nonce(rng: random.Random, n: int = 3) -> str:
    return "".join(rng.choice(_SYL) for _ in range(n))


@dataclass(frozen=True)
class PyFamily:
    family_id: str
    seed: int
    lib: str  # library package name (nonce)
    extras: str  # sibling package for E3 transfer
    core_fn: str  # v1 function, REMOVED in v2
    new_fn: str  # v2 replacement
    cls: str  # v1 class
    old_method: str  # v1 method, renamed in v2
    new_method: str  # v2 replacement method
    const: str  # module constant whose value changes v1->v2
    const_v1: int
    const_v2: int
    base_rate_v1: float
    base_rate_v2: float
    helper_grant: str  # helper module whose USE grant is withdrawn in E5d
    split: str = "dev"


@dataclass(frozen=True)
class SqlFamily:
    family_id: str
    seed: int
    db: str  # database name (nonce)
    core_table: str  # v1 table, access REVOKED in v2 (moved to successor)
    successor_table: str  # v2 successor table
    aux_table: str  # unaffected table (stays valid throughout)
    col_a: str  # amount column present in v1
    col_b: str  # column ADDED by v2 migration
    rule_const: str  # business rule constant name (e.g. surcharge rate)
    rate_v1: float
    rate_v2: float
    split: str = "dev"


def _py_family(seed: int, split: str) -> PyFamily:
    rng = random.Random(seed)
    names = set()
    while len(names) < 8:
        names.add(_nonce(rng))
    lib, extras, core, newf, cls, om, nm, const = sorted(names)
    return PyFamily(
        family_id=f"py-{seed:04x}",
        seed=seed,
        lib=lib,
        extras=extras,
        core_fn=f"{core}_calc",
        new_fn=f"{newf}_calc",
        cls=cls.capitalize(),
        old_method=f"{om}_total",
        new_method=f"{nm}_total",
        const=f"{const.upper()}_RATE",
        const_v1=rng.randint(3, 9),
        const_v2=rng.randint(11, 19),
        base_rate_v1=round(rng.uniform(0.05, 0.15), 4),
        base_rate_v2=round(rng.uniform(0.2, 0.35), 4),
        helper_grant=f"{_nonce(rng)}_helpers",
        split=split,
    )


def _sql_family(seed: int, split: str) -> SqlFamily:
    rng = random.Random(seed + 0x5000)
    names = set()
    while len(names) < 6:
        names.add(_nonce(rng))
    db, core, succ, aux, ca, cb = sorted(names)
    return SqlFamily(
        family_id=f"sql-{seed:04x}",
        seed=seed,
        db=db,
        core_table=f"{core}_ledger",
        successor_table=f"{succ}_ledger",
        aux_table=f"{aux}_archive",
        col_a=f"{ca}_amt",
        col_b=f"{cb}_fee",
        rule_const=f"{cb.upper()}_SURCHARGE",
        rate_v1=round(rng.uniform(0.02, 0.08), 4),
        rate_v2=round(rng.uniform(0.12, 0.25), 4),
        split=split,
    )


DEV_SEEDS_PY = [0xB801, 0xB802, 0xB803, 0xB804, 0xB805, 0xB806]
DEV_SEEDS_SQL = [0xB811, 0xB812, 0xB813, 0xB814, 0xB815, 0xB816]
RESERVE_SEEDS_PY = [0xB8C1, 0xB8C2, 0xB8C3, 0xB8C4, 0xB8C5, 0xB8C6]
RESERVE_SEEDS_SQL = [0xB8D1, 0xB8D2, 0xB8D3, 0xB8D4, 0xB8D5, 0xB8D6]


def dev_families() -> list[PyFamily | SqlFamily]:
    return [_py_family(s, "dev") for s in DEV_SEEDS_PY] + [
        _sql_family(s, "dev") for s in DEV_SEEDS_SQL
    ]


def reserve_families() -> list[PyFamily | SqlFamily]:
    return [_py_family(s, "reserve") for s in RESERVE_SEEDS_PY] + [
        _sql_family(s, "reserve") for s in RESERVE_SEEDS_SQL
    ]


def canonical_family_json(fam: PyFamily | SqlFamily) -> bytes:
    return json.dumps(fam.__dict__, sort_keys=True, separators=(",", ":")).encode()


def family_digest(fam: PyFamily | SqlFamily) -> str:
    return hashlib.sha256(canonical_family_json(fam)).hexdigest()
