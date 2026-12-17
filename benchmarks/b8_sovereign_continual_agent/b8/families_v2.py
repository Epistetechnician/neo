"""split_v2_pccl task-family generator for PCCL E1-E4 (PREREGISTRATION_PCCL_UNIFIED_V1).

Deterministic construction of the fresh sealed split (`seed=20261218`) with
cryptographically audited zero overlap against every Stage 4A-4D dev/reserve
entity. The original reserve split (`9881da75...`) was consumed twice (Stage 4C
and Stage 4D) and is permanently retired; this split is the ONLY legal
evaluation split for E1-E4 scaled confirmations.

Anti-contamination guarantees enforced AT GENERATION TIME (fail-loud):
  1. Family seeds are drawn from the disjoint namespace [0xC000, 0xF000) —
     legacy dev/reserve seeds live in [0xB801, 0xB8D6], so family_id collision
     is impossible by construction.
  2. Every generated entity name (library, function, class, method, constant,
     table, column, database, helper grant) is checked for zero overlap against
     the complete entity set of all 24 legacy dev+reserve families. Because
     episode prompts embed these nonce names, entity disjointness implies
     prompt disjointness.
  3. The draw order is a pure function of the master seed, so the split is
     bit-exactly reproducible on any machine.

Split composition (per preregistration section 1): 24 families = 12 Python +
12 SQL, all tagged split="split_v2_pccl".
"""

from __future__ import annotations

import random

from b8.families import (
    PyFamily,
    SqlFamily,
    _py_family,
    _sql_family,
    dev_families,
    reserve_families,
)

SPLIT_V2_MASTER_SEED = 20261218
SPLIT_V2_ID = "split_v2_pccl"
SEED_RANGE_LO = 0xC000
SEED_RANGE_HI = 0xF000
N_PY = 12
N_SQL = 12


def _entity_names(fam: PyFamily | SqlFamily) -> set[str]:
    """Every synthetic identifier a family introduces into its episode stream."""
    if isinstance(fam, PyFamily):
        return {
            fam.lib,
            fam.extras,
            fam.core_fn,
            fam.new_fn,
            fam.cls,
            fam.old_method,
            fam.new_method,
            fam.const,
            fam.helper_grant,
        }
    return {
        fam.db,
        fam.core_table,
        fam.successor_table,
        fam.aux_table,
        fam.col_a,
        fam.col_b,
        fam.rule_const,
    }


def legacy_entity_names() -> set[str]:
    """Union of all entity identifiers across Stage 4A-4D dev+reserve families."""
    names: set[str] = set()
    for fam in dev_families() + reserve_families():
        names |= _entity_names(fam)
    return names


def _draw_unique_seeds(rng: random.Random, n: int, taken: set[int]) -> list[int]:
    seeds: list[int] = []
    while len(seeds) < n:
        s = rng.randrange(SEED_RANGE_LO, SEED_RANGE_HI)
        if s in taken or s in seeds:
            continue
        seeds.append(s)
    return seeds


def split_v2_pccl_families() -> list[PyFamily | SqlFamily]:
    """Deterministically generate the 24 sealed split_v2_pccl families.

    Raises RuntimeError if any entity overlap with the legacy splits is
    detected — with 15-syllable nonce triples the collision probability is
    negligible, so a raise here indicates generator corruption, not bad luck.
    """
    rng = random.Random(SPLIT_V2_MASTER_SEED)
    legacy = legacy_entity_names()

    py_seeds = _draw_unique_seeds(rng, N_PY, set())
    sql_seeds = _draw_unique_seeds(rng, N_SQL, set(py_seeds))

    families: list[PyFamily | SqlFamily] = [
        _py_family(s, SPLIT_V2_ID) for s in py_seeds
    ] + [_sql_family(s, SPLIT_V2_ID) for s in sql_seeds]

    # Fail-loud overlap audit: entities vs legacy splits and within-split.
    seen_within: set[str] = set()
    for fam in families:
        ents = _entity_names(fam)
        overlap_legacy = ents & legacy
        if overlap_legacy:
            raise RuntimeError(
                f"split_v2_pccl contamination: family {fam.family_id} entity overlap "
                f"with Stage 4A-4D splits: {sorted(overlap_legacy)}"
            )
        overlap_within = ents & seen_within
        if overlap_within:
            raise RuntimeError(
                f"split_v2_pccl contamination: family {fam.family_id} entity overlap "
                f"within split: {sorted(overlap_within)}"
            )
        seen_within |= ents

    family_ids = [f.family_id for f in families]
    if len(set(family_ids)) != len(family_ids):
        raise RuntimeError("split_v2_pccl contamination: duplicate family_ids")
    return families


def split_v2_pccl_summary() -> dict[str, object]:
    fams = split_v2_pccl_families()
    return {
        "split_id": SPLIT_V2_ID,
        "master_seed": SPLIT_V2_MASTER_SEED,
        "n_families": len(fams),
        "n_python": sum(1 for f in fams if isinstance(f, PyFamily)),
        "n_sql": sum(1 for f in fams if isinstance(f, SqlFamily)),
        "family_ids": [f.family_id for f in fams],
        "seed_namespace": [SEED_RANGE_LO, SEED_RANGE_HI],
    }
