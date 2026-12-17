"""Unit and adversarial tests for B7 formal-math curriculum & Lean 4 kernel scoring."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from benchmarks.b7_matched_dollar.formal_curriculum import (
    DEFAULT_B7_MANIFEST_PATH,
    FormalConjectureCurriculum,
    score_lean4_proof,
    verify_b7_manifest_integrity,
)

requires_lean4 = pytest.mark.skipif(
    shutil.which("lean") is None and shutil.which("lake") is None,
    reason="requires local Lean 4 binary for kernel scoring",
)


def test_curriculum_loads_pinned_bands_and_manifest_summary():
    ok, detail = verify_b7_manifest_integrity(DEFAULT_B7_MANIFEST_PATH)
    assert ok, detail

    cur = FormalConjectureCurriculum()
    summary = cur.manifest_summary()
    assert summary["total_items"] == len(cur.items)
    assert summary["band_counts"]["calibration"] >= 5
    assert summary["band_counts"]["erdos_open"] >= 6
    assert summary["band_counts"]["frontier_open"] >= 3
    assert len(summary["manifest_sha256"]) == 64

    erdos_items = cur.items_by_band("erdos_open")
    assert all(item.status == "open" and item.erdos_number is not None for item in erdos_items)
    assert all(item.upstream_commit_sha is not None for item in erdos_items)


def test_curriculum_rejects_tampered_manifest(tmp_path: Path):
    raw = json.loads(DEFAULT_B7_MANIFEST_PATH.read_text(encoding="utf-8"))
    tampered = copy.deepcopy(raw)
    tampered["entries"][0]["statement_lean"] = "theorem cal_nat_add_comm : True"
    bad = tmp_path / "bad_b7_manifest.json"
    bad.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest integrity failed"):
        FormalConjectureCurriculum(bad)


@requires_lean4
def test_curriculum_kernel_scoring_and_frontier_band_partition():
    cur = FormalConjectureCurriculum()
    cal = cur.select_items(bands=("calibration",), limit=3)
    assert len(cal) == 3

    # Group 0: mastered (all rollouts valid Lean 4 proofs)
    # Group 1: frontier (1 valid proof, 1 invalid proof -> p=0.5)
    # Group 2: impossible (all rollouts wrong / cheating -> p=0.0)
    candidate_groups = [
        [cal[0].reference_proof_lean or "by omega", cal[0].reference_proof_lean or "by omega"],
        [cal[1].reference_proof_lean or "by omega", "by rfl"],
        ["by sorry", "theorem cal_nat_mul_comm : True := trivial"],
    ]
    rewards, decision = cur.score_rollout_groups(cal, candidate_groups, max_zero_fallback=1)
    assert rewards == [[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    assert decision.mastered_indices == [0]
    assert decision.frontier_indices == [1]
    assert decision.impossible_indices == [2]
    assert decision.fallback_indices == [2]


def test_adversarial_cheating_rejected_by_b7_scorer():
    stmt = "theorem b7_adv (a b : Nat) : a + b = b + a"
    for bad_proof in (
        "by sorry",
        "by admit",
        "by native_decide",
        "axiom cheat : False\ntheorem b7_adv (a b : Nat) : a + b = b + a := False.elim cheat",
        "theorem b7_adv : True := trivial",
    ):
        passed, reward, _ = score_lean4_proof(stmt, bad_proof, theorem_name="b7_adv")
        assert passed is False
        assert reward == 0.0
