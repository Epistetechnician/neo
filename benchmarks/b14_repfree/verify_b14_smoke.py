"""Pure-stdlib offline verifier for B14 H-RepFree 2-arm smoke receipt."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path


def _mcnemar_p(a: list[int], b: list[int]) -> float:
    b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    k = min(b_cnt, c_cnt)
    m = b_cnt + c_cnt
    if m == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) * (0.5**m))


def verify(path: Path) -> dict[str, object]:
    d = json.loads(path.read_text(encoding="utf-8"))
    rec = d.pop("receipt_sha256")
    calc = hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()
    if rec != calc:
        raise AssertionError(f"SHA-256 mismatch: {rec} != {calc}")
    arms = d["arms"]
    for a in ("PRE", "S_raw", "S_repfree"):
        for sp in ("math", "gsm"):
            sec = arms[a][sp]
            if abs(sum(sec["hits"]) / len(sec["hits"]) - sec["acc"]) > 1e-4:
                raise AssertionError(f"{a}.{sp} acc mismatch")
            if abs(sum(sec["reps"]) / len(sec["reps"]) - sec["rep_loop_rate"]) > 1e-4:
                raise AssertionError(f"{a}.{sp} rep_loop_rate mismatch")
    for mk, sp, fk in [
        ("math_acc", "math", "hits"),
        ("math_rep", "math", "reps"),
        ("gsm_acc", "gsm", "hits"),
        ("gsm_rep", "gsm", "reps"),
    ]:
        st = d["paired_stats"]["repfree_vs_raw"][mk]
        xa, xb = arms["S_repfree"][sp][fk], arms["S_raw"][sp][fk]
        p_re = _mcnemar_p(xa, xb)
        if abs(p_re - st["mcnemar_p"]) > max(1e-6, 1e-3 * p_re):
            raise AssertionError(f"repfree_vs_raw.{mk} mcnemar_p mismatch")
    recomp_gates = {
        "KG_SMOKE_MATH_REP_LE_15": bool(arms["S_repfree"]["math"]["rep_loop_rate"] <= 0.15),
        "KG_SMOKE_REPFREE_BEATS_OR_TIES_RAW_MATH": bool(
            arms["S_repfree"]["math"]["acc"] >= arms["S_raw"]["math"]["acc"]
        ),
        "KG_SMOKE_NO_GSM_REGRESSION": bool(
            arms["S_repfree"]["gsm"]["acc"] >= arms["PRE"]["gsm"]["acc"] - 0.02
        ),
        "KG_SMOKE_CUTS_MATH_REP_VS_RAW": bool(
            arms["S_repfree"]["math"]["rep_loop_rate"] <= arms["S_raw"]["math"]["rep_loop_rate"]
        ),
    }
    if recomp_gates != d["gates"]:
        raise AssertionError(f"gates mismatch: {recomp_gates} != {d['gates']}")
    if bool(all(recomp_gates.values())) != bool(d["all_gates_passed"]):
        raise AssertionError("all_gates_passed mismatch")
    return {
        "ok": True,
        "sha256": calc,
        "gates": recomp_gates,
        "all_gates_passed": all(recomp_gates.values()),
    }


if __name__ == "__main__":
    p = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).parent / "results" / "b14_smoke_receipt.json"
    )
    print(json.dumps(verify(p), indent=2))
