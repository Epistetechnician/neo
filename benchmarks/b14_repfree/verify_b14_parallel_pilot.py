"""Pure-stdlib offline verifier for B14 matched-FLOP parallel pilot receipt."""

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
    for a in ("PRE", "S_repfree", "P_repfree_avg", "P_repfree_kl"):
        for sp in ("math", "gsm"):
            sec = arms[a][sp]
            if abs(sum(sec["hits"]) / len(sec["hits"]) - sec["acc"]) > 1e-4:
                raise AssertionError(f"{a}.{sp} acc mismatch")
            if abs(sum(sec["reps"]) / len(sec["reps"]) - sec["rep_loop_rate"]) > 1e-4:
                raise AssertionError(f"{a}.{sp} rep_loop_rate mismatch")
    for pk, aa, ab in [
        ("pkl_vs_srf", "P_repfree_kl", "S_repfree"),
        ("pkl_vs_pavg", "P_repfree_kl", "P_repfree_avg"),
    ]:
        for mk, sp, fk in [
            ("math_acc", "math", "hits"),
            ("math_rep", "math", "reps"),
            ("gsm_acc", "gsm", "hits"),
            ("gsm_rep", "gsm", "reps"),
        ]:
            st = d["paired_stats"][pk][mk]
            p_re = _mcnemar_p(arms[aa][sp][fk], arms[ab][sp][fk])
            if abs(p_re - st["mcnemar_p"]) > max(1e-6, 1e-3 * p_re):
                raise AssertionError(f"{pk}.{mk} mcnemar_p mismatch")
    s_info = arms["S_repfree"]["train"]
    w_infos = arms["P_repfree_kl"]["workers"]
    pk_m, pk_g = arms["P_repfree_kl"]["math"], arms["P_repfree_kl"]["gsm"]
    pa_m, s_m, pre_g = arms["P_repfree_avg"]["math"], arms["S_repfree"]["math"], arms["PRE"]["gsm"]
    recomp = {
        "KG_PP_MATCHED_ROLLOUTS": bool(
            s_info["n_rollouts"] == sum(w["n_rollouts"] for w in w_infos)
        ),
        "KG_PP_NO_COLLAPSE": bool(pk_m["rep_loop_rate"] <= 0.15),
        "KG_PP_BEATS_S_REPFREE_MATH": bool(pk_m["acc"] >= s_m["acc"] + 0.015),
        "KG_PP_KL_BEATS_AVG_MERGE": bool(pk_m["acc"] > pa_m["acc"]),
        "KG_PP_NO_GSM_REGRESSION": bool(pk_g["acc"] >= pre_g["acc"] - 0.02),
    }
    if recomp != d["gates"]:
        raise AssertionError(f"gates mismatch: {recomp} != {d['gates']}")
    if bool(all(recomp.values())) != bool(d["all_gates_passed"]):
        raise AssertionError("all_gates_passed mismatch")
    return {"ok": True, "sha256": calc, "gates": recomp, "all_gates_passed": all(recomp.values())}


if __name__ == "__main__":
    p = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).parent / "results" / "b14_parallel_pilot_receipt.json"
    )
    print(json.dumps(verify(p), indent=2))
