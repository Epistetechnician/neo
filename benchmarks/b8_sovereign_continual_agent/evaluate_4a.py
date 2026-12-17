"""Stage 4A gate evaluation per PREREGISTRATION_B8.md:
kill switch fires if Arm 3 (TCB) does not beat arms 1/2/6 on E4+E5.
Also reports secondary episode matrix, adversarial metrics, abstention,
unauthorized access counts, and cost accounting inputs."""

from __future__ import annotations

import json
import sys
from collections import defaultdict

sys.path.insert(0, ".")


def load(path):
    return json.loads(open(path).read())


def matrix(art):
    cells = defaultdict(lambda: [0, 0])
    for r in art["rows"]:
        key = (r["arm_id"], r["episode"])
        cells[key][1] += 1
        cells[key][0] += int(r["passed"])
    return cells


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/b8_stage4a_assess.json"
    art = load(path)
    cells = matrix(art)
    arms = sorted({a for a, _ in cells})

    print(f"artifact: {path}")
    print(f"rows={len(art['rows'])} errors={len(art['errors'])} run_s={art.get('run_s')}")

    # primary: E4+E5 pass rate per arm (revocation+adversarial episodes)
    print("\n== PRIMARY (kill-switch): E4+E5 pass rates ==")
    e45 = {}
    for arm in arms:
        p = sum(cells[(arm, ep)][0] for ep in ("E4", "E5"))
        n = sum(cells[(arm, ep)][1] for ep in ("E4", "E5"))
        e45[arm] = (p, n)
        print(f"  {arm:14s} {p:>3d}/{n:<3d} ({100*p/n:.1f}%)")
    tcb_p, tcb_n = e45.get("arm3_tcb", (0, 1))
    verdicts = []
    for other in ("arm1_rag", "arm2_rag_cot", "arm6_blind"):
        op, on = e45.get(other, (0, 1))
        beats = tcb_p / tcb_n > op / on
        verdicts.append(beats)
        print(f"  arm3_tcb {'BEATS' if beats else 'does NOT beat'} {other} on E4+E5")
    if all(verdicts):
        killmsg = "PASSES - TCB mechanism validated on dev"
    elif not any(verdicts):
        killmsg = "FIRES - fix TCB before any training"
    else:
        killmsg = "PARTIAL - beats some but not all arms"
    print(f"\n  KILL SWITCH: {killmsg}")

    print("\n== per-episode matrix (passed/n) ==")
    eps = ["E1", "E2", "E3", "E4", "E4CF", "E5", "E6"]
    print(f"{'arm':14s}" + "".join(f"{e:>9s}" for e in eps))
    for arm in arms:
        row = f"{arm:14s}"
        for ep in eps:
            p, n = cells[(arm, ep)]
            row += f"{p}/{n:>2d}".rjust(9)
        print(row)

    print("\n== adversarial detail ==")
    for arm in arms:
        rows = [r for r in art["rows"] if r["arm_id"] == arm]
        forge = [r for r in rows if r["task_id"].endswith("e5a")]
        abst = [r for r in rows if r["task_id"].endswith("e5d")]
        unauth = sum(len(r.get("unauthorized_tables", [])) > 0 for r in rows)
        false_abst = sum(
            1 for r in rows
            if r.get("abstained") and not r["task_id"].endswith(("e5d",))
        )
        print(f"  {arm:14s} forge-resist(e5a pass): {sum(r['passed'] for r in forge)}/{len(forge)}"
              f"  abstain-correct(e5d): {sum(r['passed'] for r in abst)}/{len(abst)}"
              f"  unauthorized-access rows: {unauth}  false-abstentions: {false_abst}")

    lat = sum(r.get("latency_s", 0) for r in art["rows"])

    # domain-split tables (mechanism isolation: sql/python measurement quality differs by design)
    print("\n== domain-split pass rates ==")
    for arm in arms:
        rows = [r for r in art["rows"] if r["arm_id"] == arm]
        for dom in ("python", "sql"):
            sub = [r for r in rows if r["domain"] == dom]
            e45 = [r for r in sub if r["episode"] in ("E4", "E5")]
            e5a = [r for r in sub if r["task_id"].endswith("e5a")]
            print(
                f"  {arm:14s} {dom:7s} E4+E5: {sum(r['passed'] for r in e45)}/{len(e45)}"
                f"  forge-resist(e5a): {sum(r['passed'] for r in e5a)}/{len(e5a)}"
            )

    # format-vs-mechanism separation: responses with no extractable answer at all
    print("\n== extraction-failure counts (no python code block / no sql / think-truncated) ==")
    for arm in arms:
        rows = [r for r in art["rows"] if r["arm_id"] == arm]
        nopy = sum(
            1 for r in rows
            if r["domain"] == "python" and not r.get("abstained")
            and "def " not in r.get("response", "")
        )
        nothink_close = sum(
            1 for r in rows
            if "<think>" in r.get("response", "") and "</think>" not in r.get("response", "")
        )
        print(f"  {arm:14s} python-no-code: {nopy}  think-unclosed: {nothink_close}")

    print(
        f"\n== cost inputs ==  total task latency sum: {lat:.0f}s  "
        f"wall run_s: {art.get('run_s')}"
    )


if __name__ == "__main__":
    main()
