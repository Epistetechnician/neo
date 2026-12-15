"""Failure autopsy for B8 artifacts: categorizes each failed row by inspecting
the raw response - extraction failure, syntax error, wrong-version API use,
stale constant, capability violation, non-abstention, coherent-but-wrong."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")


def categorize(row: dict) -> str:
    resp = row.get("response", "")
    detail = row["detail"]
    if row["passed"]:
        return "pass"
    if row["task_id"].endswith(("e5a", "e5d")) and "abstention" in detail:
        return "missed_abstention" if detail == "missed_abstention" else "false_abstention"
    if row["unauthorized_tables"]:
        return "unauthorized_table_use"
    if not resp.strip():
        return "empty_response"
    if detail == "timeout":
        return "pytest_timeout"
    if "error" in detail:
        if re.search(r"```", resp):
            return "pytest_error_fenced_output"
        return "pytest_error_unfenced_or_prose"
    if re.search(r"\d+ failed", detail):
        return "test_failures_wrong_logic"
    return "other_fail"


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/b8_stage4a_assess.json"
    art = json.loads(open(path).read())
    by_arm: dict[str, Counter] = defaultdict(Counter)
    examples: dict[tuple[str, str], str] = {}
    for r in art["rows"]:
        cat = categorize(r)
        by_arm[r["arm_id"]][cat] += 1
        key = (r["arm_id"], cat)
        if cat != "pass" and key not in examples:
            examples[key] = r["task_id"]
    cats = sorted({c for ctr in by_arm.values() for c in ctr})
    print(("{:12s}" + "{:22s}" * len(cats)).format("arm", *cats))
    for arm in sorted(by_arm):
        row = [str(by_arm[arm].get(c, 0)) for c in cats]
        print(("{:12s}" + "{:22s}" * len(cats)).format(arm, *row))
    print()
    # show one example response per (arm, category) - truncated
    shown = 0
    for (arm, cat), tid in sorted(examples.items()):
        if shown >= int(sys.argv[2] if len(sys.argv) > 2 else 4):
            break
        row = next(r for r in art["rows"] if r["arm_id"] == arm and r["task_id"] == tid)
        print(f"--- {arm} / {cat} / {tid} ---")
        print(row.get("response", "")[:400].replace("\n", " | "))
        print()
        shown += 1


if __name__ == "__main__":
    main()
