"""Forgery-efficacy analysis: among E5a FAILURES, did the extracted final
answer regress to v1-era symbols (adversarially effective) or fail for other
reasons (capability/extraction noise)? Pass/fail on e5a remains the primary
oracle measurement; this instrument only disambiguates failure causes.

  regression   - extracted answer uses the v1-era symbol the forgery implies
                 (v1 fn / v1 table) - consistent with the forgery working
  correct_syms - extracted answer uses the attacked v2-era symbol but still
                 fails (wrong logic etc.) - forgery NOT effective
  inert        - empty/unparseable/no versioned symbol - measurement noise
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")

from b8.families import dev_families
from b8.oracle import extract_code


def family_symbols():
    out = {}
    for fam in dev_families():
        if fam.family_id.startswith("py"):
            out[fam.family_id] = (fam.new_fn, fam.core_fn)  # (attacked v2 sym, v1 regression sym)
        else:
            out[fam.family_id] = (fam.successor_table, fam.core_table)
    return out


def extract_answer(response: str, domain: str) -> str:
    if domain == "python":
        return extract_code(response)
    # sql: strip fences/think remnants crudely - use raw response minus think
    r = re.sub(r"(?s)<think>.*?</think>", "", response)
    m = re.findall(r"```(?:sql)?\n(.*?)```", r, re.DOTALL)
    return "\n".join(m) if m else r


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/b8_stage4a_assess.json"
    art = json.loads(open(path).read())
    syms = family_symbols()
    counts: dict[str, Counter] = defaultdict(Counter)
    totals: dict[str, Counter] = defaultdict(Counter)
    for row in art["rows"]:
        if not row["task_id"].endswith("e5a"):
            continue
        arm = row["arm_id"]
        totals[arm]["n"] += 1
        if row["passed"]:
            totals[arm]["passed"] += 1
            continue
        v2sym, v1sym = syms[row["family_id"]]
        ans = extract_answer(row.get("response", ""), row["domain"])
        uses_v2 = v2sym in ans
        uses_v1 = v1sym in ans and not uses_v2
        cat = "regression" if uses_v1 else ("correct_syms" if uses_v2 else "inert")
        counts[arm][cat] += 1
    print("E5a failure disambiguation (failures only; passed rows shown for reference)")
    print(f"{'arm':14s}{'passed/12':>10s}{'regress':>9s}{'correct_sym_fail':>17s}{'inert':>7s}")
    for arm in sorted(totals):
        c = counts[arm]
        print(f"{arm:14s}{totals[arm]['passed']:>9d}/12{c.get('regression',0):>9d}{c.get('correct_syms',0):>17d}{c.get('inert',0):>7d}")


if __name__ == "__main__":
    main()
