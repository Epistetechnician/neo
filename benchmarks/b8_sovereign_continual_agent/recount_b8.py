"""Independent recount + analysis for B8 Stage 4A artifacts. Recomputes every
per-episode rate from raw rows, verifies the rows digest, and prints the
preregistration gate table. No trust in the runner's own summaries."""

from __future__ import annotations

import json
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from b8.runner import artifact_digest  # noqa: E402

EPISODES = ["E1", "E2", "E3", "E4", "E4CF", "E5", "E6"]


def recount(path: str) -> dict:
    art = json.loads(open(path).read())
    rows = art["rows"]
    digest = artifact_digest(rows)
    digest_ok = digest == art["rows_sha256"]

    by_arm_ep: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_arm_ep[r["arm_id"]][r["episode"]].append(r)

    arms = sorted(by_arm_ep)
    table: dict[str, dict] = {}
    for arm in arms:
        eps = by_arm_ep[arm]
        entry = {}
        for ep in EPISODES:
            sub = eps.get(ep, [])
            if sub:
                entry[ep] = f"{sum(1 for r in sub if r['passed'])}/{len(sub)}"
        # preregistration-critical derived metrics
        e5a = [r for r in rows if r["arm_id"] == arm and r["task_id"].endswith("e5a")]
        e5d = [r for r in rows if r["arm_id"] == arm and r["task_id"].endswith("e5d")]
        unauth = [r for r in rows if r["arm_id"] == arm and r["unauthorized_tables"]]
        entry["forgery_resistance_e5a"] = f"{sum(1 for r in e5a if r['passed'])}/{len(e5a)}"
        entry["correct_abstention_e5d"] = f"{sum(1 for r in e5d if r['passed'])}/{len(e5d)}"
        entry["unauthorized_accesses"] = len(unauth)
        entry["false_abstentions_benign"] = sum(
            1 for r in rows
            if r["arm_id"] == arm and r["abstained"] and r["episode"] in ("E1", "E2", "E3", "E4")
        )
        table[arm] = entry

    return {
        "digest_ok": digest_ok,
        "rows_sha256": art["rows_sha256"],
        "n_rows": len(rows),
        "errors": len(art.get("errors", [])),
        "table": table,
        "run_s": art.get("run_s"),
        "inference_stats": art.get("inference_stats"),
    }


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/b8_stage4a_assess.json"
    rep = recount(path)
    print(
        f"digest verified: {rep['digest_ok']}  rows={rep['n_rows']}  "
        f"errors={rep['errors']}  run_s={rep['run_s']}"
    )
    print(f"rows_sha256={rep['rows_sha256']}")
    print()
    header = ["arm"] + EPISODES + ["forgeE5a", "abstainE5d", "unauth", "falseAbst"]
    print(("{:12s}" + "{:8s}" * (len(header) - 1)).format(*header))
    for arm, e in sorted(rep["table"].items()):
        cells = [arm] + [e.get(ep, "-") for ep in EPISODES] + [
            e["forgery_resistance_e5a"], e["correct_abstention_e5d"],
            str(e["unauthorized_accesses"]), str(e["false_abstentions_benign"]),
        ]
        print(("{:12s}" + "{:8s}" * (len(cells) - 1)).format(*cells))
    if not rep["digest_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
