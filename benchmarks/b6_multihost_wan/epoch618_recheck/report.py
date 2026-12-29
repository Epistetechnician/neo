"""Recompute the epoch 618 recheck tables from the saved answers."""

import collections
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "b5_kg4_rlvr"))
from rlvr_utils import extract_verifiable_answer  # noqa: E402

NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
NEW_PROBLEM = r"\n\s*(?:Problem:|Solve the math problem)"


def rows(name: str) -> list[dict]:
    with gzip.open(HERE / name, "rt") as lines:
        return [json.loads(line) for line in lines]


def marked(text: str, gold: str) -> bool:
    return extract_verifiable_answer(text) == gold


def any_number(text: str, gold: str) -> bool:
    if extract_verifiable_answer(text) is not None:
        return marked(text, gold)
    found = re.findall(NUMBER, text)
    return bool(found) and marked(f"#### {found[-1]}", gold)


TESTS = {
    "marked answer, 192 tokens": lambda r: marked(r["short"], r["gold"]),
    "any number, 512 tokens, cut": lambda r: any_number(
        re.split(NEW_PROBLEM, r["text"])[0], r["gold"]
    ),
    "any number, 512 tokens, whole": lambda r: any_number(r["text"], r["gold"]),
}


def summary() -> dict:
    by_arm = collections.defaultdict(dict)
    for row in rows("answers.jsonl.gz"):
        by_arm[row["arm"]][row["i"]] = row
    out = {}
    for test, correct in TESTS.items():
        score = {
            arm: np.array([correct(got[i]) for i in sorted(got)], dtype=float)
            for arm, got in by_arm.items()
        }
        out[test] = {"base": score["base"].mean()}
        for arm in ("tuned", "saved"):
            diff = score[arm] - score["base"]
            ci95 = 1.96 * diff.std(ddof=1) / len(diff) ** 0.5
            out[test][arm] = (score[arm].mean(), diff.mean(), ci95)
    return out


def replays() -> dict:
    out = {}
    for name in ("replay_old", "replay"):
        hits = collections.defaultdict(list)
        for row in rows(f"{name}.jsonl.gz"):
            hits[row["side"], row["arm"]].append(marked(row["text"], row["gold"]))
        out[name] = {key: float(np.mean(value)) for key, value in hits.items()}
    return out


if __name__ == "__main__":
    for test, score in summary().items():
        print(f"{test}: base {score['base']:.1%}")
        for arm in ("tuned", "saved"):
            mean, diff, ci95 = score[arm]
            print(f"  {arm} {mean:.1%} ({100 * diff:+.1f} +/- {100 * ci95:.1f} points)")
    for name, score in replays().items():
        for (side, arm), mean in score.items():
            print(f"{name} {side} {arm}: {mean:.1%}")
