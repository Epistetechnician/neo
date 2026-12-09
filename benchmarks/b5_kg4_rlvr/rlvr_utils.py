"""Pure-Python verifiable-reward parser and Dr. GRPO advantage math for KG-4 RLVR."""

from __future__ import annotations

import math
import re


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace("$", "").replace(",", "").strip()
    try:
        val = float(cleaned)
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return cleaned


def extract_gsm8k_gold(answer_text: str) -> str:
    """Extract canonical numeric ground-truth answer after `####` in GSM8K."""
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer_text)
    if not m:
        raise ValueError(f"Missing #### gold answer in: {answer_text[:80]}")
    return _normalize_number(m.group(1))


def extract_verifiable_answer(completion: str) -> str | None:
    """Deterministic verifiable numeric answer parser for RLVR rollouts."""
    m_hash = re.findall(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)", completion)
    if m_hash:
        return _normalize_number(m_hash[-1])
    m_box = re.findall(r"\\boxed\{\s*([-+]?\$?[\d,]+(?:\.\d+)?)\s*\}", completion)
    if m_box:
        return _normalize_number(m_box[-1])
    m_final = re.findall(
        r"(?:final answer|answer)\s*(?:is|:)\s*([-+]?\$?[\d,]+(?:\.\d+)?)",
        completion,
        flags=re.IGNORECASE,
    )
    if m_final:
        return _normalize_number(m_final[-1])
    return None


def compute_dr_grpo_advantages(rewards: list[float]) -> list[float]:
    """Dr. GRPO unbiased group-relative advantage: A_i = r_i - mean(r) (no std division)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    return [r - mean_r for r in rewards]


def _format_gsm8k_prompt(question: str) -> str:
    return (
        "Solve the math problem step by step. "
        "Put your final numeric answer on the last line as `#### <number>`.\n\n"
        f"Problem: {question.strip()}\n"
        "Solution:"
    )


def load_gsm8k_problems() -> list[dict]:
    """GSM8K train-split items with verifiable gold answers (shared-objective WAN sharding:
    workers take disjoint slices [offset:offset+160])."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    return [
        {
            "id": f"train_{i}",
            "prompt": _format_gsm8k_prompt(ds[i]["question"]),
            "gold": extract_gsm8k_gold(ds[i]["answer"]),
            "gold_solution": ds[i]["answer"].strip(),
        }
        for i in range(len(ds))
    ]


def load_gsm8k_eval(offset: int, n: int) -> list[dict]:
    """GSM8K test-split items for sealed holdout / untouched reserve evaluation."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [
        {
            "id": f"test_{offset + i}",
            "prompt": _format_gsm8k_prompt(ds[offset + i]["question"]),
            "gold": extract_gsm8k_gold(ds[offset + i]["answer"]),
        }
        for i in range(n)
    ]
