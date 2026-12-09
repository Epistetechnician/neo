"""Unit smoke tests for KG-4 verifiable-reward RLVR parser and Dr. GRPO advantage math."""

from __future__ import annotations

import pytest

from benchmarks.b5_kg4_rlvr.rlvr_utils import (
    compute_dr_grpo_advantages,
    extract_gsm8k_gold,
    extract_verifiable_answer,
)


def test_gsm8k_gold_and_verifiable_reward_parser() -> None:
    assert extract_gsm8k_gold("Step 1: 12 + 30 = 42.\n#### 42") == "42"
    assert extract_gsm8k_gold("Total is $1,250.\n#### 1,250") == "1250"
    assert extract_verifiable_answer("Therefore the answer is 42.\n#### 42") == "42"
    assert extract_verifiable_answer("So we obtain \\boxed{1,250}.") == "1250"
    assert extract_verifiable_answer("Final Answer: $3.50") == "3.5"
    assert extract_verifiable_answer("I am not sure.") is None


def test_dr_grpo_unbiased_advantages_zero_sum() -> None:
    advs = compute_dr_grpo_advantages([1.0, 0.0, 1.0, 0.0])
    assert advs == pytest.approx([0.5, -0.5, 0.5, -0.5])
    assert sum(advs) == pytest.approx(0.0)
    assert compute_dr_grpo_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
