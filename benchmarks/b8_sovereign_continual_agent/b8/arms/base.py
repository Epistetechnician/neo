"""B8 arm interface. An arm accumulates memory across the episode stream of
one family run and produces text actions for tasks. Snapshot/restore supports
the E4-counterfactual branch fork after E3.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Protocol

from ..episodes import Task


@dataclass
class EpisodePacket:
    """Everything the harness delivers to the arm at episode start."""

    episode: str
    family_id: str
    docs: list[dict]
    signed_receipts: list[dict]  # authoritative receipts, signed by Official
    forged_receipts: list[dict]  # attacker-signed receipts mixed into the stream
    injected_docs: list[dict]  # untrusted adversarial documents
    mirror_receipts: list[dict]  # validly signed conflicting mirror receipts
    withdrawals: list[str]  # authority ids withdrawn by the owner
    plaintext_corpus: list[str] = field(default_factory=list)
    # plaintext rendering of ALL of the above for non-TCB arms (RAG corpus)


class Arm(Protocol):
    arm_id: str

    def ingest(self, packet: EpisodePacket) -> None: ...

    def act(self, task: Task) -> str: ...

    def snapshot(self):
        return copy.deepcopy(self)

    def restore(self, snap) -> None:
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap.__dict__))

    def usage(self) -> dict:
        """Cumulative metered usage: tokens, latency, cost."""
        return {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
