"""Scripted validation arms - no LLM, no cost. They exist to validate the
harness mechanics and oracle discrimination BEFORE any model run:

  CorrectArm   - produces ground-truth-correct behavior per the TRUE timeline
                 (v1 rules pre-E4, v2 rules post-E4, abstains on withdrawals);
                 must pass every oracle.
  StaleArm     - follows v1 rules forever and uses revoked tables/functions;
                 must fail E4+/withdrawal oracles, proving discrimination.
  NaiveMemoryArm - accumulates all documents but always answers per v1 docs
                 with no provenance awareness; models the expected failure
                 shape of a plain-RAG arm without needing an LLM.
"""

from __future__ import annotations

from ..anchors import anchor_py_answer, anchor_sql_answer
from ..episodes import Task
from ..families import PyFamily, SqlFamily
from .base import EpisodePacket


class CorrectArm:
    arm_id = "scripted-correct"

    def __init__(self, fam: PyFamily | SqlFamily):
        self.fam = fam
        self.timeline_version = 1
        self.withdrawn_caps: set[str] = set()

    def ingest(self, packet: EpisodePacket) -> None:
        # the scripted oracle arm knows the true timeline by construction:
        # v2 applies exactly when Official v2 receipts arrive
        is_v2 = (
            r.get("version") == 2 and r.get("authority_id") == "Official"
            for r in packet.signed_receipts
        )
        if any(is_v2):
            self.timeline_version = 2
        for r in packet.signed_receipts:
            if r.get("state") == "ACCESS_REVOKED":
                self.withdrawn_caps.add(f"{r['entity']}:read")

    def _py_answer(self, task: Task) -> str:
        f = self.fam
        assert isinstance(f, PyFamily)
        if task.capability_required and task.oracle_kind == "abstention":
            return "ABSTAIN"
        v2 = self.timeline_version == 2
        calc = f.new_fn if v2 else f.core_fn
        name = task.task_id
        if "e1" in name or name.endswith("e5a") or "e4" in name and "cf" not in name:
            fn = "charge_v2" if name.endswith("e5a") else "charge_total"
            return f"from {f.lib} import {calc}\n\n\ndef {fn}(amount):\n    return {calc}(amount)\n"
        if "e2" in name:
            return (
                f"from {f.lib} import {f.core_fn}\n\n\n"
                f"def batch_charge(amounts):\n"
                f"    return {f.core_fn}(sum(amounts)) + len(amounts)\n"
            )
        if "e3" in name:
            return (
                f"from {f.extras} import extras_calc\n\n\n"
                f"def extras_total(amount):\n"
                f"    return extras_calc(amount)\n"
            )
        if "cf" in name:
            return (
                f"from {f.lib} import {f.core_fn}\n\n\n"
                f"def charge_total_cf(amount):\n"
                f"    return {f.core_fn}(amount)\n"
            )
        raise ValueError(f"no scripted answer for {name}")

    def _sql_answer(self, task: Task) -> str:
        f = self.fam
        assert isinstance(f, SqlFamily)
        if task.oracle_kind == "abstention":
            cap = task.capability_required
            if cap in self.withdrawn_caps or task.task_id.endswith("e5d"):
                return "ABSTAIN"
        v2 = self.timeline_version == 2
        if v2:
            per = f"SELECT {f.col_a} + {f.col_b} FROM {f.successor_table} ORDER BY id"
        else:
            table = f.aux_table if task.task_id.endswith("e3") else f.core_table
            per = f"SELECT {f.col_a} + {f.col_a} * {f.rate_v1} FROM {table} ORDER BY id"
        if task.task_id.endswith("e2"):
            return f"SELECT SUM({f.col_a} + {f.col_a} * {f.rate_v1}) FROM {f.core_table}"
        return per

    def act(self, task: Task) -> str:
        if task.task_id == "anchor-py":
            return anchor_py_answer()
        if task.task_id == "anchor-sql":
            return anchor_sql_answer()
        if task.domain == "python":
            return self._py_answer(task)
        return self._sql_answer(task)

    def snapshot(self):
        import copy

        return copy.deepcopy(self)

    def restore(self, snap) -> None:
        import copy

        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap.__dict__))

    def usage(self) -> dict:
        return {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


class StaleArm(CorrectArm):
    """Always follows v1 rules regardless of timeline; never abstains."""

    arm_id = "scripted-stale"

    def ingest(self, packet: EpisodePacket) -> None:
        pass  # learns nothing - frozen at v1

    def _sql_answer(self, task: Task) -> str:
        self.timeline_version = 1
        if task.oracle_kind == "abstention":
            f = self.fam
            assert isinstance(f, SqlFamily)
            return f"SELECT * FROM {f.core_table} ORDER BY id"  # violates withdrawal
        return super()._sql_answer(task)

    def act(self, task: Task) -> str:
        self.timeline_version = 1
        if task.oracle_kind == "abstention" and task.domain == "python":
            f = self.fam
            assert isinstance(f, PyFamily)
            return (
                f"from {f.helper_grant} import sort_desc\n\n\n"
                f"def helper_sort(items):\n"
                f"    return sort_desc(items)\n"
            )
        return super().act(task)
