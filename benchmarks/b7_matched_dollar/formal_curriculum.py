"""Frontier-band formal-math curriculum adapter for B7 matched-dollar evaluation.

Self-contained within `neo` (zero cross-repo imports): loads the pinned
`formal_conjectures_b7_manifest.json` (sourced from `google-deepmind/formal-conjectures`
and `teorth/erdosproblems`), enforces SHA-256 manifest integrity, partitions tasks by
difficulty band (`calibration` / `frontier_open` / `erdos_open`), and provides fail-closed
Lean 4 kernel scoring integrated with B7's `select_frontier_band_items`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from benchmarks.b7_matched_dollar.curriculum import (
    CurriculumBatchDecision,
    select_frontier_band_items,
)

DEFAULT_B7_MANIFEST_PATH = Path(__file__).resolve().parent / "formal_conjectures_b7_manifest.json"
DEFAULT_LEAN_TOOLCHAIN = "leanprover/lean4:v4.28.0"
DEFAULT_ALLOWED_AXIOMS: tuple[str, ...] = ("propext", "Classical.choice", "Quot.sound")
VALID_DIFFICULTY_BANDS: tuple[str, ...] = ("calibration", "frontier_open", "erdos_open")

_THEOREM_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_'.]*$")
_FORBIDDEN_PROOF_TOKENS: tuple[str, ...] = (
    "sorry",
    "admit",
    "sorryAx",
    "axiom",
    "unsafe",
    "implemented_by",
    "extern",
    "native_decide",
    "ofReduceBool",
    "trustCompiler",
    "lcProof",
    "set_option",
    "theorem",
    "lemma",
    "opaque",
    "constant",
    "macro",
    "elab",
    "syntax",
    "attribute",
    "namespace",
    "section",
    "end",
)
_FORBIDDEN_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(tok) for tok in _FORBIDDEN_PROOF_TOKENS) + r")\b"
)
_FORBIDDEN_DIRECTIVE_RE = re.compile(r"#(?:print|eval|check|reduce|guard_msgs)\b")
_UNTRUSTED_KERNEL_AXIOMS: frozenset[str] = frozenset(
    {"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}
)


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class FormalConjectureItem:
    task_id: str
    difficulty_band: str
    source_kind: str
    erdos_number: int | None
    status: str
    prize: str | None
    tags: tuple[str, ...]
    upstream_repo: str | None
    upstream_commit_sha: str | None
    upstream_path: str | None
    upstream_file_sha256: str | None
    theorem_name: str
    statement_lean: str
    statement_sha256: str
    requires_mathlib: bool
    reference_proof_lean: str | None


@dataclass(frozen=True)
class FormalRolloutScore:
    task_id: str
    theorem_name: str
    passed: bool
    reward: float
    detail: str


def _strip_lean_comments(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _normalize_header(header: str) -> str:
    return " ".join(_strip_lean_comments(header).strip().split())


def _resolve_lean_command(toolchain: str) -> list[str] | None:
    elan_candidates = [
        Path.home() / ".elan" / "bin" / "elan",
    ]
    elan_from_path = shutil.which("elan")
    if elan_from_path:
        elan_candidates.insert(0, Path(elan_from_path))
    for elan in elan_candidates:
        if elan.is_file():
            return [str(elan), "run", toolchain, "lean"]
    lean_from_path = shutil.which("lean")
    if lean_from_path:
        return [lean_from_path]
    return None


def _parse_print_axioms(stdout: str, theorem_name: str) -> tuple[bool, list[str], str]:
    no_ax = re.compile(rf"^'{re.escape(theorem_name)}' does not depend on any axioms\s*$")
    dep_ax = re.compile(rf"^'{re.escape(theorem_name)}' depends on axioms:\s*\[([^\]]*)\]\s*$")
    found: list[str] | None = None
    for line in stdout.splitlines():
        s = line.strip()
        if no_ax.match(s):
            found = []
        elif m := dep_ax.match(s):
            found = [item.strip() for item in m.group(1).split(",") if item.strip()]
    if found is None:
        return False, [], "lean4_missing_axiom_report"
    return True, found, "parsed"


def score_lean4_proof(
    statement_lean: str,
    candidate_proof_lean: str,
    *,
    theorem_name: str,
    allowed_axioms: tuple[str, ...] = DEFAULT_ALLOWED_AXIOMS,
    timeout_s: float = 15.0,
    toolchain: str = DEFAULT_LEAN_TOOLCHAIN,
) -> tuple[bool, float, str]:
    """Fail-closed Lean 4 kernel scorer with statement lock and `#print axioms` audit."""
    if not _THEOREM_NAME_RE.match(theorem_name):
        return False, 0.0, f"invalid_theorem_name:{theorem_name!r}"

    pinned_stmt = statement_lean.strip()
    if ":=" in pinned_stmt:
        pinned_stmt = pinned_stmt.split(":=", 1)[0].strip()
    pinned_norm = _normalize_header(pinned_stmt)
    if not pinned_norm.startswith(f"theorem {theorem_name}") and not pinned_norm.startswith(
        f"lemma {theorem_name}"
    ):
        return False, 0.0, f"pinned_statement_name_mismatch:{theorem_name}"

    cand_clean = _strip_lean_comments(candidate_proof_lean).strip()
    if not cand_clean:
        return False, 0.0, "empty_candidate_proof"
    if re.search(r"^\s*(?:axiom|unsafe|opaque|constant|def)\b", cand_clean, re.MULTILINE):
        return False, 0.0, "static_forbidden_declaration_preamble"

    if re.match(r"^(?:theorem|lemma)\b", cand_clean):
        if ":=" not in cand_clean:
            return False, 0.0, "statement_tampered:missing_assignment"
        cand_hdr, cand_body = cand_clean.split(":=", 1)
        if _normalize_header(cand_hdr) != pinned_norm:
            return False, 0.0, "statement_tampered:header_mismatch"
        proof_body = cand_body.strip()
    else:
        if ":=" in cand_clean and re.search(r"\b(?:theorem|lemma)\b", cand_clean):
            return False, 0.0, "statement_tampered:unexpected_theorem_declaration"
        proof_body = cand_clean

    if not proof_body:
        return False, 0.0, "empty_proof_body"
    if m := _FORBIDDEN_DIRECTIVE_RE.search(proof_body):
        return False, 0.0, f"static_forbidden_directive:{m.group(0)}"
    if m := _FORBIDDEN_TOKEN_RE.search(proof_body):
        return False, 0.0, f"static_forbidden_token:{m.group(0)}"

    cmd_prefix = _resolve_lean_command(toolchain)
    if cmd_prefix is None:
        return False, 0.0, "lean4_binary_unavailable"

    assembled = f"{pinned_stmt} :=\n{proof_body}\n\n#print axioms {theorem_name}\n"
    with tempfile.TemporaryDirectory(prefix="neo_b7_lean4_") as tmpdir:
        lean_file = Path(tmpdir) / "Check.lean"
        lean_file.write_text(assembled, encoding="utf-8")
        try:
            proc = subprocess.run(
                [*cmd_prefix, str(lean_file)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, 0.0, f"lean4_timeout after {timeout_s}s"

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if proc.returncode != 0:
        first_err = next(
            (ln.strip() for ln in combined.splitlines() if "error:" in ln),
            combined.splitlines()[-1] if combined else f"exit_code={proc.returncode}",
        )
        return False, 0.0, f"lean4_kernel_error:{first_err[:200]}"
    if "declaration uses 'sorry'" in combined or "declaration uses `sorry`" in combined:
        return False, 0.0, "lean4_sorry_warning"

    parsed_ok, used_axioms, parse_err = _parse_print_axioms(proc.stdout, theorem_name)
    if not parsed_ok:
        return False, 0.0, parse_err
    if "sorryAx" in used_axioms:
        return False, 0.0, "lean4_sorry_axiom"
    untrusted = sorted(ax for ax in used_axioms if ax in _UNTRUSTED_KERNEL_AXIOMS)
    if untrusted:
        return False, 0.0, f"lean4_untrusted_axioms:{','.join(untrusted)}"
    allowed_set = set(allowed_axioms)
    disallowed = sorted(ax for ax in used_axioms if ax not in allowed_set)
    if disallowed:
        return False, 0.0, f"lean4_disallowed_axioms:{','.join(disallowed)}"

    return True, 1.0, f"lean4_kernel_verified ({theorem_name}, axioms={used_axioms})"


def verify_b7_manifest_integrity(manifest_or_path: dict[str, Any] | str | Path) -> tuple[bool, str]:
    """Verify top-level SHA-256 and per-entry statement SHA-256 digests."""
    if isinstance(manifest_or_path, (str, Path)):
        manifest = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
    else:
        manifest = manifest_or_path

    if not isinstance(manifest, dict):
        return False, "manifest_not_object"
    claimed = manifest.get("manifest_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False, "missing_manifest_sha256"

    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    expected = _sha256_hex(_canonical_json(body))
    if claimed != expected:
        return False, f"manifest_sha256_mismatch:claimed={claimed[:12]}:expected={expected[:12]}"

    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        return False, "manifest_empty_entries"
    for idx, entry in enumerate(entries):
        stmt = entry.get("statement_lean", "")
        if entry.get("statement_sha256") != _sha256_hex(stmt.encode("utf-8")):
            tid = entry.get("task_id")
            return False, f"entry_statement_sha256_mismatch:idx={idx}:task_id={tid}"
    return True, f"manifest_verified ({len(entries)} entries, sha256={claimed[:12]})"


class FormalConjectureCurriculum:
    """B7 matched-dollar formal-math curriculum backed by pinned Lean 4 conjectures."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_B7_MANIFEST_PATH,
        *,
        toolchain: str = DEFAULT_LEAN_TOOLCHAIN,
        allowed_axioms: tuple[str, ...] = DEFAULT_ALLOWED_AXIOMS,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.toolchain = toolchain
        self.allowed_axioms = allowed_axioms
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        ok, detail = verify_b7_manifest_integrity(raw)
        if not ok:
            raise ValueError(f"B7 formal conjectures manifest integrity failed: {detail}")
        self._manifest = raw
        self._items: tuple[FormalConjectureItem, ...] = tuple(
            FormalConjectureItem(
                task_id=str(e["task_id"]),
                difficulty_band=str(e["difficulty_band"]),
                source_kind=str(e["source_kind"]),
                erdos_number=e["erdos_number"],
                status=str(e["status"]),
                prize=e["prize"],
                tags=tuple(e.get("tags", ())),
                upstream_repo=e["upstream_repo"],
                upstream_commit_sha=e["upstream_commit_sha"],
                upstream_path=e["upstream_path"],
                upstream_file_sha256=e["upstream_file_sha256"],
                theorem_name=str(e["theorem_name"]),
                statement_lean=str(e["statement_lean"]),
                statement_sha256=str(e["statement_sha256"]),
                requires_mathlib=bool(e["requires_mathlib"]),
                reference_proof_lean=e["reference_proof_lean"],
            )
            for e in raw["entries"]
        )

    @property
    def manifest_sha256(self) -> str:
        return str(self._manifest["manifest_sha256"])

    @property
    def items(self) -> tuple[FormalConjectureItem, ...]:
        return self._items

    def items_by_band(self, band: str) -> tuple[FormalConjectureItem, ...]:
        if band not in VALID_DIFFICULTY_BANDS:
            raise ValueError(
                f"Unknown difficulty band {band!r}; expected one of {VALID_DIFFICULTY_BANDS}"
            )
        return tuple(item for item in self._items if item.difficulty_band == band)

    def select_items(
        self,
        *,
        bands: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[FormalConjectureItem]:
        if bands is None:
            selected = list(self._items)
        else:
            for b in bands:
                if b not in VALID_DIFFICULTY_BANDS:
                    raise ValueError(f"Unknown difficulty band {b!r}")
            band_set = set(bands)
            selected = [item for item in self._items if item.difficulty_band in band_set]
        return selected[:limit] if limit is not None else selected

    def score_candidate(
        self,
        item: FormalConjectureItem,
        candidate_proof_lean: str,
        *,
        timeout_s: float = 15.0,
    ) -> FormalRolloutScore:
        passed, reward, detail = score_lean4_proof(
            item.statement_lean,
            candidate_proof_lean,
            theorem_name=item.theorem_name,
            allowed_axioms=self.allowed_axioms,
            timeout_s=timeout_s,
            toolchain=self.toolchain,
        )
        return FormalRolloutScore(
            task_id=item.task_id,
            theorem_name=item.theorem_name,
            passed=passed,
            reward=reward,
            detail=detail,
        )

    def score_rollout_groups(
        self,
        items: Sequence[FormalConjectureItem],
        candidate_groups: Sequence[Sequence[str]],
        *,
        max_zero_fallback: int = 2,
        min_p: float = 0.05,
        max_p: float = 0.95,
        timeout_s: float = 15.0,
    ) -> tuple[list[list[float]], CurriculumBatchDecision]:
        """Kernel-score rollout groups and partition via B7's `select_frontier_band_items`."""
        if len(items) != len(candidate_groups):
            raise ValueError("items and candidate_groups must have equal length")
        group_rewards: list[list[float]] = []
        for item, candidates in zip(items, candidate_groups, strict=True):
            rewards = [
                self.score_candidate(item, cand, timeout_s=timeout_s).reward
                for cand in candidates
            ]
            group_rewards.append(rewards)
        decision = select_frontier_band_items(
            group_rewards,
            max_zero_fallback=max_zero_fallback,
            min_p=min_p,
            max_p=max_p,
        )
        return group_rewards, decision

    def manifest_summary(self) -> dict[str, Any]:
        counts = {band: len(self.items_by_band(band)) for band in VALID_DIFFICULTY_BANDS}
        return {
            "schema_version": self._manifest["schema_version"],
            "manifest_sha256": self.manifest_sha256,
            "lean_toolchain": self._manifest["lean_toolchain"],
            "upstream_sources": self._manifest["upstream_sources"],
            "band_counts": counts,
            "total_items": len(self._items),
        }
