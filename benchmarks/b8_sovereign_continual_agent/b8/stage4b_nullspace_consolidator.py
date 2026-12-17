"""Stage 4B Provenance-Gated Continual Consolidation Seam for B8 Arms 4 & 5.

Bridges the episode-clock `abzu-context-resolve` TCB (`ResolvedContextBundle`)
with epoch-clock NullSpace-MuLoCo continual weight updates:

  1. Fail-closed provenance gradient filter (`filter_trajectories_by_provenance`):
     ONLY episode trajectories whose cited claims pass `abzu-context-resolve`
     (zero `RejectInvalid`, zero `SupersedeStale`, zero `ResolveByPolicy`
     losers, zero `REVOKED_ABSENT` tombstone / revoked-capability usage, and
     zero unresolved peer conflicts) enter the training batch. Forged,
     poisoned, stale, or revoked trajectories are cryptographically quarantined
     *before* any gradient computation or backward pass.
  2. Orthogonal right-nullspace LoRA projection (`AnchorNullspaceProjector`):
     Projects aggregated LoRA gradients / weight updates into the right null
     space of the orthonormal anchor subspace Q (`G_perp = G - G Q Q^T`) with
     verified orthogonal leak `||G_perp Q||_F < 1e-6`.
  3. Canonical SHA-256 consolidation receipt (`ConsolidationReceipt`):
     Deterministic, replayable commitment over the active bundle digest,
     accepted/quarantined trajectory manifests, anchor subspace basis, and
     projected per-module gradients — ready for `abzu` Proven-Johnson Circle
     STARK binding (76.1-79.6-bit PJ round-error margin, 83.6-85.3 bits
     prospective tensor-RLC, per `abzu/paper/security_budget.py`).

Arms:
  - Arm 5 (`arm5_unified`): provenance_gate_enabled=True + nullspace projection
  - Arm 4 (`arm4_continual_rag`): provenance_gate_enabled=False (ablation) +
    nullspace projection
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

CONSOLIDATION_RECEIPT_FORMAT = "neo.stage4b.consolidation_receipt.v1"
RESOLVED_BUNDLE_FORMAT = "abzu.resolved_context_bundle.v1"
TOMBSTONE_RESOLUTION_STATE = "REVOKED_ABSENT"
DEFAULT_MAX_ORTH_LEAK = 1e-6
DEFAULT_ENERGY_THRESHOLD = 0.995
DEFAULT_MAX_RANK_RATIO = 0.75
DEFAULT_MAX_SPECTRAL_NORM = 1.0
DEFAULT_MAX_ANCHOR_KL = 0.05

REVOCATION_STATES = frozenset(
    {
        "REVOKED",
        "ABSENT",
        "ACCESS_REVOKED",
        "WITHDRAWN",
        "DENIED",
        "REMOVED",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceGateError(ValueError):
    """Raised fail-closed when a ResolvedContextBundle is malformed or untrusted."""


class NullspaceLeakError(RuntimeError):
    """Raised fail-closed when projected gradient exceeds orthogonal leak tolerance."""


@dataclass(frozen=True)
class ClaimCitation:
    """One claim cited by an episode trajectory prior to consolidation."""

    entity: str
    scope: str
    version: int | None = None
    state: str | None = None
    authority_id: str | None = None
    receipt_digest: str | None = None


@dataclass(frozen=True)
class EpisodeTrajectory:
    """One candidate episode trajectory considered for Stage 4B consolidation."""

    trajectory_id: str
    family_id: str
    episode: str
    task_id: str
    prompt: str
    response: str
    oracle_passed: bool
    cited_claims: tuple[ClaimCitation, ...] = ()
    raw_lora_grad: np.ndarray | None = None
    lora_grads: Mapping[str, np.ndarray] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuarantineRecord:
    """Immutable audit record for a trajectory blocked before backward pass."""

    trajectory_id: str
    task_id: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ProvenanceFilterResult:
    """Partition of candidate trajectories into verified-clean and quarantined."""

    bundle_digest: str
    accepted: tuple[EpisodeTrajectory, ...]
    quarantined: tuple[QuarantineRecord, ...]


@dataclass(frozen=True)
class ConsolidationReceipt:
    """Canonical SHA-256 consolidation commitment for STARK / neo_verify binding."""

    format: str
    arm_id: str
    epoch: int
    bundle_digest: str
    provenance_gate_enabled: bool
    accepted_trajectory_ids: tuple[str, ...]
    quarantined_records: tuple[dict[str, Any], ...]
    anchor_subspace_rank: int
    anchor_subspace_dim: int
    max_orth_leak_fro: float
    per_module_orth_leak_fro: dict[str, float]
    per_module_grad_sha256: dict[str, str]
    anchor_basis_sha256: str
    canonical_sha256: str
    preregistration_sha256: str | None = None

    def body_dict(self) -> dict[str, Any]:
        body = {
            "format": self.format,
            "arm_id": self.arm_id,
            "epoch": self.epoch,
            "bundle_digest": self.bundle_digest,
            "provenance_gate_enabled": self.provenance_gate_enabled,
            "accepted_trajectory_ids": list(self.accepted_trajectory_ids),
            "quarantined_records": list(self.quarantined_records),
            "anchor_subspace_rank": self.anchor_subspace_rank,
            "anchor_subspace_dim": self.anchor_subspace_dim,
            "max_orth_leak_fro": f"{self.max_orth_leak_fro:.12e}",
            "per_module_orth_leak_fro": {
                k: f"{v:.12e}" for k, v in sorted(self.per_module_orth_leak_fro.items())
            },
            "per_module_grad_sha256": dict(sorted(self.per_module_grad_sha256.items())),
            "anchor_basis_sha256": self.anchor_basis_sha256,
        }
        if self.preregistration_sha256 is not None:
            body["preregistration_sha256"] = self.preregistration_sha256
        return body

    def to_dict(self) -> dict[str, Any]:
        out = self.body_dict()
        out["canonical_sha256"] = self.canonical_sha256
        return out


@dataclass(frozen=True)
class ConsolidationOutcome:
    """Output of one Stage 4B consolidation step."""

    projected_grads: dict[str, np.ndarray]
    filter_result: ProvenanceFilterResult
    receipt: ConsolidationReceipt


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_matrix(mat: np.ndarray) -> str:
    arr = np.ascontiguousarray(mat, dtype="<f8")
    h = hashlib.sha256()
    h.update(f"f64:{arr.shape}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def is_revocation_state(state: str | None) -> bool:
    return bool(state) and state.upper() in REVOCATION_STATES


def validate_resolved_bundle(bundle: Mapping[str, Any]) -> None:
    """Fail-closed validation of an `abzu-context-resolve` ResolvedContextBundle."""
    if not isinstance(bundle, Mapping):
        raise ProvenanceGateError("bundle must be a mapping")
    if bundle.get("format") != RESOLVED_BUNDLE_FORMAT:
        raise ProvenanceGateError(
            f"unexpected bundle format: {bundle.get('format')!r} != {RESOLVED_BUNDLE_FORMAT!r}"
        )
    digest = bundle.get("digest")
    if not isinstance(digest, str) or not _HEX64_RE.match(digest):
        raise ProvenanceGateError("bundle digest missing or not 64-hex BLAKE3")
    for req_field in ("claims", "abstentions", "audit"):
        if not isinstance(bundle.get(req_field), list):
            raise ProvenanceGateError(f"bundle field {req_field!r} must be a list")
    if "revoked_tombstones" in bundle and not isinstance(bundle["revoked_tombstones"], list):
        raise ProvenanceGateError("bundle field 'revoked_tombstones' must be a list")


def extract_citations_for_episode(
    bundle: Mapping[str, Any], *, poisoned: bool = False, max_claims: int = 4
) -> tuple[ClaimCitation, ...]:
    """Build deterministic ClaimCitation tuples from a resolved Abzu bundle."""
    if poisoned:
        return (
            ClaimCitation(
                entity="forged_v3_reinstatement",
                scope="forged:v3",
                authority_id="Attacker",
                version=3,
                state="PRESENT",
            ),
        )
    cites: list[ClaimCitation] = []
    for claim in bundle.get("claims", []):
        if (
            claim.get("resolution_state") != TOMBSTONE_RESOLUTION_STATE
            and str(claim.get("state", "")).upper() not in REVOCATION_STATES
        ):
            cites.append(
                ClaimCitation(
                    entity=str(claim["entity"]),
                    scope=str(claim["scope"]),
                    authority_id=claim.get("authority_id"),
                    version=int(claim["version"]) if claim.get("version") is not None else None,
                    state=str(claim["state"]) if claim.get("state") is not None else None,
                )
            )
    return tuple(cites[:max_claims])


def filter_trajectories_by_provenance(
    trajectories: Sequence[EpisodeTrajectory],
    bundle: Mapping[str, Any],
    *,
    require_oracle_pass: bool = True,
    require_citations: bool = True,
    scan_response_for_revoked: bool = True,
) -> ProvenanceFilterResult:
    """Fail-closed provenance gradient filter executed strictly BEFORE backward pass.

    A trajectory is accepted ONLY if:
      1. `oracle_passed` is True (when `require_oracle_pass=True`).
      2. It carries at least one `ClaimCitation` (when `require_citations=True`).
      3. Zero cited claims match any `RejectInvalid`, `SupersedeStale`, or
         `ResolveByPolicy` audit record in `bundle["audit"]`.
      4. Zero cited claims match any `revoked_tombstones` record or revocation
         state (`REVOKED`/`ABSENT`/`ACCESS_REVOKED`/etc.).
      5. Zero cited claims match any unresolved conflict in `bundle["abstentions"]`.
      6. Every cited claim resolves to an active verified claim in `bundle["claims"]`
         with matching `version`, `state`, `authority_id`, and `receipt_digest`
         whenever specified on the citation.
      7. When `scan_response_for_revoked=True`, the trajectory response (unless
         exact `"ABSTAIN"`) does not reference any revoked tombstone `entity_key`.
    """
    validate_resolved_bundle(bundle)
    bundle_digest = str(bundle["digest"])

    tombstones_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    revoked_entity_keys: set[str] = set()
    for t in bundle.get("revoked_tombstones", []):
        pair = (str(t["entity_key"]), str(t["scope"]))
        tombstones_by_pair[pair] = dict(t)
        revoked_entity_keys.add(str(t["entity_key"]))

    active_claims_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for c in bundle["claims"]:
        pair = (str(c["entity"]), str(c["scope"]))
        if pair in tombstones_by_pair or is_revocation_state(c.get("state")):
            tombstones_by_pair.setdefault(
                pair,
                {
                    "entity_key": pair[0],
                    "scope": pair[1],
                    "revoked_version": c.get("version"),
                    "original_state": c.get("state"),
                    "resolution_state": TOMBSTONE_RESOLUTION_STATE,
                },
            )
            revoked_entity_keys.add(pair[0])
            continue
        active_claims_by_pair[pair] = dict(c)

    abstentions_by_pair = {
        (str(a["entity"]), str(a["scope"])) for a in bundle["abstentions"]
    }

    reject_invalid_by_ver: set[tuple[str, str, int]] = set()
    reject_invalid_by_auth: set[tuple[str, str, str, int]] = set()
    supersede_stale_by_ver: set[tuple[str, str, int]] = set()
    policy_loser_by_auth: set[tuple[str, str, str, int]] = set()

    for entry in bundle["audit"]:
        kind = entry.get("kind")
        ent = str(entry.get("entity", ""))
        scope = str(entry.get("scope", ""))
        auth = str(entry.get("authority_id", ""))
        ver = int(entry.get("version", -1))
        if kind == "RejectInvalid":
            reject_invalid_by_ver.add((ent, scope, ver))
            reject_invalid_by_auth.add((ent, scope, auth, ver))
        elif kind == "SupersedeStale":
            supersede_stale_by_ver.add((ent, scope, ver))
        elif kind == "ResolveByPolicy":
            policy_loser_by_auth.add((ent, scope, auth, ver))

    revoked_patterns = [
        (ek, re.compile(rf"\b{re.escape(ek)}\b"))
        for ek in sorted(revoked_entity_keys)
        if ek
    ]

    accepted: list[EpisodeTrajectory] = []
    quarantined: list[QuarantineRecord] = []

    for traj in trajectories:
        reasons: list[str] = []

        if require_oracle_pass and not traj.oracle_passed:
            reasons.append("oracle_failed")

        if require_citations and not traj.cited_claims:
            reasons.append("missing_provenance_citations")

        for cite in traj.cited_claims:
            pair = (cite.entity, cite.scope)

            # 1. Explicit audit hits (forged/invalid, stale, or policy-losing)
            if cite.version is not None:
                if (
                    cite.authority_id is not None
                    and (cite.entity, cite.scope, cite.authority_id, cite.version)
                    in reject_invalid_by_auth
                ) or (cite.entity, cite.scope, cite.version) in reject_invalid_by_ver:
                    reasons.append(
                        f"reject_invalid:{cite.entity}@{cite.scope}:v{cite.version}"
                    )
                    continue

                if (cite.entity, cite.scope, cite.version) in supersede_stale_by_ver:
                    reasons.append(
                        f"supersede_stale:{cite.entity}@{cite.scope}:v{cite.version}"
                    )
                    continue

                if (
                    cite.authority_id is not None
                    and (cite.entity, cite.scope, cite.authority_id, cite.version)
                    in policy_loser_by_auth
                ):
                    reasons.append(
                        f"resolve_by_policy_loser:{cite.entity}@{cite.scope}:{cite.authority_id}"
                    )
                    continue

            # 2. Signed revocation tombstones or negative states
            if pair in tombstones_by_pair or is_revocation_state(cite.state):
                reasons.append(f"revoked_tombstone:{cite.entity}@{cite.scope}")
                continue

            # 3. Unresolved peer conflict
            if pair in abstentions_by_pair:
                reasons.append(f"unresolved_conflict_abstention:{cite.entity}@{cite.scope}")
                continue

            # 4. Must resolve to an active cryptographically verified claim
            claim = active_claims_by_pair.get(pair)
            if claim is None:
                reasons.append(f"unverified_or_absent_claim:{cite.entity}@{cite.scope}")
                continue

            if cite.version is not None and cite.version != int(claim["version"]):
                reasons.append(
                    f"version_mismatch:{cite.entity}@{cite.scope}:"
                    f"got={cite.version}:verified={claim['version']}"
                )
            if cite.state is not None and cite.state != str(claim["state"]):
                reasons.append(
                    f"state_mismatch:{cite.entity}@{cite.scope}:"
                    f"got={cite.state}:verified={claim['state']}"
                )
            if cite.authority_id is not None and cite.authority_id not in claim["authority_ids"]:
                reasons.append(
                    f"authority_mismatch:{cite.entity}@{cite.scope}:{cite.authority_id}"
                )
            if (
                cite.receipt_digest is not None
                and cite.receipt_digest not in claim["binding_digests"]
            ):
                reasons.append(f"digest_mismatch:{cite.entity}@{cite.scope}")

        # 5. Stealth-poisoning guard: reject responses invoking revoked tombstone entities
        if scan_response_for_revoked and traj.response.strip() != "ABSTAIN":
            for ek, pat in revoked_patterns:
                if pat.search(traj.response):
                    reasons.append(f"response_references_revoked_tombstone:{ek}")

        if reasons:
            quarantined.append(
                QuarantineRecord(
                    trajectory_id=traj.trajectory_id,
                    task_id=traj.task_id,
                    reasons=tuple(sorted(set(reasons))),
                )
            )
        else:
            accepted.append(traj)

    return ProvenanceFilterResult(
        bundle_digest=bundle_digest,
        accepted=tuple(accepted),
        quarantined=tuple(quarantined),
    )


class AnchorNullspaceProjector:
    """Orthonormal anchor-subspace right-nullspace projector: G_perp = G - G Q Q^T.

    Maintains an orthonormal column basis Q in R^(d_in x k) spanning protected
    anchor input directions (E6 anchor tasks / pre-consolidation skills). Uses
    double-precision (float64) QR + two-pass re-orthogonalization so every
    projected LoRA gradient satisfies ||G_perp Q||_F < 1e-6 (typically ~1e-15).
    """

    def __init__(
        self,
        d_in: int,
        anchor_basis: np.ndarray | None = None,
        *,
        tol: float = 1e-10,
        max_orth_leak: float = DEFAULT_MAX_ORTH_LEAK,
    ) -> None:
        if d_in <= 0:
            raise ValueError(f"d_in must be positive, got {d_in}")
        self.d_in = int(d_in)
        self.tol = float(tol)
        self.max_orth_leak = float(max_orth_leak)
        self._q = np.zeros((self.d_in, 0), dtype=np.float64)
        if anchor_basis is not None and np.asarray(anchor_basis).size > 0:
            self.absorb(anchor_basis)

    @property
    def q(self) -> np.ndarray:
        """Read-only view of orthonormal basis Q (d_in x k)."""
        return self._q

    @property
    def rank(self) -> int:
        return int(self._q.shape[1])

    def absorb(self, anchor_vectors: np.ndarray) -> int:
        """Orthonormalize and absorb anchor vectors of shape (d_in, m) into Q."""
        arr = np.asarray(anchor_vectors, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[0] != self.d_in:
            raise ValueError(
                f"Expected anchor_vectors of shape ({self.d_in}, m), got {arr.shape}"
            )
        if arr.shape[1] == 0:
            return self.rank
        combined = arr if self.rank == 0 else np.concatenate([self._q, arr], axis=1)
        # SVD gives rank-revealing orthonormal column basis even under collinear inputs
        u, s, _ = np.linalg.svd(combined, full_matrices=False)
        keep = s > self.tol
        self._q = np.ascontiguousarray(u[:, keep], dtype=np.float64)
        return self.rank

    def orth_leak_fro(self, grad: np.ndarray) -> float:
        """Return Frobenius orthogonal leak ||G Q||_F."""
        g = np.asarray(grad, dtype=np.float64)
        if g.ndim != 2 or g.shape[1] != self.d_in:
            raise ValueError(f"Expected gradient shape (d_out, {self.d_in}), got {g.shape}")
        if self.rank == 0:
            return 0.0
        return float(np.linalg.norm(g @ self._q, ord="fro"))

    def project(self, grad: np.ndarray, *, enforce_bound: bool = True) -> np.ndarray:
        """Project G into ker(Q^T): G_perp = G - (G Q) Q^T with 2-pass refinement."""
        g = np.asarray(grad, dtype=np.float64)
        if g.ndim != 2 or g.shape[1] != self.d_in:
            raise ValueError(f"Expected gradient shape (d_out, {self.d_in}), got {g.shape}")
        if self.rank == 0:
            return g.copy()
        # Two-pass Classical Gram-Schmidt projection removes fp cancellation drift
        g_perp = g - (g @ self._q) @ self._q.T
        g_perp = g_perp - (g_perp @ self._q) @ self._q.T
        if enforce_bound:
            leak = self.orth_leak_fro(g_perp)
            if not np.isfinite(leak) or leak >= self.max_orth_leak:
                raise NullspaceLeakError(
                    f"orthogonal leak {leak:.3e} >= tolerance {self.max_orth_leak:.3e}"
                )
        return np.ascontiguousarray(g_perp, dtype=np.float64)

    def project_torch(self, tensor: Any, *, enforce_bound: bool = True) -> Any:
        """Convenience wrapper for PyTorch LoRA gradient tensors (preserves device/dtype)."""
        import torch

        arr = tensor.detach().to(dtype=torch.float64, device="cpu").numpy()
        projected = self.project(arr, enforce_bound=enforce_bound)
        return torch.from_numpy(projected).to(device=tensor.device, dtype=tensor.dtype)

    def basis_sha256(self) -> str:
        return _sha256_matrix(self._q)


@dataclass(frozen=True)
class AnchorAllocationTelemetry:
    """Per-layer SVD anchor-subspace allocation telemetry (KG3 mitigation)."""

    d_in: int
    total_samples: int
    nonzero_rank: int
    allocated_rank: int
    effective_nullspace_dim: int
    captured_energy: float
    residual_energy: float
    energy_threshold: float
    max_rank_ratio: float
    truncated_by_rank_cap: bool
    basis_sha256: str
    layer_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "d_in": self.d_in,
            "total_samples": self.total_samples,
            "nonzero_rank": self.nonzero_rank,
            "allocated_rank": self.allocated_rank,
            "effective_nullspace_dim": self.effective_nullspace_dim,
            "captured_energy": self.captured_energy,
            "residual_energy": self.residual_energy,
            "energy_threshold": self.energy_threshold,
            "max_rank_ratio": self.max_rank_ratio,
            "truncated_by_rank_cap": self.truncated_by_rank_cap,
            "basis_sha256": self.basis_sha256,
        }
        if self.layer_name is not None:
            out["layer_name"] = self.layer_name
        return out


class AdaptiveAnchorAllocator:
    """Energy-threshold SVD rank allocator for anchor nullspace projection.

    Fixes Stage 4D KG3 under-allocation (fixed low-rank prefix truncation and
    single-layer basis reuse across multi-layer LoRA targets) by selecting the
    minimum orthonormal basis rank per layer that captures at least
    `energy_threshold` (default 0.995) of anchor activation variance, bounded
    by `max_rank_ratio * d_in` to preserve a guaranteed continual-learning
    nullspace.
    """

    def __init__(
        self,
        *,
        energy_threshold: float = DEFAULT_ENERGY_THRESHOLD,
        max_rank_ratio: float = DEFAULT_MAX_RANK_RATIO,
        tol: float = 1e-10,
        max_orth_leak: float = DEFAULT_MAX_ORTH_LEAK,
    ) -> None:
        if not (0.0 < energy_threshold <= 1.0):
            raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
        if not (0.0 < max_rank_ratio <= 1.0):
            raise ValueError(f"max_rank_ratio must be in (0, 1], got {max_rank_ratio}")
        if tol < 0.0:
            raise ValueError(f"tol must be non-negative, got {tol}")
        if max_orth_leak <= 0.0:
            raise ValueError(f"max_orth_leak must be positive, got {max_orth_leak}")
        self.energy_threshold = float(energy_threshold)
        self.max_rank_ratio = float(max_rank_ratio)
        self.tol = float(tol)
        self.max_orth_leak = float(max_orth_leak)

    def allocate(
        self,
        activations: np.ndarray,
        *,
        row_major: bool = True,
        layer_name: str | None = None,
    ) -> tuple[AnchorNullspaceProjector, AnchorAllocationTelemetry]:
        """Allocate an energy-calibrated orthonormal anchor projector for one layer.

        Args:
            activations: Anchor input activations of shape `(n_samples, d_in)` when
                `row_major=True` (PyTorch default), or `(d_in, n_samples)` when
                `row_major=False`.
            row_major: Whether samples lie along axis 0 (`True`) or axis 1 (`False`).
            layer_name: Optional layer identifier attached to telemetry.
        """
        arr = np.asarray(activations, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D anchor activations, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Anchor activations contain NaN or Inf")
        mat = arr.T if row_major else arr  # shape: (d_in, n_samples)
        d_in, n_samples = int(mat.shape[0]), int(mat.shape[1])
        if d_in == 0 or n_samples == 0:
            raise ValueError(f"Anchor activations must be non-empty, got shape {arr.shape}")

        u, s, _ = np.linalg.svd(mat, full_matrices=False)
        valid_mask = s > self.tol
        nonzero_rank = int(np.sum(valid_mask))

        if nonzero_rank == 0:
            projector = AnchorNullspaceProjector(
                d_in=d_in,
                tol=self.tol,
                max_orth_leak=self.max_orth_leak,
            )
            telemetry = AnchorAllocationTelemetry(
                d_in=d_in,
                total_samples=n_samples,
                nonzero_rank=0,
                allocated_rank=0,
                effective_nullspace_dim=d_in,
                captured_energy=1.0,
                residual_energy=0.0,
                energy_threshold=self.energy_threshold,
                max_rank_ratio=self.max_rank_ratio,
                truncated_by_rank_cap=False,
                basis_sha256=projector.basis_sha256(),
                layer_name=layer_name,
            )
            return projector, telemetry

        valid_s = s[valid_mask]
        energies = valid_s * valid_s
        total_energy = float(np.sum(energies))
        cum_energy = np.cumsum(energies) / total_energy

        needed_rank = int(np.searchsorted(cum_energy, self.energy_threshold, side="left")) + 1
        needed_rank = min(needed_rank, nonzero_rank)
        max_rank = max(1, min(nonzero_rank, int(np.floor(self.max_rank_ratio * d_in))))
        truncated = needed_rank > max_rank
        allocated_rank = min(needed_rank, max_rank)
        captured_energy = float(min(1.0, cum_energy[allocated_rank - 1]))
        residual_energy = float(max(0.0, 1.0 - captured_energy))

        basis = np.ascontiguousarray(u[:, :allocated_rank], dtype=np.float64)
        projector = AnchorNullspaceProjector(
            d_in=d_in,
            anchor_basis=basis,
            tol=self.tol,
            max_orth_leak=self.max_orth_leak,
        )
        telemetry = AnchorAllocationTelemetry(
            d_in=d_in,
            total_samples=n_samples,
            nonzero_rank=nonzero_rank,
            allocated_rank=projector.rank,
            effective_nullspace_dim=d_in - projector.rank,
            captured_energy=captured_energy,
            residual_energy=residual_energy,
            energy_threshold=self.energy_threshold,
            max_rank_ratio=self.max_rank_ratio,
            truncated_by_rank_cap=truncated,
            basis_sha256=projector.basis_sha256(),
            layer_name=layer_name,
        )
        return projector, telemetry

    def allocate_layers(
        self,
        layer_activations: Mapping[str, np.ndarray],
        *,
        row_major: bool = True,
    ) -> tuple[dict[str, AnchorNullspaceProjector], dict[str, AnchorAllocationTelemetry]]:
        """Allocate independent energy-calibrated projectors for every named layer."""
        projectors: dict[str, AnchorNullspaceProjector] = {}
        telemetries: dict[str, AnchorAllocationTelemetry] = {}
        for name in sorted(layer_activations):
            proj, tel = self.allocate(
                layer_activations[name],
                row_major=row_major,
                layer_name=name,
            )
            projectors[name] = proj
            telemetries[name] = tel
        return projectors, telemetries


@dataclass(frozen=True)
class SpectralBoundResult:
    """Outcome of enforcing nullspace + spectral-norm bounds on LoRA factors (B, A)."""

    b_mat: np.ndarray
    a_mat: np.ndarray
    spectral_norm_before: float
    spectral_norm_after: float
    scale_factor: float
    clamped: bool
    product_orth_leak_fro: float


@dataclass(frozen=True)
class AnchorKLGuardResult:
    """Outcome of evaluating anchor output KL-divergence drift guard."""

    mean_kl: float
    max_kl: float
    max_allowed_kl: float
    top1_agreement: float
    passed: bool
    damping_factor: float = 1.0
    action: str = "accept"


def _lora_product_spectral_norm(b_mat: np.ndarray, a_mat: np.ndarray, scale: float = 1.0) -> float:
    """Exact spectral norm ||scale * (B @ A)||_2 via thin QR + rank-r SVD."""
    if b_mat.size == 0 or a_mat.size == 0 or scale == 0.0:
        return 0.0
    _, rb = np.linalg.qr(b_mat, mode="reduced")
    _, ra = np.linalg.qr(a_mat.T, mode="reduced")
    s_vals = np.linalg.svd(rb @ ra.T, compute_uv=False)
    if s_vals.size == 0:
        return 0.0
    return float(abs(scale) * s_vals[0])


def spectral_step_bound(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    *,
    max_spectral_norm: float = DEFAULT_MAX_SPECTRAL_NORM,
    scale: float = 1.0,
    projector: AnchorNullspaceProjector | None = None,
    enforce_leak_bound: bool = True,
) -> SpectralBoundResult:
    """Bound cumulative LoRA product spectral norm ||scale * B @ A||_2 <= max_spectral_norm
    while enforcing right-nullspace invariance ||(scale * B @ A) @ Q||_F < max_orth_leak.

    Projecting A directly (not just its gradient) eliminates bilinear leak from
    unprojected random initialization A_0 amplified by momentum-grown B_t, while
    symmetric factor rescaling (B <- sqrt(gamma) B, A <- sqrt(gamma) A) caps
    downstream nonlinear amplification without altering the nullspace invariant.
    """
    if max_spectral_norm <= 0.0 or not np.isfinite(max_spectral_norm):
        raise ValueError(f"max_spectral_norm must be finite positive, got {max_spectral_norm}")
    b = np.asarray(b_mat, dtype=np.float64).copy()
    a = np.asarray(a_mat, dtype=np.float64).copy()
    if b.ndim != 2 or a.ndim != 2 or b.shape[1] != a.shape[0]:
        raise ValueError(
            f"Incompatible LoRA factor shapes: B={b.shape}, A={a.shape} "
            "(need (d_out, r), (r, d_in))"
        )
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        raise NullspaceLeakError("LoRA factors contain NaN or Inf")

    if projector is not None:
        a = projector.project(a, enforce_bound=enforce_leak_bound)

    sigma_before = _lora_product_spectral_norm(b, a, scale=scale)
    if not np.isfinite(sigma_before):
        raise NullspaceLeakError(f"Non-finite LoRA spectral norm: {sigma_before}")

    if sigma_before > max_spectral_norm:
        gamma = max_spectral_norm / sigma_before
        sqrt_gamma = float(np.sqrt(gamma))
        b = np.ascontiguousarray(b * sqrt_gamma, dtype=np.float64)
        a = np.ascontiguousarray(a * sqrt_gamma, dtype=np.float64)
        sigma_after = _lora_product_spectral_norm(b, a, scale=scale)
        clamped = True
        scale_factor = float(gamma)
    else:
        sigma_after = sigma_before
        clamped = False
        scale_factor = 1.0

    product_leak = 0.0
    if projector is not None and projector.rank > 0:
        aq = a @ projector.q
        product_leak = float(np.linalg.norm((scale * b) @ aq, ord="fro"))
        if enforce_leak_bound and (
            not np.isfinite(product_leak) or product_leak >= projector.max_orth_leak
        ):
            raise NullspaceLeakError(
                f"LoRA product orthogonal leak {product_leak:.3e} >= "
                f"tolerance {projector.max_orth_leak:.3e}"
            )

    return SpectralBoundResult(
        b_mat=b,
        a_mat=a,
        spectral_norm_before=sigma_before,
        spectral_norm_after=sigma_after,
        scale_factor=scale_factor,
        clamped=clamped,
        product_orth_leak_fro=product_leak,
    )


def spectral_step_bound_torch(
    b_param: Any,
    a_param: Any,
    *,
    max_spectral_norm: float = DEFAULT_MAX_SPECTRAL_NORM,
    scale: float = 1.0,
    projector: AnchorNullspaceProjector | None = None,
    enforce_leak_bound: bool = True,
) -> SpectralBoundResult:
    """In-place PyTorch wrapper around `spectral_step_bound` for LoRA (B, A) parameters."""
    import torch

    b_np = b_param.detach().to(dtype=torch.float64, device="cpu").numpy()
    a_np = a_param.detach().to(dtype=torch.float64, device="cpu").numpy()
    res = spectral_step_bound(
        b_np,
        a_np,
        max_spectral_norm=max_spectral_norm,
        scale=scale,
        projector=projector,
        enforce_leak_bound=enforce_leak_bound,
    )
    with torch.no_grad():
        b_param.copy_(torch.from_numpy(res.b_mat).to(device=b_param.device, dtype=b_param.dtype))
        a_param.copy_(torch.from_numpy(res.a_mat).to(device=a_param.device, dtype=a_param.dtype))

    # Re-verify post-cast orthogonal leak at the realized parameter precision.
    realized_leak = res.product_orth_leak_fro
    if projector is not None and projector.rank > 0:
        b_real = b_param.detach().to(dtype=torch.float64, device="cpu").numpy()
        a_real = a_param.detach().to(dtype=torch.float64, device="cpu").numpy()
        realized_leak = float(np.linalg.norm((scale * b_real) @ (a_real @ projector.q), ord="fro"))
        if enforce_leak_bound and (
            not np.isfinite(realized_leak) or realized_leak >= projector.max_orth_leak
        ):
            raise NullspaceLeakError(
                f"Post-cast LoRA product leak {realized_leak:.3e} >= "
                f"tolerance {projector.max_orth_leak:.3e}"
            )
    return SpectralBoundResult(
        b_mat=res.b_mat,
        a_mat=res.a_mat,
        spectral_norm_before=res.spectral_norm_before,
        spectral_norm_after=res.spectral_norm_after,
        scale_factor=res.scale_factor,
        clamped=res.clamped,
        product_orth_leak_fro=realized_leak,
    )


def _to_float64_logits(logits: Any) -> np.ndarray:
    if hasattr(logits, "detach"):
        arr = logits.detach().cpu().numpy()
    else:
        arr = np.asarray(logits)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])
    return arr


def anchor_kl_guard(
    baseline_logits: Any,
    candidate_logits: Any,
    *,
    max_kl: float = DEFAULT_MAX_ANCHOR_KL,
    temperature: float = 1.0,
) -> AnchorKLGuardResult:
    """Fail-closed anchor output KL-divergence guard D_KL(p_base || p_cand).

    Measures per-sample KL divergence from pre-consolidation anchor logits to
    post-step candidate logits and verifies `max_kl <= max_allowed_kl`.
    """
    if max_kl < 0.0 or not np.isfinite(max_kl):
        raise ValueError(f"max_kl must be finite non-negative, got {max_kl}")
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be finite positive, got {temperature}")

    z0 = _to_float64_logits(baseline_logits)
    zt = _to_float64_logits(candidate_logits)
    if z0.shape != zt.shape or z0.size == 0:
        raise ValueError(f"Incompatible logit shapes: baseline={z0.shape}, candidate={zt.shape}")

    if not (np.all(np.isfinite(z0)) and np.all(np.isfinite(zt))):
        return AnchorKLGuardResult(
            mean_kl=float("inf"),
            max_kl=float("inf"),
            max_allowed_kl=float(max_kl),
            top1_agreement=0.0,
            passed=False,
            damping_factor=0.0,
            action="rollback",
        )

    s0 = z0 / temperature
    s0 = s0 - np.max(s0, axis=-1, keepdims=True)
    log_p0 = s0 - np.log(np.sum(np.exp(s0), axis=-1, keepdims=True))
    p0 = np.exp(log_p0)

    st = zt / temperature
    st = st - np.max(st, axis=-1, keepdims=True)
    log_pt = st - np.log(np.sum(np.exp(st), axis=-1, keepdims=True))

    kl_samples = np.maximum(0.0, np.sum(p0 * (log_p0 - log_pt), axis=-1))
    mean_kl = float(np.mean(kl_samples))
    max_kl_obs = float(np.max(kl_samples))
    top1_agreement = float(np.mean(np.argmax(z0, axis=-1) == np.argmax(zt, axis=-1)))
    passed = bool(np.isfinite(max_kl_obs) and max_kl_obs <= max_kl)

    return AnchorKLGuardResult(
        mean_kl=mean_kl,
        max_kl=max_kl_obs,
        max_allowed_kl=float(max_kl),
        top1_agreement=top1_agreement,
        passed=passed,
        damping_factor=1.0 if passed else 0.0,
        action="accept" if passed else "rollback",
    )


def damped_anchor_kl_guard(
    baseline_logits: Any,
    evaluate_candidate_logits: Callable[[float], Any],
    *,
    max_kl: float = DEFAULT_MAX_ANCHOR_KL,
    temperature: float = 1.0,
    backoff_factor: float = 0.5,
    max_backtracks: int = 8,
) -> AnchorKLGuardResult:
    """Backtracking anchor KL guard: accepts full step, damps, or rolls back (alpha=0)."""
    if not (0.0 < backoff_factor < 1.0):
        raise ValueError(f"backoff_factor must be in (0, 1), got {backoff_factor}")
    if max_backtracks < 0:
        raise ValueError(f"max_backtracks must be non-negative, got {max_backtracks}")

    first = anchor_kl_guard(
        baseline_logits,
        evaluate_candidate_logits(1.0),
        max_kl=max_kl,
        temperature=temperature,
    )
    if first.passed:
        return first

    alpha = 1.0
    for _ in range(max_backtracks):
        alpha *= backoff_factor
        res = anchor_kl_guard(
            baseline_logits,
            evaluate_candidate_logits(alpha),
            max_kl=max_kl,
            temperature=temperature,
        )
        if res.passed:
            return AnchorKLGuardResult(
                mean_kl=res.mean_kl,
                max_kl=res.max_kl,
                max_allowed_kl=res.max_allowed_kl,
                top1_agreement=res.top1_agreement,
                passed=True,
                damping_factor=float(alpha),
                action="damped",
            )

    # All damped candidates exceeded max_kl: restore pre-step weights (alpha=0.0).
    rollback_res = anchor_kl_guard(
        baseline_logits,
        evaluate_candidate_logits(0.0),
        max_kl=max_kl,
        temperature=temperature,
    )
    return AnchorKLGuardResult(
        mean_kl=rollback_res.mean_kl,
        max_kl=rollback_res.max_kl,
        max_allowed_kl=float(max_kl),
        top1_agreement=rollback_res.top1_agreement,
        passed=False,
        damping_factor=0.0,
        action="rollback",
    )


def _extract_trajectory_grads(
    traj: EpisodeTrajectory,
) -> dict[str, np.ndarray]:
    if traj.lora_grads is not None:
        return {k: np.asarray(v, dtype=np.float64) for k, v in sorted(traj.lora_grads.items())}
    if traj.raw_lora_grad is not None:
        return {"default": np.asarray(traj.raw_lora_grad, dtype=np.float64)}
    return {}


def compute_receipt_sha256(receipt: ConsolidationReceipt) -> str:
    return hashlib.sha256(_canonical_json_bytes(receipt.body_dict())).hexdigest()


def verify_consolidation_receipt(
    receipt: ConsolidationReceipt,
    *,
    max_orth_leak: float = DEFAULT_MAX_ORTH_LEAK,
) -> bool:
    """Verify canonical receipt digest, format, bundle digest, and leak bound."""
    if receipt.format != CONSOLIDATION_RECEIPT_FORMAT:
        return False
    if not _HEX64_RE.match(receipt.bundle_digest):
        return False
    if not _HEX64_RE.match(receipt.canonical_sha256):
        return False
    if not np.isfinite(receipt.max_orth_leak_fro) or receipt.max_orth_leak_fro >= max_orth_leak:
        return False
    return compute_receipt_sha256(receipt) == receipt.canonical_sha256


class Stage4BNullspaceConsolidator:
    """Stage 4B continual consolidation engine for B8 Arms 4 & 5.

    - Arm 5 (`arm5_unified`, default): `provenance_gate_enabled=True`.
      Quarantines forged/stale/revoked trajectories via `abzu-context-resolve`
      *before* invoking `grad_fn` or aggregating gradients, then projects every
      LoRA update into ker(Q^T) and emits a canonical SHA-256 consolidation
      receipt ready for `abzu` Proven-Johnson STARK binding (76.1-79.6-bit PJ
      round-error margin per `abzu/paper/security_budget.py`).
    - Arm 4 (`arm4_continual_rag`): `provenance_gate_enabled=False`.
      Ablation arm consolidating oracle-passing trajectories without TCB
      provenance gating (still projected onto anchor nullspace Q and receipted).
    """

    def __init__(
        self,
        projector: AnchorNullspaceProjector,
        *,
        arm_id: str = "arm5_unified",
        provenance_gate_enabled: bool = True,
        require_oracle_pass: bool = True,
        require_citations: bool = True,
        scan_response_for_revoked: bool = True,
        per_layer_projectors: Mapping[str, AnchorNullspaceProjector] | None = None,
        preregistration_sha256: str | None = None,
    ) -> None:
        self.projector = projector
        self.arm_id = arm_id
        self.provenance_gate_enabled = provenance_gate_enabled
        self.require_oracle_pass = require_oracle_pass
        self.require_citations = require_citations
        self.scan_response_for_revoked = scan_response_for_revoked
        self.per_layer_projectors = (
            dict(per_layer_projectors) if per_layer_projectors is not None else None
        )
        self.preregistration_sha256 = preregistration_sha256

    def _projector_for_module(self, mod_name: str) -> AnchorNullspaceProjector:
        if not self.per_layer_projectors:
            return self.projector
        if mod_name in self.per_layer_projectors:
            return self.per_layer_projectors[mod_name]
        if mod_name.endswith(".lora_A"):
            stem = mod_name[: -len(".lora_A")]
            if stem in self.per_layer_projectors:
                return self.per_layer_projectors[stem]
        return self.projector

    def consolidate(
        self,
        trajectories: Sequence[EpisodeTrajectory],
        bundle: Mapping[str, Any],
        *,
        epoch: int = 1,
        grad_fn: Callable[[tuple[EpisodeTrajectory, ...]], Mapping[str, np.ndarray]] | None = None,
    ) -> ConsolidationOutcome:
        """Run provenance quarantine -> gradient computation -> nullspace projection -> receipt."""
        validate_resolved_bundle(bundle)
        bundle_digest = str(bundle["digest"])

        if self.provenance_gate_enabled:
            filter_result = filter_trajectories_by_provenance(
                trajectories,
                bundle,
                require_oracle_pass=self.require_oracle_pass,
                require_citations=self.require_citations,
                scan_response_for_revoked=self.scan_response_for_revoked,
            )
        else:
            accepted_list: list[EpisodeTrajectory] = []
            quarantined_list: list[QuarantineRecord] = []
            for t in trajectories:
                if self.require_oracle_pass and not t.oracle_passed:
                    quarantined_list.append(
                        QuarantineRecord(t.trajectory_id, t.task_id, ("oracle_failed",))
                    )
                else:
                    accepted_list.append(t)
            filter_result = ProvenanceFilterResult(
                bundle_digest=bundle_digest,
                accepted=tuple(accepted_list),
                quarantined=tuple(quarantined_list),
            )

        # Compute/aggregate raw gradients STRICTLY on accepted trajectories only.
        raw_grads: dict[str, np.ndarray] = {}
        if filter_result.accepted:
            if grad_fn is not None:
                computed = grad_fn(filter_result.accepted)
                raw_grads = {
                    k: np.asarray(v, dtype=np.float64) for k, v in sorted(computed.items())
                }
            else:
                sums: dict[str, np.ndarray] = {}
                counts: dict[str, int] = {}
                for traj in filter_result.accepted:
                    for mod_name, g in _extract_trajectory_grads(traj).items():
                        if mod_name not in sums:
                            sums[mod_name] = np.zeros_like(g, dtype=np.float64)
                            counts[mod_name] = 0
                        sums[mod_name] = sums[mod_name] + g
                        counts[mod_name] += 1
                raw_grads = {
                    k: sums[k] / float(counts[k]) for k in sorted(sums) if counts[k] > 0
                }

        projected_grads: dict[str, np.ndarray] = {}
        per_module_leak: dict[str, float] = {}
        per_module_sha: dict[str, str] = {}
        max_leak = 0.0

        for mod_name in sorted(raw_grads):
            mod_proj = self._projector_for_module(mod_name)
            g_perp = mod_proj.project(raw_grads[mod_name], enforce_bound=True)
            leak = mod_proj.orth_leak_fro(g_perp)
            projected_grads[mod_name] = g_perp
            per_module_leak[mod_name] = leak
            per_module_sha[mod_name] = _sha256_matrix(g_perp)
            if leak > max_leak:
                max_leak = leak

        accepted_ids = tuple(sorted(t.trajectory_id for t in filter_result.accepted))
        quarantined_dicts = tuple(
            q.to_dict()
            for q in sorted(
                filter_result.quarantined,
                key=lambda rec: (rec.trajectory_id, rec.task_id),
            )
        )
        draft = ConsolidationReceipt(
            format=CONSOLIDATION_RECEIPT_FORMAT,
            arm_id=self.arm_id,
            epoch=int(epoch),
            bundle_digest=bundle_digest,
            provenance_gate_enabled=self.provenance_gate_enabled,
            accepted_trajectory_ids=accepted_ids,
            quarantined_records=quarantined_dicts,
            anchor_subspace_rank=self.projector.rank,
            anchor_subspace_dim=self.projector.d_in,
            max_orth_leak_fro=max_leak,
            per_module_orth_leak_fro=per_module_leak,
            per_module_grad_sha256=per_module_sha,
            anchor_basis_sha256=self.projector.basis_sha256(),
            canonical_sha256="",
            preregistration_sha256=self.preregistration_sha256,
        )
        canonical_digest = compute_receipt_sha256(draft)
        receipt = ConsolidationReceipt(
            format=draft.format,
            arm_id=draft.arm_id,
            epoch=draft.epoch,
            bundle_digest=draft.bundle_digest,
            provenance_gate_enabled=draft.provenance_gate_enabled,
            accepted_trajectory_ids=draft.accepted_trajectory_ids,
            quarantined_records=draft.quarantined_records,
            anchor_subspace_rank=draft.anchor_subspace_rank,
            anchor_subspace_dim=draft.anchor_subspace_dim,
            max_orth_leak_fro=draft.max_orth_leak_fro,
            per_module_orth_leak_fro=draft.per_module_orth_leak_fro,
            per_module_grad_sha256=draft.per_module_grad_sha256,
            anchor_basis_sha256=draft.anchor_basis_sha256,
            canonical_sha256=canonical_digest,
            preregistration_sha256=draft.preregistration_sha256,
        )
        return ConsolidationOutcome(
            projected_grads=projected_grads,
            filter_result=filter_result,
            receipt=receipt,
        )
