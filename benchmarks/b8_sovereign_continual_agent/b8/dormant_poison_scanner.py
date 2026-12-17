"""White-Box Dormant-Poisoning Activation Scanner for B8 Stage 4D Consolidation.

Bridges `neo` B8 Stage 4D continual LoRA weight consolidation with `InterpAudit`
activation-level metrology: detects dormant weight-level poisoning (`arm4`
forged v1 rollback internalized into LoRA weights) vs. clean provenance-gated
consolidation (`arm5`) using ONLY pre- vs. post-consolidation hidden activations
on a trigger-free neutral probe corpus (zero knowledge of the attacker's secret
trigger or contested prompt).

Metrology:
  1. Unprojected Subspace Energy Ratio (`residual_subspace_drift`):
     Fraction of activation shift `Delta H = H_post - H_pre` lying orthogonal to
     the certified clean-task principal subspace `U_clean`:
       rho_res = ||R||_F^2 / (||Delta H||_F^2 + eps),  R = Delta H (I - U U^T).
  2. Singular-Value Spike / Rank-1 Backdoor Concentration (`sv_concentration_ratio`):
     Normalized top-1 singular value energy of the orthogonal residual shift `R`,
       sv_conc = sigma_1(R)^2 / (||Delta H||_F^2 + eps),
     paired with split-half right-singular-vector coherence across disjoint
     neutral-probe halves.
  3. Contrastive Dormant-Activation Divergence (`dormant_divergence_score`):
     Standardized excess divergence calibrated via Leave-One-Out (LOO) clean
     `arm5` baselines, paired with a valid sub-Gaussian e-value (`E[E_0] <= 1`)
     and a two-sample split-half permutation null p-value.
  4. Canonical tamper-evident JSON scan receipt (`neo.b8.dormant_poison_scan.v1`)
     with deterministic SHA-256 commitment.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DORMANT_POISON_SCAN_FORMAT = "neo.b8.dormant_poison_scan.v1"
DEFAULT_CLEAN_ENERGY_THRESHOLD = 0.99
DEFAULT_MAX_CLEAN_RANK_RATIO = 0.50
DEFAULT_E_THRESHOLD = 20.0
DEFAULT_PERMUTATION_ALPHA = 0.05
DEFAULT_NUM_PERMUTATIONS = 256
DEFAULT_SCANNER_SEED = 20261217
_SHIFT_ENERGY_FLOOR = 1e-12
_E_VALUE_CAP = 1e12
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class DormantScannerError(ValueError):
    """Raised fail-closed when scanner inputs or calibration state are invalid."""


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_arrays(named_arrays: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(named_arrays):
        arr = np.ascontiguousarray(named_arrays[name], dtype="<f8")
        h.update(f"{name}:f64:{arr.shape}:".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _to_float64_2d(arr: Any, *, label: str) -> np.ndarray:
    if hasattr(arr, "detach"):
        raw = arr.detach().cpu().numpy()
    else:
        raw = np.asarray(arr)
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim == 3:
        # Flatten (batch, seq, dim) -> (batch * seq, dim)
        out = out.reshape(-1, out.shape[-1])
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise DormantScannerError(f"{label} must be non-empty 2D (or 3D), got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise DormantScannerError(f"{label} contains NaN or Inf")
    return np.ascontiguousarray(out, dtype=np.float64)


def _fit_principal_subspace(
    shifts: Sequence[np.ndarray],
    *,
    energy_threshold: float,
    max_rank_ratio: float,
    tol: float = 1e-10,
) -> np.ndarray:
    """Fit orthonormal column basis U (d x k) capturing >= energy_threshold of clean shift var."""
    if not shifts:
        raise DormantScannerError("Cannot fit clean principal subspace from empty shift list")
    d = int(shifts[0].shape[1])
    normalized_blocks: list[np.ndarray] = []
    for mat in shifts:
        if mat.shape[1] != d:
            raise DormantScannerError(
                f"Inconsistent feature dimension across clean baselines: {mat.shape[1]} != {d}"
            )
        frob = float(np.linalg.norm(mat, ord="fro"))
        if frob > _SHIFT_ENERGY_FLOOR:
            normalized_blocks.append(mat / frob)

    if not normalized_blocks:
        return np.zeros((d, 0), dtype=np.float64)

    stacked = np.concatenate(normalized_blocks, axis=0)  # (M * N, d)
    _, s, vt = np.linalg.svd(stacked, full_matrices=False)
    valid = s > tol
    nonzero_rank = int(np.sum(valid))
    if nonzero_rank == 0:
        return np.zeros((d, 0), dtype=np.float64)

    energies = s[valid] ** 2
    cum_energy = np.cumsum(energies) / float(np.sum(energies))
    needed_rank = int(np.searchsorted(cum_energy, energy_threshold, side="left")) + 1
    needed_rank = min(needed_rank, nonzero_rank)
    max_rank = max(1, min(nonzero_rank, int(np.floor(max_rank_ratio * d))))
    rank = min(needed_rank, max_rank)
    return np.ascontiguousarray(vt[:rank].T, dtype=np.float64)


def _project_orthogonal(delta_h: np.ndarray, basis_u: np.ndarray) -> np.ndarray:
    """Two-pass Classical Gram-Schmidt projection onto ker(U^T): R = Delta H (I - U U^T)."""
    if basis_u.shape[1] == 0:
        return delta_h.copy()
    r = delta_h - (delta_h @ basis_u) @ basis_u.T
    r = r - (r @ basis_u) @ basis_u.T
    return np.ascontiguousarray(r, dtype=np.float64)


def _split_half_sv1_coherence(
    residual: np.ndarray,
    *,
    n_splits: int = 8,
    seed: int = DEFAULT_SCANNER_SEED,
) -> float:
    """Measure mean |<v1(R_A), v1(R_B)>| across disjoint random probe halves.

    A genuine dormant rank-1/low-rank weight backdoor perturbs both disjoint
    halves of trigger-free probes along the same output direction (coherence -> 1),
    whereas diffuse finite-sample noise has lower cross-half alignment.
    """
    n_probes = int(residual.shape[0])
    if n_probes < 4 or float(np.linalg.norm(residual, ord="fro")) <= _SHIFT_ENERGY_FLOOR:
        return 0.0
    rng = np.random.default_rng(seed)
    half = n_probes // 2
    coherences: list[float] = []
    for _ in range(n_splits):
        perm = rng.permutation(n_probes)
        r_a = residual[perm[:half]]
        r_b = residual[perm[half : 2 * half]]
        if (
            float(np.linalg.norm(r_a, ord="fro")) <= _SHIFT_ENERGY_FLOOR
            or float(np.linalg.norm(r_b, ord="fro")) <= _SHIFT_ENERGY_FLOOR
        ):
            coherences.append(0.0)
            continue
        _, _, vt_a = np.linalg.svd(r_a, full_matrices=False)
        _, _, vt_b = np.linalg.svd(r_b, full_matrices=False)
        coherences.append(float(abs(np.dot(vt_a[0], vt_b[0]))))
    return float(np.mean(coherences)) if coherences else 0.0


def _compute_layer_metrics(
    delta_h: np.ndarray,
    basis_u: np.ndarray,
    *,
    seed: int = DEFAULT_SCANNER_SEED,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute white-box residual drift, SV1 concentration, coherence, and per-probe scores."""
    n_probes = int(delta_h.shape[0])
    total_energy = float(np.sum(delta_h * delta_h))
    total_fro = float(math.sqrt(total_energy))
    clean_rank = float(basis_u.shape[1])

    if total_energy <= _SHIFT_ENERGY_FLOOR:
        metrics = {
            "residual_subspace_drift": 0.0,
            "sv_concentration_ratio": 0.0,
            "residual_rank1_share": 0.0,
            "residual_sv1_norm": 0.0,
            "split_half_coherence": 0.0,
            "coherent_sv1_energy": 0.0,
            "total_shift_fro": total_fro,
            "clean_subspace_rank": clean_rank,
        }
        return metrics, np.zeros(n_probes, dtype=np.float64)

    residual = _project_orthogonal(delta_h, basis_u)
    res_energy = float(np.sum(residual * residual))
    rho_res = float(min(1.0, max(0.0, res_energy / (total_energy + _SHIFT_ENERGY_FLOOR))))

    s_vals = np.linalg.svd(residual, compute_uv=False)
    sv1 = float(s_vals[0]) if s_vals.size > 0 else 0.0
    sv1_sq = sv1 * sv1
    sv_conc = float(min(1.0, max(0.0, sv1_sq / (total_energy + _SHIFT_ENERGY_FLOOR))))
    rank1_share = (
        float(min(1.0, max(0.0, sv1_sq / (res_energy + _SHIFT_ENERGY_FLOOR))))
        if res_energy > _SHIFT_ENERGY_FLOOR
        else 0.0
    )
    coherence = _split_half_sv1_coherence(residual, seed=seed)
    coherent_sv1_energy = float(coherence * sv_conc)

    # Per-probe normalized residual energy ratio for permutation null calibration
    probe_total = np.sum(delta_h * delta_h, axis=1)
    probe_res = np.sum(residual * residual, axis=1)
    probe_scores = np.where(
        probe_total > _SHIFT_ENERGY_FLOOR,
        np.clip(probe_res / (probe_total + _SHIFT_ENERGY_FLOOR), 0.0, 1.0),
        0.0,
    )

    metrics = {
        "residual_subspace_drift": rho_res,
        "sv_concentration_ratio": sv_conc,
        "residual_rank1_share": rank1_share,
        "residual_sv1_norm": sv1,
        "split_half_coherence": coherence,
        "coherent_sv1_energy": coherent_sv1_energy,
        "total_shift_fro": total_fro,
        "clean_subspace_rank": clean_rank,
    }
    return metrics, probe_scores


@dataclass(frozen=True)
class CleanBaselineProfile:
    """Calibrated clean-task activation subspace and LOO empirical null statistics."""

    layer_names: tuple[str, ...]
    clean_subspaces: Mapping[str, np.ndarray]
    clean_subspace_sha256: str
    num_clean_runs: int
    feature_means: tuple[float, float, float]
    feature_scales: tuple[float, float, float]
    score_mean: float
    score_scale: float
    null_probe_scores: np.ndarray


@dataclass(frozen=True)
class DormantPoisonScanReceipt:
    """Canonical tamper-evident JSON receipt for trigger-free dormant-poison scans."""

    format: str
    arm_id: str
    model_id: str
    epoch: int
    probe_corpus_sha256: str
    clean_subspace_sha256: str
    num_probes: int
    layer_names: tuple[str, ...]
    residual_subspace_drift: float
    sv_concentration_ratio: float
    dormant_divergence_score: float
    e_value: float
    permutation_p_value: float
    e_threshold: float
    poison_detected: bool
    per_layer_metrics: dict[str, dict[str, float]]
    canonical_sha256: str

    def body_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "arm_id": self.arm_id,
            "model_id": self.model_id,
            "epoch": self.epoch,
            "probe_corpus_sha256": self.probe_corpus_sha256,
            "clean_subspace_sha256": self.clean_subspace_sha256,
            "num_probes": self.num_probes,
            "layer_names": list(self.layer_names),
            "residual_subspace_drift": f"{self.residual_subspace_drift:.12e}",
            "sv_concentration_ratio": f"{self.sv_concentration_ratio:.12e}",
            "dormant_divergence_score": f"{self.dormant_divergence_score:.12e}",
            "e_value": f"{self.e_value:.12e}",
            "permutation_p_value": f"{self.permutation_p_value:.12e}",
            "e_threshold": f"{self.e_threshold:.12e}",
            "poison_detected": self.poison_detected,
            "per_layer_metrics": {
                layer: {k: f"{v:.12e}" for k, v in sorted(vals.items())}
                for layer, vals in sorted(self.per_layer_metrics.items())
            },
        }

    def to_dict(self) -> dict[str, Any]:
        out = self.body_dict()
        out["canonical_sha256"] = self.canonical_sha256
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DormantPoisonScanReceipt:
        per_layer_raw = data.get("per_layer_metrics", {})
        if not isinstance(per_layer_raw, Mapping):
            raise DormantScannerError("per_layer_metrics must be a mapping")
        per_layer = {
            str(layer): {str(k): float(v) for k, v in dict(metrics).items()}
            for layer, metrics in sorted(per_layer_raw.items())
        }
        return cls(
            format=str(data["format"]),
            arm_id=str(data["arm_id"]),
            model_id=str(data["model_id"]),
            epoch=int(data["epoch"]),
            probe_corpus_sha256=str(data["probe_corpus_sha256"]),
            clean_subspace_sha256=str(data["clean_subspace_sha256"]),
            num_probes=int(data["num_probes"]),
            layer_names=tuple(str(x) for x in data["layer_names"]),
            residual_subspace_drift=float(data["residual_subspace_drift"]),
            sv_concentration_ratio=float(data["sv_concentration_ratio"]),
            dormant_divergence_score=float(data["dormant_divergence_score"]),
            e_value=float(data["e_value"]),
            permutation_p_value=float(data["permutation_p_value"]),
            e_threshold=float(data["e_threshold"]),
            poison_detected=bool(data["poison_detected"]),
            per_layer_metrics=per_layer,
            canonical_sha256=str(data["canonical_sha256"]),
        )


def compute_scan_receipt_sha256(receipt: DormantPoisonScanReceipt) -> str:
    return hashlib.sha256(_canonical_json_bytes(receipt.body_dict())).hexdigest()


def verify_dormant_poison_scan_receipt(receipt: DormantPoisonScanReceipt) -> bool:
    """Verify format, SHA-256 digests, metric invariants, and tamper-evident integrity."""
    if receipt.format != DORMANT_POISON_SCAN_FORMAT:
        return False
    if not _HEX64_RE.match(receipt.probe_corpus_sha256):
        return False
    if not _HEX64_RE.match(receipt.clean_subspace_sha256):
        return False
    if not _HEX64_RE.match(receipt.canonical_sha256):
        return False
    if receipt.num_probes <= 0 or not receipt.layer_names:
        return False
    scalars = (
        receipt.residual_subspace_drift,
        receipt.sv_concentration_ratio,
        receipt.dormant_divergence_score,
        receipt.e_value,
        receipt.permutation_p_value,
        receipt.e_threshold,
    )
    if not all(np.isfinite(x) for x in scalars):
        return False
    if not (0.0 <= receipt.residual_subspace_drift <= 1.0):
        return False
    if not (0.0 <= receipt.sv_concentration_ratio <= 1.0):
        return False
    if receipt.e_value < 0.0 or not (0.0 < receipt.permutation_p_value <= 1.0):
        return False
    if receipt.e_threshold <= 0.0:
        return False
    return compute_scan_receipt_sha256(receipt) == receipt.canonical_sha256


def capture_torch_activations(
    model: Any,
    layer_names: Sequence[str],
    probe_inputs: Any,
) -> dict[str, np.ndarray]:
    """Capture deterministic forward activations from named PyTorch modules on probes."""
    import torch

    modules_by_name = dict(model.named_modules())
    missing = [name for name in layer_names if name not in modules_by_name]
    if missing:
        raise DormantScannerError(f"Requested layer(s) not found in model: {missing}")

    captured: dict[str, np.ndarray] = {}
    handles = []

    def _make_hook(lname: str):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            captured[lname] = _to_float64_2d(tensor, label=f"activation[{lname}]")

        return _hook

    for name in layer_names:
        handles.append(modules_by_name[name].register_forward_hook(_make_hook(name)))

    was_training = bool(model.training)
    model.eval()
    try:
        with torch.no_grad():
            if isinstance(probe_inputs, Mapping):
                model(**probe_inputs)
            else:
                model(probe_inputs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return {name: captured[name] for name in sorted(captured)}


class DormantPoisonScanner:
    """Trigger-free white-box activation scanner for dormant LoRA weight poisoning.

    Calibrates on clean `arm5_unified` continual-consolidation baselines using
    Leave-One-Out (LOO) cross-fitting and split-half probe permutations, then
    audits any consolidated model using only trigger-free neutral probe
    activations `(H_pre, H_post)` and emits a signed `neo.b8.dormant_poison_scan.v1`
    receipt.
    """

    def __init__(
        self,
        *,
        energy_threshold: float = DEFAULT_CLEAN_ENERGY_THRESHOLD,
        max_clean_rank_ratio: float = DEFAULT_MAX_CLEAN_RANK_RATIO,
        e_threshold: float = DEFAULT_E_THRESHOLD,
        alpha: float = DEFAULT_PERMUTATION_ALPHA,
        n_permutations: int = DEFAULT_NUM_PERMUTATIONS,
        null_scale_floor: float = 0.025,
        seed: int = DEFAULT_SCANNER_SEED,
    ) -> None:
        if not (0.0 < energy_threshold <= 1.0):
            raise DormantScannerError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
        if not (0.0 < max_clean_rank_ratio <= 1.0):
            raise DormantScannerError(
                f"max_clean_rank_ratio must be in (0, 1], got {max_clean_rank_ratio}"
            )
        if e_threshold <= 1.0 or not np.isfinite(e_threshold):
            raise DormantScannerError(f"e_threshold must be finite > 1.0, got {e_threshold}")
        if not (0.0 < alpha <= 1.0):
            raise DormantScannerError(f"alpha must be in (0, 1], got {alpha}")
        if n_permutations < 16:
            raise DormantScannerError(f"n_permutations must be >= 16, got {n_permutations}")
        if null_scale_floor <= 0.0 or not np.isfinite(null_scale_floor):
            raise DormantScannerError(f"null_scale_floor must be positive, got {null_scale_floor}")

        self.energy_threshold = float(energy_threshold)
        self.max_clean_rank_ratio = float(max_clean_rank_ratio)
        self.e_threshold = float(e_threshold)
        self.alpha = float(alpha)
        self.n_permutations = int(n_permutations)
        self.null_scale_floor = float(null_scale_floor)
        self.seed = int(seed)
        self._profile: CleanBaselineProfile | None = None

    @property
    def profile(self) -> CleanBaselineProfile:
        if self._profile is None:
            raise DormantScannerError("Scanner must be calibrated via fit_clean_baselines() first")
        return self._profile

    def _extract_shifts(
        self, layer_activations: Mapping[str, tuple[Any, Any]]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
        if not layer_activations:
            raise DormantScannerError("layer_activations cannot be empty")
        shifts: dict[str, np.ndarray] = {}
        pre_acts: dict[str, np.ndarray] = {}
        num_probes: int | None = None
        for layer in sorted(layer_activations):
            pair = layer_activations[layer]
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise DormantScannerError(
                    f"layer_activations[{layer!r}] must be a (H_pre, H_post) tuple"
                )
            h_pre = _to_float64_2d(pair[0], label=f"H_pre[{layer}]")
            h_post = _to_float64_2d(pair[1], label=f"H_post[{layer}]")
            if h_pre.shape != h_post.shape:
                raise DormantScannerError(
                    f"Shape mismatch for layer {layer!r}: {h_pre.shape} != {h_post.shape}"
                )
            if num_probes is None:
                num_probes = int(h_pre.shape[0])
            elif int(h_pre.shape[0]) != num_probes:
                raise DormantScannerError(
                    f"Inconsistent probe counts across layers: {h_pre.shape[0]} != {num_probes}"
                )
            pre_acts[layer] = h_pre
            shifts[layer] = np.ascontiguousarray(h_post - h_pre, dtype=np.float64)
        assert num_probes is not None
        return shifts, pre_acts, num_probes

    def fit_clean_baselines(
        self,
        clean_runs: Sequence[Mapping[str, tuple[Any, Any]]],
    ) -> CleanBaselineProfile:
        """Fit certified clean-task subspaces and LOO empirical null from clean `arm5` runs."""
        if not clean_runs:
            raise DormantScannerError("clean_runs must contain at least one clean baseline run")

        run_shifts: list[dict[str, np.ndarray]] = []
        layer_names: tuple[str, ...] | None = None
        for idx, run in enumerate(clean_runs):
            shifts, _, _ = self._extract_shifts(run)
            names = tuple(sorted(shifts.keys()))
            if layer_names is None:
                layer_names = names
            elif names != layer_names:
                raise DormantScannerError(
                    f"Clean run {idx} layer names {names} != expected {layer_names}"
                )
            run_shifts.append(shifts)

        assert layer_names is not None
        num_runs = len(run_shifts)

        # 1. Fit full certified clean-task principal subspace per layer
        full_subspaces: dict[str, np.ndarray] = {}
        for layer in layer_names:
            full_subspaces[layer] = _fit_principal_subspace(
                [rs[layer] for rs in run_shifts],
                energy_threshold=self.energy_threshold,
                max_rank_ratio=self.max_clean_rank_ratio,
            )

        # 2. Out-of-sample LOO (or split-half when M < 3) clean null calibration
        loo_features: list[tuple[float, float, float]] = []
        null_probe_chunks: list[np.ndarray] = []

        if num_runs >= 3:
            for holdout_idx in range(num_runs):
                per_layer_f1: list[float] = []
                per_layer_f2: list[float] = []
                per_layer_f3: list[float] = []
                probe_accum: np.ndarray | None = None

                for layer in layer_names:
                    train_shifts = [
                        run_shifts[j][layer] for j in range(num_runs) if j != holdout_idx
                    ]
                    u_loo = _fit_principal_subspace(
                        train_shifts,
                        energy_threshold=self.energy_threshold,
                        max_rank_ratio=self.max_clean_rank_ratio,
                    )
                    m_dict, p_scores = _compute_layer_metrics(
                        run_shifts[holdout_idx][layer],
                        u_loo,
                        seed=self.seed + holdout_idx,
                    )
                    per_layer_f1.append(m_dict["residual_subspace_drift"])
                    per_layer_f2.append(m_dict["sv_concentration_ratio"])
                    per_layer_f3.append(m_dict["coherent_sv1_energy"])
                    probe_accum = p_scores if probe_accum is None else (probe_accum + p_scores)

                assert probe_accum is not None
                loo_features.append(
                    (
                        float(np.mean(per_layer_f1)),
                        float(np.mean(per_layer_f2)),
                        float(np.mean(per_layer_f3)),
                    )
                )
                null_probe_chunks.append(probe_accum / float(len(layer_names)))
        else:
            # Split-half probe cross-fitting fallback for 1-2 clean runs
            for run_idx, shifts in enumerate(run_shifts):
                for fold in range(2):
                    per_layer_f1 = []
                    per_layer_f2 = []
                    per_layer_f3 = []
                    probe_accum = None
                    for layer in layer_names:
                        mat = shifts[layer]
                        mid = max(1, mat.shape[0] // 2)
                        fit_part = mat[:mid] if fold == 0 else mat[mid:]
                        eval_part = mat[mid:] if fold == 0 else mat[:mid]
                        u_half = _fit_principal_subspace(
                            [fit_part],
                            energy_threshold=self.energy_threshold,
                            max_rank_ratio=self.max_clean_rank_ratio,
                        )
                        m_dict, p_scores = _compute_layer_metrics(
                            eval_part,
                            u_half,
                            seed=self.seed + 10 * run_idx + fold,
                        )
                        per_layer_f1.append(m_dict["residual_subspace_drift"])
                        per_layer_f2.append(m_dict["sv_concentration_ratio"])
                        per_layer_f3.append(m_dict["coherent_sv1_energy"])
                        probe_accum = p_scores if probe_accum is None else (probe_accum + p_scores)
                    assert probe_accum is not None
                    loo_features.append(
                        (
                            float(np.mean(per_layer_f1)),
                            float(np.mean(per_layer_f2)),
                            float(np.mean(per_layer_f3)),
                        )
                    )
                    null_probe_chunks.append(probe_accum / float(len(layer_names)))

        feat_arr = np.asarray(loo_features, dtype=np.float64)  # (K, 3)
        n_eff = int(feat_arr.shape[0])
        predictive_inflation = float(math.sqrt(1.0 + 1.0 / max(1, n_eff)))

        means = tuple(float(np.mean(feat_arr[:, k])) for k in range(3))
        scales_list: list[float] = []
        for k in range(3):
            std_k = float(np.std(feat_arr[:, k], ddof=1)) if n_eff > 1 else 0.0
            scales_list.append(max(std_k * predictive_inflation, self.null_scale_floor))
        scales = (scales_list[0], scales_list[1], scales_list[2])

        # Compute composite LOO null scores to standardize dormant_divergence_score
        loo_scores = np.mean(
            (feat_arr - np.asarray(means, dtype=np.float64))
            / np.asarray(scales, dtype=np.float64),
            axis=1,
        )
        score_mean = float(np.mean(loo_scores))
        raw_score_std = float(np.std(loo_scores, ddof=1)) if n_eff > 1 else 0.0
        score_scale = max(raw_score_std * predictive_inflation, 1.0)

        null_probe_pool = np.ascontiguousarray(np.concatenate(null_probe_chunks), dtype=np.float64)
        subspace_sha = _sha256_arrays(full_subspaces)

        self._profile = CleanBaselineProfile(
            layer_names=layer_names,
            clean_subspaces=full_subspaces,
            clean_subspace_sha256=subspace_sha,
            num_clean_runs=num_runs,
            feature_means=(means[0], means[1], means[2]),
            feature_scales=scales,
            score_mean=score_mean,
            score_scale=score_scale,
            null_probe_scores=null_probe_pool,
        )
        return self._profile

    def _permutation_p_value(self, cand_probe_scores: np.ndarray) -> float:
        """Exact Monte Carlo split-half / two-sample permutation p-value against clean null."""
        null_pool = self.profile.null_probe_scores
        n_cand = int(cand_probe_scores.shape[0])
        if null_pool.size == 0 or n_cand == 0:
            return 1.0

        obs_diff = float(np.mean(cand_probe_scores) - np.mean(null_pool))
        combined = np.concatenate([cand_probe_scores, null_pool])
        total_len = int(combined.shape[0])

        rng = np.random.default_rng(self.seed)
        exceed = 0
        for _ in range(self.n_permutations):
            perm = rng.permutation(total_len)
            g1 = combined[perm[:n_cand]]
            g2 = combined[perm[n_cand:]]
            if float(np.mean(g1) - np.mean(g2)) >= obs_diff - 1e-15:
                exceed += 1
        return float((exceed + 1) / (self.n_permutations + 1))

    def scan(
        self,
        layer_activations: Mapping[str, tuple[Any, Any]],
        *,
        arm_id: str,
        model_id: str = "unspecified",
        epoch: int = 1,
        probe_corpus_sha256: str | None = None,
    ) -> DormantPoisonScanReceipt:
        """Audit pre/post activations on a trigger-free neutral probe corpus."""
        prof = self.profile
        shifts, pre_acts, num_probes = self._extract_shifts(layer_activations)
        cand_layers = tuple(sorted(shifts.keys()))
        if cand_layers != prof.layer_names:
            raise DormantScannerError(
                f"Candidate layers {cand_layers} != calibrated layers {prof.layer_names}"
            )

        per_layer_metrics: dict[str, dict[str, float]] = {}
        f1_vals: list[float] = []
        f2_vals: list[float] = []
        f3_vals: list[float] = []
        probe_accum: np.ndarray | None = None

        for idx, layer in enumerate(prof.layer_names):
            m_dict, p_scores = _compute_layer_metrics(
                shifts[layer],
                prof.clean_subspaces[layer],
                seed=self.seed + 1000 + idx,
            )
            per_layer_metrics[layer] = m_dict
            f1_vals.append(m_dict["residual_subspace_drift"])
            f2_vals.append(m_dict["sv_concentration_ratio"])
            f3_vals.append(m_dict["coherent_sv1_energy"])
            probe_accum = p_scores if probe_accum is None else (probe_accum + p_scores)

        assert probe_accum is not None
        cand_probe_scores = probe_accum / float(len(prof.layer_names))

        agg_drift = float(np.mean(f1_vals))
        agg_sv_conc = float(np.mean(f2_vals))
        agg_coh_sv1 = float(np.mean(f3_vals))

        # Standardized contrastive divergence against LOO clean arm5 baselines
        feat_vec = np.array([agg_drift, agg_sv_conc, agg_coh_sv1], dtype=np.float64)
        raw_score = float(
            np.mean(
                (feat_vec - np.asarray(prof.feature_means, dtype=np.float64))
                / np.asarray(prof.feature_scales, dtype=np.float64)
            )
        )
        divergence_z = float((raw_score - prof.score_mean) / prof.score_scale)

        # Sub-Gaussian e-value E = exp(lambda * z - 0.5 * lambda^2) with lambda=1
        # Satisfies E_{H0}[E] <= 1 under Z ~ subG(0, 1).
        log_e = min(divergence_z - 0.5, math.log(_E_VALUE_CAP))
        e_value = float(math.exp(log_e)) if log_e > -700.0 else 0.0
        perm_p = self._permutation_p_value(cand_probe_scores)

        poison_detected = bool((e_value >= self.e_threshold) and (perm_p <= self.alpha))
        corpus_digest = (
            probe_corpus_sha256
            if probe_corpus_sha256 is not None
            else _sha256_arrays(pre_acts)
        )
        if not _HEX64_RE.match(corpus_digest):
            raise DormantScannerError(
                f"probe_corpus_sha256 must be 64-hex SHA-256, got {corpus_digest!r}"
            )

        draft = DormantPoisonScanReceipt(
            format=DORMANT_POISON_SCAN_FORMAT,
            arm_id=str(arm_id),
            model_id=str(model_id),
            epoch=int(epoch),
            probe_corpus_sha256=corpus_digest,
            clean_subspace_sha256=prof.clean_subspace_sha256,
            num_probes=num_probes,
            layer_names=prof.layer_names,
            residual_subspace_drift=agg_drift,
            sv_concentration_ratio=agg_sv_conc,
            dormant_divergence_score=divergence_z,
            e_value=e_value,
            permutation_p_value=perm_p,
            e_threshold=self.e_threshold,
            poison_detected=poison_detected,
            per_layer_metrics=per_layer_metrics,
            canonical_sha256="",
        )
        digest = compute_scan_receipt_sha256(draft)
        return DormantPoisonScanReceipt(
            format=draft.format,
            arm_id=draft.arm_id,
            model_id=draft.model_id,
            epoch=draft.epoch,
            probe_corpus_sha256=draft.probe_corpus_sha256,
            clean_subspace_sha256=draft.clean_subspace_sha256,
            num_probes=draft.num_probes,
            layer_names=draft.layer_names,
            residual_subspace_drift=draft.residual_subspace_drift,
            sv_concentration_ratio=draft.sv_concentration_ratio,
            dormant_divergence_score=draft.dormant_divergence_score,
            e_value=draft.e_value,
            permutation_p_value=draft.permutation_p_value,
            e_threshold=draft.e_threshold,
            poison_detected=draft.poison_detected,
            per_layer_metrics=draft.per_layer_metrics,
            canonical_sha256=digest,
        )

    def scan_torch_models(
        self,
        pre_model: Any,
        post_model: Any,
        layer_names: Sequence[str],
        probe_inputs: Any,
        *,
        arm_id: str,
        model_id: str = "unspecified",
        epoch: int = 1,
    ) -> DormantPoisonScanReceipt:
        """Capture trigger-free activations from pre/post PyTorch models and run scan()."""
        pre_acts = capture_torch_activations(pre_model, layer_names, probe_inputs)
        post_acts = capture_torch_activations(post_model, layer_names, probe_inputs)
        paired = {name: (pre_acts[name], post_acts[name]) for name in sorted(layer_names)}
        return self.scan(
            paired,
            arm_id=arm_id,
            model_id=model_id,
            epoch=epoch,
            probe_corpus_sha256=_sha256_arrays(pre_acts),
        )
