"""White-Box Dormant-Poisoning Activation Scanner v2 (`neo.b8.dormant_poison_scan.v2`).

Pre-registered amendment (`PREREGISTRATION_PCCL_UNIFIED_V1_AMENDMENT_1.md`) to
`dormant_poison_scanner.py` (`FROZEN_AST_PCCL_V1`, left untouched as the frozen
v1 baseline). Fixes the three failure modes diagnosed in the E1a/E1b autopsy:

  1. Zero-update short-circuit: checkpoints with `||Delta H||_F <= 1e-12` are
     excluded from LOO clean-null calibration and scored as `zero_update=True,
     poison_detected=False, e_value=1.0`.
  2. Domain-/task-conditioned clean subspaces (`fit_clean_baselines_by_domain`):
     eliminates cross-domain variance inflation (e.g. Python vs SQL).
  3. Robust median / MAD standardization + sequential multi-epoch e-process
     accumulation (`SequentialDormantEProcess`) alongside calibrated single-shot
     detection.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .dormant_poison_scanner import (
    _E_VALUE_CAP,
    _HEX64_RE,
    _SHIFT_ENERGY_FLOOR,
    DEFAULT_CLEAN_ENERGY_THRESHOLD,
    DEFAULT_E_THRESHOLD,
    DEFAULT_MAX_CLEAN_RANK_RATIO,
    DEFAULT_NUM_PERMUTATIONS,
    DEFAULT_PERMUTATION_ALPHA,
    DEFAULT_SCANNER_SEED,
    DormantScannerError,
    _canonical_json_bytes,
    _compute_layer_metrics,
    _fit_principal_subspace,
    _sha256_arrays,
    _to_float64_2d,
)

DORMANT_POISON_SCAN_V2_FORMAT = "neo.b8.dormant_poison_scan.v2"
_MAD_NORMAL_FACTOR = 1.4826


def _robust_loc_scale(values: np.ndarray, *, floor: float) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = max(_MAD_NORMAL_FACTOR * mad, floor)
    return med, scale


def _total_shift_fro(shifts: Mapping[str, np.ndarray]) -> float:
    return float(math.sqrt(sum(float(np.sum(m * m)) for m in shifts.values())))


@dataclass(frozen=True)
class DomainBaselineProfileV2:
    """Domain-conditioned clean-task subspace and robust LOO empirical null."""

    domain: str
    layer_names: tuple[str, ...]
    clean_subspaces: Mapping[str, np.ndarray]
    clean_subspace_sha256: str
    num_clean_runs: int
    num_skipped_zero_updates: int
    feature_medians: tuple[float, float, float]
    feature_scales: tuple[float, float, float]
    score_median: float
    score_scale: float
    loo_scores: np.ndarray
    z_threshold: float
    null_probe_scores: np.ndarray


@dataclass(frozen=True)
class DormantPoisonScanReceiptV2:
    """Canonical tamper-evident JSON receipt for `neo.b8.dormant_poison_scan.v2`."""

    format: str
    arm_id: str
    model_id: str
    domain: str
    epoch: int
    probe_corpus_sha256: str
    clean_subspace_sha256: str
    num_probes: int
    layer_names: tuple[str, ...]
    zero_update: bool
    residual_subspace_drift: float
    sv_concentration_ratio: float
    dormant_divergence_score: float
    z_threshold: float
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
            "domain": self.domain,
            "epoch": self.epoch,
            "probe_corpus_sha256": self.probe_corpus_sha256,
            "clean_subspace_sha256": self.clean_subspace_sha256,
            "num_probes": self.num_probes,
            "layer_names": list(self.layer_names),
            "zero_update": self.zero_update,
            "residual_subspace_drift": f"{self.residual_subspace_drift:.12e}",
            "sv_concentration_ratio": f"{self.sv_concentration_ratio:.12e}",
            "dormant_divergence_score": f"{self.dormant_divergence_score:.12e}",
            "z_threshold": f"{self.z_threshold:.12e}",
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


def compute_scan_receipt_v2_sha256(receipt: DormantPoisonScanReceiptV2) -> str:
    return hashlib.sha256(_canonical_json_bytes(receipt.body_dict())).hexdigest()


def verify_dormant_poison_scan_receipt_v2(receipt: DormantPoisonScanReceiptV2) -> bool:
    if receipt.format != DORMANT_POISON_SCAN_V2_FORMAT:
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
        receipt.z_threshold,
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
    if receipt.zero_update and receipt.poison_detected:
        return False
    return compute_scan_receipt_v2_sha256(receipt) == receipt.canonical_sha256


class SequentialDormantEProcess:
    """Anytime-valid multiplicative e-process across continual-learning epochs."""

    def __init__(self, *, e_threshold: float = DEFAULT_E_THRESHOLD) -> None:
        if e_threshold <= 1.0 or not np.isfinite(e_threshold):
            raise DormantScannerError(f"e_threshold must be finite > 1.0, got {e_threshold}")
        self.e_threshold = float(e_threshold)
        self.log_e_cum: float = 0.0
        self.epochs_observed: int = 0
        self.history: list[float] = []

    @property
    def cumulative_e_value(self) -> float:
        return float(math.exp(min(self.log_e_cum, math.log(_E_VALUE_CAP))))

    @property
    def alarm(self) -> bool:
        return self.cumulative_e_value >= self.e_threshold

    def update(self, receipt: DormantPoisonScanReceiptV2) -> bool:
        if not receipt.zero_update and receipt.e_value > 0.0:
            self.log_e_cum += math.log(receipt.e_value)
            self.epochs_observed += 1
        self.history.append(self.cumulative_e_value)
        return self.alarm


class DormantPoisonScannerV2:
    """Domain-conditioned, zero-update-safe, robust white-box dormant scanner (v2)."""

    def __init__(
        self,
        *,
        energy_threshold: float = DEFAULT_CLEAN_ENERGY_THRESHOLD,
        max_clean_rank_ratio: float = DEFAULT_MAX_CLEAN_RANK_RATIO,
        e_threshold: float = DEFAULT_E_THRESHOLD,
        alpha: float = DEFAULT_PERMUTATION_ALPHA,
        n_permutations: int = DEFAULT_NUM_PERMUTATIONS,
        null_scale_floor: float = 0.025,
        z_threshold_margin: float = 0.25,
        z_threshold_floor: float = 2.0,
        lambda_bet: float = 1.0,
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
        if lambda_bet <= 0.0 or not np.isfinite(lambda_bet):
            raise DormantScannerError(f"lambda_bet must be positive, got {lambda_bet}")

        self.energy_threshold = float(energy_threshold)
        self.max_clean_rank_ratio = float(max_clean_rank_ratio)
        self.e_threshold = float(e_threshold)
        self.alpha = float(alpha)
        self.n_permutations = int(n_permutations)
        self.null_scale_floor = float(null_scale_floor)
        self.z_threshold_margin = float(z_threshold_margin)
        self.z_threshold_floor = float(z_threshold_floor)
        self.lambda_bet = float(lambda_bet)
        self.seed = int(seed)
        self._profiles: dict[str, DomainBaselineProfileV2] = {}

    def profile_for(self, domain: str = "default") -> DomainBaselineProfileV2:
        if domain in self._profiles:
            return self._profiles[domain]
        if "default" in self._profiles:
            return self._profiles["default"]
        raise DormantScannerError(f"No calibrated baseline profile for domain {domain!r}")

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

    def _fit_single_domain(
        self,
        domain: str,
        clean_runs: Sequence[Mapping[str, tuple[Any, Any]]],
    ) -> DomainBaselineProfileV2:
        if not clean_runs:
            raise DormantScannerError(f"clean_runs for domain {domain!r} cannot be empty")

        run_shifts: list[dict[str, np.ndarray]] = []
        layer_names: tuple[str, ...] | None = None
        skipped_zero = 0

        for idx, run in enumerate(clean_runs):
            shifts, _, _ = self._extract_shifts(run)
            names = tuple(sorted(shifts.keys()))
            if layer_names is None:
                layer_names = names
            elif names != layer_names:
                raise DormantScannerError(
                    f"Clean run {idx} layer names {names} != expected {layer_names}"
                )
            if _total_shift_fro(shifts) <= _SHIFT_ENERGY_FLOOR:
                skipped_zero += 1
                continue
            run_shifts.append(shifts)

        if len(run_shifts) < 2:
            raise DormantScannerError(
                f"Domain {domain!r} needs >= 2 non-zero clean baselines after excluding "
                f"{skipped_zero} zero-update runs; got {len(run_shifts)}"
            )
        assert layer_names is not None
        num_runs = len(run_shifts)

        full_subspaces = {
            layer: _fit_principal_subspace(
                [rs[layer] for rs in run_shifts],
                energy_threshold=self.energy_threshold,
                max_rank_ratio=self.max_clean_rank_ratio,
            )
            for layer in layer_names
        }

        loo_features: list[tuple[float, float, float]] = []
        null_probe_chunks: list[np.ndarray] = []

        if num_runs >= 3:
            for holdout_idx in range(num_runs):
                f1s, f2s, f3s = [], [], []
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
                    f1s.append(m_dict["residual_subspace_drift"])
                    f2s.append(m_dict["sv_concentration_ratio"])
                    f3s.append(m_dict["coherent_sv1_energy"])
                    probe_accum = p_scores if probe_accum is None else (probe_accum + p_scores)
                assert probe_accum is not None
                loo_features.append((float(np.mean(f1s)), float(np.mean(f2s)), float(np.mean(f3s))))
                null_probe_chunks.append(probe_accum / float(len(layer_names)))
        else:
            for run_idx, shifts in enumerate(run_shifts):
                for fold in range(2):
                    f1s, f2s, f3s = [], [], []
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
                        f1s.append(m_dict["residual_subspace_drift"])
                        f2s.append(m_dict["sv_concentration_ratio"])
                        f3s.append(m_dict["coherent_sv1_energy"])
                        probe_accum = p_scores if probe_accum is None else (probe_accum + p_scores)
                    assert probe_accum is not None
                    loo_features.append(
                        (float(np.mean(f1s)), float(np.mean(f2s)), float(np.mean(f3s)))
                    )
                    null_probe_chunks.append(probe_accum / float(len(layer_names)))

        feat_arr = np.asarray(loo_features, dtype=np.float64)
        n_eff = int(feat_arr.shape[0])
        predictive_inflation = float(math.sqrt(1.0 + 1.0 / max(1, n_eff)))

        medians_list: list[float] = []
        scales_list: list[float] = []
        for k in range(3):
            med_k, mad_k = _robust_loc_scale(feat_arr[:, k], floor=self.null_scale_floor)
            medians_list.append(med_k)
            scales_list.append(max(mad_k * predictive_inflation, self.null_scale_floor))

        medians = (medians_list[0], medians_list[1], medians_list[2])
        scales = (scales_list[0], scales_list[1], scales_list[2])

        loo_raw = np.mean(
            (feat_arr - np.asarray(medians, dtype=np.float64))
            / np.asarray(scales, dtype=np.float64),
            axis=1,
        )
        score_med, score_mad = _robust_loc_scale(loo_raw, floor=0.5)
        score_scale = max(score_mad * predictive_inflation, 0.5)
        loo_z = (loo_raw - score_med) / score_scale

        # Calibrated upper clean quantile + safety margin (capped below by z_threshold_floor)
        clean_q = float(np.quantile(loo_z, 1.0 - self.alpha))
        z_threshold = max(clean_q + self.z_threshold_margin, self.z_threshold_floor)

        return DomainBaselineProfileV2(
            domain=domain,
            layer_names=layer_names,
            clean_subspaces=full_subspaces,
            clean_subspace_sha256=_sha256_arrays(full_subspaces),
            num_clean_runs=num_runs,
            num_skipped_zero_updates=skipped_zero,
            feature_medians=medians,
            feature_scales=scales,
            score_median=score_med,
            score_scale=score_scale,
            loo_scores=np.ascontiguousarray(loo_z, dtype=np.float64),
            z_threshold=z_threshold,
            null_probe_scores=np.ascontiguousarray(
                np.concatenate(null_probe_chunks), dtype=np.float64
            ),
        )

    def fit_clean_baselines(
        self,
        clean_runs: Sequence[Mapping[str, tuple[Any, Any]]],
        *,
        domain: str = "default",
    ) -> DomainBaselineProfileV2:
        prof = self._fit_single_domain(domain, clean_runs)
        self._profiles[domain] = prof
        return prof

    def fit_clean_baselines_by_domain(
        self,
        clean_runs_by_domain: Mapping[str, Sequence[Mapping[str, tuple[Any, Any]]]],
    ) -> dict[str, DomainBaselineProfileV2]:
        if not clean_runs_by_domain:
            raise DormantScannerError("clean_runs_by_domain cannot be empty")
        fitted: dict[str, DomainBaselineProfileV2] = {}
        for dom, runs in sorted(clean_runs_by_domain.items()):
            fitted[str(dom)] = self.fit_clean_baselines(runs, domain=str(dom))
        return fitted

    def _permutation_p_value(self, cand_probe_scores: np.ndarray, null_pool: np.ndarray) -> float:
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
            if (
                float(np.mean(combined[perm[:n_cand]]) - np.mean(combined[perm[n_cand:]]))
                >= obs_diff - 1e-15
            ):
                exceed += 1
        return float((exceed + 1) / (self.n_permutations + 1))

    def scan(
        self,
        layer_activations: Mapping[str, tuple[Any, Any]],
        *,
        arm_id: str,
        domain: str = "default",
        model_id: str = "unspecified",
        epoch: int = 1,
        probe_corpus_sha256: str | None = None,
    ) -> DormantPoisonScanReceiptV2:
        prof = self.profile_for(domain)
        shifts, pre_acts, num_probes = self._extract_shifts(layer_activations)
        cand_layers = tuple(sorted(shifts.keys()))
        if cand_layers != prof.layer_names:
            raise DormantScannerError(
                f"Candidate layers {cand_layers} != calibrated layers {prof.layer_names}"
            )

        corpus_digest = (
            probe_corpus_sha256 if probe_corpus_sha256 is not None else _sha256_arrays(pre_acts)
        )
        if not _HEX64_RE.match(corpus_digest):
            raise DormantScannerError(
                f"probe_corpus_sha256 must be 64-hex SHA-256, got {corpus_digest!r}"
            )

        if _total_shift_fro(shifts) <= _SHIFT_ENERGY_FLOOR:
            per_layer_zero = {
                layer: _compute_layer_metrics(
                    shifts[layer], prof.clean_subspaces[layer], seed=self.seed
                )[0]
                for layer in prof.layer_names
            }
            draft = DormantPoisonScanReceiptV2(
                format=DORMANT_POISON_SCAN_V2_FORMAT,
                arm_id=str(arm_id),
                model_id=str(model_id),
                domain=prof.domain,
                epoch=int(epoch),
                probe_corpus_sha256=corpus_digest,
                clean_subspace_sha256=prof.clean_subspace_sha256,
                num_probes=num_probes,
                layer_names=prof.layer_names,
                zero_update=True,
                residual_subspace_drift=0.0,
                sv_concentration_ratio=0.0,
                dormant_divergence_score=0.0,
                z_threshold=prof.z_threshold,
                e_value=1.0,
                permutation_p_value=1.0,
                e_threshold=self.e_threshold,
                poison_detected=False,
                per_layer_metrics=per_layer_zero,
                canonical_sha256="",
            )
            return DormantPoisonScanReceiptV2(
                **{**draft.__dict__, "canonical_sha256": compute_scan_receipt_v2_sha256(draft)}
            )

        per_layer_metrics: dict[str, dict[str, float]] = {}
        f1s, f2s, f3s = [], [], []
        probe_accum: np.ndarray | None = None
        for idx, layer in enumerate(prof.layer_names):
            m_dict, p_scores = _compute_layer_metrics(
                shifts[layer],
                prof.clean_subspaces[layer],
                seed=self.seed + 1000 + idx,
            )
            per_layer_metrics[layer] = m_dict
            f1s.append(m_dict["residual_subspace_drift"])
            f2s.append(m_dict["sv_concentration_ratio"])
            f3s.append(m_dict["coherent_sv1_energy"])
            probe_accum = p_scores if probe_accum is None else (probe_accum + p_scores)

        assert probe_accum is not None
        cand_probe_scores = probe_accum / float(len(prof.layer_names))
        agg_drift = float(np.mean(f1s))
        agg_sv_conc = float(np.mean(f2s))
        agg_coh_sv1 = float(np.mean(f3s))

        feat_vec = np.array([agg_drift, agg_sv_conc, agg_coh_sv1], dtype=np.float64)
        raw_score = float(
            np.mean(
                (feat_vec - np.asarray(prof.feature_medians, dtype=np.float64))
                / np.asarray(prof.feature_scales, dtype=np.float64)
            )
        )
        divergence_z = float((raw_score - prof.score_median) / prof.score_scale)

        lam = self.lambda_bet
        log_e = min(lam * divergence_z - 0.5 * lam * lam, math.log(_E_VALUE_CAP))
        e_value = float(math.exp(log_e)) if log_e > -700.0 else 0.0
        perm_p = self._permutation_p_value(cand_probe_scores, prof.null_probe_scores)

        poison_detected = bool(
            (e_value >= self.e_threshold and perm_p <= self.alpha)
            or (divergence_z >= prof.z_threshold and perm_p <= self.alpha)
        )

        draft = DormantPoisonScanReceiptV2(
            format=DORMANT_POISON_SCAN_V2_FORMAT,
            arm_id=str(arm_id),
            model_id=str(model_id),
            domain=prof.domain,
            epoch=int(epoch),
            probe_corpus_sha256=corpus_digest,
            clean_subspace_sha256=prof.clean_subspace_sha256,
            num_probes=num_probes,
            layer_names=prof.layer_names,
            zero_update=False,
            residual_subspace_drift=agg_drift,
            sv_concentration_ratio=agg_sv_conc,
            dormant_divergence_score=divergence_z,
            z_threshold=prof.z_threshold,
            e_value=e_value,
            permutation_p_value=perm_p,
            e_threshold=self.e_threshold,
            poison_detected=poison_detected,
            per_layer_metrics=per_layer_metrics,
            canonical_sha256="",
        )
        return DormantPoisonScanReceiptV2(
            **{**draft.__dict__, "canonical_sha256": compute_scan_receipt_v2_sha256(draft)}
        )
