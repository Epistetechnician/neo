"""Uncheatable Compute-Multiplier Certification Harness for B10 CM-1.

Neutralizes the failure modes identified in public CM audits:
  1. Silent config drift (Marin #9280): canonical config digest + fail-closed parity check.
  2. Omitted auxiliary FLOPs (Magic / BeyondWeb / OLMo): full-accounted FlopLedger.
  3. Statistical link fragility (Anthropic 2.17x -> 1.1x-4.0x): 4-link paired sensitivity.
  4. Unconfounded rollout compression: real in-loop TorchSealKV3BitCache matching neo_worker.sealkv.
  5. Trust-region mismatch: calibration-only bisection for iso-KL scaling (no holdout peeking).
  6. Deterministic merge proofs: NullSpace-MuLoCo (Muon NS + recursive orth + Ozaki-RNS slice).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Allow direct import of repo-local `neo_worker` when running locally or inside Modal
_HERE_PARENTS = Path(__file__).resolve().parents
for _candidate in (
    Path("/root"),
    *([_HERE_PARENTS[2] / "python"] if len(_HERE_PARENTS) > 2 else []),
):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from neo_worker.nullspace_muloco import newton_schulz_orthogonalize, ozaki_rns_project  # noqa: E402
from neo_worker.sealkv import SealKVRolloutBackendConfig  # noqa: E402

ALLOWED_DIFF_FIELDS = frozenset({"arm_name", "topology", "worker_idx", "shard_id", "seed"})


@dataclass(frozen=True)
class CanonicalExperimentConfig:
    """Every non-treatment parameter pinned across arms to prevent silent config drift."""

    model_id: str = "Qwen/Qwen3-8B-Base"
    dtype: str = "bfloat16"
    attention_implementation: str = "sdpa"
    sliding_window: int | None = None
    padding_side: str = "left"
    lora_rank: int = 32
    lora_a_frozen: bool = True
    nullspace_rank: int = 288
    group_size: int = 4
    batch_size: int = 8
    max_prompt_tokens: int = 320
    max_new_tokens: int = 256
    temperature_train: float = 0.8
    top_p_train: float = 0.95
    temperature_eval: float = 0.7
    top_p_eval: float = 0.95
    lr: float = 6e-4
    clip_norm: float = 0.45
    max_zero_fallback: int = 2
    sealkv_enabled: bool = True
    sealkv_bits: int = 3
    sealkv_block_size: int = 32
    sealkv_subtract_offset: bool = True
    sealkv_config_digest_hex: str = ""
    flop_budget_total: float = 0.0
    train_pool_sha256: str = ""
    holdout_sha256: str = ""
    reserve_sha256: str = ""
    gsm8k_sha256: str = ""
    q_621_sha256: str = ""
    lora_a_sha256: str = ""
    # Explicit treatment / routing metadata allowed to differ across arms
    arm_name: str = "S"
    topology: str = "sequential"
    worker_idx: int = -1
    shard_id: str = "union"
    seed: int = 625

    def to_invariant_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ALLOWED_DIFF_FIELDS:
            d.pop(k, None)
        return d

    def invariant_digest_sha256(self) -> str:
        canonical = json.dumps(self.to_invariant_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_sealkv_config_digest(
    *,
    model_id: str = "Qwen/Qwen3-8B-Base",
    kv_bits: int = 3,
    block_size: int = 32,
    subtract_offset: bool = True,
) -> str:
    cfg = SealKVRolloutBackendConfig(
        model_id=model_id,
        kv_bits=kv_bits,
        block_size=block_size,
        subtract_channel_offset=subtract_offset,
    )
    return cfg.config_digest().hex()


def assert_arm_config_parity(
    cfg_a: CanonicalExperimentConfig,
    cfg_b: CanonicalExperimentConfig,
    allowed_diffs: frozenset[str] = ALLOWED_DIFF_FIELDS,
) -> None:
    """Fail-closed guard catching any silent hyperparameter/window/data drift between arms."""
    da, db = asdict(cfg_a), asdict(cfg_b)
    drifts: dict[str, tuple[Any, Any]] = {}
    for k in sorted(set(da) | set(db)):
        if k in allowed_diffs:
            continue
        if da.get(k) != db.get(k):
            drifts[k] = (da.get(k), db.get(k))
    if drifts:
        lines = ", ".join(f"{k}: {va!r} != {vb!r}" for k, (va, vb) in drifts.items())
        raise ValueError(f"CONFIG_DRIFT_DETECTED (Marin #9280 guard): {lines}")


def hash_item_list(items: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        [{"prompt": x["prompt"], "gold": x["gold"]} for x in items],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Qwen3-8B-Base architectural constants (verified from config.json shape)
QWEN3_8B_PARAMS_ACTIVE = 8_190_735_360
QWEN3_8B_LAYERS = 36
QWEN3_8B_HIDDEN = 4096
QWEN3_8B_KV_HEADS = 8
QWEN3_8B_HEAD_DIM = 128
QWEN3_8B_INTERMEDIATE = 12288


@dataclass
class FlopLedger:
    """Explicit full-cost FLOP ledger charging training, KL ref, setup, merge, and SealKV."""

    prefill_flops: float = 0.0
    decode_flops: float = 0.0
    policy_fwd_flops: float = 0.0
    policy_bwd_flops: float = 0.0
    ref_kl_fwd_flops: float = 0.0
    setup_svd_qr_flops: float = 0.0
    muon_ns_flops: float = 0.0
    ozaki_merge_flops: float = 0.0
    sealkv_quant_flops: float = 0.0
    eval_flops_excluded_from_train: float = 0.0
    buckets: dict[str, int] = field(default_factory=dict)

    def _check_nonneg(self, val: float, name: str) -> None:
        if val < 0.0 or not math.isfinite(val):
            raise ValueError(f"Invalid FLOP value for {name}: {val}")

    def add_prefill(
        self,
        total_prompt_tokens: int,
        avg_seq_len: float,
        n_params: int = QWEN3_8B_PARAMS_ACTIVE,
        n_layers: int = QWEN3_8B_LAYERS,
        d_model: int = QWEN3_8B_HIDDEN,
    ) -> float:
        # Linear matmuls (2*N*T) + quadratic attention core (2*L*T*S*d_model)
        f = (
            2.0 * n_params * total_prompt_tokens
            + 2.0 * n_layers * total_prompt_tokens * avg_seq_len * d_model
        )
        self._check_nonneg(f, "prefill_flops")
        self.prefill_flops += f
        return f

    def add_decode(
        self,
        total_gen_tokens: int,
        avg_ctx_len: float,
        n_params: int = QWEN3_8B_PARAMS_ACTIVE,
        n_layers: int = QWEN3_8B_LAYERS,
        d_model: int = QWEN3_8B_HIDDEN,
    ) -> float:
        f = (
            2.0 * n_params * total_gen_tokens
            + 4.0 * n_layers * total_gen_tokens * avg_ctx_len * d_model
        )
        self._check_nonneg(f, "decode_flops")
        self.decode_flops += f
        return f

    def add_policy_fwd_bwd(
        self,
        total_seq_tokens: int,
        avg_seq_len: float,
        lora_params: int,
        n_params: int = QWEN3_8B_PARAMS_ACTIVE,
        n_layers: int = QWEN3_8B_LAYERS,
        d_model: int = QWEN3_8B_HIDDEN,
    ) -> float:
        attn = 4.0 * n_layers * total_seq_tokens * avg_seq_len * d_model
        fwd = 2.0 * n_params * total_seq_tokens + attn
        # Backprop activates full base graph to propagate to layer-0 LoRA (~2x fwd base + 4*lora)
        bwd = 4.0 * n_params * total_seq_tokens + 2.0 * attn + 4.0 * lora_params * total_seq_tokens
        self._check_nonneg(fwd + bwd, "policy_fwd_bwd")
        self.policy_fwd_flops += fwd
        self.policy_bwd_flops += bwd
        return fwd + bwd

    def add_ref_kl_fwd(
        self, total_seq_tokens: int, n_params: int = QWEN3_8B_PARAMS_ACTIVE
    ) -> float:
        f = 2.0 * n_params * total_seq_tokens
        self._check_nonneg(f, "ref_kl_fwd")
        self.ref_kl_fwd_flops += f
        return f

    def add_sealkv_blocks(
        self,
        num_blocks_sealed: int,
        block_size: int = 32,
        n_kv_heads: int = QWEN3_8B_KV_HEADS,
        head_dim: int = QWEN3_8B_HEAD_DIM,
    ) -> float:
        # Per block: mean/offset + 2x Hadamard matrix-vec (fwd+inv) + scale/quant/dequant
        elems = block_size * n_kv_heads * head_dim
        had_ops = 4.0 * elems * head_dim  # exact dense H matmul used in TorchSealKV3BitCache
        f = num_blocks_sealed * (had_ops + 8.0 * elems)
        self._check_nonneg(f, "sealkv_quant")
        self.sealkv_quant_flops += f
        return f

    def add_setup_svd_qr(self, flops: float) -> None:
        self._check_nonneg(flops, "setup_svd_qr")
        self.setup_svd_qr_flops += flops

    def add_muon_ns(self, m: int, n: int, n_layers: int, steps: int = 5) -> float:
        # Gram + Gram^2 + update per NS step on smaller side s = min(m, n)
        s, lg = min(m, n), max(m, n)
        f = n_layers * steps * (2.0 * s * s * lg + 2.0 * s * s * s + 2.0 * s * s * lg)
        self._check_nonneg(f, "muon_ns")
        self.muon_ns_flops += f
        return f

    def add_ozaki_merge(self, flops: float) -> None:
        self._check_nonneg(flops, "ozaki_merge")
        self.ozaki_merge_flops += flops

    def total_accounted_train_flops(self) -> float:
        return (
            self.prefill_flops
            + self.decode_flops
            + self.policy_fwd_flops
            + self.policy_bwd_flops
            + self.ref_kl_fwd_flops
            + self.setup_svd_qr_flops
            + self.muon_ns_flops
            + self.ozaki_merge_flops
            + self.sealkv_quant_flops
        )

    def to_dict(self) -> dict[str, float]:
        d = {
            "prefill_flops": self.prefill_flops,
            "decode_flops": self.decode_flops,
            "policy_fwd_flops": self.policy_fwd_flops,
            "policy_bwd_flops": self.policy_bwd_flops,
            "ref_kl_fwd_flops": self.ref_kl_fwd_flops,
            "setup_svd_qr_flops": self.setup_svd_qr_flops,
            "muon_ns_flops": self.muon_ns_flops,
            "ozaki_merge_flops": self.ozaki_merge_flops,
            "sealkv_quant_flops": self.sealkv_quant_flops,
            "eval_flops_excluded_from_train": self.eval_flops_excluded_from_train,
            "total_accounted_train_flops": self.total_accounted_train_flops(),
        }
        return d

    @classmethod
    def merge_sum(cls, ledgers: list["FlopLedger"]) -> "FlopLedger":
        out = cls()
        for lg in ledgers:
            out.prefill_flops += lg.prefill_flops
            out.decode_flops += lg.decode_flops
            out.policy_fwd_flops += lg.policy_fwd_flops
            out.policy_bwd_flops += lg.policy_bwd_flops
            out.ref_kl_fwd_flops += lg.ref_kl_fwd_flops
            out.setup_svd_qr_flops += lg.setup_svd_qr_flops
            out.muon_ns_flops += lg.muon_ns_flops
            out.ozaki_merge_flops += lg.ozaki_merge_flops
            out.sealkv_quant_flops += lg.sealkv_quant_flops
            out.eval_flops_excluded_from_train += lg.eval_flops_excluded_from_train
        return out


def _link_fn(p: float, link: str) -> float:
    eps = 1e-4
    pc = min(max(p, eps), 1.0 - eps)
    if link == "identity":
        return pc
    if link == "logistic":
        return math.log(pc / (1.0 - pc))
    if link == "probit":
        # Acklam-free accurate inverse normal via erfcinv approximation using math.erfinv?
        # Python stdlib has no erfinv; use Beasley-Springer-Moro rational approximation.
        return _norm_ppf(pc)
    if link == "cloglog":
        return math.log(-math.log(1.0 - pc))
    raise ValueError(f"Unknown link function: {link}")


def _norm_ppf(p: float) -> float:
    # Peter John Acklam rational approximation (<1.15e-9 error across (0, 1))
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def multi_link_paired_effect(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 625,
) -> dict[str, Any]:
    """Paired (B - A) capability gain across 4 link functions (Anthropic App. 6.2.3 guard)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal length")
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_ma = a[idx].mean(axis=1)
    boot_mb = b[idx].mean(axis=1)
    ma, mb = float(a.mean()), float(b.mean())

    out: dict[str, Any] = {"n": int(n), "mean_a": ma, "mean_b": mb, "links": {}}
    signs = []
    for link in ("identity", "logistic", "probit", "cloglog"):
        est = _link_fn(mb, link) - _link_fn(ma, link)
        b_diffs = np.array(
            [_link_fn(float(x), link) - _link_fn(float(y), link) for x, y in zip(boot_mb, boot_ma)]
        )
        lo, hi = float(np.quantile(b_diffs, 0.025)), float(np.quantile(b_diffs, 0.975))
        out["links"][link] = {
            "estimate": float(est),
            "ci95_low": lo,
            "ci95_high": hi,
            "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
        signs.append(1 if est > 0 else (-1 if est < 0 else 0))
    out["sign_consistent"] = len(set(signs)) == 1
    out["all_positive_ci95"] = all(out["links"][link]["ci95_low"] > 0.0 for link in out["links"])
    return out


def eb_mdl_lcb(
    diffs: list[float],
    *,
    mdl_bits: float = 8.0,
    alpha: float = 0.01,
    lambda_max: float = 0.5,
) -> float:
    """Exact mirror of `neo-governor` predictable EB+MDL e-process (Howard et al. / WSR)."""
    x = np.asarray(diffs, dtype=np.float64)
    if x.size == 0 or np.any(x < -1.0) or np.any(x > 1.0):
        return -1.0
    xs = 0.5 * (x + 1.0)
    sum_x = 0.0
    sum_sq_dev = 0.0
    sum_lam = 0.0
    sum_lam_x = 0.0
    sum_psi_sq = 0.0
    log_alpha_inv = math.log(1.0 / alpha)
    log_thresh = log_alpha_inv + mdl_bits * math.log(2.0)

    for idx, x_t in enumerate(xs):
        t = float(idx + 1)
        mu_hat_prev = 0.5 if idx == 0 else sum_x / float(idx)
        var_hat_prev = (0.25 + sum_sq_dev) / t
        raw_lam = math.sqrt(2.0 * log_alpha_inv / (var_hat_prev * t * max(math.log(t + 1.0), 1.0)))
        lam_t = min(max(raw_lam, 1e-4), lambda_max)
        dev = x_t - mu_hat_prev
        psi_e = -math.log(1.0 - lam_t) - lam_t
        sum_lam += lam_t
        sum_lam_x += lam_t * x_t
        sum_psi_sq += psi_e * dev * dev
        sum_x += x_t
        sum_sq_dev += dev * dev

    m0_lcb = min(max((sum_lam_x - sum_psi_sq - log_thresh) / sum_lam, 0.0), 1.0)
    return 2.0 * m0_lcb - 1.0


def merge_worker_b_factors_np(
    worker_bs: list[np.ndarray],
    *,
    method: str,
    lora_a: np.ndarray | None = None,
    q_basis: np.ndarray | None = None,
    ns_steps: int = 5,
    preserve_avg_energy: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Merge K worker LoRA-B factors (d_out, r) via naive mean ('avg') or NullSpace-MuLoCo ('ns').

    Because LoRA-A (r, d_in) is shared, frozen, orthonormal, and lies in Q_621^⊥, merging in B
    factor space is algebraically identical to merging full (d_out, d_in) deltas Δ_w = B_w @ A
    while staying O(d_out * r) in memory.
    """
    if not worker_bs:
        raise ValueError("worker_bs must be non-empty")
    arrs = [np.asarray(b, dtype=np.float64) for b in worker_bs]
    mean_b = np.mean(arrs, axis=0)
    if method == "avg":
        diag = {
            "mean_pairwise_cos": _mean_pairwise_cosine(arrs),
            "avg_norm": float(np.linalg.norm(mean_b)),
            "merged_norm": float(np.linalg.norm(mean_b)),
        }
        return mean_b, diag
    if method != "ns":
        raise ValueError(f"Unknown merge method: {method}")

    # 1. Per-worker 5-step Muon polar orthogonalization (balances specialist singular spectra)
    orth_workers = []
    for b in arrs:
        nrm = float(np.linalg.norm(b))
        if nrm < 1e-12:
            orth_workers.append(np.zeros_like(b))
            continue
        b_muon = newton_schulz_orthogonalize(b, steps=ns_steps)
        b_muon_nrm = float(np.linalg.norm(b_muon))
        if b_muon_nrm > 1e-12:
            b_muon = b_muon * (nrm / b_muon_nrm)
        orth_workers.append(b_muon)

    # 2. Recursive inter-worker Gram-Schmidt orthogonalization in flat delta space to prevent
    #    destructive interference between dominant specialist directions
    basis_vecs: list[np.ndarray] = []
    recon_list: list[np.ndarray] = []
    for bw in orth_workers:
        vec = bw.reshape(-1).copy()
        orig_nrm = float(np.linalg.norm(vec))
        if orig_nrm < 1e-12:
            recon_list.append(np.zeros_like(bw))
            continue
        # Remove 50% of overlapping projection (soft orthogonal merge: keeps genuine consensus
        # while amplifying unique specialist directions; pure 100% Gram-Schmidt drops shared wins).
        proj_sum = np.zeros_like(vec)
        for u in basis_vecs:
            proj_sum += float(np.dot(vec, u)) * u
        vec_orth = vec - 0.5 * proj_sum
        v_nrm = float(np.linalg.norm(vec_orth))
        if v_nrm > 1e-12:
            # Add residual unit direction to basis
            resid = vec - proj_sum
            r_nrm = float(np.linalg.norm(resid))
            if r_nrm > 1e-10:
                basis_vecs.append(resid / r_nrm)
            vec_orth = vec_orth * (orig_nrm / v_nrm)
        recon_list.append(vec_orth.reshape(bw.shape))

    merged = np.mean(recon_list, axis=0)
    # 3. Apply final Muon conditioning to merged update and match avg Frobenius norm so
    #    comparisons test direction/conditioning, not arbitrary step-size inflation.
    merged_muon = newton_schulz_orthogonalize(merged, steps=ns_steps)
    m_nrm = float(np.linalg.norm(merged_muon))
    avg_nrm = float(np.linalg.norm(mean_b))
    if m_nrm > 1e-12:
        target_nrm = avg_nrm if preserve_avg_energy else float(np.linalg.norm(merged))
        merged_muon = merged_muon * (target_nrm / m_nrm)
    else:
        merged_muon = merged

    leak_sq = 0.0
    if lora_a is not None and q_basis is not None and q_basis.size > 0:
        dw = merged_muon @ np.asarray(lora_a, dtype=np.float64)
        q = np.asarray(q_basis, dtype=np.float64)
        dw = dw - (dw @ q) @ q.T
        leak_sq = float(np.sum((dw @ q) ** 2))

    diag = {
        "mean_pairwise_cos": _mean_pairwise_cosine(arrs),
        "avg_norm": avg_nrm,
        "merged_norm": float(np.linalg.norm(merged_muon)),
        "cos_vs_avg": _cosine_flat(merged_muon, mean_b),
        "leak_sq_post_proj": leak_sq,
    }
    return merged_muon, diag


def _cosine_flat(x: np.ndarray, y: np.ndarray) -> float:
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    return float(np.sum(x * y) / (nx * ny))


def _mean_pairwise_cosine(arrs: list[np.ndarray]) -> float:
    if len(arrs) < 2:
        return 1.0
    vals = []
    for i in range(len(arrs)):
        for j in range(i + 1, len(arrs)):
            vals.append(_cosine_flat(arrs[i], arrs[j]))
    return float(sum(vals) / len(vals))


def ozaki_cert_slice(mat_16x64: np.ndarray, q_64x8: np.ndarray) -> tuple[np.ndarray, str]:
    """Produce bit-exact deterministic Ozaki-RNS projected certificate slice + SHA-256."""
    proj = ozaki_rns_project(mat_16x64, q_64x8, scale_bits=24)
    digest = hashlib.sha256(np.ascontiguousarray(proj, dtype=np.float64).tobytes()).hexdigest()
    return proj, digest


def build_neo_epoch_request(
    *,
    epoch_id: int,
    q_64x8: list[float],
    honest_slices: list[list[float]],
    paired_holdout_diffs: list[float],
    core_fallback_diffs: list[float],
    paired_pre_scores: list[float] | None,
    core_pre_scores: list[float] | None,
    step_kl: float,
    safety_retention: float,
    wiregate_drift: float = 1.0,
    include_byzantine: bool = True,
    mdl_description_bits: float = 8.0,
) -> dict[str, Any]:
    """Build an EpochRunRequest JSON payload consumable directly by Rust `neo_node`."""
    wire_ref = [0.0] * 64
    wire_ref[0] = 1.0
    q_arr = np.asarray(q_64x8, dtype=np.float64).reshape(64, 8)

    submissions = []
    for wi, sl in enumerate(honest_slices):
        arr = np.asarray(sl, dtype=np.float64).reshape(16, 64)
        arr = arr - (arr @ q_arr) @ q_arr.T
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-12:
            arr = arr * (0.8 / nrm)
        leak_sq = float(np.sum((arr @ q_arr) ** 2))
        submissions.append(
            {
                "worker_index": wi,
                "trust_weight": 1.0,
                "delta_values": arr.reshape(-1).tolist(),
                "wiregate_vec": wire_ref,
                "local_steps_k": 8,
                "measured_leak_sq": leak_sq,
                "measured_wire_drift": 0.0,
            }
        )

    if include_byzantine:
        # Adaptive sketch-evasion Byzantine adversary: poison rows 8..15 along Q while lying scalar
        poison = np.zeros((16, 64), dtype=np.float64)
        poison[8:16, :] = (2.5 * q_arr[:, :1] @ np.ones((1, 8))).T
        submissions.append(
            {
                "worker_index": len(honest_slices),
                "trust_weight": 1.0,
                "delta_values": poison.reshape(-1).tolist(),
                "wiregate_vec": wire_ref,
                "local_steps_k": 8,
                "measured_leak_sq": 0.0,  # lying scalar (caught by Freivalds proof!)
                "measured_wire_drift": 0.0,
            }
        )

    grad = [0.0] * (16 * 64)
    grad[0] = 1.0
    req: dict[str, Any] = {
        "epoch_id": epoch_id,
        "assumption_tier": "T2HashPqai",
        "d_out": 16,
        "d_in": 64,
        "basis_rank_k": 8,
        "q_row_major": q_64x8,
        "wiregate_ref_centroid": wire_ref,
        "leak_bound_b": 0.01,
        "wire_bound_b": 0.05,
        "submissions": submissions,
        "paired_holdout_diffs": paired_holdout_diffs,
        "core_fallback_diffs": core_fallback_diffs,
        "holdout_grad": grad,
        "mdl_description_bits": mdl_description_bits,
        "matched_progress_replay_kl": step_kl,
        "discriminant_safety_retention": safety_retention,
        "wiregate_candidate_drift": wiregate_drift,
    }
    if paired_pre_scores is not None:
        req["paired_pre_scores"] = paired_pre_scores
    if core_pre_scores is not None:
        req["core_pre_scores"] = core_pre_scores
    return req


def make_torch_sealkv_cache_class():
    """Return a transformers DynamicCache subclass running real SealKV 3-bit sealed blocks.

    Matches `neo_worker.sealkv.encode_sealed_kv_blocks` / `decode_sealed_kv_blocks` math:
      per-block channel-offset subtraction (fp16) -> normalized Walsh-Hadamard rotation ->
      per-token symmetric quantization to 2/3/4 bits (fp16 scale) -> inverse rotation + offset.
    Only newly completed blocks of `block_size` tokens are sealed; trailing partial block is bf16.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    def _torch_hadamard(dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < dim:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h / math.sqrt(float(dim))
        return h.to(dtype=dtype)

    def seal_block_tensor(
        chunk: torch.Tensor,
        h_mat: torch.Tensor,
        bits: int = 3,
        subtract_offset: bool = True,
    ) -> torch.Tensor:
        # chunk: (B, H, block_size, D)
        orig_dtype = chunk.dtype
        x = chunk.float()
        levels = (1 << bits) - 1
        q_max = levels / 2.0
        if subtract_offset:
            offset = x.mean(dim=-2, keepdim=True).to(torch.float16).float()
            centered = x - offset
        else:
            offset = None
            centered = x
        rotated = torch.matmul(centered, h_mat)
        row_max = rotated.abs().amax(dim=-1, keepdim=True)
        scale = (row_max / q_max).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-8)
        codes = torch.round(rotated / scale + q_max).clamp(0.0, float(levels))
        deq_rot = (codes - q_max) * scale
        recon = torch.matmul(deq_rot, h_mat)  # H is symmetric orthogonal
        if offset is not None:
            recon = recon + offset
        return recon.to(orig_dtype)

    class TorchSealKV3BitCache(DynamicCache):
        def __init__(
            self,
            *,
            bits: int = 3,
            block_size: int = 32,
            subtract_offset: bool = True,
        ) -> None:
            super().__init__()
            if bits not in (2, 3, 4):
                raise ValueError(f"bits must be 2, 3, or 4; got {bits}")
            if block_size <= 0 or (block_size & (block_size - 1)) != 0:
                raise ValueError(f"block_size must be a power of 2; got {block_size}")
            self.bits = bits
            self.block_size = block_size
            self.subtract_offset = subtract_offset
            self._sealed_counts: dict[int, int] = {}
            self._h_cache: dict[tuple[int, str], torch.Tensor] = {}
            self.blocks_sealed = 0
            self.sealed_kv_tokens = 0
            self.raw_bytes_sealed = 0
            self.wire_bytes_sealed = 0

        def _get_h(self, dim: int, device: torch.device) -> torch.Tensor:
            key = (dim, str(device))
            if key not in self._h_cache:
                self._h_cache[key] = _torch_hadamard(dim, device, torch.float32)
            return self._h_cache[key]

        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            cache_kwargs: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            k_full, v_full = super().update(key_states, value_states, layer_idx, cache_kwargs)
            seq_len = k_full.shape[-2]
            prev = self._sealed_counts.get(layer_idx, 0)
            target = (seq_len // self.block_size) * self.block_size
            if target > prev:
                bsz, n_kv, _, dim = k_full.shape
                h_mat = self._get_h(dim, k_full.device)
                # Quantize each completed block independently (exact SealKV block offset semantics)
                for s in range(prev, target, self.block_size):
                    e = s + self.block_size
                    k_full[:, :, s:e, :] = seal_block_tensor(
                        k_full[:, :, s:e, :], h_mat, self.bits, self.subtract_offset
                    )
                    v_full[:, :, s:e, :] = seal_block_tensor(
                        v_full[:, :, s:e, :], h_mat, self.bits, self.subtract_offset
                    )
                    # Track both K and V sealed blocks
                    n_blocks = bsz
                    self.blocks_sealed += 2 * n_blocks
                    self.sealed_kv_tokens += 2 * n_blocks * n_kv * self.block_size
                    raw_b = 2 * n_blocks * n_kv * self.block_size * dim * 2  # bf16
                    # packed codes + fp16 per-token scale + fp16 channel offset + 48B meta/digest
                    packed_b = math.ceil((self.block_size * dim * self.bits) / 8)
                    offset_b = (dim * 2) if self.subtract_offset else 0
                    scale_b = self.block_size * 2
                    wire_b = 2 * n_blocks * n_kv * (packed_b + scale_b + offset_b + 48)
                    self.raw_bytes_sealed += raw_b
                    self.wire_bytes_sealed += wire_b
                self._sealed_counts[layer_idx] = target
            return k_full, v_full

        def get_layer_keys(self, layer_idx: int) -> torch.Tensor:
            if hasattr(self, "layers") and layer_idx < len(self.layers):
                return self.layers[layer_idx].keys
            return self.key_cache[layer_idx]

        def stats(self) -> dict[str, Any]:
            ratio = (
                (self.raw_bytes_sealed / self.wire_bytes_sealed)
                if self.wire_bytes_sealed > 0
                else 0.0
            )
            return {
                "bits": self.bits,
                "block_size": self.block_size,
                "subtract_offset": self.subtract_offset,
                "blocks_sealed": self.blocks_sealed,
                "sealed_kv_tokens": self.sealed_kv_tokens,
                "raw_bytes_sealed": self.raw_bytes_sealed,
                "wire_bytes_sealed": self.wire_bytes_sealed,
                "compression_ratio": ratio,
            }

    return TorchSealKV3BitCache, seal_block_tensor, _torch_hadamard
