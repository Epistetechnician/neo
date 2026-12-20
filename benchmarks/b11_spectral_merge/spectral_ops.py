"""Pure spectral consensus merge operators and diagnostics for B11 (zero retraining)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def mean_layers(workers: list[list[np.ndarray]]) -> list[np.ndarray]:
    k = float(len(workers))
    return [sum(w[li].astype(np.float32) for w in workers) / k for li in range(len(workers[0]))]


def svd_topk_layers(bs: list[np.ndarray], k: int) -> tuple[list[np.ndarray], dict[str, float]]:
    out: list[np.ndarray] = []
    e_kept = 0.0
    e_tot = 0.0
    flops = 0.0
    for mat in bs:
        m = mat.astype(np.float32)
        d_out, r = m.shape
        kk = min(k, r)
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        rec = (u[:, :kk] * s[:kk]) @ vt[:kk, :]
        out.append(rec.astype(np.float32))
        e_kept += float(np.sum(s[:kk] ** 2))
        e_tot += float(np.sum(s**2))
        flops += 2.0 * d_out * r * r + 2.0 * d_out * kk * r
    return out, {
        "norm_f": math.sqrt(max(0.0, e_kept)),
        "kept_energy_frac": e_kept / max(e_tot, 1e-24),
        "merge_flops": flops,
    }


def mp_wiener_iso_layers(
    workers: list[list[np.ndarray]],
    null_signs: list[float] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Parameter-free Marchenko-Pastur Wiener spectral shrinkage using an unbiased null contrast."""
    k = len(workers)
    if k < 2:
        raise ValueError("mp_wiener_iso_layers requires at least 2 workers")
    if null_signs is None:
        null_signs = [1.0 if (i % 2 == 0) else -1.0 for i in range(k)]
    if len(null_signs) != k:
        raise ValueError("null_signs length must equal number of workers")
    if abs(sum(null_signs)) > 1e-6:
        raise ValueError("null_signs must sum to 0 so common signal cancels identically")

    n_layers = len(workers[0])
    out: list[np.ndarray] = []
    e_kept = 0.0
    e_tot = 0.0
    flops = 0.0
    ratio_acc = None
    gain_acc = None
    for li in range(n_layers):
        avg = sum(w[li].astype(np.float32) for w in workers) / float(k)
        null = sum(null_signs[i] * workers[i][li].astype(np.float32) for i in range(k)) / float(k)
        d_out, r = avg.shape
        u, s, vt = np.linalg.svd(avg, full_matrices=False)
        _, sn, _ = np.linalg.svd(null, full_matrices=False)
        g = np.maximum(0.0, (s**2 - sn**2) / np.maximum(s**2, 1e-24))
        s_hat = s * g
        rec = (u * s_hat) @ vt
        out.append(rec.astype(np.float32))
        e_kept += float(np.sum(s_hat**2))
        e_tot += float(np.sum(s**2))
        flops += 4.0 * d_out * r * r + 2.0 * d_out * r * r
        rat = s / np.maximum(sn, 1e-12)
        ratio_acc = rat.copy() if ratio_acc is None else ratio_acc + rat
        gain_acc = g.copy() if gain_acc is None else gain_acc + g

    mean_ratio = (ratio_acc / float(n_layers)).tolist() if ratio_acc is not None else []
    mean_gain = (gain_acc / float(n_layers)).tolist() if gain_acc is not None else []
    return out, {
        "norm_f": math.sqrt(max(0.0, e_kept)),
        "kept_energy_frac": e_kept / max(e_tot, 1e-24),
        "merge_flops": flops,
        "mean_sv_ratio_first8": [round(float(x), 4) for x in mean_ratio[:8]],
        "mean_gain_first8": [round(float(x), 4) for x in mean_gain[:8]],
        "mean_gain_last8": [round(float(x), 4) for x in mean_gain[-8:]],
    }


def flat_cosine(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    num = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        xf = x.astype(np.float64)
        yf = y.astype(np.float64)
        num += float(np.sum(xf * yf))
        na += float(np.sum(xf * xf))
        nb += float(np.sum(yf * yf))
    return num / max(math.sqrt(na * nb), 1e-24)


def flat_norm(a: list[np.ndarray]) -> float:
    return math.sqrt(sum(float(np.sum(x.astype(np.float64) ** 2)) for x in a))


def max_nullspace_leak_sq(
    bs: list[np.ndarray],
    lora_a: list[np.ndarray],
    q_621: list[np.ndarray],
) -> float:
    """Measure max_l ||(B_l A_l) Q_621,l||_F^2 / ||B_l A_l||_F^2 across all layers."""
    worst = 0.0
    for b, a, q in zip(bs, lora_a, q_621):
        aq = a.astype(np.float64) @ q.astype(np.float64)
        leak_mat = b.astype(np.float64) @ aq
        # Note: ||B A||_F^2 = ||B||_F^2 when A has orthonormal rows
        denom = max(float(np.sum(b.astype(np.float64) ** 2)), 1e-30)
        worst = max(worst, float(np.sum(leak_mat * leak_mat)) / denom)
    return worst
