"""Pure spectral tail/rank-1 decomposition operators for B12 mechanism isolation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def svd_tail_layers(bs: list[np.ndarray], k: int = 1) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Return orthogonal spectral tail M - SVD_k(M) and per-spectrum diagnostics."""
    out: list[np.ndarray] = []
    e_kept = 0.0
    e_tot = 0.0
    flops = 0.0
    sv_acc = None
    for mat in bs:
        m = mat.astype(np.float32)
        d_out, r = m.shape
        kk = min(k, r)
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        top = (u[:, :kk] * s[:kk]) @ vt[:kk, :]
        tail = m - top
        out.append(tail.astype(np.float32))
        e_tot += float(np.sum(s**2))
        e_kept += float(np.sum(s[kk:] ** 2))
        flops += 2.0 * d_out * r * r + 2.0 * d_out * kk * r
        sv_acc = s.copy() if sv_acc is None else sv_acc + s
    mean_sv = (sv_acc / float(len(bs))).tolist() if sv_acc is not None else []
    return out, {
        "norm_f": math.sqrt(max(0.0, e_kept)),
        "kept_energy_frac": e_kept / max(e_tot, 1e-24),
        "merge_flops": flops,
        "mean_sv_first8": [round(float(x), 5) for x in mean_sv[:8]],
    }


def sv_spectrum_summary(bs: list[np.ndarray], n_top: int = 8) -> dict[str, Any]:
    sv_acc = None
    e_sum = None
    e_tot = 0.0
    for mat in bs:
        _, s, _ = np.linalg.svd(mat.astype(np.float32), full_matrices=False)
        sv_acc = s.copy() if sv_acc is None else sv_acc + s
        sq = s**2
        e_sum = sq.copy() if e_sum is None else e_sum + sq
        e_tot += float(np.sum(sq))
    n = float(len(bs))
    top_sv = sv_acc[:n_top] if sv_acc is not None else []
    top_e = e_sum[:n_top] if e_sum is not None else []
    return {
        "mean_sv_top": [round(float(x / n), 5) for x in top_sv],
        "energy_frac_top": [round(float(x / max(e_tot, 1e-24)), 5) for x in top_e],
    }
