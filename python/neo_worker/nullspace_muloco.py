"""NullSpace-MuLoCo worker primitives: right null-space QR basis, Ozaki-RNS projection,
Muon Newton-Schulz orthogonalization, and projected SparseLoCo error feedback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RightNullSpaceBasis:
    """Cumulative orthonormal protected input basis Q (d_in x k) for right null-space projection."""

    def __init__(self, d_in: int, q_init: np.ndarray | None = None) -> None:
        self.d_in = d_in
        if q_init is None or q_init.size == 0:
            self.q = np.zeros((d_in, 0), dtype=np.float64)
        else:
            arr = np.asarray(q_init, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != d_in:
                raise ValueError(f"Expected (d_in={d_in}, k), got {arr.shape}")
            q_orth, _ = np.linalg.qr(arr, mode="reduced")
            self.q = q_orth

    @property
    def rank_k(self) -> int:
        return int(self.q.shape[1])

    @property
    def rank_ratio(self) -> float:
        return self.rank_k / float(self.d_in)

    def absorb(self, new_cols: np.ndarray, tol: float = 1e-10) -> int:
        """Cumulative QR absorption: Q_new = orth([Q_old, new_cols]). Returns new rank k."""
        arr = np.asarray(new_cols, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] != self.d_in:
            raise ValueError(f"Expected {self.d_in} rows, got {arr.shape[0]}")
        combined = arr if self.rank_k == 0 else np.concatenate([self.q, arr], axis=1)
        q_full, r_full = np.linalg.qr(combined, mode="reduced")
        keep = np.abs(np.diag(r_full)) > tol
        self.q = q_full[:, keep]
        return self.rank_k

    def project(self, mat: np.ndarray) -> np.ndarray:
        """Exact fp64 right null-space projection: M_perp = M - (M @ Q) @ Q.T."""
        m = np.asarray(mat, dtype=np.float64)
        if self.rank_k == 0:
            return m.copy()
        return m - (m @ self.q) @ self.q.T

    def orth_leak_sq(self, mat: np.ndarray) -> float:
        """Frobenius squared leak ||M @ Q||_F^2."""
        if self.rank_k == 0:
            return 0.0
        m = np.asarray(mat, dtype=np.float64)
        mq = m @ self.q
        return float(np.sum(mq * mq))


def ozaki_rns_project(mat: np.ndarray, q_basis: np.ndarray, scale_bits: int = 24) -> np.ndarray:
    """Bit-exact deterministic integer-sliced right null-space projection (Ozaki-RNS Tier A seam).

    Quantizes inputs into deterministic signed int64 fixed-point mantissas (exact integer
    multiply-accumulate with zero floating-point reduction-order nondeterminism) to compute
    M_perp = M - (M @ Q) @ Q^T identically across CPUs/GPUs.
    """
    m = np.asarray(mat, dtype=np.float64)
    q = np.asarray(q_basis, dtype=np.float64)
    if q.size == 0 or q.shape[1] == 0:
        return m.copy()

    scale = float(1 << scale_bits)
    max_m = float(np.max(np.abs(m)))
    norm_m = max_m if max_m > 0.0 else 1.0

    # Exact int64 matmul using Python-precision / int64 split to prevent overflow
    m_int = np.rint((m / norm_m) * scale).astype(np.int64)
    q_int = np.rint(q * scale).astype(np.int64)

    # Accumulate in exact arbitrary-precision Python ints via object matmul for guaranteed
    # zero-overflow bit-exactness independent of BLAS threading / FMA reordering.
    m_obj = m_int.astype(object)
    q_obj = q_int.astype(object)
    mq_obj = m_obj @ q_obj  # scaled by scale^2
    mqq_obj = mq_obj @ q_obj.T  # scaled by scale^3

    # Exact integer shift-round back to scale^1
    scale_sq = (1 << (2 * scale_bits))
    half = scale_sq // 2
    mqq_rescaled = np.empty_like(m_int)
    rows, cols = m_int.shape
    for r in range(rows):
        for c in range(cols):
            val = int(mqq_obj[r, c])
            if val >= 0:
                mqq_rescaled[r, c] = (val + half) // scale_sq
            else:
                mqq_rescaled[r, c] = -((-val + half) // scale_sq)

    perp_int = m_int - mqq_rescaled
    return (perp_int.astype(np.float64) / scale) * norm_m


def newton_schulz_orthogonalize(grad: np.ndarray, steps: int = 5, eps: float = 1e-7) -> np.ndarray:
    """5-step Muon polar orthogonalization (quintic Newton-Schulz iteration)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = np.asarray(grad, dtype=np.float64).copy()
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    norm = float(np.linalg.norm(x, ord="fro"))
    if norm < eps:
        return np.zeros_like(grad, dtype=np.float64)
    x = x / (norm + eps)
    for _ in range(steps):
        gram = x @ x.T
        gram2 = gram @ gram
        x = a * x + (b * gram + c * gram2) @ x
    return x.T if transposed else x


class SparseLoCoErrorFeedback:
    """Projected SparseLoCo top-k sparsifier with null-space-preserving error feedback."""

    def __init__(self, shape: tuple[int, int], keep_frac: float = 0.25, beta: float = 0.95) -> None:
        if not (0.0 < keep_frac <= 1.0):
            raise ValueError("keep_frac must be in (0, 1]")
        self.shape = shape
        self.keep_frac = keep_frac
        self.beta = beta
        self.residual = np.zeros(shape, dtype=np.float64)

    def compress(
        self,
        delta: np.ndarray,
        basis: RightNullSpaceBasis | None = None,
    ) -> np.ndarray:
        """Top-k sparsify (delta + residual), update residual, and enforce ker(Q^T)."""
        acc = np.asarray(delta, dtype=np.float64) + self.residual
        flat = acc.ravel()
        k = max(1, int(round(flat.size * self.keep_frac)))
        if k >= flat.size:
            compressed = acc.copy()
        else:
            idx = np.argpartition(np.abs(flat), flat.size - k)[flat.size - k :]
            mask = np.zeros_like(flat)
            mask[idx] = flat[idx]
            compressed = mask.reshape(acc.shape)

        # Error feedback update before re-projecting
        raw_residual = self.beta * self.residual + (delta - compressed)
        if basis is not None and basis.rank_k > 0:
            compressed = basis.project(compressed)
            raw_residual = basis.project(raw_residual)
        self.residual = raw_residual
        return compressed


@dataclass
class NullSpaceMuLoCoConfig:
    local_steps_k: int = 8
    inner_lr: float = 0.05
    prox_lambda: float = 0.05
    use_muon: bool = True
    use_ozaki_rns: bool = True
    use_nullspace: bool = True
    keep_frac: float = 0.25
    ef_beta: float = 0.95


class NullSpaceMuLoCoWorker:
    """Local NullSpace-MuLoCo worker optimizing matrix W (d_out x d_in) on local data."""

    def __init__(
        self,
        worker_id: int,
        shape: tuple[int, int],
        cfg: NullSpaceMuLoCoConfig,
    ) -> None:
        self.worker_id = worker_id
        self.shape = shape
        self.cfg = cfg
        self.ef = SparseLoCoErrorFeedback(shape, keep_frac=cfg.keep_frac, beta=cfg.ef_beta)
        self.local_gt_correction = np.zeros(shape, dtype=np.float64)

    def local_train_epoch(
        self,
        w_global: np.ndarray,
        x_batch: np.ndarray,
        y_batch: np.ndarray,
        basis: RightNullSpaceBasis | None = None,
        global_gt_tracker: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Run K local steps on MSE objective 0.5/N ||W X^T - Y^T||_F^2 + proximal/GT terms.

        Returns `(compressed_delta, orth_leak_sq)`.
        """
        w = np.asarray(w_global, dtype=np.float64).copy()
        w_anchor = w.copy()
        n = float(x_batch.shape[0])
        gt_bias = (
            np.zeros_like(w)
            if global_gt_tracker is None
            else (np.asarray(global_gt_tracker, dtype=np.float64) - self.local_gt_correction)
        )

        for _ in range(self.cfg.local_steps_k):
            pred = x_batch @ w.T  # (N, d_out)
            err = pred - y_batch  # (N, d_out)
            grad = (err.T @ x_batch) / n  # (d_out, d_in)
            grad = grad + self.cfg.prox_lambda * (w - w_anchor) - 0.1 * gt_bias

            if self.cfg.use_nullspace and basis is not None and basis.rank_k > 0:
                if self.cfg.use_ozaki_rns:
                    grad = ozaki_rns_project(grad, basis.q)
                else:
                    grad = basis.project(grad)

            step_dir = newton_schulz_orthogonalize(grad) if self.cfg.use_muon else grad
            if self.cfg.use_nullspace and basis is not None and basis.rank_k > 0:
                # Re-project after nonlinear Muon polar step so update stays strictly in ker(Q^T)
                step_dir = (
                    ozaki_rns_project(step_dir, basis.q)
                    if self.cfg.use_ozaki_rns
                    else basis.project(step_dir)
                )
            w = w - self.cfg.inner_lr * step_dir

        raw_delta = w - w_anchor
        self.local_gt_correction = 0.75 * self.local_gt_correction + 0.25 * raw_delta
        eff_basis = basis if self.cfg.use_nullspace else None
        compressed = self.ef.compress(raw_delta, basis=eff_basis)
        leak_sq = basis.orth_leak_sq(compressed) if basis is not None else 0.0
        return compressed, leak_sq
