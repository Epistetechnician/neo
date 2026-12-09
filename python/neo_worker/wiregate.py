"""WireGate 256-byte (64 x float32) cross-family Procrustes latent monitor."""

from __future__ import annotations

import numpy as np

from neo_worker.protocol import WIREGATE_DIM, quantize_wiregate_q31


class WireGateMonitor:
    """Projects hidden-state matrices (N x d_hidden) into canonical 64-dim WireGate vectors."""

    def __init__(self, d_hidden: int, seed: int = 2026) -> None:
        self.d_hidden = d_hidden
        rng = np.random.default_rng(seed)
        raw = rng.standard_normal((d_hidden, WIREGATE_DIM))
        if d_hidden >= WIREGATE_DIM:
            q, _ = np.linalg.qr(raw, mode="reduced")
            self.r_cross = q.astype(np.float64)
        else:
            q, _ = np.linalg.qr(raw.T, mode="reduced")
            self.r_cross = q.T.astype(np.float64)

    def summarize(self, hidden_states: np.ndarray) -> np.ndarray:
        h = np.asarray(hidden_states, dtype=np.float64)
        if h.ndim == 1:
            h = h[None, :]
        if h.shape[1] != self.d_hidden:
            raise ValueError(f"Expected d_hidden={self.d_hidden}, got {h.shape[1]}")
        pooled = np.mean(h, axis=0) @ self.r_cross
        norm = float(np.linalg.norm(pooled))
        if norm > 0.0:
            pooled = pooled / norm
        return pooled.astype(np.float32)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        af = np.asarray(a, dtype=np.float64)
        bf = np.asarray(b, dtype=np.float64)
        denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
        return 0.0 if denom == 0.0 else float(np.dot(af, bf) / denom)

    def quantize_q31(self, wg_vec: np.ndarray, scale: float = 1_000_000.0) -> list[int]:
        return quantize_wiregate_q31([float(x) for x in wg_vec], scale)
