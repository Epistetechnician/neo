"""Real PyTorch Transformer LoRA NullSpace-MuLoCo, TOPLOC fingerprints, and DeMo DCT codec.

Implements Phase 1–3 worker primitives in PyTorch (CPU / MPS friendly, <200 MB RSS):
  - `NullSpaceLoRALinear`: LoRA B @ A adapter with exact right null-space projection
    A_perp = A (I - Q Q^T), guaranteeing (B @ A_perp) @ Q == 0 identically.
  - `TinyCausalTransformer`: Lightweight real multi-head causal Transformer with LoRA
    adapters for deterministic local continual post-training & replay_kl measurement.
  - `toploc_fingerprint`: Tier A TOPLOC top-k logit polynomial fingerprint (RFC-002).
  - `DeMoDCTCodec`: Phase 3 DeMo discrete cosine transform momentum compression + EF.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct, idct

from neo_worker.nullspace_muloco import (
    RightNullSpaceBasis,
    newton_schulz_orthogonalize,
    ozaki_rns_project,
)


class NullSpaceLoRALinear(nn.Module):
    """Linear layer with frozen base weight W0 and NullSpace-projected LoRA (B @ A)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 4.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = alpha / float(rank)

        gen = torch.Generator().manual_seed(seed)
        w0 = torch.randn(out_features, in_features, generator=gen) / math.sqrt(in_features)
        self.register_buffer("w0", w0)
        self.lora_a = nn.Parameter(
            torch.randn(rank, in_features, generator=gen) * (0.1 / math.sqrt(in_features))
        )
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))

    def effective_delta(self) -> torch.Tensor:
        return (self.lora_b @ self.lora_a) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.w0)
        lora = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + lora

    @torch.no_grad()
    def project_lora_a_nullspace(self, basis: RightNullSpaceBasis, use_ozaki: bool = True) -> None:
        """Enforce A Q = 0 so (B A) Q = 0 identically for every LoRA rank."""
        a_np = self.lora_a.detach().cpu().numpy().astype(np.float64)
        proj = ozaki_rns_project(a_np, basis.q) if use_ozaki else basis.project(a_np)
        self.lora_a.copy_(torch.from_numpy(proj).to(self.lora_a.dtype).to(self.lora_a.device))


class TinyCausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, lora_rank: int, seed: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = NullSpaceLoRALinear(d_model * 2, d_model, rank=lora_rank, seed=seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attn_out
        mlp_in = F.gelu(self.fc1(self.ln2(x)))
        return x + self.fc2(mlp_in)


class TinyCausalTransformer(nn.Module):
    """Small real Causal Transformer with NullSpaceLoRALinear output projection for B1/E2E."""

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 32,
        n_heads: int = 4,
        lora_rank: int = 4,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.block = TinyCausalBlock(d_model, n_heads, lora_rank, seed=seed + 1)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = NullSpaceLoRALinear(d_model, vocab_size, rank=lora_rank, seed=seed + 2)

        # Freeze base parameters; train only LoRA parameters
        for name, param in self.named_parameters():
            param.requires_grad = "lora_" in name

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(input_ids)
        h = self.ln_f(self.block(x))
        logits = self.lm_head(h)
        return logits, h

    @torch.no_grad()
    def extract_head_basis(self, input_ids: torch.Tensor, rank_k: int = 8) -> RightNullSpaceBasis:
        """Build protected input subspace Q from frozen hidden activations on Task A."""
        _, h = self.forward(input_ids)
        mat = h.reshape(-1, h.size(-1)).detach().cpu().numpy().astype(np.float64)  # (N, d_model)
        # Right singular vectors span the Task A hidden-state subspace
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        k = min(rank_k, vt.shape[0])
        q_cols = vt[:k].T  # (d_model, k)
        return RightNullSpaceBasis(d_in=h.size(-1), q_init=q_cols)


@dataclass
class TOPLOCFingerprint:
    top_k: int
    modulus_p: int
    coeffs: list[int]
    digest_hex: str


def toploc_fingerprint(
    logits: torch.Tensor,
    top_k: int = 8,
    modulus_p: int = 65521,
) -> TOPLOCFingerprint:
    """Tier A TOPLOC rollout fingerprint (RFC-002 §2.2): Newton polynomial over quantized top-k."""
    flat = logits.detach().float().cpu()
    if flat.ndim == 3:
        flat = flat[:, -1, :]  # final token logits
    mean_logits = flat.mean(dim=0)
    k = min(top_k, mean_logits.numel())
    vals, idxs = torch.topk(mean_logits, k=k, sorted=True)
    # Quantize top-k values into Z_p and evaluate deterministic rolling hash + polynomial coeffs
    q_vals = [int(round(float(v) * 100.0)) % modulus_p for v in vals]
    q_idxs = [int(i) % modulus_p for i in idxs]
    coeffs = [((q_vals[j] * 131 + q_idxs[j] * 17 + j) % modulus_p) for j in range(k)]
    raw = ",".join(f"{i}:{c}" for i, c in zip(q_idxs, coeffs)).encode("utf-8")
    digest_hex = hashlib.blake2s(raw).hexdigest()
    return TOPLOCFingerprint(
        top_k=k,
        modulus_p=modulus_p,
        coeffs=coeffs,
        digest_hex=digest_hex,
    )


def toploc_distance(a: TOPLOCFingerprint, b: TOPLOCFingerprint, tol: int = 2) -> tuple[bool, int]:
    """Compare two TOPLOC fingerprints with bounded hardware tolerance (FP rounding)."""
    if a.top_k != b.top_k or a.modulus_p != b.modulus_p:
        return False, a.modulus_p
    p = a.modulus_p
    max_diff = 0
    for x, y in zip(a.coeffs, b.coeffs):
        d = abs(x - y)
        d = min(d, p - d)
        max_diff = max(max_diff, d)
    return max_diff <= tol, max_diff


class DeMoDCTCodec:
    """Phase 3 DeMo DCT-compressed momentum codec with error feedback & null-space safety."""

    def __init__(self, shape: tuple[int, int], keep_frac: float = 0.2) -> None:
        self.shape = shape
        self.keep_frac = keep_frac
        self.residual = np.zeros(shape, dtype=np.float64)

    def compress_and_reconstruct(
        self,
        delta: np.ndarray,
        basis: RightNullSpaceBasis | None = None,
    ) -> tuple[np.ndarray, float]:
        """Apply 2D DCT-II, retain top-k frequency components, update EF, enforce ker(Q^T)."""
        acc = np.asarray(delta, dtype=np.float64) + self.residual
        freq = dct(dct(acc, type=2, norm="ortho", axis=0), type=2, norm="ortho", axis=1)
        flat = freq.ravel()
        k = max(1, int(round(self.keep_frac * flat.size)))
        idx = np.argpartition(np.abs(flat), -k)[-k:]
        sparse_freq = np.zeros_like(flat)
        sparse_freq[idx] = flat[idx]
        recon = idct(
            idct(sparse_freq.reshape(self.shape), type=2, norm="ortho", axis=1),
            type=2,
            norm="ortho",
            axis=0,
        )
        self.residual = acc - recon
        if basis is not None:
            recon = basis.project(recon)
            self.residual = basis.project(self.residual)
        compression_ratio = float(flat.size) / float(k)
        return recon, compression_ratio


def train_lora_head_nullspace_epoch(
    model: TinyCausalTransformer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    basis: RightNullSpaceBasis | None,
    steps: int = 12,
    lr: float = 0.08,
    use_muon: bool = True,
) -> tuple[np.ndarray, TOPLOCFingerprint]:
    """Run K local steps on the LM-head LoRA adapter and return effective delta W_head + TOPLOC."""
    head = model.lm_head
    w_before = head.effective_delta().detach().cpu().numpy().astype(np.float64).copy()

    # Train only lm_head LoRA for clean single-layer basis accounting
    opt = torch.optim.SGD([head.lora_a, head.lora_b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits, _ = model(input_ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        if use_muon and head.lora_a.grad is not None:
            g_np = head.lora_a.grad.detach().cpu().numpy().astype(np.float64)
            if basis is not None:
                g_np = ozaki_rns_project(g_np, basis.q)
            g_orth = newton_schulz_orthogonalize(g_np, steps=3)
            if basis is not None:
                g_orth = ozaki_rns_project(g_orth, basis.q)
            head.lora_a.grad.copy_(torch.from_numpy(g_orth).to(head.lora_a.grad.dtype))
        opt.step()
        if basis is not None:
            head.project_lora_a_nullspace(basis, use_ozaki=True)

    with torch.no_grad():
        final_logits, _ = model(input_ids)
        fp = toploc_fingerprint(final_logits)
        w_after = head.effective_delta().detach().cpu().numpy().astype(np.float64)

    delta = w_after - w_before
    if basis is not None:
        delta = ozaki_rns_project(delta, basis.q)
    return delta, fp


@torch.no_grad()
def compute_replay_kl(
    logits_ref: torch.Tensor,
    logits_new: torch.Tensor,
) -> float:
    """Mean token-level KL(p_ref || p_new) on protected Task A prompts."""
    p_ref = F.softmax(logits_ref.float(), dim=-1)
    log_p_ref = F.log_softmax(logits_ref.float(), dim=-1)
    log_p_new = F.log_softmax(logits_new.float(), dim=-1)
    kl = torch.sum(p_ref * (log_p_ref - log_p_new), dim=-1)
    return float(kl.mean().item())
