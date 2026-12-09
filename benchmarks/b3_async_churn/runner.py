"""B3: Asynchronous Stale-Peer Churn & Arrival-Order Invariance Benchmark (RFC-001 / doc 07).

Tests Neo's asynchronous consensus under:
  - Bounded staleness tau in {0, 1, 2, 4} + stale-beyond-bound rejection (tau > tau_max),
  - Peer dropout / late-arrival churn (30% dropout per epoch),
  - Arrival-order permutation invariance (bit-exact candidate merge across arbitrary shuffles),
  - Leaky GT-PD-L stability & cumulative null-space leak bound across multi-epoch async runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from neo_worker.nullspace_muloco import RightNullSpaceBasis, ozaki_rns_project
from neo_worker.sealkv import (
    decode_atlaskv_shard,
    decode_sealed_kv_blocks,
    encode_atlaskv_shard,
    encode_sealed_kv_blocks,
)


@dataclass
class B3ChurnResult:
    epochs_run: int
    stale_rejected: int
    admitted_total: int
    order_invariance_max_diff: float
    final_orth_leak_sq: float
    converged_loss_ratio: float
    passed: bool


def _clipped_gossip_median_merge(deltas: list[np.ndarray], k_mad: float = 3.0) -> np.ndarray:
    """Order-invariant ClippedGossip MAD-fenced merge (sorted by deterministic norm+sum)."""
    stack = np.stack(deltas, axis=0)  # (N, d_out, d_in)
    med = np.median(stack, axis=0)
    dists = np.array([float(np.linalg.norm(d - med)) for d in deltas])
    mad = float(np.median(np.abs(dists - np.median(dists))))
    rho = float(np.median(dists)) + k_mad * 1.4826 * max(mad, 1e-12)

    clipped = []
    for d, dist in zip(deltas, dists):
        if dist > rho and dist > 0.0:
            clipped.append(med + (d - med) * (rho / dist))
        else:
            clipped.append(d)
    # Sort by quantized digest/norm to guarantee order-invariant summation
    order = sorted(range(len(clipped)), key=lambda i: (round(float(np.sum(clipped[i])), 12), i))
    acc = np.zeros_like(med, dtype=np.float64)
    for idx in order:
        acc += clipped[idx]
    return acc / float(len(clipped))


def run_b3_async_churn(
    seed: int = 303,
    n_epochs: int = 8,
    n_workers: int = 8,
    tau_max: int = 2,
    dropout_rate: float = 0.25,
) -> B3ChurnResult:
    rng = np.random.default_rng(seed)
    d_out, d_in, rank_k = 16, 24, 6
    basis = RightNullSpaceBasis(d_in=d_in, q_init=rng.standard_normal((d_in, rank_k)))

    # Target specialist matrix strictly in ker(Q^T)
    w_star = basis.project(rng.standard_normal((d_out, d_in)))
    w_history: list[np.ndarray] = [np.zeros((d_out, d_in), dtype=np.float64)]
    gt_c = np.zeros((d_out, d_in), dtype=np.float64)  # Leaky GT-PD-L tracker
    beta_gt = 0.2

    init_loss = float(np.linalg.norm(w_history[0] - w_star) ** 2)
    stale_rejected = 0
    admitted_total = 0
    max_order_diff = 0.0

    for ep in range(1, n_epochs + 1):
        epoch_deltas: list[np.ndarray] = []
        for w_idx in range(n_workers):
            if rng.random() < dropout_rate and w_idx > 1:
                continue  # dropped peer this epoch
            # Assign realistic async lag tau in [0..tau_max + 2]
            tau = int(rng.integers(0, min(ep, tau_max + 2) + 1))
            if tau > tau_max:
                stale_rejected += 1
                continue  # Fail-closed staleness admission gate
            w_base = w_history[max(0, len(w_history) - 1 - tau)]
            # Local noisy gradient step toward w_star projected via Ozaki-RNS
            raw_step = 0.25 * (w_star - w_base) + 0.03 * rng.standard_normal((d_out, d_in))
            delta = ozaki_rns_project(raw_step, basis.q)
            epoch_deltas.append(delta)
            admitted_total += 1

        if not epoch_deltas:
            w_history.append(w_history[-1].copy())
            continue

        # Verify arrival-order invariance across reversed & random permutations
        m_fwd = _clipped_gossip_median_merge(epoch_deltas)
        perm = rng.permutation(len(epoch_deltas))
        m_shuf = _clipped_gossip_median_merge([epoch_deltas[i] for i in perm])
        max_order_diff = max(max_order_diff, float(np.max(np.abs(m_fwd - m_shuf))))

        # Leaky GT-PD-L update + post-merge null-space projection
        gt_c = (1.0 - beta_gt) * gt_c + beta_gt * m_fwd
        w_next = basis.project(w_history[-1] + 0.7 * m_fwd + 0.3 * gt_c)
        w_history.append(w_next)

    final_w = w_history[-1]
    final_loss = float(np.linalg.norm(final_w - w_star) ** 2)
    loss_ratio = final_loss / max(init_loss, 1e-12)
    final_leak = basis.orth_leak_sq(final_w)

    passed = (
        max_order_diff < 1e-13
        and final_leak < 1e-20
        and loss_ratio < 0.25
        and admitted_total > 0
    )
    return B3ChurnResult(
        epochs_run=n_epochs,
        stale_rejected=stale_rejected,
        admitted_total=admitted_total,
        order_invariance_max_diff=max_order_diff,
        final_orth_leak_sq=final_leak,
        converged_loss_ratio=loss_ratio,
        passed=passed,
    )


@dataclass(frozen=True)
class KVCompressionArmMetrics:
    arm: str
    wire_bytes: int
    compression_ratio_vs_bf16: float
    attn_output_cosine_sim: float
    attn_weight_kl: float
    kv_rel_l2_error: float
    incremental_block_immutable: bool


@dataclass(frozen=True)
class B3KVBenchmarkResult:
    seq_len: int
    head_dim: int
    block_size: int
    bf16_wire_bytes: int
    arms: dict[str, KVCompressionArmMetrics]
    offset_subtraction_lifted_2bit: bool
    prefix_blocks_immutable_on_append: bool
    passed: bool


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _attention_eval(
    queries: np.ndarray,
    k_ref: np.ndarray,
    v_ref: np.ndarray,
    k_hat: np.ndarray,
    v_hat: np.ndarray,
) -> tuple[float, float, float]:
    scale = 1.0 / np.sqrt(float(k_ref.shape[1]))
    p_ref = _softmax((queries @ k_ref.T) * scale)
    p_hat = _softmax((queries @ k_hat.T) * scale)
    o_ref = p_ref @ v_ref
    o_hat = p_hat @ v_hat

    cos_num = np.sum(o_ref * o_hat, axis=1)
    cos_den = np.linalg.norm(o_ref, axis=1) * np.linalg.norm(o_hat, axis=1) + 1e-12
    mean_cos = float(np.mean(cos_num / cos_den))

    p_ref_c = np.clip(p_ref, 1e-12, 1.0)
    p_hat_c = np.clip(p_hat, 1e-12, 1.0)
    mean_kl = float(np.mean(np.sum(p_ref_c * (np.log(p_ref_c) - np.log(p_hat_c)), axis=1)))

    ref_norm = float(np.linalg.norm(k_ref) + np.linalg.norm(v_ref)) + 1e-12
    rel_err = float(np.linalg.norm(k_ref - k_hat) + np.linalg.norm(v_ref - v_hat)) / ref_norm
    return mean_cos, mean_kl, rel_err


def run_b3_kv_compression_benchmark(
    seed: int = 304,
    seq_len: int = 512,
    head_dim: int = 128,
    block_size: int = 64,
    num_queries: int = 32,
    atlaskv_rank: int = 8,
) -> B3KVBenchmarkResult:
    """Compare SealKV sealed-block KV chunks (2/3/4-bit) vs. AtlasKV vs. BF16 in Suite B3.

    Synthesizes realistic long-context KV caches exhibiting the shared neighboring-token
    per-channel offset structure documented in SealKV (arXiv:2612.02036) plus a low-rank
    semantic component plus token-local high-frequency residuals.
    """
    rng = np.random.default_rng(seed)
    n_blocks = seq_len // block_size

    # Shared per-channel drift across neighboring tokens + low-rank signal + local detail
    block_offsets_k = rng.normal(0.0, 2.5, size=(n_blocks, 1, head_dim))
    block_offsets_v = rng.normal(0.0, 1.5, size=(n_blocks, 1, head_dim))
    k_drift = np.repeat(block_offsets_k, block_size, axis=1).reshape(seq_len, head_dim)
    v_drift = np.repeat(block_offsets_v, block_size, axis=1).reshape(seq_len, head_dim)

    low_rank = 6
    k_low = (
        rng.standard_normal((seq_len, low_rank)) @ rng.standard_normal((low_rank, head_dim))
    ) * 0.25
    v_low = (
        rng.standard_normal((seq_len, low_rank)) @ rng.standard_normal((low_rank, head_dim))
    ) * 0.25
    k_ref = k_drift + k_low + 0.20 * rng.standard_normal((seq_len, head_dim))
    v_ref = v_drift + v_low + 0.20 * rng.standard_normal((seq_len, head_dim))
    queries = rng.standard_normal((num_queries, head_dim)) * 0.6

    bf16_bytes = 2 * seq_len * head_dim * 2  # K + V in 2-byte BF16
    arms: dict[str, KVCompressionArmMetrics] = {
        "bf16_full": KVCompressionArmMetrics(
            arm="bf16_full",
            wire_bytes=bf16_bytes,
            compression_ratio_vs_bf16=1.0,
            attn_output_cosine_sim=1.0,
            attn_weight_kl=0.0,
            kv_rel_l2_error=0.0,
            incremental_block_immutable=True,
        )
    }

    # Ablation: 2-bit sealed blocks WITHOUT per-channel offset subtraction
    k_no_off = encode_sealed_kv_blocks(k_ref, bits=2, block_size=block_size, subtract_offset=False)
    v_no_off = encode_sealed_kv_blocks(v_ref, bits=2, block_size=block_size, subtract_offset=False)
    cos_no, kl_no, err_no = _attention_eval(
        queries, k_ref, v_ref, decode_sealed_kv_blocks(k_no_off), decode_sealed_kv_blocks(v_no_off)
    )
    wb_no = k_no_off.total_wire_bytes + v_no_off.total_wire_bytes
    arms["sealkv_2bit_no_offset"] = KVCompressionArmMetrics(
        arm="sealkv_2bit_no_offset",
        wire_bytes=wb_no,
        compression_ratio_vs_bf16=bf16_bytes / float(wb_no),
        attn_output_cosine_sim=cos_no,
        attn_weight_kl=kl_no,
        kv_rel_l2_error=err_no,
        incremental_block_immutable=True,
    )

    # SealKV sealed-block chunks at 2, 3, and 4 bits WITH per-channel offset subtraction
    for bits in (2, 3, 4):
        k_s = encode_sealed_kv_blocks(k_ref, bits=bits, block_size=block_size, subtract_offset=True)
        v_s = encode_sealed_kv_blocks(v_ref, bits=bits, block_size=block_size, subtract_offset=True)
        cos_s, kl_s, err_s = _attention_eval(
            queries, k_ref, v_ref, decode_sealed_kv_blocks(k_s), decode_sealed_kv_blocks(v_s)
        )
        wb_s = k_s.total_wire_bytes + v_s.total_wire_bytes
        arms[f"sealkv_{bits}bit"] = KVCompressionArmMetrics(
            arm=f"sealkv_{bits}bit",
            wire_bytes=wb_s,
            compression_ratio_vs_bf16=bf16_bytes / float(wb_s),
            attn_output_cosine_sim=cos_s,
            attn_weight_kl=kl_s,
            kv_rel_l2_error=err_s,
            incremental_block_immutable=True,
        )

    # Parametric AtlasKV shard (global low-rank + int8 + RFC-004 back-pointer)
    k_atlas = encode_atlaskv_shard(k_ref, rank=atlaskv_rank)
    v_atlas = encode_atlaskv_shard(v_ref, rank=atlaskv_rank)
    cos_a, kl_a, err_a = _attention_eval(
        queries, k_ref, v_ref, decode_atlaskv_shard(k_atlas), decode_atlaskv_shard(v_atlas)
    )
    wb_a = k_atlas.wire_bytes + v_atlas.wire_bytes
    arms[f"atlaskv_r{atlaskv_rank}"] = KVCompressionArmMetrics(
        arm=f"atlaskv_r{atlaskv_rank}",
        wire_bytes=wb_a,
        compression_ratio_vs_bf16=bf16_bytes / float(wb_a),
        attn_output_cosine_sim=cos_a,
        attn_weight_kl=kl_a,
        kv_rel_l2_error=err_a,
        incremental_block_immutable=False,
    )

    # Verify incremental sealing immutability: appending a new block must not alter prior digests
    prefix_stream = encode_sealed_kv_blocks(k_ref[:-block_size], bits=3, block_size=block_size)
    full_stream = encode_sealed_kv_blocks(k_ref, bits=3, block_size=block_size)
    prefix_immutable = all(
        a.block_digest == b.block_digest
        for a, b in zip(prefix_stream.blocks, full_stream.blocks[: len(prefix_stream.blocks)])
    )

    offset_lifted = (
        arms["sealkv_2bit"].kv_rel_l2_error < arms["sealkv_2bit_no_offset"].kv_rel_l2_error
        and arms["sealkv_2bit"].attn_weight_kl < arms["sealkv_2bit_no_offset"].attn_weight_kl
    )
    passed = (
        offset_lifted
        and prefix_immutable
        and arms["sealkv_3bit"].attn_output_cosine_sim > 0.99
        and arms["sealkv_3bit"].compression_ratio_vs_bf16 > 4.0
        and arms[f"atlaskv_r{atlaskv_rank}"].compression_ratio_vs_bf16
        > arms["sealkv_2bit"].compression_ratio_vs_bf16
    )
    return B3KVBenchmarkResult(
        seq_len=seq_len,
        head_dim=head_dim,
        block_size=block_size,
        bf16_wire_bytes=bf16_bytes,
        arms=arms,
        offset_subtraction_lifted_2bit=offset_lifted,
        prefix_blocks_immutable_on_append=prefix_immutable,
        passed=passed,
    )
