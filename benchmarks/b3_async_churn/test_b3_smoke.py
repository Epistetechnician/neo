"""Smoke tests for B3 Asynchronous Stale-Peer Churn & SealKV vs. AtlasKV Compression."""

from __future__ import annotations

import pytest
from neo_worker.sealkv import SealKVRolloutBackendConfig

from benchmarks.b3_async_churn.runner import run_b3_async_churn, run_b3_kv_compression_benchmark


def test_b3_async_churn_converges_and_is_arrival_order_invariant() -> None:
    res = run_b3_async_churn(seed=303, n_epochs=10, n_workers=8, tau_max=2, dropout_rate=0.25)
    assert res.passed, f"B3 failed: {res}"
    assert res.stale_rejected >= 1
    assert res.order_invariance_max_diff < 1e-13
    assert res.final_orth_leak_sq < 1e-20
    assert res.converged_loss_ratio < 0.25


def test_sealkv_vllm_rollout_backend_config_pinning() -> None:
    cfg = SealKVRolloutBackendConfig(model_id="Qwen/Qwen3-8B-Base", kv_bits=3, block_size=64)
    args = cfg.to_vllm_engine_args()
    assert args["kv_cache_dtype"] == "sealkv_int3"
    assert args["sealkv_calibration_free"] is True
    assert args["sealkv_subtract_channel_offset"] is True
    assert cfg.estimated_decode_speedup_vs_bf16() >= 3.0
    assert len(cfg.config_digest()) == 32
    assert cfg.config_digest() == SealKVRolloutBackendConfig().config_digest()
    assert cfg.config_digest() != SealKVRolloutBackendConfig(kv_bits=2).config_digest()

    with pytest.raises(ValueError):
        SealKVRolloutBackendConfig(kv_bits=5)


def test_b3_sealkv_sealed_blocks_vs_atlaskv_pareto() -> None:
    res = run_b3_kv_compression_benchmark(
        seed=304, seq_len=512, head_dim=128, block_size=64, num_queries=32, atlaskv_rank=8
    )
    assert res.passed, f"B3 KV benchmark failed: {res}"
    assert res.offset_subtraction_lifted_2bit is True
    assert res.prefix_blocks_immutable_on_append is True
    assert res.arms["sealkv_3bit"].attn_output_cosine_sim > 0.99
    assert res.arms["sealkv_4bit"].attn_weight_kl < res.arms["sealkv_3bit"].attn_weight_kl
    assert res.arms["sealkv_3bit"].attn_weight_kl < res.arms["sealkv_2bit"].attn_weight_kl
    assert (
        res.arms["atlaskv_r8"].compression_ratio_vs_bf16
        > res.arms["sealkv_2bit"].compression_ratio_vs_bf16
    )
