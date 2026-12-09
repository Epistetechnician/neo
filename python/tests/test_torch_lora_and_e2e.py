"""Unit & end-to-end integration tests for PyTorch Transformer LoRA, TOPLOC, DeMo, and Rust CLI."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from neo_worker.nullspace_muloco import RightNullSpaceBasis  # noqa: E402
from neo_worker.orchestrator import run_live_python_rust_epoch  # noqa: E402
from neo_worker.torch_lora import (  # noqa: E402
    DeMoDCTCodec,
    TinyCausalTransformer,
    compute_replay_kl,
    toploc_distance,
    toploc_fingerprint,
    train_lora_head_nullspace_epoch,
)


def test_torch_transformer_lora_nullspace_beats_random_and_unconstrained_on_replay_kl() -> None:
    torch.manual_seed(123)
    vocab, d_model = 16, 16
    base = TinyCausalTransformer(vocab_size=vocab, d_model=d_model, n_heads=2, lora_rank=4, seed=7)
    task_a_ids = torch.randint(0, vocab, (16, 8))
    task_b_ids = torch.randint(0, vocab, (24, 8))
    task_b_tgt = (task_b_ids + 5) % vocab

    true_basis = base.extract_head_basis(task_a_ids, rank_k=6)
    rng = np.random.default_rng(7)
    rand_basis = RightNullSpaceBasis(d_in=d_model, q_init=rng.standard_normal((d_model, 6)))

    with torch.no_grad():
        logits_ref, _ = base(task_a_ids)

    kls: dict[str, float] = {}
    for arm, active_basis in (
        ("nullspace", true_basis),
        ("random_basis", rand_basis),
        ("unconstrained", None),
    ):
        m = TinyCausalTransformer(vocab_size=vocab, d_model=d_model, n_heads=2, lora_rank=4, seed=7)
        m.load_state_dict(base.state_dict())
        delta, _ = train_lora_head_nullspace_epoch(
            m, task_b_ids, task_b_tgt, basis=active_basis, steps=14, lr=0.12, use_muon=True
        )
        if arm == "nullspace":
            assert true_basis.orth_leak_sq(delta) < 1e-12
        with torch.no_grad():
            logits_after, _ = m(task_a_ids)
        kls[arm] = compute_replay_kl(logits_ref, logits_after)

    # NullSpace projection beats rank-matched random & unconstrained on Task A replay_kl
    assert kls["nullspace"] < kls["random_basis"] * 0.5
    assert kls["nullspace"] < kls["unconstrained"] * 0.5
    assert kls["nullspace"] < 0.01


def test_toploc_fingerprint_is_deterministic_and_detects_logit_tampering() -> None:
    logits = torch.tensor([[[1.2, -0.5, 3.4, 0.1, 2.7, -1.3, 0.8, 2.1, -0.2, 1.9]]])
    fp1 = toploc_fingerprint(logits, top_k=6)
    fp2 = toploc_fingerprint(logits + 1e-5, top_k=6)
    fp_tampered = toploc_fingerprint(logits * -1.0, top_k=6)

    ok_close, diff_close = toploc_distance(fp1, fp2, tol=2)
    ok_bad, _ = toploc_distance(fp1, fp_tampered, tol=2)
    assert ok_close and diff_close <= 1
    assert not ok_bad


def test_demo_dct_codec_compresses_and_preserves_nullspace() -> None:
    rng = np.random.default_rng(55)
    basis = RightNullSpaceBasis(d_in=32, q_init=rng.standard_normal((32, 6)))
    codec = DeMoDCTCodec(shape=(16, 32), keep_frac=0.2)
    for _ in range(4):
        raw = basis.project(rng.standard_normal((16, 32)))
        recon, ratio = codec.compress_and_reconstruct(raw, basis=basis)
        assert ratio >= 4.5
        assert basis.orth_leak_sq(recon) < 1e-22


def test_live_python_pytorch_to_rust_neo_node_and_offline_neo_verify_e2e() -> None:
    res = run_live_python_rust_epoch(seed=2026, n_honest=4, include_byzantine=True)
    bundle = res["bundle"]

    assert res["replay_kl"] < 0.01
    assert bundle["admitted_count"] == 4  # 4 honest admitted; 1 Byzantine rejected fail-closed
    assert len(bundle["worker_records"]) == 5
    assert bundle["worker_records"][4]["admitted"] is False
    assert bundle["promotion_verdict"]["decision"] == "Promote"
    assert bundle["post_merge_orth_leak_sq"] < 1e-18
    assert sum(p["share_bps"] for p in bundle["payouts"]) == 10_000
    assert "VERIFIED epoch=1 admitted=4 decision=Promote" in res["verify_stdout"]
    assert res["tamper_rejected"] is True
