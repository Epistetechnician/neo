"""Local CPU unit tests for B10 CM-1 uncheatable harness + SealKV parity + Rust neo_verify."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "python"))

import cm_harness as h  # noqa: E402
from neo_worker.sealkv import decode_sealed_kv_blocks, encode_sealed_kv_blocks  # noqa: E402


def test_config_hash_and_marin_9280_guard() -> None:
    d_hex = h.make_sealkv_config_digest()
    cfg_s = h.CanonicalExperimentConfig(
        sealkv_config_digest_hex=d_hex,
        flop_budget_total=2.0e17,
        arm_name="S",
        topology="sequential",
        worker_idx=-1,
        shard_id="union",
        seed=625,
    )
    cfg_p = h.CanonicalExperimentConfig(
        sealkv_config_digest_hex=d_hex,
        flop_budget_total=2.0e17,
        arm_name="P_w0",
        topology="parallel_k4",
        worker_idx=0,
        shard_id="algebra+prealgebra",
        seed=626,
    )
    assert cfg_s.invariant_digest_sha256() == cfg_p.invariant_digest_sha256()
    h.assert_arm_config_parity(cfg_s, cfg_p)

    # Simulate silent Marin #9280 sliding-window drift
    cfg_drift = h.CanonicalExperimentConfig(
        sealkv_config_digest_hex=d_hex,
        flop_budget_total=2.0e17,
        sliding_window=2048,
        arm_name="P_w0",
        topology="parallel_k4",
    )
    try:
        h.assert_arm_config_parity(cfg_s, cfg_drift)
        raise AssertionError("Expected CONFIG_DRIFT_DETECTED")
    except ValueError as e:
        assert "sliding_window" in str(e)


def test_flop_ledger_charges_all_buckets() -> None:
    lg = h.FlopLedger()
    lg.add_prefill(256 * 8, 256.0)
    lg.add_decode(128 * 32, 320.0)
    lg.add_policy_fwd_bwd(20 * 300, 300.0, lora_params=36 * 32 * (4096 + 12288))
    lg.add_ref_kl_fwd(1000)
    lg.add_setup_svd_qr(5e14)
    lg.add_muon_ns(12288, 32, 36, steps=5)
    lg.add_ozaki_merge(1e10)
    lg.add_sealkv_blocks(128)
    total = lg.total_accounted_train_flops()
    d = lg.to_dict()
    for key in (
        "prefill_flops",
        "decode_flops",
        "policy_fwd_flops",
        "policy_bwd_flops",
        "ref_kl_fwd_flops",
        "setup_svd_qr_flops",
        "muon_ns_flops",
        "ozaki_merge_flops",
        "sealkv_quant_flops",
    ):
        assert d[key] > 0.0, f"expected positive {key}"
    assert math.isclose(total, d["total_accounted_train_flops"], rel_tol=1e-12)
    merged = h.FlopLedger.merge_sum([lg, lg])
    assert math.isclose(merged.total_accounted_train_flops(), 2.0 * total, rel_tol=1e-12)
    # Eval FLOPs are kept separate from train FLOPs
    lg.eval_flops_excluded_from_train += 1e16
    assert math.isclose(lg.total_accounted_train_flops(), total, rel_tol=1e-12)


def test_multi_link_and_eb_mdl() -> None:
    rng = np.random.default_rng(0)
    a = np.clip(rng.normal(0.36, 0.25, size=1000), 0.0, 1.0).tolist()
    b = np.clip(np.asarray(a) + rng.normal(0.06, 0.15, size=1000), 0.0, 1.0).tolist()
    res = h.multi_link_paired_effect(a, b, n_boot=500, seed=42)
    assert res["sign_consistent"] is True
    assert res["all_positive_ci95"] is True
    for lk in ("identity", "logistic", "probit", "cloglog"):
        assert res["links"][lk]["estimate"] > 0.0
    diffs = (np.asarray(b) - np.asarray(a)).tolist()
    assert h.eb_mdl_lcb(diffs, mdl_bits=8.0, alpha=0.01) > 0.0
    assert h.eb_mdl_lcb(diffs, mdl_bits=32.0, alpha=0.01) < h.eb_mdl_lcb(
        diffs, mdl_bits=8.0, alpha=0.01
    )


def test_merge_ns_vs_avg_and_ozaki() -> None:
    rng = np.random.default_rng(7)
    d_out, r, d_in, k_q = 64, 8, 128, 16
    q_mat, _ = np.linalg.qr(rng.normal(size=(d_in, k_q)), mode="reduced")
    a_raw = rng.normal(size=(r, d_in))
    a_null = a_raw - (a_raw @ q_mat) @ q_mat.T
    a_orth, _ = np.linalg.qr(a_null.T, mode="reduced")
    lora_a = a_orth.T

    # Create 4 specialists with correlated dominant direction + distinct secondary signals
    shared = rng.normal(size=(d_out, r))
    shared /= np.linalg.norm(shared)
    workers = []
    for i in range(4):
        spec = np.zeros((d_out, r))
        spec[:, i] = 1.0
        w = 0.8 * shared + 0.6 * spec + 0.05 * rng.normal(size=(d_out, r))
        workers.append(w)

    m_avg, d_avg = h.merge_worker_b_factors_np(workers, method="avg", lora_a=lora_a, q_basis=q_mat)
    m_ns, d_ns = h.merge_worker_b_factors_np(workers, method="ns", lora_a=lora_a, q_basis=q_mat)
    assert math.isclose(d_avg["avg_norm"], d_ns["merged_norm"], rel_tol=1e-6)
    assert d_ns["leak_sq_post_proj"] < 1e-20
    assert 0.0 < d_ns["cos_vs_avg"] < 0.999
    assert not np.allclose(m_avg, m_ns)

    # Bit-exact Ozaki-RNS deterministic certificate slice
    q_64x8, _ = np.linalg.qr(rng.normal(size=(64, 8)), mode="reduced")
    sl = rng.normal(size=(16, 64))
    p1, dig1 = h.ozaki_cert_slice(sl, q_64x8)
    p2, dig2 = h.ozaki_cert_slice(sl.copy(), q_64x8.copy())
    assert dig1 == dig2
    assert float(np.sum((p1 @ q_64x8) ** 2)) < 1e-8
    assert np.array_equal(p1, p2)


def test_sealkv_torch_matches_numpy_codec() -> None:
    torch = pytest.importorskip("torch", reason="requires PyTorch for SealKV parity check")
    rng = np.random.default_rng(123)
    kv_np = rng.normal(size=(32, 128)).astype(np.float32)
    stream = encode_sealed_kv_blocks(kv_np, bits=3, block_size=32, subtract_offset=True)
    recon_np = decode_sealed_kv_blocks(stream)

    # Standalone math check mirroring make_torch_sealkv_cache_class
    h_np = np.array([[1.0]], dtype=np.float32)
    while h_np.shape[0] < 128:
        h_np = np.block([[h_np, h_np], [h_np, -h_np]])
    h_np = h_np / math.sqrt(128.0)
    h_t = torch.from_numpy(h_np)

    x = torch.from_numpy(kv_np).unsqueeze(0).unsqueeze(0)  # (1, 1, 32, 128)
    levels = 7
    q_max = 3.5
    offset = x.mean(dim=-2, keepdim=True).to(torch.float16).float()
    rotated = torch.matmul(x - offset, h_t)
    scale = (
        (rotated.abs().amax(dim=-1, keepdim=True) / q_max)
        .clamp_min(1e-8)
        .to(torch.float16)
        .float()
        .clamp_min(1e-8)
    )
    codes = torch.round(rotated / scale + q_max).clamp(0.0, float(levels))
    recon_t = (torch.matmul((codes - q_max) * scale, h_t) + offset).squeeze(0).squeeze(0).numpy()

    max_diff = float(np.max(np.abs(recon_np - recon_t)))
    assert max_diff < 1e-4, f"SealKV numpy vs torch mismatch: max_diff={max_diff}"
    ratio = (kv_np.size * 2) / stream.total_wire_bytes
    assert ratio > 3.5, f"unexpectedly low SealKV 3-bit ratio: {ratio}"


def _resolve_rust_bin(name: str) -> Path:
    for profile in ("release", "debug"):
        candidate = REPO_ROOT / "target" / profile / name
        if candidate.is_file():
            return candidate
    pytest.fail(f"{name} binary not found under target/release or target/debug")


def test_rust_neo_node_and_neo_verify_roundtrip() -> None:
    neo_node = _resolve_rust_bin("neo_node")
    neo_verify = _resolve_rust_bin("neo_verify")

    rng = np.random.default_rng(99)
    q_64x8, _ = np.linalg.qr(rng.normal(size=(64, 8)), mode="reduced")
    honest = [rng.normal(size=(16, 64)).reshape(-1).tolist() for _ in range(4)]
    req = h.build_neo_epoch_request(
        epoch_id=6250,
        q_64x8=q_64x8.reshape(-1).tolist(),
        honest_slices=honest,
        paired_holdout_diffs=[0.25] * 1000,
        core_fallback_diffs=[0.10] * 300,
        paired_pre_scores=[0.35] * 1000,
        core_pre_scores=[0.50] * 300,
        step_kl=0.02,
        safety_retention=0.999,
        wiregate_drift=1.0,
        include_byzantine=True,
    )
    with tempfile.TemporaryDirectory() as td:
        req_p = Path(td) / "req.json"
        bun_p = Path(td) / "bundle.json"
        req_p.write_text(json.dumps(req))
        r1 = subprocess.run([str(neo_node), str(req_p), str(bun_p)], capture_output=True, text=True)
        assert r1.returncode == 0, f"neo_node failed: {r1.stderr}"
        r2 = subprocess.run([str(neo_verify), str(bun_p)], capture_output=True, text=True)
        assert r2.returncode == 0, f"neo_verify failed: {r2.stderr}"
        assert "VERIFIED" in r2.stdout and "decision=Promote" in r2.stdout, r2.stdout
        bundle = json.loads(bun_p.read_text())
        assert bundle["admitted_count"] == 4
        assert any(not w["admitted"] and w["worker_index"] == 4 for w in bundle["worker_records"])


if __name__ == "__main__":
    for fn in (
        test_config_hash_and_marin_9280_guard,
        test_flop_ledger_charges_all_buckets,
        test_multi_link_and_eb_mdl,
        test_merge_ns_vs_avg_and_ozaki,
        test_sealkv_torch_matches_numpy_codec,
        test_rust_neo_node_and_neo_verify_roundtrip,
    ):
        fn()
        print(f"PASS {fn.__name__}")
