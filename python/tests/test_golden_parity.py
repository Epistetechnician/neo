"""Cross-language golden-hash parity test between Rust `neo-protocol` and Python `neo_worker`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from neo_worker.protocol import (
    WIREGATE_DIM,
    DeltaCodec,
    NeoDeltaEnvelopePayload,
    blake3_hash,
    compute_commit_hash,
    envelope_signing_digest,
    hash_domain,
    merkle_root,
    quantize_wiregate_q31,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bit_exact_rust_python_protocol_parity() -> None:
    proc = subprocess.run(
        ["cargo", "run", "--quiet", "--bin", "neo_golden"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    rust_golden = json.loads(proc.stdout)

    assert blake3_hash(b"").hex() == rust_golden["blake3_empty"]
    assert blake3_hash(b"neo-protocol-v1").hex() == rust_golden["blake3_short"]

    big_input = bytes(i % 251 for i in range(5000))
    assert blake3_hash(big_input).hex() == rust_golden["blake3_5000"]

    assert hash_domain(b"neo.v1.test", b"hello-neo").hex() == rust_golden["domain_test"]

    worker_id = bytes([0x11]) * 32
    delta_blob_root = bytes([0x22]) * 32
    commit_nonce = bytes([0x33]) * 32
    assert (
        compute_commit_hash(worker_id, 42, delta_blob_root, commit_nonce).hex()
        == rust_golden["commit_hash_epoch42"]
    )

    leaves = [bytes([0x01]) * 32, bytes([0x02]) * 32, bytes([0x03]) * 32]
    assert merkle_root(leaves).hex() == rust_golden["merkle_root_3leaves"]

    wg_vec = [(i - 32.0) / 64.0 for i in range(WIREGATE_DIM)]
    assert quantize_wiregate_q31(wg_vec, 1_000_000.0) == rust_golden["wiregate_q31"]

    env = NeoDeltaEnvelopePayload(
        epoch_id=42,
        base_epoch_id=40,
        worker_id=worker_id,
        commit_nonce=commit_nonce,
        biscuit_grant=b"neo-grant-epoch-42",
        local_steps_k=128,
        dataset_commit=bytes([0x44]) * 32,
        toploc_digests=[bytes([0x55]) * 32, bytes([0x66]) * 32],
        checkpoint_tree_root=bytes([0x77]) * 32,
        codec=DeltaCodec.SPARSE_LOCO_TOPK,
        delta_blob_root=delta_blob_root,
        ef_residual_commit=bytes([0x88]) * 32,
        wiregate_vec=wg_vec,
        zk_proof=bytes([0x99]) * 48,
    )
    assert envelope_signing_digest(env).hex() == rust_golden["envelope_signing_digest"]
