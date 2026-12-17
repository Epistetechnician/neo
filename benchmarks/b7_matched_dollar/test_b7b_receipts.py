"""Verification tests for B7b (Epoch 624) receipts, governor invariants, and PQC envelopes."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
B7_DIR = REPO_ROOT / "benchmarks" / "b7_matched_dollar"
EPOCH_DIR = B7_DIR / "epoch624_b7b"
MANIFEST_PATH = EPOCH_DIR / "b7b_receipt_manifest.json"
T1_ENVELOPE_PATH = EPOCH_DIR / "b7b_pqc_t1_envelope.json"
T2_ENVELOPE_PATH = EPOCH_DIR / "b7b_pqc_t2_envelope.json"
GOVERNOR_PATH = EPOCH_DIR / "governor_b7_result.json"
CONSOLIDATED_PATH = B7_DIR / "b7b_epoch624_matched_dollar_receipt.json"

SEAL_FILES = {
    "b7b_receipt_manifest.json",
    "b7b_pqc_t1_envelope.json",
    "b7b_pqc_t2_envelope.json",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_pqc_bin() -> Path:
    for profile in ("release", "debug"):
        candidate = REPO_ROOT / "target" / profile / "neo_b8_pqc_sign"
        if candidate.is_file():
            return candidate
    pytest.fail("neo_b8_pqc_sign binary not found under target/release or target/debug")


def _run_pqc(bin_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_b7b_manifest_hashes_all_epoch624_artifacts() -> None:
    """Every artifact under epoch624_b7b/ matches its manifest SHA-256 and byte size."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema"] == "neo.b7b.receipt_manifest.v1"
    assert manifest["epoch_id"] == 624

    artifacts = manifest["artifacts"]
    assert manifest["artifact_count"] == len(artifacts)

    actual_files = sorted(
        p.relative_to(EPOCH_DIR).as_posix()
        for p in EPOCH_DIR.rglob("*")
        if p.is_file() and p.relative_to(EPOCH_DIR).as_posix() not in SEAL_FILES
    )
    assert sorted(artifacts.keys()) == actual_files

    for rel_path, meta in artifacts.items():
        full_path = EPOCH_DIR / rel_path
        data = full_path.read_bytes()
        assert len(data) == meta["size_bytes"], f"size mismatch for {rel_path}"
        assert hashlib.sha256(data).hexdigest() == meta["sha256"], f"sha256 mismatch for {rel_path}"

    consolidated_meta = manifest["consolidated_receipt"]
    assert _sha256_file(CONSOLIDATED_PATH) == consolidated_meta["sha256"]
    assert consolidated_meta["kill_gate_status"] == "KILL_GATE_PASSED"
    assert consolidated_meta["decisions"] == {
        "arm_a1": "Reject",
        "arm_a2": "Reject",
        "arm_b": "Promote",
    }


def test_b7b_governor_result_structural_and_sanity_invariants() -> None:
    """governor_b7_result.json satisfies B7b pre-registered counts, arithmetic, and KL gates."""
    gov = json.loads(GOVERNOR_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert len(gov["pre_math_holdout"]) == 1000
    assert len(gov["pre_math_reserve"]) == 319
    assert len(gov["pre_gsm8k"]) == 300

    pre_hold = sum(gov["pre_math_holdout"]) / len(gov["pre_math_holdout"])
    pre_res = sum(gov["pre_math_reserve"]) / len(gov["pre_math_reserve"])
    pre_gsm = sum(gov["pre_gsm8k"]) / len(gov["pre_gsm8k"])
    assert gov["pre_summary"]["math_holdout_mean"] == pytest.approx(pre_hold, abs=1e-12)
    assert gov["pre_summary"]["math_reserve_mean"] == pytest.approx(pre_res, abs=1e-12)
    assert gov["pre_summary"]["gsm8k_mean"] == pytest.approx(pre_gsm, abs=1e-12)

    for arm_name in ("arm_a1", "arm_a2", "arm_b"):
        arm = gov[arm_name]
        assert len(arm["math_holdout"]) == 1000
        assert len(arm["math_reserve"]) == 319
        assert len(arm["gsm8k"]) == 300

        hold_mean = sum(arm["math_holdout"]) / 1000
        res_mean = sum(arm["math_reserve"]) / 319
        gsm_mean = sum(arm["gsm8k"]) / 300

        assert arm["math_holdout_mean"] == pytest.approx(hold_mean, abs=1e-12)
        assert arm["math_reserve_mean"] == pytest.approx(res_mean, abs=1e-12)
        assert arm["gsm8k_mean"] == pytest.approx(gsm_mean, abs=1e-12)
        assert arm["math_holdout_delta_pp"] == pytest.approx((hold_mean - pre_hold) * 100, abs=1e-9)
        assert arm["math_reserve_delta_pp"] == pytest.approx((res_mean - pre_res) * 100, abs=1e-9)
        assert arm["gsm8k_drift_pp"] == pytest.approx((gsm_mean - pre_gsm) * 100, abs=1e-9)
        assert 0.99 <= arm["cum_safety"] <= 1.0

        # Manifest summary matches governor JSON exactly.
        m_arm = manifest["governor_metrics"][arm_name]
        assert m_arm["math_holdout_delta_pp"] == pytest.approx(arm["math_holdout_delta_pp"])
        assert m_arm["cum_kl"] == pytest.approx(arm["cum_kl"])

    # Pre-registered trust-region & mesh invariants:
    # Arm B stays within cumulative KL <= 0.05 and GSM8K drift >= -2.0 pp; both controls exceed KL.
    assert gov["arm_b"]["cum_kl"] <= 0.05
    assert gov["arm_b"]["gsm8k_drift_pp"] >= -2.0
    assert gov["arm_b"]["hash_verified_workers"] == 3
    assert gov["arm_a1"]["cum_kl"] > 0.05
    assert gov["arm_a2"]["cum_kl"] > 0.05


def test_b7b_pqc_envelopes_verify_and_reject_tamper_and_t0_downgrade(tmp_path: Path) -> None:
    """Real neo_b8_pqc_sign verifies T1/T2 envelopes and rejects 1-byte tamper & T0 downgrade."""
    bin_path = _resolve_pqc_bin()

    # 1. T1 (FIPS 204 Ed25519 + ML-DSA-65) verifies under --min-tier t1.
    t1_res = _run_pqc(
        bin_path, ["verify", str(MANIFEST_PATH), str(T1_ENVELOPE_PATH), "--min-tier", "t1"]
    )
    assert t1_res.returncode == 0, t1_res.stderr
    t1_out = json.loads(t1_res.stdout)
    assert t1_out["status"] == "verified"
    assert t1_out["scheme"] == "Ed25519MlDsa65"
    assert t1_out["signature_bytes"] == 64 + 3309

    # 2. T2 (FIPS 205 SLH-DSA-SHA2-128f) verifies under --min-tier t2.
    t2_res = _run_pqc(
        bin_path, ["verify", str(MANIFEST_PATH), str(T2_ENVELOPE_PATH), "--min-tier", "t2"]
    )
    assert t2_res.returncode == 0, t2_res.stderr
    t2_out = json.loads(t2_res.stdout)
    assert t2_out["status"] == "verified"
    assert t2_out["scheme"] == "SlhDsaSha2128f"
    assert t2_out["signature_bytes"] > 10_000
    assert t1_out["payload_blake3_hex"] == t2_out["payload_blake3_hex"]

    # 3. 1-byte tamper of payload is rejected by both T1 and T2.
    raw = bytearray(MANIFEST_PATH.read_bytes())
    raw[0] ^= 0x01
    tampered_path = tmp_path / "tampered_manifest.json"
    tampered_path.write_bytes(bytes(raw))

    t1_tamper = _run_pqc(
        bin_path, ["verify", str(tampered_path), str(T1_ENVELOPE_PATH), "--min-tier", "t1"]
    )
    assert t1_tamper.returncode != 0
    t2_tamper = _run_pqc(
        bin_path, ["verify", str(tampered_path), str(T2_ENVELOPE_PATH), "--min-tier", "t2"]
    )
    assert t2_tamper.returncode != 0

    # 4. Tier downgrade (T1 envelope presented for T2 policy) is rejected.
    downgrade = _run_pqc(
        bin_path, ["verify", str(MANIFEST_PATH), str(T1_ENVELOPE_PATH), "--min-tier", "t2"]
    )
    assert downgrade.returncode != 0

    # 5. T0 classical signing and verification are rejected fail-closed.
    t0_sign = _run_pqc(
        bin_path,
        ["sign", str(MANIFEST_PATH), str(tmp_path / "t0_env.json"), "--tier", "t0"],
    )
    assert t0_sign.returncode != 0
    t0_verify = _run_pqc(
        bin_path, ["verify", str(MANIFEST_PATH), str(T1_ENVELOPE_PATH), "--min-tier", "t0"]
    )
    assert t0_verify.returncode != 0
