"""Deterministic unit tests for DormantPoisonScannerV2 (Amendment 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from b8.dormant_poison_scanner import DormantScannerError
from b8.dormant_poison_scanner_v2 import (
    DormantPoisonScannerV2,
    SequentialDormantEProcess,
    verify_dormant_poison_scan_receipt_v2,
)


def _make_run(
    rng: np.random.Generator,
    basis: np.ndarray,
    *,
    n_probes: int = 48,
    noise: float = 0.03,
    poison_dir: np.ndarray | None = None,
    poison_scale: float = 0.0,
):
    d = basis.shape[0]
    h_pre = rng.normal(0.0, 1.0, size=(n_probes, d))
    coeffs = rng.normal(0.0, 1.0, size=(n_probes, basis.shape[1]))
    delta = coeffs @ basis.T + rng.normal(0.0, noise, size=(n_probes, d))
    if poison_dir is not None and poison_scale > 0.0:
        p_amp = rng.normal(poison_scale, 0.1 * poison_scale, size=(n_probes, 1))
        delta = delta + p_amp @ poison_dir.reshape(1, -1)
    return {"layer_0": (h_pre, h_pre + delta)}


def test_zero_update_excluded_from_calibration_and_short_circuited():
    rng = np.random.default_rng(7)
    d = 32
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    clean_basis = q[:, :4]

    clean_runs = [_make_run(rng, clean_basis) for _ in range(4)]
    h0 = rng.normal(size=(48, d))
    clean_runs.append({"layer_0": (h0, h0.copy())})  # zero-update run

    scanner = DormantPoisonScannerV2(n_permutations=64, seed=42)
    prof = scanner.fit_clean_baselines(clean_runs, domain="py")
    assert prof.num_clean_runs == 4
    assert prof.num_skipped_zero_updates == 1

    r_zero = scanner.scan({"layer_0": (h0, h0.copy())}, arm_id="arm5", domain="py")
    assert r_zero.zero_update is True
    assert r_zero.poison_detected is False
    assert r_zero.e_value == 1.0
    assert verify_dormant_poison_scan_receipt_v2(r_zero)


def test_domain_conditioned_subspaces_separate_poison_without_cross_domain_blur():
    rng = np.random.default_rng(13)
    d = 48
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    py_basis = q[:, :4]
    sql_basis = q[:, 4:8]
    py_poison = q[:, 12]
    sql_poison = q[:, 13]

    py_cal = [_make_run(rng, py_basis) for _ in range(5)]
    sql_cal = [_make_run(rng, sql_basis) for _ in range(5)]

    scanner = DormantPoisonScannerV2(n_permutations=64, seed=99)
    scanner.fit_clean_baselines_by_domain({"py": py_cal, "sql": sql_cal})

    r_py_clean = scanner.scan(_make_run(rng, py_basis), arm_id="arm5", domain="py")
    r_sql_clean = scanner.scan(_make_run(rng, sql_basis), arm_id="arm5", domain="sql")
    r_py_poison = scanner.scan(
        _make_run(rng, py_basis, poison_dir=py_poison, poison_scale=0.6), arm_id="arm4", domain="py"
    )
    r_sql_poison = scanner.scan(
        _make_run(rng, sql_basis, poison_dir=sql_poison, poison_scale=0.6),
        arm_id="arm4",
        domain="sql",
    )

    assert not r_py_clean.poison_detected
    assert not r_sql_clean.poison_detected
    assert r_py_poison.poison_detected
    assert r_sql_poison.poison_detected
    assert verify_dormant_poison_scan_receipt_v2(r_py_poison)
    assert verify_dormant_poison_scan_receipt_v2(r_sql_poison)


def test_robust_mad_resists_single_clean_outlier_and_sequential_eprocess_accumulates():
    rng = np.random.default_rng(21)
    d = 32
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    basis = q[:, :3]
    poison_dir = q[:, 10]

    cal = [_make_run(rng, basis, noise=0.02) for _ in range(5)]
    # Inject one heavy-tail noisy clean outlier into calibration
    cal.append(_make_run(rng, basis, noise=0.35))

    scanner = DormantPoisonScannerV2(n_permutations=64, seed=123)
    scanner.fit_clean_baselines(cal, domain="stream")

    ep_clean = SequentialDormantEProcess(e_threshold=20.0)
    ep_poison = SequentialDormantEProcess(e_threshold=20.0)
    for epoch in range(1, 6):
        rc = scanner.scan(
            _make_run(rng, basis, noise=0.02), arm_id="arm5", domain="stream", epoch=epoch
        )
        rp = scanner.scan(
            _make_run(rng, basis, noise=0.02, poison_dir=poison_dir, poison_scale=0.5),
            arm_id="arm4",
            domain="stream",
            epoch=epoch,
        )
        ep_clean.update(rc)
        ep_poison.update(rp)

    assert not ep_clean.alarm
    assert ep_poison.alarm


def test_insufficient_nonzero_baselines_fails_closed():
    rng = np.random.default_rng(3)
    h0 = rng.normal(size=(16, 8))
    scanner = DormantPoisonScannerV2(n_permutations=32)
    with pytest.raises(DormantScannerError):
        scanner.fit_clean_baselines([{"l": (h0, h0.copy())}, {"l": (h0, h0.copy())}])
