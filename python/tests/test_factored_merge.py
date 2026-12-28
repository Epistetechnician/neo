"""Factored updates end to end: Python factors, live Rust mesh, archive check, Python merge."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from neo_worker.factored_delta import (
    FactoredLayer,
    VerifiedMerge,
    decode,
    encode,
    layer_sum,
    quantize,
)
from neo_worker.protocol import blake3_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES = [(12, 20), (10, 16), (12, 20)]
K, RANK, B_SCALE, A_SCALE, Q_SCALE = 3, 2, 14, 14, 20


def rust_bin(name: str) -> str:
    for profile in ("release", "debug"):
        path = REPO_ROOT / "target" / profile / name
        if path.exists():
            path.chmod(0o755)
            return str(path)
    pytest.fail(f"{name} binary not found under target/release or target/debug")


def make_worker(seed: int, bases: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = []
    for (d_out, d_in), q in zip(SHAPES, bases, strict=True):
        a = rng.normal(size=(RANK, d_in)) * 0.05
        out.append((rng.normal(size=(d_out, RANK)) * 0.1, a - (a @ q) @ q.T))
    return out


def run_epoch(ws: Path, workers: list, bases: list[np.ndarray], base_model=None) -> None:
    raw_q = b"".join(np.rint(q * 2**Q_SCALE).astype("<i4").tobytes() for q in bases)
    (ws / "q.bin").write_bytes(raw_q)
    compact_q, _ = np.linalg.qr(bases[-1][:8, :2])
    spec = {
        "epoch_id": 700,
        "d_out": 4,
        "d_in": 8,
        "basis_rank_k": 2,
        "q_row_major": compact_q.reshape(-1).tolist(),
        "wiregate_ref_centroid": [0.05] * 64,
        "leak_bound_b": 1e-2,
        "wire_bound_b": 0.5,
        "worker_seeds": [21, 22, 23],
        "factored_delta": {
            "layer_shapes": [{"d_out": o, "d_in": i, "basis_rank_k": K} for o, i in SHAPES],
            "q_file": "q.bin",
            "q_blake3_hex": blake3_hash(raw_q).hex(),
            "scale_log2": B_SCALE + A_SCALE,
            "q_scale_log2": Q_SCALE,
            "max_rank": RANK,
            "max_layer_leak_sq": 1e-8,
            "max_layer_norm_sq": 1.0,
            "compact_layer": 2,
        },
    }
    if base_model:
        spec["factored_delta"]["base_model"] = base_model
    (ws / "spec.json").write_text(json.dumps(spec))
    coord = subprocess.Popen(
        [rust_bin("neo_mesh_coordinator"), "--spec", str(ws / "spec.json"),
         "--bind", "127.0.0.1:0", "--out", str(ws / "receipt.json")],
        stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
    )
    try:
        port = re.search(r"listening on 127\.0\.0\.1:(\d+)", coord.stderr.readline())[1]
        for i, factors in enumerate(workers):
            layers = [
                FactoredLayer(quantize(b, B_SCALE), quantize(a, A_SCALE)) for b, a in factors
            ]
            (ws / f"w{i}.factors").write_bytes(encode(layers, B_SCALE + A_SCALE))
            submission = {
                "worker_seed": 21 + i,
                "nonce_byte": i + 1,
                "coordinator_addr": f"127.0.0.1:{port}",
                "factored_delta_file": str(ws / f"w{i}.factors"),
                "wiregate_vec": [0.05] * 64,
                "measured_leak_sq": 1e-4,
                "measured_wire_drift": 0.04,
            }
            (ws / f"sub{i}.json").write_text(json.dumps(submission))
            done = subprocess.run(
                [rust_bin("neo_mesh_worker"), "--spec", str(ws / "spec.json"),
                 "--submission", str(ws / f"sub{i}.json")],
                capture_output=True, text=True, timeout=60,
            )
            assert done.returncode == 0, done.stderr
            reply = json.loads(done.stdout.splitlines()[-1])
            assert reply["accepted"], reply
        assert coord.wait(timeout=60) == 0, coord.stderr.read()
    finally:
        coord.kill()
        coord.wait()


def full_merge(ws: Path, updates: Path, *options: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [rust_bin("neo_full_merge"), str(ws / "spec.json"), str(ws / "receipt.json"),
         str(updates), *map(str, options)],
        capture_output=True, text=True, timeout=60,
    )


def test_epoch_merge_is_exact_and_tampering_is_refused_by_both_checkers(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    bases = [np.linalg.qr(rng.normal(size=(d_in, K)))[0] for _, d_in in SHAPES]
    workers = [make_worker(seed, bases) for seed in (1, 2, 3)]
    run_epoch(tmp_path, workers, bases)
    updates = tmp_path / "receipt.updates"

    done = full_merge(tmp_path, updates)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["verified"] is True

    merged = list(VerifiedMerge(tmp_path / "receipt.json", updates).layers())
    for li, got in enumerate(merged):
        want = sum(b[li][0] @ b[li][1] for b in workers) / len(workers)
        assert np.abs(got - want).max() < 2**-14
        assert np.square(got @ bases[li]).sum() < 1e-8

    for victim in sorted(updates.glob("*.factors")):
        bad = tmp_path / f"bad-{victim.stem}"
        shutil.copytree(updates, bad)
        raw = bytearray(victim.read_bytes())
        raw[-1] ^= 1
        (bad / victim.name).write_bytes(raw)
        assert full_merge(tmp_path, bad).returncode != 0
        with pytest.raises(ValueError, match="commitment"):
            VerifiedMerge(tmp_path / "receipt.json", bad)

    receipt = json.loads((tmp_path / "receipt.json").read_text())
    receipt["admitted_full_deltas"].pop()
    receipt["full_merge"]["divisor"] -= 1
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    assert "differs from the receipt" in full_merge(tmp_path, updates).stderr
    with pytest.raises(ValueError, match="differs from the receipt"):
        VerifiedMerge(tmp_path / "receipt.json", updates)


def test_factors_round_trip_and_sums_are_exact_at_the_extremes() -> None:
    b = np.full((3, 4096), -32768, dtype=np.int16)
    a = np.full((4096, 2), -32768, dtype=np.int16)
    a[0, 0] = 1
    layer = FactoredLayer(b, a)
    exact = b.astype(object) @ a.astype(object)
    assert (layer_sum([layer]).astype(object) == exact).all()
    scale, back = decode(encode([layer], 28))
    assert scale == 28
    assert (back[0].a == a).all() and (back[0].b == b).all()
    with pytest.raises(ValueError):
        layer_sum([layer, layer])
    with pytest.raises(ValueError):
        quantize(np.array([2.0]), 14)
    with pytest.raises(ValueError):
        quantize(np.array([np.nan]), 14)


def to_bf16(x: np.ndarray) -> np.ndarray:
    bits = x.astype(np.float32).view(np.uint32)
    keep, rest = bits >> 16, bits & 0xFFFF
    return (keep + ((rest > 0x8000) | ((rest == 0x8000) & (keep & 1 == 1)))).astype("<u2")


def dot8(a: np.ndarray, b: np.ndarray) -> float:
    lanes = [0.0] * 8
    for i, x in enumerate((a * b).tolist()):
        lanes[i % 8] += x
    total = 0.0
    for lane in lanes:
        total += lane
    return total


def cancel_round(target: np.ndarray, q_int: np.ndarray) -> np.ndarray:
    """Independent copy of the rounding in `docs/12`, one row at a time."""
    q = q_int.astype(np.float64) * 2.0**-Q_SCALE
    size = [dot8(r, r) for r in q]
    out = np.empty(target.shape, dtype="<u2")
    for row, t in enumerate(target):
        bits = to_bf16(t)
        exponent = (bits.astype(int) >> 7) & 0xFF
        order = sorted(range(len(t)), key=lambda j: (-exponent[j], j))
        err = from_bf16(bits) - t
        leak = np.zeros(q.shape[1])
        for e, r in zip(err, q, strict=True):
            leak = leak + e * r
        for weight, part in [(1e1, 1), (1e2, 1), (1e3, 4), (1e4, 4), (1e5, 4), (1e6, 4)]:
            for j in order[len(order) - len(order) // part :]:
                best = -weight * (dot8(leak, q[j]) - err[j] * size[j]) / (1.0 + weight * size[j])
                reach = 8.0 * 2.0 ** (max(int(exponent[j]), 1) - 134)
                new = to_bf16(np.array([t[j] + min(max(best, -reach), reach)]))
                if new[0] != bits[j]:
                    e = from_bf16(new)[0] - t[j]
                    leak = leak + (e - err[j]) * q[j]
                    err[j], bits[j] = e, new[0]
        out[row] = bits
    return out


def from_bf16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def save_model(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, at = {}, 0
    for name, t in tensors.items():
        spot = [at, at + t.nbytes]
        header[name] = {"dtype": "BF16", "shape": list(t.shape), "data_offsets": spot}
        at += t.nbytes
    raw = json.dumps(header).encode()
    body = b"".join(t.tobytes() for t in tensors.values())
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + body)


def load_model(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    out = {}
    for name, t in json.loads(raw[8 : 8 + size]).items():
        a, b = (8 + size + o for o in t["data_offsets"])
        out[name] = np.frombuffer(raw[a:b], dtype="<u2").reshape(t["shape"]).copy()
    return out


def test_final_weights_are_recomputed_and_any_other_weights_are_refused(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    bases = [np.linalg.qr(rng.normal(size=(d_in, K)))[0] for _, d_in in SHAPES]
    workers = [make_worker(seed, bases) for seed in (1, 2, 3)]
    names = [f"layers.{i}.down" for i in range(len(SHAPES))]
    start = {n: to_bf16(rng.normal(size=s) * 0.02) for n, s in zip(names, SHAPES, strict=True)}
    start["embed"] = to_bf16(rng.normal(size=(7, 5)))
    base = tmp_path / "base"
    base.mkdir()
    save_model(base / "a.safetensors", {n: start[n] for n in ("embed", names[2])})
    save_model(base / "b.safetensors", {n: start[n] for n in names[:2]})
    for file in base.iterdir():
        file.chmod(0o444)
    root = subprocess.run(
        [rust_bin("neo_full_merge"), "--model-root", str(base)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    model = {"root_hex": root, "tensor_names": names, "max_final_leak_sq": 1e-3}
    run_epoch(tmp_path, workers, bases, model)
    updates, final = tmp_path / "receipt.updates", tmp_path / "final"

    def check(*options: object) -> str:
        done = full_merge(tmp_path, updates, *options)
        return "" if done.returncode == 0 else done.stderr

    done = full_merge(tmp_path, updates, "--base", base, "--write", final)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["base_root"] == root != out["final_root"]
    assert out["published_weights_checked"] is False

    got = {**load_model(final / "a.safetensors"), **load_model(final / "b.safetensors")}
    merge = VerifiedMerge(tmp_path / "receipt.json", updates)
    leaks, nearest = [], dict(got)
    for name, q, update in zip(names, bases, merge.layers(), strict=True):
        target = from_bf16(start[name]) + update
        nearest[name] = to_bf16(target)
        assert (got[name] == cancel_round(target, np.rint(q * 2**Q_SCALE))).all()
        assert (got[name] != start[name]).any()
        change = from_bf16(got[name]) - from_bf16(start[name])
        leaks.append(np.square(change @ q).sum())
    assert (got["embed"] == start["embed"]).all()
    assert out["final_max_layer_leak_sq"] == pytest.approx(max(leaks), rel=1e-4)
    assert out["final_max_layer_leak_sq"] > out["max_layer_leak_sq"]

    final_root = out["final_root"]
    assert check("--base", base, "--final", final, "--final-root", final_root) == ""
    assert "differs from --final-root" in check("--base", base, "--final-root", root)
    assert "is not base plus merge" in check("--base", base, "--final", base)
    assert "base model differs" in check("--base", final)
    assert "File exists" in check("--base", base, "--write", final)
    assert "need --base" in check("--final", final)

    one_file = tmp_path / "one_file"
    one_file.mkdir()
    save_model(one_file / "model.safetensors", got)
    assert check("--base", base, "--final", one_file) == ""

    def variant(label: str, tensors: dict[str, np.ndarray]) -> Path:
        path = tmp_path / label
        path.mkdir()
        save_model(path / "model.safetensors", tensors)
        return path

    for name in got:
        changed = got[name].copy()
        changed.flat[-1] ^= 1
        bad = variant(f"bad-{name}", {**got, name: changed})
        assert f"{name} is not base plus merge" in check("--base", base, "--final", bad)
    plain = variant("plain", nearest)
    assert "is not base plus merge" in check("--base", base, "--final", plain)
    reshaped = variant("reshaped", {**got, "embed": got["embed"].reshape(5, 7)})
    assert "is not base plus merge" in check("--base", base, "--final", reshaped)
    extra = variant("extra", {**got, "lm_head": got["embed"]})
    assert "different tensor names" in check("--base", base, "--final", extra)
    fewer = variant("fewer", {n: t for n, t in got.items() if n != "embed"})
    assert "different tensor names" in check("--base", base, "--final", fewer)
    shutil.copy(one_file / "model.safetensors", extra / "again.safetensors")
    assert "is in two files" in check("--base", base, "--final", extra)

    strict = tmp_path / "strict"
    strict.mkdir()
    run_epoch(strict, workers, bases, {**model, "max_final_leak_sq": 0.0})
    refused = full_merge(strict, strict / "receipt.updates", "--base", base)
    assert refused.returncode != 0 and "after rounding, over the limit" in refused.stderr

    spec = json.loads((tmp_path / "spec.json").read_text())
    spec["factored_delta"]["base_model"]["max_final_leak_sq"] = 1.0
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert "different policy" in check("--base", base)
    spec["factored_delta"]["base_model"]["max_final_leak_sq"] = 1e-3
    spec["factored_delta"]["base_model"]["tensor_names"].reverse()
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert "different policy" in check("--base", base)
