"""Parallel benchmark runner: one thread per (arm, family), inference calls
routed through a shared batching inferer. Thread-parallelism is semantically
exact for Stage 4A because frozen arms never adapt to prior model responses -
every prompt is a pure function of the deterministic episode stream."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .harness import run_family

SEMANTIC_KEYS = (
    "family_id", "split", "episode", "task_id", "domain", "arm_id",
    "passed", "score", "detail", "unauthorized_tables", "abstained",
)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


ROW_ORDER = ("arm_id", "family_id", "episode", "task_id")


def artifact_digest(rows: list[dict]) -> str:
    # normalize through a json round trip and canonical row ordering so the
    # digest is identical whether computed pre-serialization over
    # thread-completion-ordered rows or post-deserialization over sorted rows
    semantic_rows = json.loads(json.dumps(
        [{k: r[k] for k in SEMANTIC_KEYS if k in r} for r in rows], default=str
    ))
    semantic_rows.sort(key=lambda r: tuple(str(r.get(k, "")) for k in ROW_ORDER))
    return hashlib.sha256(canonical(semantic_rows)).hexdigest()


class BatchingInferer:
    """Queues inference requests from worker threads and fulfills them in
    batches via a backend generate_fn(req_dicts, max_tokens) -> responses.
    Each request dict carries prompt/max_tokens/think so the backend can
    apply per-request chat-template thinking control.
    Greedy-decoding prefix property makes mixed max_tokens batching exact:
    a request truncated to its own cap is bit-identical to generating with
    that cap (EOS before the cap ends the sequence either way)."""

    def __init__(self, generate_fn, max_batch: int = 24, batch_window_s: float = 0.15):
        self.generate_fn = generate_fn
        self.max_batch = max_batch
        self.batch_window_s = batch_window_s
        self._pending: list[dict] = []
        self._cond = threading.Condition()
        self._shutdown = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.stats = {"batches": 0, "requests": 0, "output_tokens": 0, "input_tokens": 0}

    def infer(self, prompt: str, max_tokens: int, think: bool = False) -> str:
        req = {
            "prompt": prompt, "max_tokens": max_tokens, "think": think,
            "event": threading.Event(), "response": None, "error": None,
        }
        with self._cond:
            self._pending.append(req)
            self._cond.notify()
        req["event"].wait()
        if req["error"] is not None:
            raise RuntimeError(f"inference failed: {req['error']}")
        return req["response"]

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._shutdown:
                    self._cond.wait(timeout=self.batch_window_s)
                if self._shutdown and not self._pending:
                    return
                deadline = time.monotonic() + self.batch_window_s
                while len(self._pending) < self.max_batch:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
                    if len(self._pending) >= self.max_batch:
                        break
                batch = self._pending[: self.max_batch]
                del self._pending[: self.max_batch]
            if not batch:
                continue
            try:
                cap = max(r["max_tokens"] for r in batch)
                outs = self.generate_fn(batch, cap)
                for r, out in zip(batch, outs):
                    r["response"] = out
            except Exception as e:  # noqa: BLE001 - propagate to every waiter
                err = f"{e}\n{traceback.format_exc()}"
                for r in batch:
                    r["error"] = err
            self.stats["batches"] += 1
            self.stats["requests"] += len(batch)
            for r in batch:
                r["event"].set()

    def shutdown(self) -> None:
        with self._cond:
            self._shutdown = True
            self._cond.notify_all()
        self._thread.join(timeout=30)


def run_stage4a(arm_classes: dict, families: list, inferer: BatchingInferer,
                precomputed_dir: str | None = None, max_workers: int = 48) -> dict:
    """Run all (arm, family) pairs in parallel threads. inferer must be
    thread-safe. Returns canonical artifact rows + digest."""
    rows: list[dict] = []
    lock = threading.Lock()
    errors: list[str] = []

    def one(arm_name, cls, fam):
        try:
            kwargs = {"infer_fn": inferer.infer}
            arm = cls(fam, **kwargs)
            fam_rows = run_family(arm, fam)
            for r in fam_rows:
                r["arm_id"] = arm_name
            with lock:
                rows.extend(fam_rows)
        except Exception:  # noqa: BLE001
            with lock:
                errors.append(f"{arm_name}/{fam.family_id}: {traceback.format_exc()}")

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = []
        for arm_name, cls in arm_classes.items():
            for fam in families:
                futs.append(pool.submit(one, arm_name, cls, fam))
        for f in futs:
            f.result()
    wall = time.monotonic() - t0

    artifact = {
        "benchmark": "b8_sovereign_continual_agent",
        "stage": "4A",
        "rows": sorted(
            rows,
            key=lambda r: (r["arm_id"], r["family_id"], r["episode"], r["task_id"]),
        ),
        "wall_s": round(wall, 2),
        "inference_stats": dict(inferer.stats),
        "errors": errors,
    }
    artifact["rows_sha256"] = artifact_digest(rows)
    return artifact
