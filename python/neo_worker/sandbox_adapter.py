"""Clean SandboxRunner protocol adapter for verifiable code/agentic RLVR.

Implements Neo's adapter-first boundary (docs/02-ARCHITECTURE.md):
- When `NEO_ABZU_VPR_ENDPOINT` is set, `AbzuVprHttpSandboxAdapter` delegates
  execution to an external `abzu` RFC-003 VPR CoW/Barrier sandbox broker.
- Otherwise, `SubprocessIsolatedSandbox` executes Python unit tests in an
  isolated subprocess with resource limits, a fresh temp dir, and a hard
  wall-clock timeout so public `neo` remains 100% self-contained.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class VprTrajectoryReceipt:
    """Deterministic verifiable execution receipt for a single RLVR rollout."""

    backend: str
    passed: bool
    timed_out: bool
    exit_code: int
    elapsed_ms: float
    code_sha256: str
    tests_sha256: str
    receipt_sha256: str
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _receipt_hash(
    backend: str,
    passed: bool,
    timed_out: bool,
    exit_code: int,
    code_sha256: str,
    tests_sha256: str,
) -> str:
    payload = json.dumps(
        {
            "backend": backend,
            "passed": passed,
            "timed_out": timed_out,
            "exit_code": exit_code,
            "code_sha256": code_sha256,
            "tests_sha256": tests_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_hex(payload)


def extract_python_code(completion: str) -> str:
    """Extract executable Python code from an LLM completion."""
    if not completion:
        return ""
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", completion, flags=re.DOTALL | re.I)
    if fenced:
        return fenced[0].strip()
    text = completion.strip()
    if "```" in text:
        text = text.split("```", 1)[0].strip()
    for stop_marker in ("\n# Test", "\nassert ", "\nif __name__", "\nProblem:", "\nQuestion:"):
        if stop_marker in text:
            text = text.split(stop_marker, 1)[0].rstrip()
    return text


class SandboxRunner(ABC):
    """Protocol trait for verifiable code/trajectory execution."""

    @abstractmethod
    def run_python_tests(
        self,
        code: str,
        tests: str,
        *,
        setup_code: str = "",
        timeout_s: float = 2.0,
    ) -> VprTrajectoryReceipt:
        """Execute `code` against `tests` and return a deterministic receipt."""


class SubprocessIsolatedSandbox(SandboxRunner):
    """Standalone isolated-subprocess Python test runner with POSIX rlimits."""

    def __init__(self, max_cpu_s: int = 2, max_fsize_bytes: int = 1_048_576) -> None:
        self.max_cpu_s = max_cpu_s
        self.max_fsize_bytes = max_fsize_bytes

    def run_python_tests(
        self,
        code: str,
        tests: str,
        *,
        setup_code: str = "",
        timeout_s: float = 2.0,
    ) -> VprTrajectoryReceipt:
        code_sha = _sha256_hex(code)
        tests_sha = _sha256_hex(setup_code + "\n" + tests)
        if not code.strip():
            r_sha = _receipt_hash("subprocess-isolated", False, False, 1, code_sha, tests_sha)
            return VprTrajectoryReceipt(
                backend="subprocess-isolated",
                passed=False,
                timed_out=False,
                exit_code=1,
                elapsed_ms=0.0,
                code_sha256=code_sha,
                tests_sha256=tests_sha,
                receipt_sha256=r_sha,
                error="empty_code",
            )

        script = f"{setup_code}\n{code}\n\n{tests}\n"
        t0 = time.perf_counter()

        def _apply_limits() -> None:
            if hasattr(os, "uname"):
                import resource

                resource.setrlimit(resource.RLIMIT_CPU, (self.max_cpu_s, self.max_cpu_s))
                resource.setrlimit(
                    resource.RLIMIT_FSIZE, (self.max_fsize_bytes, self.max_fsize_bytes)
                )

        with tempfile.TemporaryDirectory(prefix="neo_vpr_") as tmpdir:
            script_path = os.path.join(tmpdir, "run_test.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)
            env = {
                "PATH": "/usr/bin:/bin",
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", script_path],
                    cwd=tmpdir,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=timeout_s,
                    preexec_fn=_apply_limits if os.name == "posix" else None,
                    check=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                passed = proc.returncode == 0
                err = "" if passed else proc.stderr.decode("utf-8", errors="replace")[:200]
                r_sha = _receipt_hash(
                    "subprocess-isolated", passed, False, proc.returncode, code_sha, tests_sha
                )
                return VprTrajectoryReceipt(
                    backend="subprocess-isolated",
                    passed=passed,
                    timed_out=False,
                    exit_code=proc.returncode,
                    elapsed_ms=round(elapsed_ms, 3),
                    code_sha256=code_sha,
                    tests_sha256=tests_sha,
                    receipt_sha256=r_sha,
                    error=err,
                )
            except subprocess.TimeoutExpired:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                r_sha = _receipt_hash(
                    "subprocess-isolated", False, True, -1, code_sha, tests_sha
                )
                return VprTrajectoryReceipt(
                    backend="subprocess-isolated",
                    passed=False,
                    timed_out=True,
                    exit_code=-1,
                    elapsed_ms=round(elapsed_ms, 3),
                    code_sha256=code_sha,
                    tests_sha256=tests_sha,
                    receipt_sha256=r_sha,
                    error="timeout",
                )


class AbzuVprHttpSandboxAdapter(SandboxRunner):
    """Protocol adapter for an external `abzu` RFC-003 VPR CoW/Barrier broker.

    Configured via `NEO_ABZU_VPR_ENDPOINT` (and optional `NEO_ABZU_VPR_TOKEN`).
    Fails closed (`passed=False`) on transport, schema, or timeout errors.
    """

    def __init__(self, endpoint: str, token: str = "") -> None:
        self.endpoint = endpoint.rstrip("/")
        self.token = token

    def run_python_tests(
        self,
        code: str,
        tests: str,
        *,
        setup_code: str = "",
        timeout_s: float = 2.0,
    ) -> VprTrajectoryReceipt:
        code_sha = _sha256_hex(code)
        tests_sha = _sha256_hex(setup_code + "\n" + tests)
        body = json.dumps(
            {
                "protocol": "abzu-vpr-rfc003-v1",
                "language": "python",
                "setup_code": setup_code,
                "code": code,
                "tests": tests,
                "timeout_s": timeout_s,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            f"{self.endpoint}/v1/vpr/execute", data=body, headers=headers, method="POST"
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s + 2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            passed = bool(data.get("passed", False))
            timed_out = bool(data.get("timed_out", False))
            exit_code = int(data.get("exit_code", 0 if passed else 1))
            r_sha = str(
                data.get("receipt_sha256")
                or _receipt_hash(
                    "abzu-vpr-rfc003", passed, timed_out, exit_code, code_sha, tests_sha
                )
            )
            return VprTrajectoryReceipt(
                backend="abzu-vpr-rfc003",
                passed=passed,
                timed_out=timed_out,
                exit_code=exit_code,
                elapsed_ms=round(elapsed_ms, 3),
                code_sha256=code_sha,
                tests_sha256=tests_sha,
                receipt_sha256=r_sha,
                error=str(data.get("error", ""))[:200],
            )
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            r_sha = _receipt_hash("abzu-vpr-rfc003", False, False, -2, code_sha, tests_sha)
            return VprTrajectoryReceipt(
                backend="abzu-vpr-rfc003",
                passed=False,
                timed_out=False,
                exit_code=-2,
                elapsed_ms=round(elapsed_ms, 3),
                code_sha256=code_sha,
                tests_sha256=tests_sha,
                receipt_sha256=r_sha,
                error=f"abzu_vpr_fail_closed:{type(exc).__name__}",
            )


def default_sandbox_runner() -> SandboxRunner:
    """Select external `abzu` RFC-003 broker if configured, else isolated subprocess."""
    endpoint = os.environ.get("NEO_ABZU_VPR_ENDPOINT", "").strip()
    if endpoint:
        return AbzuVprHttpSandboxAdapter(
            endpoint=endpoint,
            token=os.environ.get("NEO_ABZU_VPR_TOKEN", "").strip(),
        )
    return SubprocessIsolatedSandbox()
