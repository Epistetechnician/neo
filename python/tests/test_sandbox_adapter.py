"""Unit tests for the abzu RFC-003 SandboxRunner protocol adapter."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from neo_worker.sandbox_adapter import (
    AbzuVprHttpSandboxAdapter,
    SubprocessIsolatedSandbox,
    default_sandbox_runner,
    extract_python_code,
)


def test_subprocess_sandbox_verifies_pass_fail_timeout_and_receipt_determinism() -> None:
    sb = SubprocessIsolatedSandbox(max_cpu_s=1)
    good = "def add(a, b):\n    return a + b"
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"

    r1 = sb.run_python_tests(good, tests, timeout_s=2.0)
    r2 = sb.run_python_tests(good, tests, timeout_s=2.0)
    assert r1.passed is True
    assert r1.timed_out is False
    assert r1.exit_code == 0
    assert r1.receipt_sha256 == r2.receipt_sha256

    bad = "def add(a, b):\n    return a - b"
    r_bad = sb.run_python_tests(bad, tests, timeout_s=2.0)
    assert r_bad.passed is False
    assert r_bad.exit_code != 0

    loop = "def add(a, b):\n    while True:\n        pass"
    r_to = sb.run_python_tests(loop, tests, timeout_s=0.3)
    assert r_to.passed is False
    assert r_to.timed_out is True


def test_extract_python_code_handles_fenced_and_raw_completions() -> None:
    fenced = "Here is the solution:\n```python\ndef sq(x):\n    return x * x\n```\nDone."
    assert extract_python_code(fenced) == "def sq(x):\n    return x * x"
    raw = "def sq(x):\n    return x * x\nassert sq(3) == 9"
    assert extract_python_code(raw) == "def sq(x):\n    return x * x"


def test_abzu_vpr_http_adapter_protocol_and_fail_closed(monkeypatch) -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            assert req["protocol"] == "abzu-vpr-rfc003-v1"
            resp = json.dumps({"passed": True, "timed_out": False, "exit_code": 0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("NEO_ABZU_VPR_ENDPOINT", f"http://127.0.0.1:{port}")
        runner = default_sandbox_runner()
        assert isinstance(runner, AbzuVprHttpSandboxAdapter)
        res = runner.run_python_tests("def f(): return 1", "assert f() == 1")
        assert res.passed is True
        assert res.backend == "abzu-vpr-rfc003"
    finally:
        srv.shutdown()

    # Unreachable broker must fail closed.
    dead = AbzuVprHttpSandboxAdapter(endpoint="http://127.0.0.1:1")
    res_dead = dead.run_python_tests("def f(): return 1", "assert f() == 1", timeout_s=0.5)
    assert res_dead.passed is False
    assert res_dead.error.startswith("abzu_vpr_fail_closed:")
