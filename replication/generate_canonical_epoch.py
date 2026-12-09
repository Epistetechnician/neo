"""Generate Neo's canonical independently-auditable epoch artifact (CPU, no GPU required).

Trains real PyTorch LoRA workers (4 honest + 1 Byzantine), executes the Rust `neo_node`
pipeline (T1LatticePq hybrid PQ custody, 7-stage admission, ClippedGossip, EB+MDL promotion,
anti-Sybil attribution), and persists the exact epoch request + signed receipt bundle so any
independent party can re-verify it offline with `neo_verify` on their own hardware.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from neo_worker.orchestrator import REPO_ROOT, run_live_python_rust_epoch  # noqa: E402

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def main() -> None:
    res = run_live_python_rust_epoch(seed=2026, n_honest=4, include_byzantine=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    req_path = ARTIFACTS / "canonical_epoch_request.json"
    bundle_path = ARTIFACTS / "canonical_epoch_bundle.json"
    verify_path = ARTIFACTS / "canonical_epoch_verify.txt"

    req_path.write_text(json.dumps(res["request"]))
    bundle_path.write_text(json.dumps(res["bundle"]))

    # Independently re-verify the persisted artifact with the offline binary.
    neo_verify = REPO_ROOT / "target" / "debug" / "neo_verify"
    cmd = [str(neo_verify)] if neo_verify.exists() else [
        "cargo", "run", "--quiet", "-p", "neo-cli", "--bin", "neo_verify", "--",
    ]
    proc = subprocess.run([*cmd, str(bundle_path)], capture_output=True, text=True, check=True)
    verify_path.write_text(proc.stdout.strip() + "\n")

    verdict = res["bundle"]["promotion_verdict"]
    print(f"canonical epoch written: {bundle_path}")
    print(f"offline verify: {proc.stdout.strip()}")
    print(
        f"decision={verdict['decision']} admitted={res['bundle']['admitted_count']}/5 "
        f"replay_kl={res['replay_kl']:.6f} tamper_rejected={res['tamper_rejected']}"
    )


if __name__ == "__main__":
    main()
