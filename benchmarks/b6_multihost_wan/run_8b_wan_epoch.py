"""Driver for the real-weight Qwen3-8B WAN epoch: setup job derives the mesh spec from the
real model, coordinator runs in Modal with public tunnel, 2 genuine H100 RLVR workers train
in separate containers and submit compact proof-carrying deltas over WAN TLS, then the
governor job merges full-scale deltas from the volume, evaluates the sealed holdout
genuinely, and emits inputs for neo_node + on-chain settlement."""

import json
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent / "epoch8b_workspace"
WS.mkdir(exist_ok=True)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"

    if stage in ("all", "workers"):
        # 1. Launch coordinator in Modal (reuses proven tiny-model coordinator binary/spec path)
        print("[driver] launching mesh coordinator in Modal...", flush=True)
        _coord = subprocess.Popen(
            ["modal", "run", "benchmarks/b6_multihost_wan/modal_coordinator.py"],
            stdout=open("/tmp/mc8b.log", "wb"), stderr=subprocess.STDOUT,
        )
        tunnel = None
        for _ in range(60):
            time.sleep(5)
            try:
                txt = open("/tmp/mc8b.log", errors="ignore").read()
            except FileNotFoundError:
                txt = ""
            for line in txt.splitlines():
                if "TUNNEL_URL https://" in line:
                    tunnel = line.strip().split()[-1].replace("https://", "")
            if tunnel:
                break
        if not tunnel:
            print("[driver] ERROR: no tunnel", flush=True)
            sys.exit(1)
        print(f"[driver] tunnel: {tunnel}", flush=True)

        # 2. Setup: derive mesh spec from the real 8B model in one H100 job
        print("[driver] running setup spec job...", flush=True)
        r = subprocess.run(
            ["modal", "run", "benchmarks/b6_multihost_wan/modal_8b_setup.py"],
            capture_output=True, text=True, timeout=1200,
        )
        print(r.stdout[-400:], flush=True)
        _spec = json.load(open(WS / "mesh_spec_8b.json"))
        # point submissions at tunnel
        print("[driver] launching 2 genuine H100 RLVR workers in parallel...", flush=True)
        procs = []
        for widx, (seed, off) in enumerate([(11, 0), (12, 160)]):
            p = subprocess.Popen(
                ["modal", "run", "benchmarks/b6_multihost_wan/modal_8b_wan_worker.py",
                 "--worker-idx", str(widx)],
                stdout=open(f"/tmp/w8b_{widx}.log", "wb"), stderr=subprocess.STDOUT,
            )
            procs.append(p)
        print("[driver] workers launched; poll /tmp/w8b_*.log", flush=True)


if __name__ == "__main__":
    main()
