"""Modal-hosted neo-mesh coordinator: runs neo_mesh_coordinator inside a Modal container,
exposed to the public internet via modal.forward TCP tunnel. Workers anywhere on the
internet (Mac LAN machines, rpi5, other Modal cloud workers) connect to the tunnel
address — genuine geographically distributed WAN epoch topology."""

from __future__ import annotations

import json

import modal

app = modal.App("neo-mesh-coordinator")

coordinator_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "build-essential", "pkg-config", "libssl-dev")
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y")
    .add_local_dir("crates", "/opt/neo/crates", copy=True)
    .add_local_file("Cargo.toml", "/opt/neo/Cargo.toml", copy=True)
    .add_local_file("Cargo.lock", "/opt/neo/Cargo.lock", copy=True)
    .run_commands("cd /opt/neo && /root/.cargo/bin/cargo build -p neo-cli --release --bins")
)


@app.function(image=coordinator_image, timeout=10800, cpu=2.0)
def serve(spec: dict, expected_peers: int) -> dict:
    import subprocess
    import time

    with open("/tmp/spec.json", "w") as f:
        json.dump(spec, f)
    with modal.forward(9401, unencrypted=True) as tunnel:
        print(f"TUNNEL_URL {tunnel.url}", flush=True)
        proc = subprocess.Popen(
            [
                "/opt/neo/target/release/neo_mesh_coordinator",
                "--spec", "/tmp/spec.json",
                "--bind", "0.0.0.0:9401",
                "--out", "/tmp/receipt.json",
                "--expected-peers", str(expected_peers),
                *([] if spec.get("multi_layer_freivalds") else ["--legacy-compact-only"]),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 9000
        while time.time() < deadline:
            try:
                with open("/tmp/receipt.json") as f:
                    receipt = json.load(f)
                return {"receipt": receipt, "tunnel": tunnel.url}
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                return {"error": "coordinator exited", "log": out[-2000:], "tunnel": tunnel.url}
            time.sleep(2)
        return {"error": "timeout waiting for epoch completion", "tunnel": tunnel.url}


@app.local_entrypoint()
def main(spec_path: str = "benchmarks/b6_multihost_wan/epoch_workspace/mesh_spec.json",
         expected_peers: int = 5,
         out_path: str =
             "benchmarks/b6_multihost_wan/epoch_workspace/modal_coordinator_result.json") -> None:
    spec = json.load(open(spec_path))
    result = serve.remote(spec, expected_peers=expected_peers)
    out = out_path
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result)[:500])
