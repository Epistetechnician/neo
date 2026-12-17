"""Modal H200 runner for B8 Stage 4A: frozen-inference dev pilot.

Arms 1/2/3/6 x 12 dev families, batched greedy BF16 generation on the pinned
Qwen3.6-35B-A3B revision. The abzu-context-resolve seam binary is compiled
inside the image from the local abzu checkout (build-time copy - no abzu
source enters the neo repository; the image is ephemeral build infrastructure,
same boundary discipline as M25).

Modes:
  smoke  - 2 arms x 2 families (cost ceiling probe, minutes)
  assess - full Stage 4A dev pilot (4 arms x 12 dev families)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP_NAME = "neo-b8-stage4a"
HF_VOLUME_NAME = "hf-cache"
HF_MOUNT = "/hf-cache"
ABZU_ROOT = os.environ.get("ABZU_ROOT", str(Path.home() / "Documents/GitHub/abzu"))

MODEL_REPO = "Qwen/Qwen3.6-35B-A3B"
MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"

def stage_abzu_workspace() -> Path:
    """Stage a minimal abzu workspace (3 crates + trimmed root manifest +
    lockfile) in a local temp dir for image build-time copy. No abzu source
    is written into the neo repository; the staged copy is ephemeral."""
    import shutil

    staging = Path("/tmp/b8_abzu_staging")
    staging.mkdir(parents=True, exist_ok=True)
    src_root = Path(ABZU_ROOT)
    if not (src_root / "crates").exists():
        # in-container re-import: the image is already built and this path is
        # never read; returning the empty staging dir keeps module import safe
        return staging
    if (staging / "crates").exists():
        shutil.rmtree(staging / "crates")
    (staging / "crates").mkdir(parents=True)
    for crate in ("abzu-context", "abzu-custody", "abzu-lattice"):
        shutil.copytree(
            src_root / "crates" / crate,
            staging / "crates" / crate,
            ignore=shutil.ignore_patterns("target", ".git"),
        )
    manifest = (src_root / "Cargo.toml").read_text()
    start = manifest.index("members = [")
    end = manifest.index("]", start)
    trimmed = (
        manifest[:start]
        + 'members = [\n    "crates/abzu-context",\n    "crates/abzu-custody",\n'
        + '    "crates/abzu-lattice",\n'
        + manifest[end:]
    )
    (staging / "Cargo.toml").write_text(trimmed)
    lock = src_root / "Cargo.lock"
    if lock.exists():
        shutil.copy(lock, staging / "Cargo.lock")
    return staging


# Rust toolchain + abzu seam binary layer (cached independently of python deps)
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "pkg-config", "libssl-dev")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
        " | sh -s -- -y --default-toolchain stable --profile minimal",
    )
    .env({"PATH": "/root/.cargo/bin:$PATH"})
    .add_local_dir(str(stage_abzu_workspace()), "/opt/abzu-src", copy=True)
    .run_commands(
        "cd /opt/abzu-src && cargo build --release -p abzu-context"
        " --bin abzu-context-resolve 2>&1 | tail -3",
        "cp /opt/abzu-src/target/release/abzu-context-resolve /usr/local/bin/abzu-context-resolve",
        "rm -rf /opt/abzu-src",
        "echo seam-binary-installed",
    )
    .pip_install(
        "torch==2.15.0",
        "transformers==5.26.0",
        "safetensors==0.8.0",
        "tokenizers==0.23.3",
        "accelerate==1.16.0",
        "huggingface-hub==2.6.0",
        "pytest==8.3.5",
    )
    .env(
        {
            "HF_HOME": HF_MOUNT,
            "HF_HUB_CACHE": f"{HF_MOUNT}/hub",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(HERE / "b8", "/opt/b8pkg/b8", copy=True)
)

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(HF_VOLUME_NAME)
results_volume = modal.Volume.from_name("b8-results", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(
    image=IMAGE, gpu="H200", timeout=3 * 60 * 60,
    volumes={HF_MOUNT: hf_volume, "/results": results_volume}, secrets=[hf_secret],
)
def run_stage4a_remote(mode: str = "smoke") -> dict:
    import sys as _sys
    _sys.path.insert(0, "/opt/b8pkg")
    os.environ["ABZU_CONTEXT_RESOLVE"] = "/usr/local/bin/abzu-context-resolve"

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from b8.arms.llm import ARM_FACTORIES
    from b8.families import dev_families, reserve_families
    from b8.runner import BatchingInferer, run_stage4a

    t0 = perf_counter()
    model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION)
    hf_volume.commit()
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model.eval()
    load_s = perf_counter() - t0

    def generate(reqs: list[dict], cap: int) -> list[str]:
        # chat-template wrapping with per-request thinking control: the model
        # thinks by default in raw completion mode, burning the output budget
        # inside <think> before emitting any answer (Stage 4A calibration
        # finding). enable_thinking=False pre-closes the think block.
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=r["think"],
            )
            for r in reqs
        ]
        enc = tok(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=8192
        ).to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=cap, do_sample=False, num_beams=1,
                use_cache=True, pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        del enc, out, gen
        torch.cuda.empty_cache()
        return texts

    fams = dev_families()
    if mode == "smoke":
        fams = [fams[0], fams[6]]
        arms = {k: v for k, v in ARM_FACTORIES.items() if k in ("arm1_rag", "arm3_tcb")}
    elif mode == "confirm":
        fams = reserve_families()
        arms = dict(ARM_FACTORIES)
    else:
        arms = dict(ARM_FACTORIES)

    inferer = BatchingInferer(generate, max_batch=16, batch_window_s=0.25)
    run_t0 = perf_counter()
    artifact = run_stage4a(arms, fams, inferer, max_workers=len(arms) * len(fams))
    inferer.shutdown()
    artifact["model"] = {"repo": MODEL_REPO, "revision": MODEL_REVISION}
    artifact["gpu"] = torch.cuda.get_device_name(0)
    artifact["load_s"] = round(load_s, 1)
    artifact["run_s"] = round(perf_counter() - run_t0, 1)
    artifact["mode"] = mode
    # persist server-side before returning: results survive client disconnects
    payload = json.dumps(artifact, sort_keys=True, indent=1)
    vol_path = f"/results/b8_stage4a_{mode}.json"
    with open(vol_path, "w") as fh:
        fh.write(payload)
    results_volume.commit()
    artifact["volume_path"] = vol_path
    return artifact


def perf_counter():
    from time import perf_counter as pc
    return pc()


@app.local_entrypoint()
def main(mode: str = "smoke", out: str = ""):
    artifact = run_stage4a_remote.remote(mode)
    out_path = out or str(HERE / "results" / f"b8_stage4a_{mode}.json")
    canonical = json.dumps(artifact, sort_keys=True, indent=1)
    Path(out_path).write_text(canonical)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    print(f"mode={mode} rows={len(artifact['rows'])} errors={len(artifact['errors'])}")
    print(f"rows_sha256={artifact['rows_sha256']}")
    print(f"artifact_sha256={digest}")
    wall = artifact.get("load_s", 0) + artifact.get("run_s", 0)
    print(f"run_s={artifact.get('run_s')} wall_incl_load={wall}")
    print(f"written: {out_path}")
    for e in artifact["errors"][:3]:
        print("ERROR:", e[:300])
