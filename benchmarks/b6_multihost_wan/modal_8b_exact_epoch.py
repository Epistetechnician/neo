"""Run `exact_epoch.py` for Qwen3-8B-Base on Modal: 4 GPU workers, one CPU merge, one GPU score.

    modal run --detach benchmarks/b6_multihost_wan/modal_8b_exact_epoch.py --run-name <new name>

Each step saves to the `neo-exact-epoch` volume, so `--start train|merge|score` resumes there.
One operator holds all worker keys here, so the signatures do not show separate owners.
"""

import json
import pathlib

import modal

MODEL_ID = "Qwen/Qwen3-8B-Base"
STEPS = ["prepare", "train", "merge", "score"]


def _repo_root():
    here = pathlib.Path(__file__).resolve()
    for folder in here.parents:
        if (folder / "benchmarks" / "b5_kg4_rlvr").is_dir():
            return folder
    return here.parent


REPO = _repo_root()
app = modal.App("neo-8b-exact-epoch")
cache = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("neo-exact-epoch", create_if_missing=True)
VOLUMES = {"/cache": cache, "/runs": runs}
BIN = pathlib.Path("/neo/target/release")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "build-essential")
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
        "--default-toolchain 1.91.1"
    )
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.51.0,<5.0.0",
        "accelerate==1.3.0",
        "numpy",
        "blake3",
        "safetensors",
        "datasets>=3.0.0,<4.0.0",
    )
    .add_local_file(str(REPO / "Cargo.toml"), "/neo/Cargo.toml", copy=True)
    .add_local_file(str(REPO / "Cargo.lock"), "/neo/Cargo.lock", copy=True)
    .add_local_dir(str(REPO / "crates"), "/neo/crates", copy=True)
    .run_commands("cd /neo && /root/.cargo/bin/cargo build --release --locked -p neo-cli --bins")
    .add_local_dir(str(REPO / "python/neo_worker"), "/neo/python/neo_worker", copy=True)
    .add_local_file(
        str(REPO / "benchmarks/b5_kg4_rlvr/rlvr_utils.py"),
        "/neo/benchmarks/b5_kg4_rlvr/rlvr_utils.py",
        copy=True,
    )
    .add_local_file(
        str(REPO / "benchmarks/b6_multihost_wan/exact_epoch.py"),
        "/neo/benchmarks/b6_multihost_wan/exact_epoch.py",
        copy=True,
    )
    .env({
        "HF_HOME": "/cache/hf",
        "PYTHONPATH": "/neo/python:/neo/benchmarks/b6_multihost_wan",
    })
)


def _base() -> pathlib.Path:
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(
        MODEL_ID, allow_patterns=["*.safetensors", "*.json", "*.txt"]))


@app.function(image=image, gpu="H100", cpu=8, timeout=1800, volumes=VOLUMES)
def prepare(run_name: str) -> dict:
    import exact_epoch

    base = _base()
    cache.commit()
    out = exact_epoch.prepare(
        pathlib.Path("/runs") / run_name, base, BIN, "cuda", exact_epoch.Recipe())
    runs.commit()
    return out


@app.function(image=image, gpu="H100", cpu=4, timeout=3600, volumes=VOLUMES)
def train(run_name: str, index: int) -> dict:
    import exact_epoch

    runs.reload()
    ws = pathlib.Path("/runs") / run_name
    out = exact_epoch.train_worker(ws, _base(), index, "cuda")
    (ws / f"w{index}.json").write_text(json.dumps(out))
    runs.commit()
    return out


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes=VOLUMES)
def merge(run_name: str) -> dict:
    import exact_epoch

    runs.reload()
    ws = pathlib.Path("/runs") / run_name
    out = exact_epoch.merge(ws, _base(), BIN)
    (ws / "merge.json").write_text(json.dumps(out))
    runs.commit()
    return out


@app.function(image=image, gpu="H100", cpu=8, memory=32768, timeout=5400, volumes=VOLUMES)
def score(run_name: str, n: int, k: int, nearest: bool) -> dict:
    import exact_epoch

    runs.reload()
    out = exact_epoch.score(
        pathlib.Path("/runs") / run_name, _base(), BIN, "cuda", n, k, nearest)
    runs.commit()
    return out


@app.local_entrypoint()
def main(run_name: str, start: str = "prepare", n: int = 1319, k: int = 4, nearest: bool = False):
    todo = STEPS[STEPS.index(start):]
    if "prepare" in todo:
        print("prepare", prepare.remote(run_name), flush=True)
    if "train" in todo:
        for out in train.starmap([(run_name, i) for i in range(4)]):
            print("train", {key: out[key] for key in out if key != "losses"}, flush=True)
    if "merge" in todo:
        print("merge", merge.remote(run_name), flush=True)
    report = score.remote(run_name, n, k, nearest)
    folder = REPO / "benchmarks/b6_multihost_wan" / run_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "score.json").write_text(json.dumps(report, indent=1))
    for name, arm in report["arms"].items():
        print(name, {key: arm[key] for key in arm if not key.endswith("scores")}, flush=True)
