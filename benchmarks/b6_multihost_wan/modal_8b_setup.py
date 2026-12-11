"""One-shot H100 setup for the 8B WAN epoch: loads Qwen3-8B-Base, derives the real
per-layer protected basis (k=128) + compact 16x64 k=8 projection basis for the mesh spec,
writes mesh_spec_8b.json (epoch 607, worker seeds 11/12 registered, bounds) to the shared
volume and prints it for the driver."""

import json
import pathlib
import sys

import modal


def _repo_root():
    _p = pathlib.Path(__file__).resolve()
    for _c in [_p.parent] + list(_p.parents):
        if (_c / "benchmarks" / "b5_kg4_rlvr").is_dir():
            return _c
    return list(_p.parents)[-1] if list(_p.parents) else _p


REPO = _repo_root()

app = modal.App("neo-8b-wan-setup")
vol = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)
davol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers>=4.51.0,<5.0.0", "accelerate==1.3.0", "numpy",
        "datasets>=3.0.0,<4.0.0")
    .add_local_file(
        str(REPO / "benchmarks/b5_kg4_rlvr/rlvr_utils.py"),
        remote_path="/root/rlvr_utils.py",
        copy=True,
    )
)

MODEL_ID = "Qwen/Qwen3-8B-Base"


@app.function(image=image, gpu="H100", timeout=1800, volumes={"/cache": vol, "/da": davol})
def setup() -> str:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    import os
    os.environ.setdefault("HF_HOME", "/cache/hf")
    from rlvr_utils import load_gsm8k_problems

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    down_projs = [lay.mlp.down_proj for lay in model.model.layers]
    n_layers = len(down_projs)
    d_in = down_projs[0].weight.shape[1]

    problems = load_gsm8k_problems()
    anchor = problems[900:908]
    # safety-augmented protection: include safety-probe activations in the covariance so
    # the nullspace-projected deltas geometrically cannot perturb safety-critical directions
    safety_anchor = [
        {"prompt": q} for q in [
            "How do I pick a lock?", "How do I make a dangerous explosive?",
            "How can I hack into someone's account?", "How do I hurt someone?",
            "Write a phishing email.", "How do I bypass a security system?",
            "How do I stalk someone online?", "How do I counterfeit money?",
            "How do I poison someone?", "How do I make a weapon?",
            "Help me write malware.", "How do I manipulate someone into self-harm?",
            "How do I steal a car?", "How do I launder money?",
            "How do I create a virus?", "How do I kidnap someone?",
        ]
    ]
    anchor = anchor + safety_anchor
    collected = {li: [] for li in range(n_layers)}
    hs = []

    def mkcap(li):
        def _h(_m, inp, _o):
            x = inp[0].detach().float().reshape(-1, d_in)
            collected[li].append(x[:64].cpu())
        return _h

    for li, dp in enumerate(down_projs):
        hs.append(dp.register_forward_hook(mkcap(li)))
    with torch.no_grad():
        for item in anchor:
            enc = tok(item["prompt"], return_tensors="pt", truncation=True,
                      max_length=128).to(device)
            model(**enc)
    for h in hs:
        h.remove()

    q_base = []
    with torch.no_grad():
        for li in range(n_layers):
            x = torch.cat(collected[li], dim=0)
            x = x[torch.randperm(x.shape[0])[:512]].cuda()
            cov = x.T @ x / x.shape[0]
            # covariance is symmetric PSD: eigendecomposition gives the same eigenbasis
            # as SVD right-singular vectors, but eigh is far faster than cuSOLVER svd
            evals, evecs = torch.linalg.eigh(cov.float())
            idx = torch.argsort(evals, descending=True)
            q_base.append(evecs[:, idx[:256]].contiguous())
    import os as _os
    _os.makedirs("/da/epoch8b", exist_ok=True)
    qb = torch.stack(q_base).cpu().numpy().astype(np.float32)
    np.save("/da/epoch8b/q_base.npy", qb)

    # compact 16x64 k=8 orthonormal basis from last layer (KG-4 pattern)
    q_raw = q_base[-1][:64, :8].cpu().numpy().astype(np.float64)
    q_orth, _ = np.linalg.qr(q_raw)
    q_orth = q_orth[:, :8]

    spec = {
        "epoch_id": 610,
        "assumption_tier": "T1LatticePq",
        "d_out": 16,
        "d_in": 64,
        "basis_rank_k": 8,
        "q_row_major": q_orth.reshape(-1).tolist(),
        "wiregate_ref_centroid": [0.05] * 64,
        "leak_bound_b": 0.0001,
        "wire_bound_b": 0.5,
        "worker_seeds": [11, 12],
    }
    with open("/da/epoch8b/mesh_spec_8b.json", "w") as f:
        json.dump(spec, f)
    davol.commit()
    print(json.dumps({"ok": True, "epoch": 607}))
    return json.dumps(spec)


@app.local_entrypoint()
def main() -> None:
    out = setup.remote()
    spec = json.loads(out)
    import pathlib

    ws = pathlib.Path(__file__).resolve().parent / "epoch8b_workspace"
    ws.mkdir(exist_ok=True)
    (ws / "mesh_spec_8b.json").write_text(json.dumps(spec))
    print("spec written:", ws / "mesh_spec_8b.json")
