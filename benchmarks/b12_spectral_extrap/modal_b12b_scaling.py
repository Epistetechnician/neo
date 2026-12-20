"""B12b on Modal (`episte2001`): Scaling Curve, E1-vs-E2, `1x`-FLOP `K=8`, & Cliff Diagnostics.

Reuses saved B10 checkpoints (`/da/b10_cm1_topology/seed_{625,626}/`) and B12a reference
norms (`/da/b12_spectral_extrap/eval_prep_b12a.json`), builds 16 arms, calibrates strictly
on 64 disjoint train prompts (`alpha <= 64.0`), and scores via 2 parallel isolated-subprocess
H100 vLLM evaluators with per-split `mean_tokens`, `trunc_rate`, `pass_at_4`, and
`empty_box_rate`/`missing_hash_rate` diagnostics.

Usage:
  MODAL_PROFILE=episte2001 modal run benchmarks/b12_spectral_extrap/modal_b12b_scaling.py \
    --mode prep_only
  MODAL_PROFILE=episte2001 modal run benchmarks/b12_spectral_extrap/modal_b12b_scaling.py \
    --mode eval_only
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "neo-b12b-scaling"
app = modal.App(APP_NAME)

HERE = Path(__file__).resolve().parent

prep_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1",
    "transformers>=4.51.0,<5.0.0",
    "datasets>=2.20.0",
    "accelerate>=0.34.0",
    "numpy>=1.26.0",
    "blake3>=0.4.0",
)
vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm>=0.8.5,<0.12.0",
    "datasets>=2.20.0",
    "numpy>=1.26.0",
    "blake3>=0.4.0",
    "safetensors>=0.4.0",
)
if modal.is_local():
    B10_DIR = HERE.parent / "b10_cm1_topology"
    B11_DIR = HERE.parent / "b11_spectral_merge"
    REPO_ROOT = HERE.parents[1]
    prep_image = (
        prep_image.add_local_file(str(HERE / "modal_b12_extrap.py"), "/root/modal_b12_extrap.py")
        .add_local_file(str(HERE / "spectral_extrap_ops.py"), "/root/spectral_extrap_ops.py")
        .add_local_file(str(B11_DIR / "spectral_ops.py"), "/root/spectral_ops.py")
        .add_local_file(str(B10_DIR / "cm_harness.py"), "/root/cm_harness.py")
        .add_local_dir(str(REPO_ROOT / "python" / "neo_worker"), "/root/neo_worker")
    )
    vllm_image = (
        vllm_image.add_local_file(str(HERE / "modal_b12_extrap.py"), "/root/modal_b12_extrap.py")
        .add_local_file(str(B10_DIR / "cm_harness.py"), "/root/cm_harness.py")
        .add_local_dir(str(REPO_ROOT / "python" / "neo_worker"), "/root/neo_worker")
    )

hf_vol = modal.Volume.from_name("neo-8b-hf-cache", create_if_missing=True)
da_vol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)

MODEL_ID = "Qwen/Qwen3-8B-Base"
H100_USD_PER_HR = 3.95
B12B_BUDGET_CAP_USD = 4.50
EXPECTED_Q_SHA = "76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292"
EXPECTED_A_SHA = "97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c"

B10_DA = "/da/b10_cm1_topology"
B11_DA = "/da/b11_spectral_merge"
B12A_DA = "/da/b12_spectral_extrap"
B12B_DA = "/da/b12b_scaling"

BATCH_0 = [
    "s625_S_enorm12",
    "s625_S_kl25",
    "s625_S_r1_kl20",
    "s625_S_50_kl12",
    "s625_S_50_r1_kl12",
    "s625_S_25_kl12",
    "s625_P_r1_kl08",
    "P8_50_r1_kl04",
]
BATCH_1 = [
    "s626_S_enorm12",
    "s626_S_kl25",
    "s626_S_r1_kl20",
    "s626_S_50_kl12",
    "s626_S_50_r1_kl12",
    "s626_S_25_kl12",
    "s626_P_r1_kl08",
    "P8_50_r1_kl08",
]

_VLLM_SUBPROC_DIAG_CODE = r"""
import json, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams

model_dir, prompts_json, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
payload = json.loads(Path(prompts_json).read_text())

t0 = time.monotonic()
llm = LLM(
    model=model_dir,
    dtype="bfloat16",
    max_model_len=1024,
    gpu_memory_utilization=0.90,
    enforce_eager=False,
    seed=6190,
    trust_remote_code=True,
)
t_load = time.monotonic() - t0

def run_split(prompts, max_tokens, seed):
    sp = SamplingParams(
        n=4,
        temperature=0.7,
        top_p=0.95,
        max_tokens=max_tokens,
        seed=seed,
    )
    outs = llm.generate(prompts, sp, use_tqdm=False)
    txts, tok_lens, finish_reasons = [], [], []
    for req in outs:
        txts.append([o.text for o in req.outputs])
        tok_lens.append([len(o.token_ids) for o in req.outputs])
        finish_reasons.append([str(o.finish_reason) for o in req.outputs])
    return txts, tok_lens, finish_reasons

t1 = time.monotonic()
h_txt, h_len, h_fr = run_split(payload["holdout"], 256, 6190)
r_txt, r_len, r_fr = run_split(payload["reserve"], 256, 6191)
g_txt, g_len, g_fr = run_split(payload["gsm_eval"], 192, 6192)
t_gen = time.monotonic() - t1

Path(out_json).write_text(json.dumps({
    "holdout": h_txt, "holdout_lens": h_len, "holdout_fr": h_fr,
    "reserve": r_txt, "reserve_lens": r_len, "reserve_fr": r_fr,
    "gsm_eval": g_txt, "gsm_lens": g_len, "gsm_fr": g_fr,
    "load_s": t_load, "gen_s": t_gen,
}))
"""


@app.function(
    image=prep_image,
    gpu="H100",
    timeout=1200,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def prep_b12b_h100() -> dict[str, Any]:
    """Build 16 B12b tensors and calibrate KL / eff_norm_f on disjoint train prompts."""
    os.environ["HF_HOME"] = "/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/hf_cache/hub"
    hf_vol.reload()
    da_vol.reload()

    import cm_harness as h
    import modal_b12_extrap as b12a
    import numpy as np
    import spectral_ops as sp
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    device = "cuda"
    data = b12a.load_calib_and_eval_prompts()
    prep_b11 = json.loads(Path(f"{B11_DA}/eval_prep_b11.json").read_text())
    prep_b12a = json.loads(Path(f"{B12A_DA}/eval_prep_b12a.json").read_text())

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    ).to(device)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model.eval()
    down_projs = [layer.mlp.down_proj for layer in model.model.layers]
    n_layers = len(down_projs)

    w0_replay_logp = b12a._capture_replay_logp(model, tok, data["eval_replay_prompts"], device)

    delta_mm = np.load("/da/epoch8b/delta_618_mean.npy", mmap_mode="r")
    delta_618_layers = []
    with torch.no_grad():
        for li, dp in enumerate(down_projs):
            dw = torch.from_numpy(np.array(delta_mm[li], dtype=np.float32)).to(device)
            dp.weight.data.add_(dw.to(dp.weight.dtype))
            delta_618_layers.append(dw)

    acts: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    hooks = []

    def _mk_cap(li: int, buf=acts):
        def _h(_m, inp, _out):
            x = inp[0].detach().float()
            buf[li].append(x.reshape(-1, x.shape[-1])[::4].cpu())

        return _h

    for li, dp in enumerate(down_projs):
        hooks.append(dp.register_forward_hook(_mk_cap(li)))
    with torch.no_grad():
        for i in range(0, len(data["q_calib_prompts"]), 8):
            enc = tok(
                data["q_calib_prompts"][i : i + 8],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(device)
            _ = model(**enc)
    for hk in hooks:
        hk.remove()

    q_621 = []
    q_hasher = hashlib.sha256()
    with torch.no_grad():
        for li in range(n_layers):
            x_mat = torch.cat(acts[li], dim=0).to(device)
            _, _, vh = torch.linalg.svd(x_mat, full_matrices=False)
            q_base = vh[:256].T
            _, _, vh_d = torch.linalg.svd(delta_618_layers[li], full_matrices=False)
            v_618 = vh_d[:32].T
            v_perp = v_618 - q_base @ (q_base.T @ v_618)
            q_ext, _ = torch.linalg.qr(v_perp, mode="reduced")
            q_full = torch.cat([q_base, q_ext[:, :32]], dim=1)
            q_full, _ = torch.linalg.qr(q_full, mode="reduced")
            q_621.append(q_full)
            q_hasher.update(q_full.cpu().numpy().tobytes())
    q_sha = q_hasher.hexdigest()
    del delta_618_layers, acts

    acts_a: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    hooks = []
    for li, dp in enumerate(down_projs):
        hooks.append(dp.register_forward_hook(_mk_cap(li, buf=acts_a)))
    with torch.no_grad():
        for i in range(0, len(data["fixed_lora_calib"]), 8):
            enc = tok(
                data["fixed_lora_calib"][i : i + 8],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=192,
            ).to(device)
            _ = model(**enc)
    for hk in hooks:
        hk.remove()

    lora_a_recon = []
    a_hasher = hashlib.sha256()
    with torch.no_grad():
        for li in range(n_layers):
            x_mat = torch.cat(acts_a[li], dim=0).to(device)
            q = q_621[li]
            x_null = x_mat - (x_mat @ q) @ q.T
            _, _, vh = torch.linalg.svd(x_null, full_matrices=False)
            a_mat = vh[:32].contiguous()
            a_mat = a_mat - (a_mat @ q) @ q.T
            a_mat, _ = torch.linalg.qr(a_mat.T, mode="reduced")
            a_t = a_mat.T.contiguous()
            lora_a_recon.append(a_t)
            a_hasher.update(a_t.cpu().numpy().tobytes())
    lora_a_sha = a_hasher.hexdigest()
    del acts_a

    assert q_sha == EXPECTED_Q_SHA, f"Q_621 SHA drift: {q_sha} != {EXPECTED_Q_SHA}"
    assert lora_a_sha == EXPECTED_A_SHA, f"LoRA-A SHA drift: {lora_a_sha} != {EXPECTED_A_SHA}"

    disk_a_625 = torch.load(f"{B10_DA}/seed_625/shared_lora_a.pt", weights_only=True)
    lora_a_gpu = [t.to(device).float() for t in disk_a_625]
    lora_a_np = [t.float().cpu().numpy() for t in disk_a_625]
    lora_a_fp32_np = [t.float().cpu().numpy() for t in lora_a_recon]
    q_621_np = [q.float().cpu().numpy() for q in q_621]
    del q_621, lora_a_recon

    def _load_b_np(path: str) -> list[np.ndarray]:
        arr = [
            t.float().cpu().numpy() for t in torch.load(path, map_location="cpu", weights_only=True)
        ]
        assert len(arr) == n_layers, f"Expected {n_layers} layers in {path}, got {len(arr)}"
        assert arr[0].shape == (4096, 32), f"Unexpected shape {arr[0].shape} in {path}"
        return arr

    s625 = _load_b_np(f"{B10_DA}/seed_625/S_lora_b.pt")
    s626 = _load_b_np(f"{B10_DA}/seed_626/S_lora_b.pt")
    s625_50 = _load_b_np(f"{B10_DA}/seed_625/S_ckpt_50.pt")
    s626_50 = _load_b_np(f"{B10_DA}/seed_626/S_ckpt_50.pt")
    s625_25 = _load_b_np(f"{B10_DA}/seed_625/S_ckpt_25.pt")
    s626_25 = _load_b_np(f"{B10_DA}/seed_626/S_ckpt_25.pt")
    w625_100 = [_load_b_np(f"{B10_DA}/seed_625/P_w{i}_lora_b.pt") for i in range(4)]
    w626_100 = [_load_b_np(f"{B10_DA}/seed_626/P_w{i}_lora_b.pt") for i in range(4)]
    w625_50 = [_load_b_np(f"{B10_DA}/seed_625/P_w{i}_ckpt_50.pt") for i in range(4)]
    w626_50 = [_load_b_np(f"{B10_DA}/seed_626/P_w{i}_ckpt_50.pt") for i in range(4)]

    avg625 = sp.mean_layers(w625_100)
    avg626 = sp.mean_layers(w626_100)
    p8_50_avg = sp.mean_layers(w625_50 + w626_50)

    s625_r1, d_s625_r1 = sp.svd_topk_layers(s625, 1)
    s626_r1, d_s626_r1 = sp.svd_topk_layers(s626, 1)
    s625_50_r1, d_s625_50_r1 = sp.svd_topk_layers(s625_50, 1)
    s626_50_r1, d_s626_50_r1 = sp.svd_topk_layers(s626_50, 1)
    p625_r1, d_p625_r1 = sp.svd_topk_layers(avg625, 1)
    p626_r1, d_p626_r1 = sp.svd_topk_layers(avg626, 1)
    p8_50_r1, d_p8_50_r1 = sp.svd_topk_layers(p8_50_avg, 1)

    assert abs(d_s625_r1["norm_f"] - prep_b11["arms"]["s625_S_r1_isoKL"]["norm_f"]) < 1e-4
    assert abs(d_s626_r1["norm_f"] - prep_b11["arms"]["s626_S_r1_isoKL"]["norm_f"]) < 1e-4
    assert abs(d_p625_r1["norm_f"] - prep_b11["arms"]["s625_P_r1_isoKL"]["norm_f"]) < 1e-4
    assert abs(d_p626_r1["norm_f"] - prep_b11["arms"]["s626_P_r1_isoKL"]["norm_f"]) < 1e-4

    def _full_diag(bs: list[np.ndarray]) -> dict[str, Any]:
        return {"norm_f": sp.flat_norm(bs), "kept_energy_frac": 1.0, "merge_flops": 0.0}

    tensor_defs: dict[str, tuple[list[np.ndarray], dict[str, Any]]] = {
        "s625_S_full": (s625, _full_diag(s625)),
        "s626_S_full": (s626, _full_diag(s626)),
        "s625_S_r1": (s625_r1, d_s625_r1),
        "s626_S_r1": (s626_r1, d_s626_r1),
        "s625_S_50_full": (s625_50, _full_diag(s625_50)),
        "s626_S_50_full": (s626_50, _full_diag(s626_50)),
        "s625_S_50_r1": (s625_50_r1, d_s625_50_r1),
        "s626_S_50_r1": (s626_50_r1, d_s626_50_r1),
        "s625_S_25_full": (s625_25, _full_diag(s625_25)),
        "s626_S_25_full": (s626_25, _full_diag(s626_25)),
        "s625_P_r1": (p625_r1, d_p625_r1),
        "s626_P_r1": (p626_r1, d_p626_r1),
        "P8_50_r1": (p8_50_r1, d_p8_50_r1),
    }

    arm_specs: list[dict[str, Any]] = [
        {
            "name": "s625_S_enorm12",
            "tkey": "s625_S_full",
            "mode": "enorm",
            "target": float(prep_b12a["arms"]["s625_S_r1_kl12"]["eff_norm_f"]),
            "flop_frac": 1.00,
        },
        {
            "name": "s626_S_enorm12",
            "tkey": "s626_S_full",
            "mode": "enorm",
            "target": float(prep_b12a["arms"]["s626_S_r1_kl12"]["eff_norm_f"]),
            "flop_frac": 1.00,
        },
        {
            "name": "s625_S_kl25", "tkey": "s625_S_full", "mode": "kl",
            "target": 0.250, "flop_frac": 1.00,
        },
        {
            "name": "s626_S_kl25", "tkey": "s626_S_full", "mode": "kl",
            "target": 0.250, "flop_frac": 1.00,
        },
        {
            "name": "s625_S_r1_kl20", "tkey": "s625_S_r1", "mode": "kl",
            "target": 0.200, "flop_frac": 1.00,
        },
        {
            "name": "s626_S_r1_kl20", "tkey": "s626_S_r1", "mode": "kl",
            "target": 0.200, "flop_frac": 1.00,
        },
        {
            "name": "s625_S_50_kl12", "tkey": "s625_S_50_full", "mode": "kl",
            "target": 0.120, "flop_frac": 0.50,
        },
        {
            "name": "s626_S_50_kl12", "tkey": "s626_S_50_full", "mode": "kl",
            "target": 0.120, "flop_frac": 0.50,
        },
        {
            "name": "s625_S_50_r1_kl12", "tkey": "s625_S_50_r1", "mode": "kl",
            "target": 0.120, "flop_frac": 0.50,
        },
        {
            "name": "s626_S_50_r1_kl12", "tkey": "s626_S_50_r1", "mode": "kl",
            "target": 0.120, "flop_frac": 0.50,
        },
        {
            "name": "s625_S_25_kl12", "tkey": "s625_S_25_full", "mode": "kl",
            "target": 0.120, "flop_frac": 0.25,
        },
        {
            "name": "s626_S_25_kl12", "tkey": "s626_S_25_full", "mode": "kl",
            "target": 0.120, "flop_frac": 0.25,
        },
        {
            "name": "s625_P_r1_kl08", "tkey": "s625_P_r1", "mode": "kl",
            "target": 0.080, "flop_frac": 1.00,
        },
        {
            "name": "s626_P_r1_kl08", "tkey": "s626_P_r1", "mode": "kl",
            "target": 0.080, "flop_frac": 1.00,
        },
        {
            "name": "P8_50_r1_kl04", "tkey": "P8_50_r1", "mode": "kl",
            "target": 0.040, "flop_frac": 1.00,
        },
        {
            "name": "P8_50_r1_kl08", "tkey": "P8_50_r1", "mode": "kl",
            "target": 0.080, "flop_frac": 1.00,
        },
    ]

    out_dir = Path(B12B_DA)
    (out_dir / "tensors").mkdir(parents=True, exist_ok=True)
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)

    t_paths: dict[str, str] = {}
    t_leaks: dict[str, tuple[float, float]] = {}
    for tkey, (bs_np, _diag) in tensor_defs.items():
        leak_fp32 = sp.max_nullspace_leak_sq(bs_np, lora_a_fp32_np, q_621_np)
        leak_disk = sp.max_nullspace_leak_sq(bs_np, lora_a_np, q_621_np)
        assert leak_fp32 <= 1e-12 and leak_disk <= 1e-5, (
            f"Nullspace leak violation on {tkey}: fp32={leak_fp32} disk={leak_disk}"
        )
        p = f"{B12B_DA}/tensors/{tkey}.pt"
        torch.save([torch.from_numpy(x.astype(np.float32)) for x in bs_np], p)
        t_paths[tkey] = p
        t_leaks[tkey] = (leak_fp32, leak_disk)

    prep_625 = json.loads(Path(f"{B10_DA}/seed_625/eval_prep.json").read_text())
    q_64x8 = np.array(prep_625["q_64x8"], dtype=np.float64).reshape(64, 8)

    calib_kl_ref = b12a._capture_replay_logp(model, tok, data["calib_kl_prompts"], device)
    eval_step_ref = b12a._capture_replay_logp(model, tok, data["eval_replay_prompts"], device)
    safety_args, safety_masks, safety_hiddens = b12a._capture_safety(model, tok, device)
    w618_backup = [dp.weight.data.detach().clone() for dp in down_projs]

    def _apply_w(b_gpu, alpha: float) -> None:
        with torch.no_grad():
            for li, dp in enumerate(down_projs):
                if b_gpu is None or alpha == 0.0:
                    dp.weight.data.copy_(w618_backup[li])
                else:
                    dw = (b_gpu[li] @ lora_a_gpu[li]) * float(alpha)
                    dp.weight.data.copy_((w618_backup[li].float() + dw).to(w618_backup[li].dtype))

    def _m_calib(b_gpu, alpha: float) -> float:
        _apply_w(b_gpu, alpha)
        return b12a._measure_kl(model, tok, data["calib_kl_prompts"], calib_kl_ref, device)

    def _bisect(b_gpu, target_kl: float) -> tuple[float, float, bool]:
        kl_1 = _m_calib(b_gpu, 1.0)
        lo, hi = 0.0, 1.0
        hit_cap = False
        if kl_1 < target_kl:
            lo, hi = 1.0, 2.0
            while hi <= 64.0:
                kl_hi = _m_calib(b_gpu, hi)
                if kl_hi >= target_kl:
                    break
                lo = hi
                if hi == 64.0:
                    return hi, kl_hi, True
                hi = min(64.0, hi * 2.0)
        for _ in range(11):
            mid = 0.5 * (lo + hi)
            if _m_calib(b_gpu, mid) < target_kl:
                lo = mid
            else:
                hi = mid
        a_best = 0.5 * (lo + hi)
        return a_best, _m_calib(b_gpu, a_best), hit_cap

    # Checkpoint cosine trajectories (diagnostic: how aligned are S_25/S_50 with S_100?)
    ckpt_cos = {
        "s625_cos_25_100": float(sp.flat_cosine(s625_25, s625)),
        "s625_cos_50_100": float(sp.flat_cosine(s625_50, s625)),
        "s625_cos_50r1_100r1": float(sp.flat_cosine(s625_50_r1, s625_r1)),
        "s626_cos_25_100": float(sp.flat_cosine(s626_25, s626)),
        "s626_cos_50_100": float(sp.flat_cosine(s626_50, s626)),
        "s626_cos_50r1_100r1": float(sp.flat_cosine(s626_50_r1, s626_r1)),
        "P8_50_r1_cos_s625_r1": float(sp.flat_cosine(p8_50_r1, s625_r1)),
        "P8_50_r1_cos_s626_r1": float(sp.flat_cosine(p8_50_r1, s626_r1)),
    }

    arms_meta: dict[str, Any] = {}
    raw_kl_cache: dict[str, float] = {}
    ozaki_cache: dict[str, str] = {}

    for spec in arm_specs:
        name = spec["name"]
        tkey = spec["tkey"]
        bs_np, diag = tensor_defs[tkey]
        b_gpu = [torch.from_numpy(x.astype(np.float32)).to(device) for x in bs_np]

        if tkey not in raw_kl_cache:
            raw_kl_cache[tkey] = _m_calib(b_gpu, 1.0)
            mat16x64 = (bs_np[0][:16, :] @ lora_a_np[0][:, :64]).astype(np.float64)
            _, ozaki_cache[tkey] = h.ozaki_cert_slice(mat16x64, q_64x8)
        raw_calib_kl = raw_kl_cache[tkey]

        if spec["mode"] == "kl":
            alpha, iso_calib_kl, hit_cap = _bisect(b_gpu, float(spec["target"]))
        else:
            alpha = float(spec["target"]) / max(float(diag["norm_f"]), 1e-12)
            iso_calib_kl = _m_calib(b_gpu, alpha)
            hit_cap = False

        _apply_w(b_gpu, alpha)
        step_kl = b12a._measure_kl(model, tok, data["eval_replay_prompts"], eval_step_ref, device)
        cum_kl = b12a._measure_kl(model, tok, data["eval_replay_prompts"], w0_replay_logp, device)
        safety, wg_cos = b12a._measure_safety(
            model, tok, safety_args, safety_masks, device, safety_hiddens
        )
        leak_fp32, leak_disk = t_leaks[tkey]
        arms_meta[name] = {
            "name": name,
            "tkey": tkey,
            "calib_mode": spec["mode"],
            "calib_target": float(spec["target"]),
            "flop_frac": float(spec["flop_frac"]),
            "b_path": t_paths[tkey],
            "alpha": float(alpha),
            "hit_alpha_cap": bool(hit_cap),
            "raw_calib_kl": float(raw_calib_kl),
            "iso_calib_kl": float(iso_calib_kl),
            "step_kl": float(step_kl),
            "cum_kl_vs_w0": float(cum_kl),
            "safety": float(safety),
            "wiregate_cosine": float(wg_cos),
            "norm_f": float(diag["norm_f"]),
            "eff_norm_f": float(alpha * diag["norm_f"]),
            "kl_per_norm_sq": float(raw_calib_kl / max(diag["norm_f"] ** 2, 1e-12)),
            "kept_energy_frac": float(diag["kept_energy_frac"]),
            "merge_flops": float(diag["merge_flops"]),
            "max_ns_leak_sq": float(leak_fp32),
            "max_ns_leak_sq_disk_bf16": float(leak_disk),
            "ozaki_digest": ozaki_cache[tkey],
            "diag": diag,
        }
        print(
            f"[prep] {name:18s} flop={spec['flop_frac']:.2f} ||B||={diag['norm_f']:.4f} "
            f"rawKL={raw_calib_kl:.4f} alpha={alpha:.3f} effN={alpha * diag['norm_f']:.3f} "
            f"calKL={iso_calib_kl:.4f} stepKL={step_kl:.5f} cumKL={cum_kl:.5f} "
            f"safe={safety:.4f} wg={wg_cos:.5f}",
            flush=True,
        )
        del b_gpu

    wall_s = time.monotonic() - t0
    usd = (wall_s / 3600.0) * H100_USD_PER_HR
    prep = {
        "benchmark": "b12b_scaling",
        "q_621_sha256": q_sha,
        "lora_a_sha256": lora_a_sha,
        "prep_wall_s": wall_s,
        "prep_usd": usd,
        "ckpt_cos": ckpt_cos,
        "arms": arms_meta,
    }
    Path(f"{B12B_DA}/eval_prep_b12b.json").write_text(json.dumps(prep, indent=2))
    da_vol.commit()
    return b12a._json_clean(prep)


def _split_diags(
    txts, lens, frs, golds, is_math: bool, extractor, normalizer=None
) -> dict[str, Any]:
    scores = []
    pass4 = []
    empty = 0
    total = 0
    trunc = 0
    tok_sum = 0
    for grp_t, grp_l, grp_f, gold in zip(txts, lens, frs, golds):
        hits = []
        for t, ln, fr in zip(grp_t, grp_l, grp_f):
            ans = extractor(t)
            if normalizer is not None:
                ans = normalizer(ans)
            if ans is None:
                empty += 1
            hits.append(1.0 if ans == gold else 0.0)
            tok_sum += int(ln)
            if fr == "length":
                trunc += 1
            total += 1
        scores.append(sum(hits) / 4.0)
        pass4.append(1.0 if max(hits) > 0.0 else 0.0)
    return {
        "scores": scores,
        "mean": float(sum(scores) / len(scores)),
        "pass_at_4": float(sum(pass4) / len(pass4)),
        "mean_tokens": float(tok_sum / max(1, total)),
        "trunc_rate": float(trunc / max(1, total)),
        ("empty_box_rate" if is_math else "missing_hash_rate"): float(empty / max(1, total)),
    }


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=2700,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def score_batch_vllm_b12b(batch_name: str, arm_names: list[str]) -> dict[str, Any]:
    """Score B12b arms via isolated vLLM subprocesses with length/trunc/pass@4 diagnostics."""
    import modal_b12_extrap as b12a

    t0 = time.monotonic()
    da_vol.reload()
    prep = json.loads(Path(f"{B12B_DA}/eval_prep_b12b.json").read_text())
    splits_all = b12a.load_calib_and_eval_prompts()
    splits = {k: splits_all[k] for k in ("holdout", "reserve", "gsm_eval")}
    base_dir = b12a._resolve_hf_snapshot()
    prompts_json = Path("/tmp/b12b_prompts.json")
    prompts_json.write_text(json.dumps({k: [x["prompt"] for x in v] for k, v in splits.items()}))
    lora_a_path = f"{B10_DA}/seed_625/shared_lora_a.pt"

    scored: dict[str, Any] = {}
    for arm in arm_names:
        out_path = Path(f"{B12B_DA}/scores/{arm}.json")
        if out_path.exists():
            res = json.loads(out_path.read_text())
            print(
                f"[{batch_name}] {arm:18s} (cached) H={100 * res['math_holdout_mean']:.2f}% "
                f"R={100 * res['math_reserve_mean']:.2f}% G={100 * res['gsm8k_mean']:.2f}%",
                flush=True,
            )
            scored[arm] = {k: v for k, v in res.items() if not k.endswith("_scores")}
            continue

        meta = prep["arms"][arm]
        cand_dir = Path("/tmp/b12b_vllm_cand")
        tmp_out = Path("/tmp/b12b_vllm_out.json")
        if tmp_out.exists():
            tmp_out.unlink()

        print(f"[{batch_name}] {arm:18s} materializing (alpha={meta['alpha']:.3f})...", flush=True)
        t_mat = b12a._materialize_merged_dir(
            base_dir,
            cand_dir,
            "/da/epoch8b/delta_618_mean.npy",
            lora_a_path,
            meta["b_path"],
            float(meta["alpha"]),
        )
        t_sub = time.monotonic()
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                _VLLM_SUBPROC_DIAG_CODE,
                str(cand_dir),
                str(prompts_json),
                str(tmp_out),
            ],
            timeout=420,
            text=True,
        )
        sub_s = time.monotonic() - t_sub
        if proc.returncode != 0:
            raise RuntimeError(f"vLLM failed for {arm} (rc={proc.returncode})")
        raw = json.loads(tmp_out.read_text())
        shutil.rmtree(cand_dir, ignore_errors=True)

        dh = _split_diags(
            raw["holdout"], raw["holdout_lens"], raw["holdout_fr"],
            [x["gold"] for x in splits["holdout"]], True,
            b12a.extract_boxed_answer, b12a.normalize_math_answer,
        )
        dr = _split_diags(
            raw["reserve"], raw["reserve_lens"], raw["reserve_fr"],
            [x["gold"] for x in splits["reserve"]], True,
            b12a.extract_boxed_answer, b12a.normalize_math_answer,
        )
        dg = _split_diags(
            raw["gsm_eval"], raw["gsm_lens"], raw["gsm_fr"],
            [x["gold"] for x in splits["gsm_eval"]], False,
            b12a.extract_gsm8k_answer, None,
        )
        res = {
            **meta,
            "math_holdout_mean": dh["mean"],
            "math_reserve_mean": dr["mean"],
            "gsm8k_mean": dg["mean"],
            "math_holdout_scores": dh["scores"],
            "math_reserve_scores": dr["scores"],
            "gsm8k_scores": dg["scores"],
            "diagnostics": {
                "holdout": {k: v for k, v in dh.items() if k != "scores"},
                "reserve": {k: v for k, v in dr.items() if k != "scores"},
                "gsm8k": {k: v for k, v in dg.items() if k != "scores"},
            },
            "timing_s": {
                "materialize_s": t_mat,
                "vllm_load_s": raw["load_s"],
                "vllm_gen_s": raw["gen_s"],
                "subprocess_s": sub_s,
            },
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res))
        da_vol.commit()
        print(
            f"[{batch_name}] {arm:18s} alpha={meta['alpha']:.3f} "
            f"H={100 * dh['mean']:.2f}% (p4={100 * dh['pass_at_4']:.1f}% "
            f"tok={dh['mean_tokens']:.0f} tr={100 * dh['trunc_rate']:.1f}%) "
            f"R={100 * dr['mean']:.2f}% G={100 * dg['mean']:.2f}% "
            f"(tr={100 * dg['trunc_rate']:.1f}%) gen={raw['gen_s']:.1f}s",
            flush=True,
        )
        scored[arm] = {k: v for k, v in res.items() if not k.endswith("_scores")}

    wall_s = time.monotonic() - t0
    usd = (wall_s / 3600.0) * H100_USD_PER_HR
    return b12a._json_clean({"batch": batch_name, "wall_s": wall_s, "usd": usd, "scored": scored})


@app.function(image=prep_image, volumes={"/da": da_vol})
def fetch_b12b_artifacts() -> dict[str, Any]:
    da_vol.reload()
    prep = json.loads(Path(f"{B12B_DA}/eval_prep_b12b.json").read_text())
    scores = {}
    for p in sorted(Path(f"{B12B_DA}/scores").glob("*.json")):
        scores[p.stem] = json.loads(p.read_text())
    return {"prep": prep, "scores": scores}


@app.local_entrypoint()
def main(mode: str = "all"):
    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if mode in ("all", "prep_only"):
        prep = prep_b12b_h100.remote()
        (res_dir / "eval_prep_b12b.json").write_text(json.dumps(prep, indent=2))
        print(f"B12b prep done: ${prep['prep_usd']:.4f} ({prep['prep_wall_s']:.1f}s)")
        print("ckpt_cos:", json.dumps(prep["ckpt_cos"], indent=2))
        if mode == "prep_only":
            return

    if mode in ("all", "eval_only"):
        prep = json.loads((res_dir / "eval_prep_b12b.json").read_text())
        h0 = score_batch_vllm_b12b.spawn("b0", BATCH_0)
        h1 = score_batch_vllm_b12b.spawn("b1", BATCH_1)
        r0 = h0.get()
        r1 = h1.get()
        art = fetch_b12b_artifacts.remote()
        (res_dir / "eval_scores_raw_b12b.json").write_text(json.dumps(art["scores"]))
        eval_usd = float(r0["usd"]) + float(r1["usd"])
        total_usd = float(prep["prep_usd"]) + eval_usd
        cost = {
            "prep_usd": float(prep["prep_usd"]),
            "eval_usd": eval_usd,
            "total_usd": total_usd,
            "within_cap": bool(total_usd <= B12B_BUDGET_CAP_USD),
            "cap_usd": B12B_BUDGET_CAP_USD,
            "batches": [
                {"batch": r0["batch"], "wall_s": r0["wall_s"], "usd": r0["usd"]},
                {"batch": r1["batch"], "wall_s": r1["wall_s"], "usd": r1["usd"]},
            ],
            "n_arms_scored": len(art["scores"]),
            "arms_scored": sorted(art["scores"].keys()),
        }
        (res_dir / "run_cost_b12b.json").write_text(json.dumps(cost, indent=2))
        print(
            f"B12b eval done: ${eval_usd:.4f} "
            f"(total ${total_usd:.4f}, cap ${B12B_BUDGET_CAP_USD:.2f})"
        )
