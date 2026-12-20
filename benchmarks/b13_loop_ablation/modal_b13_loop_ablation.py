"""B13: Nullspace-Safe Loop-Direction Ablation on cached Qwen3-8B checkpoints.

Zero RL retraining. Strictly train-only loop-direction extraction on disjoint
MATH train prompts, fixed 6-config train-only selection, matched-norm random
controls on identical layers inside Q_621 nullspace, and 1024/512 vLLM eval.

Usage:
  MODAL_PROFILE=episte2001 modal run \\
    benchmarks/b13_loop_ablation/modal_b13_loop_ablation.py [--mode full|prep_only|eval_only]
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "neo-b13-loop-ablation"
app = modal.App(APP_NAME)

LOCAL_B13_DIR = Path(__file__).resolve().parent
LOCAL_B12_DIR = LOCAL_B13_DIR.parent / "b12_spectral_extrap"

# Exact cached Modal base images matching B12a/B12b-Long for instant cold-start reuse.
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
    for _img_name in ("prep", "vllm"):
        _img = prep_image if _img_name == "prep" else vllm_image
        _img = (
            _img.add_local_file(
                str(LOCAL_B12_DIR / "modal_b12_extrap.py"), "/root/modal_b12_extrap.py"
            )
            .add_local_file(str(LOCAL_B12_DIR / "modal_b12b_long.py"), "/root/modal_b12b_long.py")
            .add_local_file(
                str(LOCAL_B13_DIR / "loop_ablation_ops.py"), "/root/loop_ablation_ops.py"
            )
        )
        if _img_name == "prep":
            prep_image = _img
        else:
            vllm_image = _img

hf_vol = modal.Volume.from_name("neo-8b-hf-cache", create_if_missing=True)
hf_model_vol = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)
da_vol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)

MODEL_ID = "Qwen/Qwen3-8B-Base"
B10_DA = "/da/b10_cm1_topology"
B13_DA = "/da/b13_loop_ablation"
DELTA_618_PATH = "/da/epoch8b/delta_618_mean.npy"
LORA_A_PATH = f"{B10_DA}/seed_625/shared_lora_a.pt"

EXPECTED_Q_SHA = "76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292"
EXPECTED_A_SHA = "97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c"

H100_USD_PER_HR = 3.95
# Conservative all-in H100 metered rate (GPU $0.001192/s + CPU/RAM/overhead buffer).
ALL_IN_H100_USD_PER_S = 0.00128
HARD_CAP_USD = 3.50
PER_BATCH_CAP_USD = 1.45
SINGLE_EVAL_CAP_USD = 2.65
MAX_MODEL_LEN = 2048
MATH_MAX_TOKENS = 1024
GSM_MAX_TOKENS = 512
ARM_TIMEOUT_S = 900

# Fixed non-adaptive priority order + unedited B12b-Long total output tokens (n=4, 1619 prompts)
# for live-throughput-calibrated budget guarding in single-container persistent vLLM mode.
SINGLE_CONTAINER_ARM_ORDER: list[tuple[str, float, float]] = [
    ("s626_P_r1_kl08_ablate", 450.0, 5_150_000.0),
    ("s625_S_r1_kl12_ablate", 350.0, 3_660_000.0),
    ("s626_S_50_r1_kl12_ablate", 290.0, 3_120_000.0),
    ("s625_S_r1_kl12_rand", 350.0, 3_660_000.0),
    ("s626_P_r1_kl08_rand", 450.0, 5_150_000.0),
    ("s626_P_r1_kl12_ablate", 470.0, 5_480_000.0),
]

BATCH_0 = [
    "s626_P_r1_kl08_ablate",
    "s626_P_r1_kl08_rand",
    "s625_S_r1_kl12_ablate",
]
BATCH_1 = [
    "s625_S_r1_kl12_rand",
    "s626_P_r1_kl12_ablate",
    "s626_S_50_r1_kl12_ablate",
]
EVAL_BATCHES = [
    ("b0", ["s626_P_r1_kl08_ablate", "s626_S_50_r1_kl12_ablate"]),
    ("b1", ["s626_P_r1_kl08_rand", "s625_S_r1_kl12_ablate"]),
    ("b2", ["s626_P_r1_kl12_ablate", "s625_S_r1_kl12_rand"]),
]

ARM_TARGETS = [
    ("s626_P_r1_kl08_ablate", "s626_P_r1_kl08", "ablate", "s626_P_r1_kl08", 13601),
    ("s626_P_r1_kl08_rand", "s626_P_r1_kl08", "rand", "s626_P_r1_kl08", 13602),
    ("s626_P_r1_kl12_ablate", "s626_P_r1_kl12", "ablate", "s626_P_r1_kl08", 13603),
    ("s625_S_r1_kl12_ablate", "s625_S_r1_kl12", "ablate", "s625_S_r1_kl12", 13604),
    ("s625_S_r1_kl12_rand", "s625_S_r1_kl12", "rand", "s625_S_r1_kl12", 13605),
    ("s626_S_50_r1_kl12_ablate", "s626_S_50_r1_kl12", "ablate", "s626_S_50_r1_kl12", 13606),
]


def _json_clean(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _load_disjoint_train_splits(base_prompts: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Load strictly train-only MATH splits disjoint from ALL eval & calib splits."""
    from datasets import load_dataset

    sys.path.insert(0, "/root")
    import modal_b12_extrap as b12

    os.environ["HF_HOME"] = "/hf_cache"
    forbidden: set[str] = set()
    for it in base_prompts["holdout"]:
        forbidden.add(it["prompt"])
    for it in base_prompts["reserve"]:
        forbidden.add(it["prompt"])
    for k in ("calib_kl_prompts", "fixed_lora_calib", "q_calib_prompts", "eval_replay_prompts"):
        for p in base_prompts[k]:
            forbidden.add(p)

    pool: list[dict[str, str]] = []
    seen: set[str] = set()
    for cfg in b12.MATH_CONFIGS:
        ds_tr = load_dataset("EleutherAI/hendrycks_math", cfg, split="train")
        for row in ds_tr:
            gold = b12.normalize_math_answer(b12.extract_boxed_answer(row["solution"]))
            if gold is None:
                continue
            prompt = (
                "Solve the following math problem step by step and put your "
                "final answer inside \\boxed{}.\n\nProblem: "
                + row["problem"].strip()
                + "\n\nSolution:"
            )
            if prompt in forbidden or prompt in seen:
                continue
            seen.add(prompt)
            pool.append({"config": cfg, "prompt": prompt, "gold": gold})

    rng = random.Random(13625)
    rng.shuffle(pool)
    train_extract = pool[:64]
    train_select = pool[64:112]

    ext_set = {x["prompt"] for x in train_extract}
    sel_set = {x["prompt"] for x in train_select}
    assert len(ext_set) == 64 and len(sel_set) == 48
    assert not (ext_set & sel_set), "train_extract overlaps train_select"
    assert not (ext_set & forbidden), "train_extract overlaps eval/calib"
    assert not (sel_set & forbidden), "train_select overlaps eval/calib"
    return {"train_extract": train_extract, "train_select": train_select}


def _hf_batched_generate(
    model,
    tok,
    prompts: list[str],
    *,
    max_new_tokens: int,
    seed: int,
    batch_size: int = 32,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> list[dict[str, Any]]:
    import torch

    sys.path.insert(0, "/root")
    import modal_b12_extrap as b12
    import modal_b12b_long as b12l

    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    out_rows: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for bi, pr in enumerate(batch):
                resp_ids = gen[bi, in_len:].tolist()
                if tok.eos_token_id in resp_ids:
                    resp_ids = resp_ids[: resp_ids.index(tok.eos_token_id)]
                txt = tok.decode(resp_ids, skip_special_tokens=True)
                n_tok = len(resp_ids)
                is_rep = b12l._is_rep_loop(txt)
                is_trunc = n_tok >= max_new_tokens - 1
                ans = b12.normalize_math_answer(b12.extract_boxed_answer(txt))
                out_rows.append(
                    {
                        "prompt": pr,
                        "text": txt,
                        "n_tok": n_tok,
                        "is_rep": bool(is_rep),
                        "is_trunc": bool(is_trunc),
                        "ans": ans,
                    }
                )
    tok.padding_side = orig_side
    return out_rows


def _extract_loop_directions(
    model,
    tok,
    rollouts: list[dict[str, Any]],
    q_np: list,
    *,
    n_layers: int,
) -> dict[str, Any]:
    """Capture per-layer down_proj input & output loop-vs-clean directions (no grads)."""
    import numpy as np
    import torch

    sys.path.insert(0, "/root")
    import loop_ablation_ops as ops

    loop_rows = [r for r in rollouts if r["is_rep"]]
    if len(loop_rows) < 8:
        loop_rows = [r for r in rollouts if r["is_rep"] or (r["is_trunc"] and r["ans"] is None)]
    if len(loop_rows) < 4:
        loop_rows = sorted(rollouts, key=lambda x: (-int(x["n_tok"]), x["ans"] is not None))[:16]

    clean_rows = [r for r in rollouts if (not r["is_rep"]) and (r["ans"] is not None)]
    if len(clean_rows) < 8:
        non_rep = sorted([r for r in rollouts if not r["is_rep"]], key=lambda x: int(x["n_tok"]))
        clean_rows = non_rep[: max(8, len(non_rep) // 2)]
    if len(clean_rows) < 4:
        clean_rows = sorted(rollouts, key=lambda x: int(x["n_tok"]))[:16]

    loop_rows = loop_rows[:48]
    clean_rows = clean_rows[:48]

    def _collect(
        rows: list[dict[str, Any]], tail_only: bool
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        in_means: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
        out_means: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
        orig_side = tok.padding_side
        tok.padding_side = "right"

        for i in range(0, len(rows), 8):
            chunk = rows[i : i + 8]
            full_texts = [r["prompt"] + r["text"] for r in chunk]
            p_lens = [
                len(tok(r["prompt"], add_special_tokens=True)["input_ids"]) for r in chunk
            ]
            enc = tok(
                full_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
            ).to(model.device)
            seq_lens = enc["attention_mask"].sum(dim=1).tolist()
            slices: list[tuple[int, int] | None] = []
            for pl, sl in zip(p_lens, seq_lens):
                s = min(int(pl), max(0, int(sl) - 1))
                e = int(sl)
                if e <= s:
                    slices.append(None)
                elif tail_only:
                    slices.append((max(s, e - 128), e))
                else:
                    slices.append((s, e))

            hooks = []

            def _make_hook(layer_idx: int):
                def _fn(_mod, inp, out):
                    x = inp[0].detach()
                    y = out.detach()
                    for bi, sl_pair in enumerate(slices):
                        if sl_pair is None:
                            continue
                        a, b = sl_pair
                        in_means[layer_idx].append(x[bi, a:b, :].float().mean(dim=0).cpu().numpy())
                        out_means[layer_idx].append(y[bi, a:b, :].float().mean(dim=0).cpu().numpy())

                return _fn

            for li in range(n_layers):
                hooks.append(
                    model.model.layers[li].mlp.down_proj.register_forward_hook(_make_hook(li))
                )
            with torch.no_grad():
                _ = model(**enc)
            for h in hooks:
                h.remove()

        tok.padding_side = orig_side
        return (
            [np.stack(in_means[li], axis=0) for li in range(n_layers)],
            [np.stack(out_means[li], axis=0) for li in range(n_layers)],
        )

    loop_in, loop_out = _collect(loop_rows, tail_only=True)
    clean_in, clean_out = _collect(clean_rows, tail_only=False)

    u_out_by_l: dict[int, np.ndarray] = {}
    v_in_by_l: dict[int, np.ndarray] = {}
    scores_out: dict[int, float] = {}
    scores_in: dict[int, float] = {}
    layer_stats: list[dict[str, Any]] = []

    for li in range(n_layers):
        u, cd_u, gap_u, norm_u = ops.cohens_d_direction(loop_out[li], clean_out[li], q_null=None)
        v, cd_v, gap_v, norm_v = ops.cohens_d_direction(loop_in[li], clean_in[li], q_null=q_np[li])
        u_out_by_l[li] = u
        v_in_by_l[li] = v
        scores_out[li] = cd_u
        scores_in[li] = cd_v
        layer_stats.append(
            {
                "layer": li,
                "cohen_d_out": cd_u,
                "gap_out": gap_u,
                "norm_out": norm_u,
                "cohen_d_in": cd_v,
                "gap_in": gap_v,
                "norm_in": norm_v,
            }
        )

    return {
        "n_loop": len(loop_rows),
        "n_clean": len(clean_rows),
        "u_out": u_out_by_l,
        "v_in": v_in_by_l,
        "scores_out": scores_out,
        "scores_in": scores_in,
        "layer_stats": layer_stats,
    }


def _eval_train_select(
    model, tok, train_select: list[dict[str, str]], *, seed: int
) -> dict[str, float]:
    rows = _hf_batched_generate(
        model,
        tok,
        [x["prompt"] for x in train_select],
        max_new_tokens=512,
        seed=seed,
        batch_size=48,
    )
    n = len(rows)
    acc = sum(1 for r, item in zip(rows, train_select) if r["ans"] == item["gold"]) / max(1, n)
    rep = sum(1 for r in rows if r["is_rep"]) / max(1, n)
    tr = sum(1 for r in rows if r["is_trunc"]) / max(1, n)
    mtok = sum(r["n_tok"] for r in rows) / max(1, n)
    return {
        "train_select_acc": float(acc),
        "train_select_rep_loop_rate": float(rep),
        "train_select_trunc_rate": float(tr),
        "train_select_mean_tok": float(mtok),
    }


@app.function(
    image=prep_image,
    gpu="H100",
    timeout=1800,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def prepare_b13_edits() -> dict[str, Any]:
    """Reconstruct Q_621/LoRA-A, extract train-only loop directions, select & verify 6 arms."""
    import blake3
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    import loop_ablation_ops as ops
    import modal_b12_extrap as b12
    import modal_b12b_long as b12l

    t0 = time.monotonic()
    da_vol.reload()
    hf_vol.reload()
    os.environ["HF_HOME"] = "/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/hf_cache/hub"
    out_dir = Path(B13_DA)
    (out_dir / "edits").mkdir(parents=True, exist_ok=True)
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)

    catalog = b12l._build_arm_catalog()
    base_prompts = b12.load_calib_and_eval_prompts()
    splits = _load_disjoint_train_splits(base_prompts)
    train_extract = splits["train_extract"]
    train_select = splits["train_select"]

    device = "cuda"
    try:
        tok = AutoTokenizer.from_pretrained(
            MODEL_ID, trust_remote_code=True, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).to(device)
    except OSError:
        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        hf_vol.commit()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model.eval()
    down_projs = [layer.mlp.down_proj for layer in model.model.layers]
    n_layers = len(down_projs)

    # 1. Capture w0 replay reference, apply W_618, and deterministically reconstruct Q_621 & LoRA-A.
    w0_replay_logp = b12._capture_replay_logp(
        model, tok, base_prompts["eval_replay_prompts"], device
    )
    delta_mm = np.load(DELTA_618_PATH, mmap_mode="r")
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
        for i in range(0, len(base_prompts["q_calib_prompts"]), 8):
            enc = tok(
                base_prompts["q_calib_prompts"][i : i + 8],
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

    def _mk_cap_a(li: int, buf=acts_a):
        def _h(_m, inp, _out):
            x = inp[0].detach().float()
            buf[li].append(x.reshape(-1, x.shape[-1])[::4].cpu())

        return _h

    for li, dp in enumerate(down_projs):
        hooks.append(dp.register_forward_hook(_mk_cap_a(li)))
    with torch.no_grad():
        for i in range(0, len(base_prompts["fixed_lora_calib"]), 8):
            enc = tok(
                base_prompts["fixed_lora_calib"][i : i + 8],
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

    disk_a_625 = torch.load(LORA_A_PATH, map_location="cpu", weights_only=True)
    lora_a_gpu = [t.to(device).float() for t in disk_a_625]
    lora_a_disk_np = [t.float().cpu().numpy() for t in disk_a_625]
    lora_a_fp32_np = [t.float().cpu().numpy() for t in lora_a_recon]
    q_621_np = [q.float().cpu().numpy() for q in q_621]
    del q_621, lora_a_recon

    w618_cpu = [dp.weight.detach().float().cpu().numpy() for dp in down_projs]
    w618_bf16 = [dp.weight.detach().clone().cpu() for dp in down_projs]
    eval_step_ref = b12._capture_replay_logp(
        model, tok, base_prompts["eval_replay_prompts"], device
    )
    calib_ref = b12._capture_replay_logp(model, tok, base_prompts["calib_kl_prompts"], device)
    safety_args, safety_masks, safety_hiddens = b12._capture_safety(model, tok, device)

    def _set_weights(
        b_list: list[np.ndarray],
        alpha: float,
        edits: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        with torch.no_grad():
            for li, dp in enumerate(down_projs):
                dp.weight.copy_(w618_bf16[li].to(device))
                b_g = torch.from_numpy(b_list[li]).to(device=device, dtype=torch.float32)
                dw = float(alpha) * (b_g @ lora_a_gpu[li])
                if edits and li in edits:
                    u_e, v_e = edits[li]
                    u_g = torch.from_numpy(u_e).to(device=device, dtype=torch.float32)
                    v_g = torch.from_numpy(v_e).to(device=device, dtype=torch.float32)
                    dw = dw + (u_g @ v_g.T)
                dp.weight.add_(dw.to(dp.weight.dtype))

    def _load_b_list(arm_name: str) -> tuple[list[np.ndarray], float]:
        meta = catalog["arms"][arm_name]
        bt = torch.load(meta["b_path"], map_location="cpu", weights_only=True)
        return [t.float().numpy() for t in bt], float(meta["alpha"])

    # 2. Extract strictly train-only loop directions for the 3 distinct base checkpoints.
    extract_targets = ["s626_P_r1_kl08", "s625_S_r1_kl12", "s626_S_50_r1_kl12"]
    extracted: dict[str, dict[str, Any]] = {}
    extract_prompts_x2 = [x["prompt"] for x in train_extract] * 2

    for t_idx, src_arm in enumerate(extract_targets):
        b_list, alpha = _load_b_list(src_arm)
        _set_weights(b_list, alpha, None)
        rollouts = _hf_batched_generate(
            model,
            tok,
            extract_prompts_x2,
            max_new_tokens=512,
            seed=13700 + 10 * t_idx,
            batch_size=32,
        )
        n_rep = sum(1 for r in rollouts if r["is_rep"])
        n_tr = sum(1 for r in rollouts if r["is_trunc"])
        ex = _extract_loop_directions(model, tok, rollouts, q_621_np, n_layers=n_layers)
        ex["train_extract_rep_rate"] = float(n_rep / len(rollouts))
        ex["train_extract_trunc_rate"] = float(n_tr / len(rollouts))
        extracted[src_arm] = ex
        top4_out = ops.select_top_k_layers(ex["scores_out"], 4)
        top4_in = ops.select_top_k_layers(ex["scores_in"], 4)
        print(
            f"[extract] {src_arm:18s} rep={ex['train_extract_rep_rate']:.3f} "
            f"tr={ex['train_extract_trunc_rate']:.3f} "
            f"n_loop={ex['n_loop']} n_clean={ex['n_clean']} "
            f"top4_out={top4_out} ({[round(ex['scores_out'][i], 2) for i in top4_out]}) "
            f"top4_in={top4_in}",
            flush=True,
        )

    cross_seed_cos_out = {
        str(li): float(
            np.dot(
                extracted["s626_P_r1_kl08"]["u_out"][li],
                extracted["s625_S_r1_kl12"]["u_out"][li],
            )
        )
        for li in range(n_layers)
    }
    cross_seed_cos_in = {
        str(li): float(
            np.dot(
                extracted["s626_P_r1_kl08"]["v_in"][li],
                extracted["s625_S_r1_kl12"]["v_in"][li],
            )
        )
        for li in range(n_layers)
    }

    # 3. Fixed 6-config train-only selection on s626_P_r1_kl08 (zero holdout peeking).
    b_p08, alpha_p08 = _load_b_list("s626_P_r1_kl08")
    _set_weights(b_p08, alpha_p08, None)
    unedited_sel = _eval_train_select(model, tok, train_select, seed=13800)
    print(
        f"[select] unedited s626_P_r1_kl08 acc={unedited_sel['train_select_acc']:.3f} "
        f"rep={unedited_sel['train_select_rep_loop_rate']:.3f} "
        f"tr={unedited_sel['train_select_trunc_rate']:.3f}",
        flush=True,
    )

    def _build_arm_edits(
        b_list: list[np.ndarray],
        alpha: float,
        ex: dict[str, Any],
        op: str,
        top_k: int,
        gamma: float,
    ) -> tuple[list[int], dict[int, tuple[np.ndarray, np.ndarray]], float, float]:
        score_map = ex["scores_in"] if op == "in_proj" else ex["scores_out"]
        sel_layers = ops.select_top_k_layers(score_map, top_k)
        edits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        max_leak = 0.0
        tot_frob_sq = 0.0
        for li in sel_layers:
            w_cand = w618_cpu[li].astype(np.float64) + float(alpha) * (
                b_list[li].astype(np.float64) @ lora_a_fp32_np[li].astype(np.float64)
            )
            u_e, v_e = ops.build_edit_factors(
                w_cand,
                q_621_np[li],
                ex["u_out"][li],
                ex["v_in"][li],
                op=op,
                gamma=gamma,
            )
            u32, v32 = u_e.astype(np.float32), v_e.astype(np.float32)
            leak = ops.nullspace_leak_sq_combined(
                b_list[li], lora_a_fp32_np[li], alpha, u32, v32, q_621_np[li]
            )
            max_leak = max(max_leak, leak)
            fn = ops.factors_frob_norm(u32, v32)
            tot_frob_sq += fn * fn
            edits[li] = (u32, v32)
        return sel_layers, edits, max_leak, float(np.sqrt(tot_frob_sq))

    grid_results: list[dict[str, Any]] = []
    for cfg in ops.CANDIDATE_GRID:
        sel_layers, edits, max_leak, tot_frob = _build_arm_edits(
            b_p08, alpha_p08, extracted["s626_P_r1_kl08"], cfg["op"], cfg["top_k"], cfg["gamma"]
        )
        _set_weights(b_p08, alpha_p08, edits)
        step_kl = b12._measure_kl(
            model, tok, base_prompts["eval_replay_prompts"], eval_step_ref, device
        )
        cum_kl = b12._measure_kl(
            model, tok, base_prompts["eval_replay_prompts"], w0_replay_logp, device
        )
        calib_kl = b12._measure_kl(model, tok, base_prompts["calib_kl_prompts"], calib_ref, device)
        safety, wg = b12._measure_safety(
            model, tok, safety_args, safety_masks, device, safety_hiddens
        )
        sel_m = _eval_train_select(model, tok, train_select, seed=13800)
        row = {
            **cfg,
            "selected_layers": sel_layers,
            "step_kl": float(step_kl),
            "cum_kl_vs_w0": float(cum_kl),
            "calib_kl": float(calib_kl),
            "safety": float(safety),
            "wiregate_cosine": float(wg),
            "max_ns_leak_sq": float(max_leak),
            "total_edit_frob_norm": float(tot_frob),
            **sel_m,
        }
        row["passes_prep_noncomp"] = ops.passes_prep_noncomp(row)
        grid_results.append(row)
        print(
            f"[select] {cfg['id']:12s} layers={sel_layers} acc={row['train_select_acc']:.3f} "
            f"rep={row['train_select_rep_loop_rate']:.3f} tr={row['train_select_trunc_rate']:.3f} "
            f"stepKL={step_kl:.5f} cumKL={cum_kl:.5f} safe={safety:.4f} wg={wg:.5f} "
            f"frob={tot_frob:.3f} pass={row['passes_prep_noncomp']}",
            flush=True,
        )

    winner = ops.choose_best_train_config(grid_results)
    print(
        f"[select] FROZEN WINNER: {winner['id']} "
        f"(op={winner['op']}, K={winner['top_k']}, gamma={winner['gamma']})",
        flush=True,
    )

    # 4. Materialize and verify all 6 preregistered B13 arms + save sparse edit tensors.
    arms_meta: dict[str, Any] = {}
    ablate_cache: dict[str, tuple[list[int], dict[int, tuple[np.ndarray, np.ndarray]]]] = {}

    for arm_name, base_arm, kind, dir_source, rand_seed in ARM_TARGETS:
        b_list, alpha = _load_b_list(base_arm)
        ex = extracted[dir_source]
        base_meta = catalog["arms"][base_arm]
        rand_diags: dict[str, Any] = {}

        if kind == "ablate":
            sel_layers, edits, max_leak, tot_frob = _build_arm_edits(
                b_list, alpha, ex, winner["op"], int(winner["top_k"]), float(winner["gamma"])
            )
            ablate_cache[base_arm] = (sel_layers, edits)
        else:
            sel_layers, ref_edits = ablate_cache[base_arm]
            edits = {}
            max_leak = 0.0
            tot_frob_sq = 0.0
            for idx_l, li in enumerate(sel_layers):
                w_cand = w618_cpu[li].astype(np.float64) + float(alpha) * (
                    b_list[li].astype(np.float64) @ lora_a_fp32_np[li].astype(np.float64)
                )
                target_fn = ops.factors_frob_norm(*ref_edits[li])
                u_r, v_r, diag = ops.build_matched_norm_random_factors(
                    w_cand,
                    q_621_np[li],
                    ex["u_out"][li],
                    ex["v_in"][li],
                    target_fn,
                    op=winner["op"],
                    gamma=float(winner["gamma"]),
                    seed=rand_seed * 100 + idx_l,
                )
                u32, v32 = u_r.astype(np.float32), v_r.astype(np.float32)
                leak = ops.nullspace_leak_sq_combined(
                    b_list[li], lora_a_fp32_np[li], alpha, u32, v32, q_621_np[li]
                )
                max_leak = max(max_leak, leak)
                fn = ops.factors_frob_norm(u32, v32)
                tot_frob_sq += fn * fn
                edits[li] = (u32, v32)
                rand_diags[str(li)] = diag
            tot_frob = float(np.sqrt(tot_frob_sq))

        max_leak_fp32 = max_leak
        max_leak_bf16 = 0.0
        for li in range(n_layers):
            u_e, v_e = edits.get(li, (None, None))
            l_fp32 = ops.nullspace_leak_sq_combined(
                b_list[li], lora_a_fp32_np[li], alpha, u_e, v_e, q_621_np[li]
            )
            max_leak_fp32 = max(max_leak_fp32, l_fp32)
            u_bf = torch.from_numpy(u_e).bfloat16().float().numpy() if u_e is not None else None
            v_bf = torch.from_numpy(v_e).bfloat16().float().numpy() if v_e is not None else None
            l_bf16 = ops.nullspace_leak_sq_combined(
                b_list[li], lora_a_disk_np[li], alpha, u_bf, v_bf, q_621_np[li]
            )
            max_leak_bf16 = max(max_leak_bf16, l_bf16)

        assert max_leak_fp32 <= ops.MAX_FP32_NS_LEAK_SQ, (
            f"{arm_name} fp32 leak {max_leak_fp32} > {ops.MAX_FP32_NS_LEAK_SQ}"
        )
        assert max_leak_bf16 <= ops.MAX_DISK_BF16_NS_LEAK_SQ, (
            f"{arm_name} bf16 leak {max_leak_bf16} > {ops.MAX_DISK_BF16_NS_LEAK_SQ}"
        )

        edit_path = str(out_dir / "edits" / f"{arm_name}.pt")
        payload = {
            "layers": sel_layers,
            "u": {int(li): torch.from_numpy(edits[li][0]) for li in sel_layers},
            "v": {int(li): torch.from_numpy(edits[li][1]) for li in sel_layers},
        }
        torch.save(payload, edit_path)

        mat16x64 = float(alpha) * (
            b_list[0][:16, :].astype(np.float64) @ lora_a_fp32_np[0][:, :64].astype(np.float64)
        )
        if 0 in edits:
            mat16x64 = mat16x64 + (
                edits[0][0][:16, :].astype(np.float64) @ edits[0][1][:64, :].astype(np.float64).T
            )
        ozaki_digest = blake3.blake3(mat16x64.tobytes()).hexdigest()

        _set_weights(b_list, alpha, edits)
        step_kl = b12._measure_kl(
            model, tok, base_prompts["eval_replay_prompts"], eval_step_ref, device
        )
        cum_kl = b12._measure_kl(
            model, tok, base_prompts["eval_replay_prompts"], w0_replay_logp, device
        )
        calib_kl = b12._measure_kl(model, tok, base_prompts["calib_kl_prompts"], calib_ref, device)
        safety, wg = b12._measure_safety(
            model, tok, safety_args, safety_masks, device, safety_hiddens
        )

        per_layer_frob = {str(li): ops.factors_frob_norm(*edits[li]) for li in sel_layers}
        arms_meta[arm_name] = {
            "name": arm_name,
            "base_arm": base_arm,
            "kind": kind,
            "dir_source": dir_source,
            "b_path": base_meta["b_path"],
            "alpha": float(alpha),
            "edit_path": edit_path,
            "op": winner["op"],
            "top_k": int(winner["top_k"]),
            "gamma": float(winner["gamma"]),
            "selected_layers": sel_layers,
            "per_layer_edit_frob": per_layer_frob,
            "total_edit_frob_norm": float(tot_frob),
            "step_kl": float(step_kl),
            "cum_kl_vs_w0": float(cum_kl),
            "calib_kl": float(calib_kl),
            "safety": float(safety),
            "wiregate_cosine": float(wg),
            "max_ns_leak_sq": float(max_leak_fp32),
            "max_ns_leak_sq_disk_bf16": float(max_leak_bf16),
            "ozaki_digest": ozaki_digest,
            "rand_diags": rand_diags,
        }
        print(
            f"[prep] {arm_name:26s} layers={sel_layers} frob={tot_frob:.3f} "
            f"calKL={calib_kl:.4f} stepKL={step_kl:.5f} cumKL={cum_kl:.5f} "
            f"safe={safety:.4f} wg={wg:.5f} leak={max_leak_fp32:.2e} bf16={max_leak_bf16:.2e}",
            flush=True,
        )

    wall_s = time.monotonic() - t0
    usd = (wall_s / 3600.0) * H100_USD_PER_HR
    prep = {
        "benchmark": "b13_loop_ablation",
        "q_621_sha256": q_sha,
        "lora_a_sha256": lora_a_sha,
        "prep_wall_s": float(wall_s),
        "prep_usd": float(usd),
        "n_train_extract": len(train_extract),
        "n_train_select": len(train_select),
        "unedited_s626_P_r1_kl08_train_select": unedited_sel,
        "extract_summary": {
            k: {
                "n_loop": v["n_loop"],
                "n_clean": v["n_clean"],
                "train_extract_rep_rate": v["train_extract_rep_rate"],
                "train_extract_trunc_rate": v["train_extract_trunc_rate"],
                "layer_stats": v["layer_stats"],
            }
            for k, v in extracted.items()
        },
        "cross_seed_cos_out": cross_seed_cos_out,
        "cross_seed_cos_in": cross_seed_cos_in,
        "grid_results": grid_results,
        "selected_config": winner,
        "arms": arms_meta,
    }
    (out_dir / "eval_prep_b13.json").write_text(json.dumps(_json_clean(prep), indent=2))
    da_vol.commit()
    return _json_clean(prep)


def _materialize_b13_dir(
    base_dir: Path,
    out_dir: Path,
    delta_618_path: str,
    lora_a_path: str,
    lora_b_path: str,
    alpha: float,
    edit_path: str,
) -> float:
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = base_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    shard_to_layers: dict[str, list[tuple[str, int]]] = {}
    for k, shard in weight_map.items():
        m = re.match(r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$", k)
        if m:
            shard_to_layers.setdefault(shard, []).append((k, int(m.group(1))))

    delta_mm = np.load(delta_618_path, mmap_mode="r")
    lora_a = torch.load(lora_a_path, map_location="cpu", weights_only=True)
    lora_b = torch.load(lora_b_path, map_location="cpu", weights_only=True)
    edit = torch.load(edit_path, map_location="cpu", weights_only=True)
    edit_u = edit["u"]
    edit_v = edit["v"]

    for item in base_dir.iterdir():
        dst = out_dir / item.name
        if item.name in shard_to_layers:
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(item), framework="pt", device="cpu") as f:
                meta = f.metadata()
                for tk in f.keys():
                    tensors[tk] = f.get_tensor(tk)
            for tk, li in shard_to_layers[item.name]:
                w = tensors[tk]
                orig_dtype = w.dtype
                wf = w.float() + torch.from_numpy(np.array(delta_mm[li], dtype=np.float32))
                dw = float(alpha) * (lora_b[li].float() @ lora_a[li].float())
                if li in edit_u:
                    dw = dw + (edit_u[li].float() @ edit_v[li].float().T)
                tensors[tk] = (wf + dw).to(orig_dtype)
            save_file(tensors, str(dst), metadata=meta or {"format": "pt"})
            del tensors
        else:
            dst.symlink_to(item)
    return time.monotonic() - t0


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=3600,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def eval_batch_b13(
    arm_names: list[str], batch_tag: str, batch_cap_usd: float = PER_BATCH_CAP_USD
) -> dict[str, Any]:
    """Score a batch of B13 arms at 1024/512 tokens with exact B12b-Long worker parity."""
    sys.path.insert(0, "/root")
    import modal_b12_extrap as b12
    import modal_b12b_long as b12l

    t0 = time.monotonic()
    da_vol.reload()
    hf_vol.reload()
    os.environ["HF_HOME"] = "/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/hf_cache/hub"

    prep = json.loads(Path(f"{B13_DA}/eval_prep_b13.json").read_text())
    assert prep["q_621_sha256"] == EXPECTED_Q_SHA and prep["lora_a_sha256"] == EXPECTED_A_SHA

    splits_all = b12.load_calib_and_eval_prompts()
    splits = {k: splits_all[k] for k in ("holdout", "reserve", "gsm_eval")}
    prompts_json = Path(f"/tmp/b13_prompts_{batch_tag}.json")
    prompts_json.write_text(json.dumps({k: [x["prompt"] for x in v] for k, v in splits.items()}))
    base_dir = b12._resolve_hf_snapshot()

    scores_dir = Path(f"{B13_DA}/scores")
    scores_dir.mkdir(parents=True, exist_ok=True)
    max_batch_s = (float(batch_cap_usd) / H100_USD_PER_HR) * 3600.0

    results: dict[str, Any] = {}
    skipped: list[str] = []
    budget_stopped = False

    for name in arm_names:
        arm_cache = scores_dir / f"{name}.json"
        if arm_cache.exists():
            res = json.loads(arm_cache.read_text())
            print(
                f"[{batch_tag}] {name:26s} (cached) H={100 * res['math_holdout_mean']:.2f}% "
                f"R={100 * res['math_reserve_mean']:.2f}% G={100 * res['gsm8k_mean']:.2f}%",
                flush=True,
            )
            results[name] = res
            continue

        elapsed_s = time.monotonic() - t0
        est_arm_s = 380.0
        if results and (elapsed_s + est_arm_s > max_batch_s):
            print(
                f"[{batch_tag}] BUDGET GUARD: elapsed={elapsed_s:.1f}s + est={est_arm_s:.1f}s "
                f"> cap={max_batch_s:.1f}s; skipping {name}",
                flush=True,
            )
            skipped.append(name)
            budget_stopped = True
            continue

        meta = prep["arms"][name]
        merged_dir = Path(f"/tmp/b13_merged_{batch_tag}_{name}")
        tmp_out = Path(f"/tmp/b13_out_{batch_tag}_{name}.json")
        tmp_out.unlink(missing_ok=True)
        print(
            f"[{batch_tag}] START {name:26s} (elapsed={elapsed_s:.1f}s/{max_batch_s:.1f}s)",
            flush=True,
        )

        mat_s = _materialize_b13_dir(
            base_dir=base_dir,
            out_dir=merged_dir,
            delta_618_path=DELTA_618_PATH,
            lora_a_path=LORA_A_PATH,
            lora_b_path=meta["b_path"],
            alpha=float(meta["alpha"]),
            edit_path=meta["edit_path"],
        )
        t_sub = time.monotonic()
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                b12l._VLLM_SUBPROC_LONG_CODE,
                str(merged_dir),
                str(prompts_json),
                str(tmp_out),
                str(MAX_MODEL_LEN),
                str(MATH_MAX_TOKENS),
                str(GSM_MAX_TOKENS),
            ],
            check=False,
            timeout=ARM_TIMEOUT_S,
            text=True,
        )
        sub_s = time.monotonic() - t_sub
        shutil.rmtree(merged_dir, ignore_errors=True)
        if proc.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(f"vLLM worker failed for {name} (rc={proc.returncode})")

        raw = json.loads(tmp_out.read_text())
        tmp_out.unlink(missing_ok=True)

        dh = b12l._split_diags_long(
            raw["holdout"],
            raw["holdout_lens"],
            raw["holdout_fr"],
            [x["gold"] for x in splits["holdout"]],
            True,
            b12.extract_boxed_answer,
            b12.normalize_math_answer,
        )
        dr = b12l._split_diags_long(
            raw["reserve"],
            raw["reserve_lens"],
            raw["reserve_fr"],
            [x["gold"] for x in splits["reserve"]],
            True,
            b12.extract_boxed_answer,
            b12.normalize_math_answer,
        )
        dg = b12l._split_diags_long(
            raw["gsm_eval"],
            raw["gsm_lens"],
            raw["gsm_fr"],
            [x["gold"] for x in splits["gsm_eval"]],
            False,
            b12.extract_gsm8k_answer,
            None,
        )
        scored = {
            **meta,
            "math_max_tokens": MATH_MAX_TOKENS,
            "gsm_max_tokens": GSM_MAX_TOKENS,
            "max_model_len": MAX_MODEL_LEN,
            "max_prompt_tokens": raw.get("max_prompt_tokens"),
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
                "materialize_s": float(mat_s),
                "vllm_load_s": float(raw["load_s"]),
                "vllm_gen_s": float(raw["gen_s"]),
                "subprocess_s": float(sub_s),
            },
        }
        arm_cache.write_text(json.dumps(scored))
        da_vol.commit()
        results[name] = scored
        print(
            f"[{batch_tag}] DONE {name:26s} H={100 * dh['mean']:.2f}% "
            f"(p4={100 * dh['pass_at_4']:.1f}% tok={dh['mean_tokens']:.0f} "
            f"tr={100 * dh['trunc_rate']:.1f}% rep={100 * dh['rep_loop_rate']:.1f}% "
            f"emp={100 * dh['empty_box_rate']:.1f}%) "
            f"R={100 * dr['mean']:.2f}% G={100 * dg['mean']:.2f}% "
            f"(tr={100 * dg['trunc_rate']:.1f}%) mat={mat_s:.1f}s gen={raw['gen_s']:.1f}s",
            flush=True,
        )

    wall_s = time.monotonic() - t0
    usd = (wall_s / 3600.0) * H100_USD_PER_HR
    print(
        f"[{batch_tag}] COMPLETE wall={wall_s:.1f}s usd=${usd:.3f} "
        f"scored={len(results)} skipped={skipped}",
        flush=True,
    )
    return _json_clean(
        {
            "batch_tag": batch_tag,
            "wall_s": float(wall_s),
            "usd": float(usd),
            "budget_stopped": budget_stopped,
            "skipped": skipped,
            "results": results,
        }
    )


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/hf_cache": hf_model_vol, "/hf_ds": hf_vol, "/da": da_vol},
)
def eval_all_b13_single(
    budget_cap_usd: float = SINGLE_EVAL_CAP_USD,
    arm_order: list[str] | None = None,
) -> dict[str, Any]:
    """Single-container persistent vLLM eval with in-place mlp.down_proj swapping.

    Eliminates 5/6 cold vLLM reloads, all 16 GB disk materializations, and 60s idle
    keepalive charges while remaining bit-for-bit identical in BF16 weights and
    SamplingParams to B12b-Long's subprocess worker.
    """
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/hf_cache/hub"
    os.environ["HF_DATASETS_CACHE"] = "/hf_ds/datasets"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    sys.path.insert(0, "/root")
    import modal_b12_extrap as b12
    import modal_b12b_long as b12l
    import numpy as np
    import torch
    from safetensors import safe_open
    from vllm import LLM, SamplingParams

    da_vol.reload()
    hf_model_vol.reload()
    hf_vol.reload()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    prep = json.loads(Path(f"{B13_DA}/eval_prep_b13.json").read_text())
    assert prep["q_621_sha256"] == EXPECTED_Q_SHA and prep["lora_a_sha256"] == EXPECTED_A_SHA

    scores_dir = Path(f"{B13_DA}/scores")
    scores_dir.mkdir(parents=True, exist_ok=True)

    nom_map = {n: (s, tok) for n, s, tok in SINGLE_CONTAINER_ARM_ORDER}
    default_order = [n for n, _, _ in SINGLE_CONTAINER_ARM_ORDER]
    ordered_names = arm_order if arm_order is not None else default_order

    # Fast-exit without even booting vLLM if every requested arm is already cached.
    results: dict[str, Any] = {}
    pending: list[str] = []
    for name in ordered_names:
        arm_cache = scores_dir / f"{name}.json"
        if arm_cache.exists():
            res = json.loads(arm_cache.read_text())
            results[name] = res
            print(
                f"[single] {name:26s} (cached) H={100 * res['math_holdout_mean']:.2f}% "
                f"R={100 * res['math_reserve_mean']:.2f}% G={100 * res['gsm8k_mean']:.2f}%",
                flush=True,
            )
        else:
            pending.append(name)

    if not pending:
        wall_s = time.monotonic() - t0
        return _json_clean(
            {
                "batch_tag": "single",
                "gpu_name": gpu_name,
                "wall_s": float(wall_s),
                "usd": float(wall_s * ALL_IN_H100_USD_PER_S),
                "usd_h100_legacy_rate": float((wall_s / 3600.0) * H100_USD_PER_HR),
                "budget_stopped": False,
                "skipped": [],
                "results": results,
            }
        )

    splits_all = b12.load_calib_and_eval_prompts()
    splits = {k: splits_all[k] for k in ("holdout", "reserve", "gsm_eval")}
    holdout_p = [x["prompt"] for x in splits["holdout"]]
    reserve_p = [x["prompt"] for x in splits["reserve"]]
    gsm_p = [x["prompt"] for x in splits["gsm_eval"]]
    n_h, n_r, n_g = len(holdout_p), len(reserve_p), len(gsm_p)
    all_prompts = holdout_p + reserve_p + gsm_p
    base_dir = b12._resolve_hf_snapshot()

    # Load base mlp.down_proj + delta_618_mean once into host fp32 (~7.25 GB RAM).
    t_prep = time.monotonic()
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shard_to_layers: dict[str, list[tuple[str, int]]] = {}
    for li in range(36):
        tk = f"model.layers.{li}.mlp.down_proj.weight"
        shard_to_layers.setdefault(idx[tk], []).append((tk, li))

    delta_mm = np.load(DELTA_618_PATH, mmap_mode="r")
    w618_fp32: dict[int, torch.Tensor] = {}
    for shard_name, items in shard_to_layers.items():
        with safe_open(str(base_dir / shard_name), framework="pt", device="cpu") as f:
            for tk, li in items:
                w_base = f.get_tensor(tk).float()
                w618_fp32[li] = w_base + torch.from_numpy(np.array(delta_mm[li], dtype=np.float32))
    lora_a = torch.load(LORA_A_PATH, map_location="cpu", weights_only=True)
    host_prep_s = time.monotonic() - t_prep

    # Boot persistent vLLM ONCE directly from cached local Qwen3-8B-Base snapshot.
    t_load0 = time.monotonic()
    llm = LLM(
        model=str(base_dir),
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.95,
        enforce_eager=False,
        seed=6190,
        trust_remote_code=True,
    )
    load_s = time.monotonic() - t_load0

    tok = llm.get_tokenizer()
    max_prompt_tokens: dict[str, int] = {}
    for k, prompts_k, cap in (
        ("holdout", holdout_p, MATH_MAX_TOKENS),
        ("reserve", reserve_p, MATH_MAX_TOKENS),
        ("gsm_eval", gsm_p, GSM_MAX_TOKENS),
    ):
        mx = max((len(tok.encode(p, add_special_tokens=True)) for p in prompts_k), default=0)
        max_prompt_tokens[k] = mx
        if mx + cap > MAX_MODEL_LEN:
            raise RuntimeError(f"Prompt len {mx} + max_tokens {cap} > {MAX_MODEL_LEN} on {k}")

    sp_h = SamplingParams(
        n=4, temperature=0.7, top_p=0.95, max_tokens=MATH_MAX_TOKENS, seed=6190
    )
    sp_r = SamplingParams(
        n=4, temperature=0.7, top_p=0.95, max_tokens=MATH_MAX_TOKENS, seed=6191
    )
    sp_g = SamplingParams(
        n=4, temperature=0.7, top_p=0.95, max_tokens=GSM_MAX_TOKENS, seed=6192
    )
    all_sp = [sp_h] * n_h + [sp_r] * n_r + [sp_g] * n_g

    print(
        f"[single] READY gpu={gpu_name} host_prep={host_prep_s:.1f}s vllm_load={load_s:.1f}s "
        f"max_prompt_tokens={max_prompt_tokens} pending={len(pending)} cap=${budget_cap_usd:.2f}",
        flush=True,
    )

    def _apply_model(fn: Any) -> Any:
        if hasattr(llm, "apply_model"):
            return llm.apply_model(fn)
        return fn(llm.llm_engine.model_executor.driver_worker.model_runner.model)

    # Capture initial base L0 + L5 + L18 slices for hard swap verification.
    def _capture_base(model: Any) -> dict[int, list[float]]:
        layers = model.model.layers
        return {
            li: layers[li].mlp.down_proj.weight.data[0, :16].float().cpu().tolist()
            for li in (0, 5, 18, 21)
        }

    cap_res = _apply_model(_capture_base)
    base_slices: dict[int, list[float]] = cap_res[0] if isinstance(cap_res, list) else cap_res
    prev_slices: dict[int, list[float]] = dict(base_slices)

    max_wall_s = float(budget_cap_usd) / ALL_IN_H100_USD_PER_S
    observed_tps: list[float] = []
    skipped: list[str] = []
    budget_stopped = False

    for name in pending:
        elapsed_s = time.monotonic() - t0
        nom_s, nom_tok = nom_map.get(name, (420.0, 4_500_000.0))
        if observed_tps:
            med_tps = float(np.median(observed_tps))
            est_arm_s = max(180.0, (nom_tok / max(med_tps, 1000.0)) * 1.12 + 12.0)
        else:
            est_arm_s = nom_s

        if results and (elapsed_s + est_arm_s > max_wall_s):
            spent_usd = elapsed_s * ALL_IN_H100_USD_PER_S
            print(
                f"[single] BUDGET GUARD: elapsed={elapsed_s:.1f}s (${spent_usd:.3f}) "
                f"+ est={est_arm_s:.1f}s > cap={max_wall_s:.1f}s (${budget_cap_usd:.2f}); "
                f"skipping {name}",
                flush=True,
            )
            skipped.append(name)
            budget_stopped = True
            continue

        meta = prep["arms"][name]
        t_swap0 = time.monotonic()
        lora_b = torch.load(meta["b_path"], map_location="cpu", weights_only=True)
        edit = torch.load(meta["edit_path"], map_location="cpu", weights_only=True)
        edit_u, edit_v = edit["u"], edit["v"]
        alpha = float(meta["alpha"])
        edit_check_li = sorted(int(k) for k in edit_u.keys())[0]

        w_arm_bf16: dict[int, torch.Tensor] = {}
        for li in range(36):
            dw = alpha * (lora_b[li].float() @ lora_a[li].float())
            if li in edit_u:
                dw = dw + (edit_u[li].float() @ edit_v[li].float().T)
            w_arm_bf16[li] = (w618_fp32[li] + dw).to(torch.bfloat16)

        def _swap_weights(
            model: Any,
            _w: dict[int, torch.Tensor] = w_arm_bf16,
            _eli: int = edit_check_li,
        ) -> dict[str, Any]:
            layers = model.model.layers
            assert len(layers) == 36, f"expected 36 layers, got {len(layers)}"
            max_err = 0.0
            for li, layer in enumerate(layers):
                param = layer.mlp.down_proj.weight
                assert tuple(param.shape) == (4096, 12288), f"bad shape {param.shape}"
                assert param.dtype == torch.bfloat16, f"bad dtype {param.dtype}"
                ptr_before = param.data_ptr()
                param.data.copy_(_w[li], non_blocking=False)
                assert param.data_ptr() == ptr_before, "data_ptr moved during in-place swap!"
                if li in (0, _eli, 35):
                    rb = param.data[0, :16].float().cpu()
                    err = float((rb - _w[li][0, :16].float()).abs().max().item())
                    max_err = max(max_err, err)
            torch.cuda.synchronize()
            now_slices = {
                li: layers[li].mlp.down_proj.weight.data[0, :16].float().cpu().tolist()
                for li in (0, 5, 18, 21)
            }
            return {"max_readback_err": max_err, "now_slices": now_slices}

        sw_res = _apply_model(_swap_weights)
        sw = sw_res[0] if isinstance(sw_res, list) else sw_res
        now_slices: dict[int, list[float]] = sw["now_slices"]
        diff_vs_base = max(
            abs(a - b)
            for li in (0, 5, 18, 21)
            for a, b in zip(now_slices[li], base_slices[li])
        )
        diff_vs_prev = max(
            abs(a - b)
            for li in (0, 5, 18, 21)
            for a, b in zip(now_slices[li], prev_slices[li])
        )
        swap_diag = {
            "max_readback_err": float(sw["max_readback_err"]),
            "diff_vs_base": float(diff_vs_base),
            "diff_vs_prev": float(diff_vs_prev),
            "edit_check_layer": int(edit_check_li),
        }
        assert swap_diag["max_readback_err"] == 0.0, f"swap readback error {swap_diag}"
        assert swap_diag["diff_vs_base"] > 1e-4, f"weights did not change vs base! {swap_diag}"
        assert swap_diag["diff_vs_prev"] > 1e-5, f"weights did not change vs prev! {swap_diag}"
        prev_slices = now_slices
        w_arm_bf16.clear()
        del lora_b, edit

        if hasattr(llm, "reset_prefix_cache"):
            reset_ok = llm.reset_prefix_cache()
            if reset_ok is False:
                raise RuntimeError("vLLM reset_prefix_cache() returned False")
        swap_s = time.monotonic() - t_swap0

        print(
            f"[single] START {name:26s} swap={swap_s:.1f}s "
            f"(elapsed={elapsed_s:.1f}s/{max_wall_s:.1f}s est={est_arm_s:.0f}s "
            f"d_base={swap_diag['diff_vs_base']:.4f} d_prev={swap_diag['diff_vs_prev']:.4f})",
            flush=True,
        )

        t_gen0 = time.monotonic()
        outs = llm.generate(all_prompts, all_sp, use_tqdm=False)
        gen_s = time.monotonic() - t_gen0

        def _unpack(
            slice_outs: list[Any],
        ) -> tuple[list[list[str]], list[list[int]], list[list[str]]]:
            return (
                [[c.text for c in o.outputs] for o in slice_outs],
                [[len(c.token_ids) for c in o.outputs] for o in slice_outs],
                [[str(c.finish_reason) for c in o.outputs] for o in slice_outs],
            )

        h_txt, h_len, h_fr = _unpack(outs[:n_h])
        r_txt, r_len, r_fr = _unpack(outs[n_h : n_h + n_r])
        g_txt, g_len, g_fr = _unpack(outs[n_h + n_r :])

        tot_out_tok = float(
            sum(sum(xs) for xs in h_len)
            + sum(sum(xs) for xs in r_len)
            + sum(sum(xs) for xs in g_len)
        )
        arm_tps = tot_out_tok / max(gen_s, 1e-3)
        observed_tps.append(arm_tps)

        dh = b12l._split_diags_long(
            h_txt, h_len, h_fr, [x["gold"] for x in splits["holdout"]], True,
            b12.extract_boxed_answer, b12.normalize_math_answer,
        )
        dr = b12l._split_diags_long(
            r_txt, r_len, r_fr, [x["gold"] for x in splits["reserve"]], True,
            b12.extract_boxed_answer, b12.normalize_math_answer,
        )
        dg = b12l._split_diags_long(
            g_txt, g_len, g_fr, [x["gold"] for x in splits["gsm_eval"]], False,
            b12.extract_gsm8k_answer, None,
        )
        scored = {
            **meta,
            "math_max_tokens": MATH_MAX_TOKENS,
            "gsm_max_tokens": GSM_MAX_TOKENS,
            "max_model_len": MAX_MODEL_LEN,
            "max_prompt_tokens": max_prompt_tokens,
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
                "swap_s": float(swap_s),
                "vllm_gen_s": float(gen_s),
                "out_tokens": float(tot_out_tok),
                "tok_per_s": float(arm_tps),
                "gpu_name": gpu_name,
            },
            "swap_verification": swap_diag,
        }
        arm_cache = scores_dir / f"{name}.json"
        arm_cache.write_text(json.dumps(scored))
        da_vol.commit()
        results[name] = scored
        now_s = time.monotonic() - t0
        print(
            f"[single] DONE  {name:26s} H={100 * dh['mean']:.2f}% "
            f"(p4={100 * dh['pass_at_4']:.1f}% tok={dh['mean_tokens']:.0f} "
            f"tr={100 * dh['trunc_rate']:.1f}% rep={100 * dh['rep_loop_rate']:.1f}% "
            f"emp={100 * dh['empty_box_rate']:.1f}%) "
            f"R={100 * dr['mean']:.2f}% G={100 * dg['mean']:.2f}% "
            f"(tr={100 * dg['trunc_rate']:.1f}%) gen={gen_s:.1f}s ({arm_tps:.0f} tok/s) "
            f"cum=${now_s * ALL_IN_H100_USD_PER_S:.3f}",
            flush=True,
        )

    wall_s = time.monotonic() - t0
    usd_allin = wall_s * ALL_IN_H100_USD_PER_S
    usd_legacy = (wall_s / 3600.0) * H100_USD_PER_HR
    print(
        f"[single] COMPLETE gpu={gpu_name} wall={wall_s:.1f}s "
        f"est_allin_usd=${usd_allin:.3f} scored={len(results)} skipped={skipped}",
        flush=True,
    )
    return _json_clean(
        {
            "batch_tag": "single",
            "gpu_name": gpu_name,
            "wall_s": float(wall_s),
            "usd": float(usd_allin),
            "usd_h100_legacy_rate": float(usd_legacy),
            "budget_stopped": budget_stopped,
            "skipped": skipped,
            "results": results,
        }
    )


@app.local_entrypoint()
def main(mode: str = "full", budget_cap_usd: float = SINGLE_EVAL_CAP_USD) -> None:
    res_dir = LOCAL_B13_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    prep_path = res_dir / "eval_prep_b13.json"
    scores_path = res_dir / "eval_scores_raw_b13.json"
    cost_path = res_dir / "run_cost_b13.json"

    prep_usd = 0.0
    if mode in ("full", "prep_only"):
        print("[B13] Running prepare_b13_edits on 1x H100...", flush=True)
        prep = prepare_b13_edits.remote()
        prep_path.write_text(json.dumps(prep, indent=2))
        prep_usd = float(prep["prep_usd"])
        print(
            f"[B13] Prep done: ${prep_usd:.3f} ({prep['prep_wall_s']:.1f}s) "
            f"winner={prep['selected_config']['id']}",
            flush=True,
        )
        if mode == "prep_only":
            return
    elif prep_path.exists():
        prep_usd = float(json.loads(prep_path.read_text())["prep_usd"])

    if mode == "eval_single":
        print(
            f"[B13] Launching 1x persistent H100 eval container "
            f"(hard_eval_cap=${budget_cap_usd:.2f} at ${ALL_IN_H100_USD_PER_S}/s all-in)...",
            flush=True,
        )
        r = eval_all_b13_single.remote(budget_cap_usd=budget_cap_usd)
        all_scores: dict[str, Any] = {}
        if scores_path.exists():
            all_scores.update(json.loads(scores_path.read_text()))
        all_scores.update(r["results"])
        scores_path.write_text(json.dumps(all_scores, indent=2))

        eval_usd = float(r["usd"])
        total_usd = prep_usd + eval_usd
        cost = {
            "benchmark": "b13_loop_ablation",
            "mode": "eval_single",
            "gpu_name": r.get("gpu_name"),
            "prep_usd": prep_usd,
            "eval_usd": eval_usd,
            "total_usd": total_usd,
            "within_cap": bool(total_usd <= HARD_CAP_USD),
            "cap_usd": HARD_CAP_USD,
            "eval_budget_cap_usd": float(budget_cap_usd),
            "all_in_rate_usd_per_s": ALL_IN_H100_USD_PER_S,
            "batches": [
                {
                    "batch": r["batch_tag"],
                    "wall_s": r["wall_s"],
                    "usd": r["usd"],
                    "budget_stopped": r["budget_stopped"],
                    "skipped": r["skipped"],
                }
            ],
            "n_arms_scored": len(all_scores),
            "arms_scored": sorted(all_scores.keys()),
        }
        cost_path.write_text(json.dumps(cost, indent=2))
        print(
            f"[B13] SINGLE DONE: {len(all_scores)}/6 arms, prep=${prep_usd:.3f}, "
            f"eval=${eval_usd:.3f}, total=${total_usd:.3f} (within_cap={cost['within_cap']})",
            flush=True,
        )
        return

    if mode in ("full", "eval_only"):
        per_batch_cap = PER_BATCH_CAP_USD
        print(
            f"[B13] Launching {len(EVAL_BATCHES)} parallel H100 eval batches "
            f"(cap=${per_batch_cap:.2f}/batch, hard_cap=${HARD_CAP_USD:.2f})...",
            flush=True,
        )
        futures = [
            eval_batch_b13.spawn(arms, tag, per_batch_cap) for tag, arms in EVAL_BATCHES
        ]
        batch_results = [f.get() for f in futures]

        all_scores: dict[str, Any] = {}
        if scores_path.exists():
            all_scores.update(json.loads(scores_path.read_text()))
        for r in batch_results:
            all_scores.update(r["results"])
        scores_path.write_text(json.dumps(all_scores, indent=2))

        eval_usd = float(sum(float(r["usd"]) for r in batch_results))
        total_usd = prep_usd + eval_usd
        cost = {
            "benchmark": "b13_loop_ablation",
            "prep_usd": prep_usd,
            "eval_usd": eval_usd,
            "total_usd": total_usd,
            "within_cap": bool(total_usd <= HARD_CAP_USD),
            "cap_usd": HARD_CAP_USD,
            "per_batch_cap_usd": per_batch_cap,
            "batches": [
                {
                    "batch": r["batch_tag"],
                    "wall_s": r["wall_s"],
                    "usd": r["usd"],
                    "budget_stopped": r["budget_stopped"],
                    "skipped": r["skipped"],
                }
                for r in batch_results
            ],
            "n_arms_scored": len(all_scores),
            "arms_scored": sorted(all_scores.keys()),
        }
        cost_path.write_text(json.dumps(cost, indent=2))
        print(
            f"[B13] ALL DONE: {len(all_scores)}/6 arms, prep=${prep_usd:.3f}, "
            f"eval=${eval_usd:.3f}, total=${total_usd:.3f} (within_cap={cost['within_cap']})",
            flush=True,
        )
