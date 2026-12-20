"""Fast vLLM H100 evaluator for B10 CM-1 (exact merged bf16 deployment weights).

Reads eval_prep.json written by `modal_b10_cm1.py --mode prep_eval --seed <S>`,
merges W_618 + alpha * B @ A onto Qwen/Qwen3-8B-Base safetensors in ephemeral
/tmp, runs vLLM in an isolated subprocess per candidate (zero cache/state bleed),
caches PRE (W_618) across seeds, and writes summary.json + eval_scores_raw.json +
neo_requests.json to both `/da/b10_cm1_topology/seed_<S>/` and local results/.

Usage:
  MODAL_PROFILE=episte2001 modal run benchmarks/b10_cm1_topology/eval_vllm.py --mode cache_pre
  MODAL_PROFILE=episte2001 modal run benchmarks/b10_cm1_topology/eval_vllm.py --mode eval --seed 625
"""

from __future__ import annotations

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

HERE = Path(__file__).resolve().parent
app = modal.App("neo-b10-cm1-vllm-eval")

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.8.5,<0.12.0",
        "datasets>=2.20.0",
        "numpy>=1.26.0",
        "blake3>=0.4.0",
        "safetensors>=0.4.0",
    )
    .add_local_file(
        str(HERE / "cm_harness.py"),
        remote_path="/root/cm_harness.py",
    )
    .add_local_dir(
        str(HERE.parents[1] / "python" / "neo_worker")
        if len(HERE.parents) > 1
        else "/root/neo_worker",
        remote_path="/root/neo_worker",
    )
)

hf_vol = modal.Volume.from_name("neo-8b-hf-cache", create_if_missing=True)
da_vol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)

MODEL_ID = "Qwen/Qwen3-8B-Base"
H100_USD_PER_HR = 3.95
MATH_CONFIGS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
PRE_CACHE_PATH = "/da/b10_cm1_topology/w618_vllm_eval.json"


def extract_boxed_answer(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = ans.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.rstrip(".")
    return s if s else None


def extract_gsm8k_answer(text: str) -> str | None:
    m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def load_eval_splits() -> dict[str, list[dict[str, str]]]:
    """Matches modal_b10_cm1.load_domain_math_data holdout/reserve/gsm_eval bit-for-bit."""
    from datasets import load_dataset

    os.environ["HF_HOME"] = "/hf_cache"
    test_items: list[dict[str, str]] = []
    for cfg in MATH_CONFIGS:
        ds_te = load_dataset("EleutherAI/hendrycks_math", cfg, split="test")
        for row in ds_te:
            gold = normalize_math_answer(extract_boxed_answer(row["solution"]))
            if gold is not None:
                test_items.append(
                    {
                        "config": cfg,
                        "prompt": (
                            "Solve the following math problem step by step and put your "
                            "final answer inside \\boxed{}.\n\nProblem: "
                            + row["problem"].strip()
                            + "\n\nSolution:"
                        ),
                        "gold": gold,
                    }
                )
    rng_te = random.Random(619)
    rng_te.shuffle(test_items)
    holdout = test_items[:1000]
    reserve = test_items[1000:1319]

    ds_gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    gsm_eval: list[dict[str, str]] = []
    for row in list(ds_gsm_te)[:300]:
        gold = extract_gsm8k_answer(row["answer"])
        if gold is not None:
            gsm_eval.append(
                {
                    "prompt": (
                        "Solve the following grade school math problem step by step "
                        "and end with #### followed by the final number.\n\nQuestion: "
                        + row["question"].strip()
                        + "\n\nAnswer:"
                    ),
                    "gold": gold,
                }
            )
    return {"holdout": holdout, "reserve": reserve, "gsm_eval": gsm_eval}


def _resolve_hf_snapshot() -> Path:
    from huggingface_hub import snapshot_download

    os.environ["HF_HOME"] = "/hf_cache"
    try:
        p = snapshot_download(MODEL_ID, local_files_only=True)
    except Exception:
        p = snapshot_download(MODEL_ID)
        hf_vol.commit()
    return Path(p)


def _materialize_merged_dir(
    base_dir: Path,
    out_dir: Path,
    delta_618_path: str,
    lora_a_path: str | None,
    lora_b_path: str | None,
    alpha: float,
) -> float:
    """Copy/symlink base HF snapshot into out_dir, patching down_proj weights in bf16."""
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
    lora_a = (
        torch.load(lora_a_path, weights_only=True)
        if (lora_a_path and lora_b_path and alpha != 0.0)
        else None
    )
    lora_b = torch.load(lora_b_path, weights_only=True) if lora_a is not None else None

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
                if lora_a is not None and lora_b is not None:
                    dw = (lora_b[li].cuda().float() @ lora_a[li].cuda().float()) * float(alpha)
                    wf = wf + dw.cpu()
                tensors[tk] = wf.to(orig_dtype)
            save_file(tensors, str(dst), metadata=meta or {"format": "pt"})
            del tensors
        else:
            dst.symlink_to(item)
    return time.monotonic() - t0


_VLLM_SUBPROC_CODE = r"""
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
    return [[o.text for o in req.outputs] for req in outs]

t1 = time.monotonic()
holdout_txts = run_split(payload["holdout"], 256, 6190)
reserve_txts = run_split(payload["reserve"], 256, 6191)
gsm_txts = run_split(payload["gsm_eval"], 192, 6192)
t_gen = time.monotonic() - t1

Path(out_json).write_text(json.dumps({
    "holdout": holdout_txts,
    "reserve": reserve_txts,
    "gsm_eval": gsm_txts,
    "load_s": t_load,
    "gen_s": t_gen,
}))
"""


def _score_candidate_vllm(
    label: str,
    base_dir: Path,
    splits: dict[str, list[dict[str, str]]],
    prompts_json: Path,
    lora_a_path: str | None,
    lora_b_path: str | None,
    alpha: float,
) -> dict[str, Any]:
    cand_dir = Path("/tmp/b10_vllm_cand")
    out_json = Path("/tmp/b10_vllm_out.json")
    if out_json.exists():
        out_json.unlink()

    t_mat = _materialize_merged_dir(
        base_dir,
        cand_dir,
        "/da/epoch8b/delta_618_mean.npy",
        lora_a_path,
        lora_b_path,
        alpha,
    )
    t_sub = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", _VLLM_SUBPROC_CODE, str(cand_dir), str(prompts_json), str(out_json)],
        capture_output=True,
        text=True,
    )
    sub_s = time.monotonic() - t_sub
    if proc.returncode != 0:
        raise RuntimeError(
            f"vLLM subprocess failed for {label} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    raw = json.loads(out_json.read_text())
    shutil.rmtree(cand_dir, ignore_errors=True)

    mh = []
    for item, grp in zip(splits["holdout"], raw["holdout"]):
        hits = sum(
            1.0 if (normalize_math_answer(extract_boxed_answer(t)) == item["gold"]) else 0.0
            for t in grp
        )
        mh.append(hits / 4.0)
    mr = []
    for item, grp in zip(splits["reserve"], raw["reserve"]):
        hits = sum(
            1.0 if (normalize_math_answer(extract_boxed_answer(t)) == item["gold"]) else 0.0
            for t in grp
        )
        mr.append(hits / 4.0)
    gs = []
    for item, grp in zip(splits["gsm_eval"], raw["gsm_eval"]):
        hits = sum(1.0 if (extract_gsm8k_answer(t) == item["gold"]) else 0.0 for t in grp)
        gs.append(hits / 4.0)

    print(
        f"[vllm] {label:12s} alpha={alpha:.4f} MATH={100 * sum(mh) / len(mh):.2f}% "
        f"RES={100 * sum(mr) / len(mr):.2f}% GSM={100 * sum(gs) / len(gs):.2f}% "
        f"mat={t_mat:.1f}s load={raw['load_s']:.1f}s gen={raw['gen_s']:.1f}s sub={sub_s:.1f}s",
        flush=True,
    )
    return {
        "label": label,
        "alpha": float(alpha),
        "math_holdout_mean": float(sum(mh) / len(mh)),
        "math_reserve_mean": float(sum(mr) / len(mr)),
        "gsm8k_mean": float(sum(gs) / len(gs)),
        "math_holdout_scores": mh,
        "math_reserve_scores": mr,
        "gsm8k_scores": gs,
        "timing_s": {
            "materialize_s": t_mat,
            "vllm_load_s": raw["load_s"],
            "vllm_gen_s": raw["gen_s"],
            "subprocess_s": sub_s,
        },
    }


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=1200,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def cache_pre_vllm() -> dict[str, Any]:
    """Evaluate and cache W_618 baseline (PRE) once across all seeds."""
    t0 = time.monotonic()
    da_vol.reload()
    splits = load_eval_splits()
    base_dir = _resolve_hf_snapshot()
    prompts_json = Path("/tmp/b10_prompts.json")
    prompts_json.write_text(json.dumps({k: [x["prompt"] for x in v] for k, v in splits.items()}))
    res = _score_candidate_vllm("PRE", base_dir, splits, prompts_json, None, None, 0.0)
    res["engine"] = "vllm"
    res["wall_s"] = time.monotonic() - t0
    res["usd"] = (res["wall_s"] / 3600.0) * H100_USD_PER_HR
    Path(PRE_CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(PRE_CACHE_PATH).write_text(json.dumps(res))
    da_vol.commit()
    return {k: v for k, v in res.items() if not k.endswith("_scores")}


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=3600,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def eval_seed_vllm(seed: int) -> dict[str, Any]:
    """Score raw + iso-KL candidates for one seed via vLLM and emit summary + neo_requests."""
    import cm_harness as h
    import numpy as np

    t0 = time.monotonic()
    da_vol.reload()
    da_dir = f"/da/b10_cm1_topology/seed_{seed}"
    prep = json.loads(Path(f"{da_dir}/eval_prep.json").read_text())
    splits = load_eval_splits()
    base_dir = _resolve_hf_snapshot()
    prompts_json = Path("/tmp/b10_prompts.json")
    prompts_json.write_text(json.dumps({k: [x["prompt"] for x in v] for k, v in splits.items()}))
    lora_a_path = f"{da_dir}/shared_lora_a.pt"

    evals: dict[str, dict[str, Any]] = {}
    pre_cache = Path(PRE_CACHE_PATH)
    if pre_cache.exists():
        pre_res = json.loads(pre_cache.read_text())
        print(
            f"[vllm] PRE (cached) MATH={100 * pre_res['math_holdout_mean']:.2f}% "
            f"RES={100 * pre_res['math_reserve_mean']:.2f}% GSM={100 * pre_res['gsm8k_mean']:.2f}%",
            flush=True,
        )
    else:
        pre_res = _score_candidate_vllm("PRE", base_dir, splits, prompts_json, None, None, 0.0)
        pre_res["engine"] = "vllm"
        pre_cache.write_text(json.dumps(pre_res))
        da_vol.commit()

    pre_meta = prep["candidates"]["PRE"]
    evals["PRE"] = {
        **pre_res,
        "step_kl": pre_meta["step_kl"],
        "cum_kl_vs_w0": pre_meta["cum_kl_vs_w0"],
        "safety": pre_meta["safety"],
        "wiregate_cosine": pre_meta["wiregate_cosine"],
    }

    for raw_lbl in ("S_raw", "P_avg_raw", "P_ns_raw"):
        cm = prep["candidates"][raw_lbl]
        sc = _score_candidate_vllm(
            raw_lbl, base_dir, splits, prompts_json, lora_a_path, f"{da_dir}/{cm['b_file']}", 1.0
        )
        evals[raw_lbl] = {
            **sc,
            "step_kl": cm["step_kl"],
            "cum_kl_vs_w0": cm["cum_kl_vs_w0"],
            "safety": cm["safety"],
            "wiregate_cosine": cm["wiregate_cosine"],
        }

    for iso_lbl, raw_lbl in (
        ("S_isoKL", "S_raw"),
        ("P_avg_isoKL", "P_avg_raw"),
        ("P_ns_isoKL", "P_ns_raw"),
    ):
        cm = prep["candidates"][iso_lbl]
        alpha = float(cm["alpha"])
        if abs(alpha - 1.0) < 0.03:
            sc = dict(evals[raw_lbl])
            sc["label"] = iso_lbl
            sc["alpha"] = alpha
            sc["reused_from"] = raw_lbl
        else:
            sc = _score_candidate_vllm(
                iso_lbl,
                base_dir,
                splits,
                prompts_json,
                lora_a_path,
                f"{da_dir}/{cm['b_file']}",
                alpha,
            )
        evals[iso_lbl] = {
            **sc,
            "step_kl": cm["step_kl"],
            "cum_kl_vs_w0": cm["cum_kl_vs_w0"],
            "safety": cm["safety"],
            "wiregate_cosine": cm["wiregate_cosine"],
        }

    def _pair(a_lbl: str, b_lbl: str) -> dict[str, Any]:
        return {
            "math_holdout": h.multi_link_paired_effect(
                evals[a_lbl]["math_holdout_scores"], evals[b_lbl]["math_holdout_scores"], seed=seed
            ),
            "math_reserve": h.multi_link_paired_effect(
                evals[a_lbl]["math_reserve_scores"], evals[b_lbl]["math_reserve_scores"], seed=seed
            ),
            "gsm8k": h.multi_link_paired_effect(
                evals[a_lbl]["gsm8k_scores"], evals[b_lbl]["gsm8k_scores"], seed=seed
            ),
            "eb_mdl_lcb_holdout": h.eb_mdl_lcb(
                [
                    b - a
                    for a, b in zip(
                        evals[a_lbl]["math_holdout_scores"], evals[b_lbl]["math_holdout_scores"]
                    )
                ]
            ),
        }

    comparisons = {
        "P_ns_isoKL_vs_S_isoKL": _pair("S_isoKL", "P_ns_isoKL"),
        "P_avg_isoKL_vs_S_isoKL": _pair("S_isoKL", "P_avg_isoKL"),
        "P_ns_isoKL_vs_P_avg_isoKL": _pair("P_avg_isoKL", "P_ns_isoKL"),
        "P_ns_raw_vs_S_raw": _pair("S_raw", "P_ns_raw"),
        "P_ns_raw_vs_P_avg_raw": _pair("P_avg_raw", "P_ns_raw"),
        "P_ns_isoKL_vs_PRE": _pair("PRE", "P_ns_isoKL"),
        "S_isoKL_vs_PRE": _pair("PRE", "S_isoKL"),
        "P_avg_isoKL_vs_PRE": _pair("PRE", "P_avg_isoKL"),
    }

    q_64x8 = np.array(prep["q_64x8"], dtype=np.float64)
    honest_slices = prep["honest_slices"]
    pre_h = evals["PRE"]["math_holdout_scores"]
    pre_g = evals["PRE"]["gsm8k_scores"]
    neo_requests = {}
    lbl_order = list(evals.keys())
    for arm_lbl in ("P_ns_isoKL", "P_avg_isoKL", "S_isoKL", "P_ns_raw", "S_raw"):
        cand_h = evals[arm_lbl]["math_holdout_scores"]
        cand_g = evals[arm_lbl]["gsm8k_scores"]
        neo_requests[arm_lbl] = h.build_neo_epoch_request(
            epoch_id=seed * 10 + lbl_order.index(arm_lbl),
            q_64x8=q_64x8.reshape(-1).tolist(),
            honest_slices=honest_slices if arm_lbl.startswith("P_") else [honest_slices[0]],
            paired_holdout_diffs=[c - p for c, p in zip(cand_h, pre_h)],
            core_fallback_diffs=[c - p for c, p in zip(cand_g, pre_g)],
            paired_pre_scores=pre_h,
            core_pre_scores=pre_g,
            step_kl=evals[arm_lbl]["step_kl"],
            safety_retention=evals[arm_lbl]["safety"],
            wiregate_drift=evals[arm_lbl]["wiregate_cosine"],
            include_byzantine=True,
        )

    vllm_wall_s = time.monotonic() - t0
    vllm_usd = (vllm_wall_s / 3600.0) * H100_USD_PER_HR
    wc = dict(prep["wall_and_cost"])
    wc["vllm_eval_wall_s"] = vllm_wall_s
    wc["vllm_eval_usd"] = vllm_usd
    wc["seed_total_usd"] = wc["S_usd"] + wc["P_usd"] + wc["prep_usd"] + vllm_usd

    summary = {
        "seed": seed,
        "eval_engine": "vllm",
        "config_invariant_sha256": prep["config_invariant_sha256"],
        "q_621_sha256": prep["q_621_sha256"],
        "lora_a_sha256": prep["lora_a_sha256"],
        "ozaki_cert_digests": prep["ozaki_cert_digests"],
        "kl_calib_raw": prep["kl_calib_raw"],
        "s_ckpt_calib_kls": prep["s_ckpt_calib_kls"],
        "kl_target_calib": prep["kl_target_calib"],
        "low_kl_regime": prep["low_kl_regime"],
        "alphas": prep["alphas"],
        "iso_calib_kls": prep["iso_calib_kls"],
        "merge_wall_s": prep["merge_wall_s"],
        "mean_ns_cos_vs_avg": prep["mean_ns_cos_vs_avg"],
        "mean_worker_pairwise_cos": prep["mean_worker_pairwise_cos"],
        "max_ns_leak_sq_post_proj": prep["max_ns_leak_sq_post_proj"],
        "flops": prep["flops"],
        "wall_and_cost": wc,
        "workers_meta": prep["workers_meta"],
        "evals": {
            k: {ek: ev for ek, ev in v.items() if not ek.endswith("_scores")}
            for k, v in evals.items()
        },
        "comparisons": comparisons,
    }
    Path(f"{da_dir}/summary.json").write_text(json.dumps(summary, indent=2))
    Path(f"{da_dir}/eval_scores_raw.json").write_text(json.dumps(evals))
    Path(f"{da_dir}/neo_requests.json").write_text(json.dumps(neo_requests))
    da_vol.commit()
    return json.loads(
        json.dumps(
            {"summary": summary, "neo_requests": neo_requests},
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    )


@app.local_entrypoint()
def main(mode: str = "cache_pre", seed: int = 625):
    if mode == "cache_pre":
        res = cache_pre_vllm.remote()
        p = HERE / "results" / "w618_vllm_eval.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return

    if mode == "eval":
        res = eval_seed_vllm.remote(seed=seed)
        out_dir = HERE / "results" / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(res["summary"], indent=2))
        (out_dir / "neo_requests.json").write_text(json.dumps(res["neo_requests"]))
        print(json.dumps(res["summary"], indent=2))
        return

    raise SystemExit(f"Unknown mode: {mode}")
