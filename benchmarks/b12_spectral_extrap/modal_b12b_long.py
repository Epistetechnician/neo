"""B12b-Long on Modal (`episte2001`): zero-retraining `max_tokens=1024/512` truncation eval.

Re-scores 12 cached B10/B12a/B12b arms on identical prompts (`holdout n=1000`, `reserve n=319`,
`gsm_eval n=300`, `n=4`, `temp=0.7`, `top_p=0.95`) with `max_tokens=1024` (MATH) and `512` (GSM8K),
`max_model_len=2048`, and no GPU prep step. Enforces a strict `$4.00` total hard cap (`$1.98`/batch
launch guard) and commits each scored arm immediately to `/da/b12b_long/scores/`.

Usage:
  MODAL_PROFILE=episte2001 modal run benchmarks/b12_spectral_extrap/modal_b12b_long.py
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "neo-b12b-long"
app = modal.App(APP_NAME)

HERE = Path(__file__).resolve().parent

prep_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy>=1.26.0",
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
    REPO_ROOT = HERE.parents[1]
    vllm_image = (
        vllm_image.add_local_file(str(HERE / "modal_b12_extrap.py"), "/root/modal_b12_extrap.py")
        .add_local_file(str(B10_DIR / "cm_harness.py"), "/root/cm_harness.py")
        .add_local_dir(str(REPO_ROOT / "python" / "neo_worker"), "/root/neo_worker")
    )

hf_vol = modal.Volume.from_name("neo-8b-hf-cache", create_if_missing=True)
da_vol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)

MODEL_ID = "Qwen/Qwen3-8B-Base"
H100_USD_PER_HR = 3.95
B12B_LONG_BUDGET_CAP_USD = 4.00
PER_BATCH_CAP_USD = 1.98
PER_ARM_TIMEOUT_S = 720
MAX_MODEL_LEN = 2048
MATH_MAX_TOKENS = 1024
GSM_MAX_TOKENS = 512

EXPECTED_Q_SHA = "76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292"
EXPECTED_A_SHA = "97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c"

B10_DA = "/da/b10_cm1_topology"
B12A_DA = "/da/b12_spectral_extrap"
B12B_DA = "/da/b12b_scaling"
B12B_LONG_DA = "/da/b12b_long"

# Priority-ordered and balanced across expected generation length (B12b trunc rates).
BATCH_0 = [
    "PRE",
    "s625_S_raw",
    "s625_S_50_r1_kl12",
    "s625_S_r1_kl12",
    "s626_S_kl25",
    "s626_P_r1_kl08",
]
BATCH_1 = [
    "s626_S_raw",
    "P8_50_r1_kl08",
    "s626_S_50_r1_kl12",
    "s626_S_r1_kl12",
    "s625_S_kl25",
    "s626_P_r1_kl12",
]

# Conservative launch-guard duration estimates (seconds) before starting each arm.
_EST_ARM_S = {
    "PRE": 220.0,
    "s625_S_raw": 220.0,
    "s626_S_raw": 220.0,
    "s625_S_50_r1_kl12": 240.0,
    "P8_50_r1_kl08": 260.0,
    "s625_S_r1_kl12": 280.0,
    "s626_S_r1_kl12": 300.0,
    "s625_S_kl25": 320.0,
    "s626_S_50_r1_kl12": 360.0,
    "s626_S_kl25": 420.0,
    "s626_P_r1_kl08": 440.0,
    "s626_P_r1_kl12": 460.0,
}

_VLLM_SUBPROC_LONG_CODE = r"""
import json, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams

model_dir, prompts_json, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
max_model_len = int(sys.argv[4])
math_max_tok = int(sys.argv[5])
gsm_max_tok = int(sys.argv[6])
payload = json.loads(Path(prompts_json).read_text())

t0 = time.monotonic()
llm = LLM(
    model=model_dir,
    dtype="bfloat16",
    max_model_len=max_model_len,
    gpu_memory_utilization=0.90,
    enforce_eager=False,
    seed=6190,
    trust_remote_code=True,
)
t_load = time.monotonic() - t0

tok = llm.get_tokenizer()
max_p = {}
for k, cap in (("holdout", math_max_tok), ("reserve", math_max_tok), ("gsm_eval", gsm_max_tok)):
    lens = [len(tok.encode(p, add_special_tokens=True)) for p in payload[k]]
    mx = max(lens) if lens else 0
    max_p[k] = mx
    if mx + cap > max_model_len:
        raise RuntimeError(
            f"Prompt len {mx} + max_tokens {cap} > max_model_len {max_model_len} on {k}"
        )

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
h_txt, h_len, h_fr = run_split(payload["holdout"], math_max_tok, 6190)
r_txt, r_len, r_fr = run_split(payload["reserve"], math_max_tok, 6191)
g_txt, g_len, g_fr = run_split(payload["gsm_eval"], gsm_max_tok, 6192)
t_gen = time.monotonic() - t1

Path(out_json).write_text(json.dumps({
    "holdout": h_txt, "holdout_lens": h_len, "holdout_fr": h_fr,
    "reserve": r_txt, "reserve_lens": r_len, "reserve_fr": r_fr,
    "gsm_eval": g_txt, "gsm_lens": g_len, "gsm_fr": g_fr,
    "max_prompt_tokens": max_p,
    "load_s": t_load,
    "gen_s": t_gen,
}))
"""


def _is_rep_loop(text: str) -> bool:
    if len(text) >= 160:
        tail = text[-600:]
        for win in (40,):
            seen: dict[str, int] = {}
            for i in range(0, max(0, len(tail) - win + 1), 10):
                sub = tail[i : i + win]
                if not sub.strip():
                    continue
                cnt = seen.get(sub, 0) + 1
                if cnt >= 3:
                    return True
                seen[sub] = cnt
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 4:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 4:
                return True
    return False


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _split_diags_long(
    txts, lens, frs, golds, is_math: bool, extractor, normalizer=None
) -> dict[str, Any]:
    scores = []
    pass4 = []
    all_lens: list[int] = []
    empty = 0
    total = 0
    trunc = 0
    rep_loops = 0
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
            iln = int(ln)
            all_lens.append(iln)
            tok_sum += iln
            if fr == "length":
                trunc += 1
                if _is_rep_loop(t):
                    rep_loops += 1
            total += 1
        scores.append(sum(hits) / 4.0)
        pass4.append(1.0 if max(hits) > 0.0 else 0.0)
    all_lens.sort()
    return {
        "scores": scores,
        "mean": float(sum(scores) / len(scores)),
        "pass_at_4": float(sum(pass4) / len(pass4)),
        "mean_tokens": float(tok_sum / max(1, total)),
        "p50_tokens": _percentile(all_lens, 0.50),
        "p90_tokens": _percentile(all_lens, 0.90),
        "trunc_rate": float(trunc / max(1, total)),
        "rep_loop_rate": float(rep_loops / max(1, total)),
        ("empty_box_rate" if is_math else "missing_hash_rate"): float(empty / max(1, total)),
    }


def _materialize_pre_dir(base_dir: Path, out_dir: Path, delta_618_path: str) -> float:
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
                tensors[tk] = wf.to(orig_dtype)
            save_file(tensors, str(dst), metadata=meta or {"format": "pt"})
            del tensors
        else:
            dst.symlink_to(item)
    return time.monotonic() - t0


def _build_arm_catalog() -> dict[str, Any]:
    prep_625 = json.loads(Path(f"{B10_DA}/seed_625/eval_prep.json").read_text())
    prep_626 = json.loads(Path(f"{B10_DA}/seed_626/eval_prep.json").read_text())
    prep_12a = json.loads(Path(f"{B12A_DA}/eval_prep_b12a.json").read_text())
    prep_12b = json.loads(Path(f"{B12B_DA}/eval_prep_b12b.json").read_text())

    q_sha = prep_12b["q_621_sha256"]
    a_sha = prep_12b["lora_a_sha256"]
    assert q_sha == EXPECTED_Q_SHA, f"Q_621 sha mismatch: {q_sha}"
    assert a_sha == EXPECTED_A_SHA, f"lora_a sha mismatch: {a_sha}"
    assert prep_12a["q_621_sha256"] == EXPECTED_Q_SHA
    assert prep_12a["lora_a_sha256"] == EXPECTED_A_SHA

    arms: dict[str, dict[str, Any]] = {}
    pre_c = prep_625["candidates"]["PRE"]
    arms["PRE"] = {
        "name": "PRE",
        "source": "b10",
        "b_path": None,
        "alpha": 0.0,
        "flop_frac": 0.0,
        "iso_calib_kl": 0.0,
        "raw_calib_kl": 0.0,
        "step_kl": float(pre_c["step_kl"]),
        "cum_kl_vs_w0": float(pre_c["cum_kl_vs_w0"]),
        "safety": float(pre_c["safety"]),
        "wiregate_cosine": float(pre_c["wiregate_cosine"]),
        "eff_norm_f": 0.0,
        "max_ns_leak_sq": 0.0,
        "max_ns_leak_sq_disk_bf16": 0.0,
    }
    for sd, p10 in (("625", prep_625), ("626", prep_626)):
        c = p10["candidates"]["S_raw"]
        raw_kl = float(p10["kl_calib_raw"]["S_raw"])
        arms[f"s{sd}_S_raw"] = {
            "name": f"s{sd}_S_raw",
            "source": "b10",
            "b_path": f"{B10_DA}/seed_{sd}/S_lora_b.pt",
            "alpha": float(c["alpha"]),
            "flop_frac": 1.0,
            "iso_calib_kl": raw_kl,
            "raw_calib_kl": raw_kl,
            "step_kl": float(c["step_kl"]),
            "cum_kl_vs_w0": float(c["cum_kl_vs_w0"]),
            "safety": float(c["safety"]),
            "wiregate_cosine": float(c["wiregate_cosine"]),
            "eff_norm_f": None,
            "max_ns_leak_sq": float(p10.get("max_ns_leak_sq_post_proj", 0.0)),
            "max_ns_leak_sq_disk_bf16": None,
        }
    for k in ("s625_S_r1_kl12", "s626_S_r1_kl12", "s626_P_r1_kl12"):
        arms[k] = {**prep_12a["arms"][k], "source": "b12a", "flop_frac": 1.0}
    for k in (
        "s625_S_kl25",
        "s626_S_kl25",
        "s625_S_50_r1_kl12",
        "s626_S_50_r1_kl12",
        "s626_P_r1_kl08",
        "P8_50_r1_kl08",
    ):
        arms[k] = {**prep_12b["arms"][k], "source": "b12b"}

    for name, meta in arms.items():
        if meta["b_path"] is not None:
            assert Path(meta["b_path"]).exists(), (
                f"Missing cached tensor for {name}: {meta['b_path']}"
            )

    return {
        "benchmark": "b12b_long",
        "q_621_sha256": q_sha,
        "lora_a_sha256": a_sha,
        "max_model_len": MAX_MODEL_LEN,
        "math_max_tokens": MATH_MAX_TOKENS,
        "gsm_max_tokens": GSM_MAX_TOKENS,
        "cap_usd": B12B_LONG_BUDGET_CAP_USD,
        "per_batch_cap_usd": PER_BATCH_CAP_USD,
        "arms": arms,
    }


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=2400,
    volumes={"/hf_cache": hf_vol, "/da": da_vol},
)
def score_batch_vllm_long(batch_name: str, arm_names: list[str]) -> dict[str, Any]:
    """Score cached arms at max_tokens=1024/512 with strict per-batch budget guard."""
    import modal_b12_extrap as b12a

    t0 = time.monotonic()
    max_batch_s = (PER_BATCH_CAP_USD / H100_USD_PER_HR) * 3600.0
    da_vol.reload()
    catalog = _build_arm_catalog()
    Path(f"{B12B_LONG_DA}/scores").mkdir(parents=True, exist_ok=True)
    if batch_name == "b0":
        Path(f"{B12B_LONG_DA}/eval_prep_b12b_long.json").write_text(json.dumps(catalog, indent=2))
        da_vol.commit()

    splits_all = b12a.load_calib_and_eval_prompts()
    splits = {k: splits_all[k] for k in ("holdout", "reserve", "gsm_eval")}
    base_dir = b12a._resolve_hf_snapshot()
    prompts_json = Path("/tmp/b12b_long_prompts.json")
    prompts_json.write_text(json.dumps({k: [x["prompt"] for x in v] for k, v in splits.items()}))
    lora_a_path = f"{B10_DA}/seed_625/shared_lora_a.pt"

    scored: dict[str, Any] = {}
    skipped: list[str] = []
    budget_stopped = False

    for arm in arm_names:
        out_path = Path(f"{B12B_LONG_DA}/scores/{arm}.json")
        if out_path.exists():
            res = json.loads(out_path.read_text())
            print(
                f"[{batch_name}] {arm:18s} (cached) H={100 * res['math_holdout_mean']:.2f}% "
                f"R={100 * res['math_reserve_mean']:.2f}% G={100 * res['gsm8k_mean']:.2f}%",
                flush=True,
            )
            scored[arm] = {k: v for k, v in res.items() if not k.endswith("_scores")}
            continue

        elapsed_s = time.monotonic() - t0
        est_s = _EST_ARM_S.get(arm, 360.0)
        if elapsed_s + est_s > max_batch_s:
            budget_stopped = True
            skipped.append(arm)
            print(
                f"[{batch_name}] BUDGET GUARD: skipping {arm} "
                f"(elapsed={elapsed_s:.1f}s + est={est_s:.1f}s > cap={max_batch_s:.1f}s)",
                flush=True,
            )
            continue

        meta = catalog["arms"][arm]
        cand_dir = Path("/tmp/b12b_long_vllm_cand")
        tmp_out = Path("/tmp/b12b_long_vllm_out.json")
        if tmp_out.exists():
            tmp_out.unlink()

        print(
            f"[{batch_name}] {arm:18s} materializing "
            f"(src={meta['source']}, alpha={meta['alpha']:.3f}, "
            f"elapsed={elapsed_s:.1f}s/{max_batch_s:.1f}s)...",
            flush=True,
        )
        if meta["b_path"] is None:
            t_mat = _materialize_pre_dir(base_dir, cand_dir, "/da/epoch8b/delta_618_mean.npy")
        else:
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
                _VLLM_SUBPROC_LONG_CODE,
                str(cand_dir),
                str(prompts_json),
                str(tmp_out),
                str(MAX_MODEL_LEN),
                str(MATH_MAX_TOKENS),
                str(GSM_MAX_TOKENS),
            ],
            timeout=PER_ARM_TIMEOUT_S,
            text=True,
        )
        sub_s = time.monotonic() - t_sub
        if proc.returncode != 0:
            raise RuntimeError(f"vLLM failed for {arm} (rc={proc.returncode})")
        raw = json.loads(tmp_out.read_text())
        shutil.rmtree(cand_dir, ignore_errors=True)

        dh = _split_diags_long(
            raw["holdout"], raw["holdout_lens"], raw["holdout_fr"],
            [x["gold"] for x in splits["holdout"]], True,
            b12a.extract_boxed_answer, b12a.normalize_math_answer,
        )
        dr = _split_diags_long(
            raw["reserve"], raw["reserve_lens"], raw["reserve_fr"],
            [x["gold"] for x in splits["reserve"]], True,
            b12a.extract_boxed_answer, b12a.normalize_math_answer,
        )
        dg = _split_diags_long(
            raw["gsm_eval"], raw["gsm_lens"], raw["gsm_fr"],
            [x["gold"] for x in splits["gsm_eval"]], False,
            b12a.extract_gsm8k_answer, None,
        )
        res = {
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
                "materialize_s": t_mat,
                "vllm_load_s": raw["load_s"],
                "vllm_gen_s": raw["gen_s"],
                "subprocess_s": sub_s,
            },
        }
        out_path.write_text(json.dumps(res))
        da_vol.commit()
        print(
            f"[{batch_name}] {arm:18s} alpha={meta['alpha']:.3f} "
            f"H={100 * dh['mean']:.2f}% (p4={100 * dh['pass_at_4']:.1f}% "
            f"tok={dh['mean_tokens']:.0f} p90={dh['p90_tokens']:.0f} "
            f"tr={100 * dh['trunc_rate']:.1f}% rep={100 * dh['rep_loop_rate']:.1f}%) "
            f"R={100 * dr['mean']:.2f}% G={100 * dg['mean']:.2f}% "
            f"(tok={dg['mean_tokens']:.0f} tr={100 * dg['trunc_rate']:.1f}%) "
            f"mat={t_mat:.1f}s load={raw['load_s']:.1f}s gen={raw['gen_s']:.1f}s",
            flush=True,
        )
        scored[arm] = {k: v for k, v in res.items() if not k.endswith("_scores")}

    wall_s = time.monotonic() - t0
    usd = (wall_s / 3600.0) * H100_USD_PER_HR
    return b12a._json_clean({
        "batch": batch_name,
        "wall_s": wall_s,
        "usd": usd,
        "budget_stopped": budget_stopped,
        "skipped": skipped,
        "scored": scored,
    })


@app.function(image=prep_image, volumes={"/da": da_vol})
def fetch_b12b_long_artifacts() -> dict[str, Any]:
    da_vol.reload()
    prep_path = Path(f"{B12B_LONG_DA}/eval_prep_b12b_long.json")
    prep = json.loads(prep_path.read_text()) if prep_path.exists() else {}
    scores = {}
    scores_dir = Path(f"{B12B_LONG_DA}/scores")
    if scores_dir.exists():
        for p in sorted(scores_dir.glob("*.json")):
            scores[p.stem] = json.loads(p.read_text())
    return {"prep": prep, "scores": scores}


@app.local_entrypoint()
def main(mode: str = "eval_only"):
    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if mode == "fetch_only":
        art = fetch_b12b_long_artifacts.remote()
        (res_dir / "eval_prep_b12b_long.json").write_text(json.dumps(art["prep"], indent=2))
        (res_dir / "eval_scores_raw_b12b_long.json").write_text(json.dumps(art["scores"]))
        print(f"Fetched {len(art['scores'])} B12b-Long arms")
        return

    if mode == "complete_missing":
        h0 = score_batch_vllm_long.spawn("b2", ["s626_P_r1_kl08"])
        h1 = score_batch_vllm_long.spawn("b3", ["s626_P_r1_kl12"])
        r0 = h0.get()
        r1 = h1.get()
        art = fetch_b12b_long_artifacts.remote()
        if art["prep"]:
            (res_dir / "eval_prep_b12b_long.json").write_text(json.dumps(art["prep"], indent=2))
        (res_dir / "eval_scores_raw_b12b_long.json").write_text(json.dumps(art["scores"]))
        cost_path = res_dir / "run_cost_b12b_long.json"
        prev = (
            json.loads(cost_path.read_text())
            if cost_path.exists()
            else {"batches": [], "prep_usd": 0.0}
        )
        batches = list(prev.get("batches", [])) + [
            {
                "batch": r["batch"],
                "wall_s": r["wall_s"],
                "usd": r["usd"],
                "budget_stopped": r["budget_stopped"],
                "skipped": r["skipped"],
            }
            for r in (r0, r1)
        ]
        eval_usd = float(sum(b["usd"] for b in batches))
        cost = {
            "prep_usd": float(prev.get("prep_usd", 0.0)),
            "eval_usd": eval_usd,
            "total_usd": float(prev.get("prep_usd", 0.0)) + eval_usd,
            "within_cap": bool(eval_usd <= B12B_LONG_BUDGET_CAP_USD),
            "cap_usd": B12B_LONG_BUDGET_CAP_USD,
            "per_batch_cap_usd": PER_BATCH_CAP_USD,
            "batches": batches,
            "n_arms_scored": len(art["scores"]),
            "arms_scored": sorted(art["scores"].keys()),
        }
        cost_path.write_text(json.dumps(cost, indent=2))
        print(
            f"B12b-Long completion done: +${float(r0['usd']) + float(r1['usd']):.4f}, "
            f"total=${eval_usd:.4f} (n={len(art['scores'])}/12)"
        )
        if r0["skipped"] or r1["skipped"]:
            print("SKIPPED by budget guard:", r0["skipped"] + r1["skipped"])
        return

    h0 = score_batch_vllm_long.spawn("b0", BATCH_0)
    h1 = score_batch_vllm_long.spawn("b1", BATCH_1)
    r0 = h0.get()
    r1 = h1.get()
    art = fetch_b12b_long_artifacts.remote()
    (res_dir / "eval_prep_b12b_long.json").write_text(json.dumps(art["prep"], indent=2))
    (res_dir / "eval_scores_raw_b12b_long.json").write_text(json.dumps(art["scores"]))
    eval_usd = float(r0["usd"]) + float(r1["usd"])
    cost = {
        "prep_usd": 0.0,
        "eval_usd": eval_usd,
        "total_usd": eval_usd,
        "within_cap": bool(eval_usd <= B12B_LONG_BUDGET_CAP_USD),
        "cap_usd": B12B_LONG_BUDGET_CAP_USD,
        "per_batch_cap_usd": PER_BATCH_CAP_USD,
        "batches": [
            {
                "batch": r0["batch"],
                "wall_s": r0["wall_s"],
                "usd": r0["usd"],
                "budget_stopped": r0["budget_stopped"],
                "skipped": r0["skipped"],
            },
            {
                "batch": r1["batch"],
                "wall_s": r1["wall_s"],
                "usd": r1["usd"],
                "budget_stopped": r1["budget_stopped"],
                "skipped": r1["skipped"],
            },
        ],
        "n_arms_scored": len(art["scores"]),
        "arms_scored": sorted(art["scores"].keys()),
    }
    (res_dir / "run_cost_b12b_long.json").write_text(json.dumps(cost, indent=2))
    print(
        f"B12b-Long done: ${eval_usd:.4f} (cap ${B12B_LONG_BUDGET_CAP_USD:.2f}, "
        f"within_cap={cost['within_cap']}, n={len(art['scores'])}/12)"
    )
    if r0["skipped"] or r1["skipped"]:
        print("SKIPPED by budget guard:", r0["skipped"] + r1["skipped"])
