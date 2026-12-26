"""B14 H-RepFree Matched-FLOP Parallel Pilot (P_repfree_kl vs P_repfree_avg vs S_repfree).

Tests the core PREREGISTRATION_H_REPFREE.md parallel hypothesis at EXACT 1.00x rollout parity
on fresh Qwen/Qwen3-8B-Base (seed 627, zero W_618/Q_621 cached weights):
  - PRE:           unedited Qwen/Qwen3-8B-Base
  - S_repfree:     32 sequential GRPO steps x G=4 = 128 rollouts (8-gram loop barrier + H>=0.15)
  - P_repfree_avg: 4 parallel LoRA workers (8 steps each x G=4 = 128 total rollouts on disjoint
                   shards of the SAME 32 prompts), naive parameter mean merge
  - P_repfree_kl:  SAME 4 trained workers merged via output-space symmetric logit-KL consensus
                   distillation on 32 DISJOINT calibration prompts (zero extra RLVR rollouts!)

Eval horizon from step 0: MATH n=128 @ 1024 tok, GSM8K n=128 @ 512 tok.
Explicit scope: fresh-base pilot (no W_618/Q_621, no Rust neo_verify bundle, 1 seed).
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B-Base"
MATH_CONFIGS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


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


def is_rep_loop_8gram(text: str, truncated: bool = False) -> bool:
    words = text.split()
    if len(words) < 24:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - 7):
        ng = tuple(words[i : i + 8])
        c = seen.get(ng, 0) + 1
        seen[ng] = c
        if c >= 3:
            return True
    if truncated and len(words) >= 40:
        tail = words[-40:]
        for p in range(4, 21):
            if tail[-p:] == tail[-2 * p : -p]:
                return True
    return False


def _mcnemar_exact(a: list[int], b: list[int]) -> dict[str, Any]:
    n = len(a)
    b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    k = min(b_cnt, c_cnt)
    m = b_cnt + c_cnt
    p = 1.0 if m == 0 else min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) * (0.5**m))
    rng = random.Random(0)
    diffs = [x - y for x, y in zip(a, b)]
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    return {
        "n": n,
        "a_mean": round(sum(a) / n, 5),
        "b_mean": round(sum(b) / n, 5),
        "delta": round((sum(a) - sum(b)) / n, 5),
        "ci95": [round(boots[50], 5), round(boots[1949], 5)],
        "a_only": b_cnt,
        "b_only": c_cnt,
        "mcnemar_p": float(f"{p:.4e}"),
    }


def _load_data(
    math_eval_n: int, gsm_eval_n: int, seed: int
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    rng = random.Random(seed)
    tr_items: list[dict[str, str]] = []
    te_items: list[dict[str, str]] = []
    for cfg in MATH_CONFIGS:
        for row in load_dataset("EleutherAI/hendrycks_math", cfg, split="train"):
            gold = normalize_math_answer(extract_boxed_answer(row["solution"]))
            if gold is not None and len(row["problem"]) <= 700:
                tr_items.append(
                    {
                        "prompt": (
                            "Solve step by step and put your final answer inside "
                            "\\boxed{}.\n\nProblem: " + row["problem"].strip() + "\n\nSolution:"
                        ),
                        "gold": gold,
                    }
                )
        for row in load_dataset("EleutherAI/hendrycks_math", cfg, split="test"):
            gold = normalize_math_answer(extract_boxed_answer(row["solution"]))
            if gold is not None:
                te_items.append(
                    {
                        "prompt": (
                            "Solve step by step and put your final answer inside "
                            "\\boxed{}.\n\nProblem: " + row["problem"].strip() + "\n\nSolution:"
                        ),
                        "gold": gold,
                    }
                )
    rng.shuffle(tr_items)
    random.Random(2026).shuffle(te_items)
    gsm_ev = []
    for row in load_dataset("openai/gsm8k", "main", split="test").select(range(gsm_eval_n)):
        g = extract_gsm8k_answer(row["answer"])
        if g is not None:
            gsm_ev.append(
                {
                    "prompt": (
                        "Solve step by step and end with #### <number>.\n\nQuestion: "
                        + row["question"].strip()
                        + "\n\nAnswer:"
                    ),
                    "gold": g,
                }
            )
    # Disjoint train (0..31) and consensus calib (32..63)
    return tr_items[:32], tr_items[32:64], te_items[:math_eval_n], gsm_ev[:gsm_eval_n]


@torch.no_grad()
def _eval_split(
    model: Any,
    tok: Any,
    items: list[dict[str, str]],
    kind: str,
    max_new: int,
    bs: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    hits, reps, truncs, lens = [], [], [], []
    for i in range(0, len(items), bs):
        sub = items[i : i + bs]
        batch = tok(
            [x["prompt"] for x in sub],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384,
        ).to(device)
        in_len = batch["input_ids"].shape[1]
        gen = model.generate(
            **batch,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for j, row in enumerate(sub):
            out_ids = gen[j, in_len:].tolist()
            n_tok = len(out_ids)
            is_trunc = True
            if tok.eos_token_id in out_ids:
                n_tok = out_ids.index(tok.eos_token_id) + 1
                is_trunc = False
            txt = tok.decode(out_ids[:n_tok], skip_special_tokens=True)
            if kind == "math":
                pred = normalize_math_answer(extract_boxed_answer(txt))
                ok = 1 if (pred is not None and pred == row["gold"]) else 0
            else:
                pred = extract_gsm8k_answer(txt)
                ok = 1 if (pred is not None and pred == row["gold"]) else 0
            hits.append(ok)
            reps.append(1 if is_rep_loop_8gram(txt, truncated=is_trunc) else 0)
            truncs.append(1 if is_trunc else 0)
            lens.append(n_tok)
    tok.padding_side = old_side
    return {
        "acc": round(float(np.mean(hits)), 5),
        "rep_loop_rate": round(float(np.mean(reps)), 5),
        "trunc_rate": round(float(np.mean(truncs)), 5),
        "avg_tok": round(float(np.mean(lens)), 1),
        "hits": hits,
        "reps": reps,
    }


def _make_lora(base_model: Any) -> Any:
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    return get_peft_model(base_model, lcfg)


def _get_lora_state(model: Any) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def _load_lora_state(model: Any, state: dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    with torch.no_grad():
        for k, v in state.items():
            cur[k].copy_(v.to(cur[k].device, dtype=cur[k].dtype))


def _train_grpo_shard(
    base_model: Any,
    tok: Any,
    shard: list[dict[str, str]],
    label: str,
    group_size: int,
    max_new_train: int,
    lr: float,
    kl_beta: float,
    ent_floor: float,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(seed)
    model = _make_lora(base_model)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0
    )
    old_side = tok.padding_side
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    t0 = time.perf_counter()
    tr_rewards, tr_reps, tr_ents = [], [], []
    active = 0
    for step, row in enumerate(shard):
        model.eval()
        tok.padding_side = "left"
        enc = tok(
            [row["prompt"]] * group_size, return_tensors="pt", truncation=True, max_length=320
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_train,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        rewards, resp_lens, rep_flags = [], [], []
        for g in range(group_size):
            out_ids = gen[g, in_len:].tolist()
            n_tok = len(out_ids)
            is_trunc = True
            if tok.eos_token_id in out_ids:
                n_tok = out_ids.index(tok.eos_token_id) + 1
                is_trunc = False
            n_tok = max(1, n_tok)
            txt = tok.decode(out_ids[:n_tok], skip_special_tokens=True)
            is_rep = is_rep_loop_8gram(txt, truncated=is_trunc)
            pred = normalize_math_answer(extract_boxed_answer(txt))
            ok = 1.0 if (pred is not None and pred == row["gold"]) else 0.0
            rewards.append(0.0 if is_rep else ok)
            resp_lens.append(n_tok)
            rep_flags.append(1.0 if is_rep else 0.0)
        tr_rewards.extend(rewards)
        tr_reps.extend(rep_flags)

        r_t = torch.tensor(rewards, device=device, dtype=torch.float32)
        if r_t.std().item() < 1e-6:
            continue
        active += 1
        adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
        tok.padding_side = old_side
        model.train()
        opt.zero_grad(set_to_none=True)
        for g in range(group_size):
            seq_len = in_len + resp_lens[g]
            seq = gen[g : g + 1, :seq_len]
            targets = seq[0, in_len:seq_len]
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=seq, use_cache=False).logits[
                    0, in_len - 1 : seq_len - 1, :
                ]
                r_chunks = []
                for cs in range(0, ref_logits.shape[0], 64):
                    rl = F.log_softmax(ref_logits[cs : cs + 64].float(), dim=-1)
                    r_chunks.append(rl.gather(-1, targets[cs : cs + 64].unsqueeze(-1)).squeeze(-1))
                ref_lp = torch.cat(r_chunks, dim=0)
            cur_logits = model(input_ids=seq, use_cache=False).logits[
                0, in_len - 1 : seq_len - 1, :
            ]
            lp_chunks, ent_chunks = [], []
            for cs in range(0, cur_logits.shape[0], 64):
                clsm = F.log_softmax(cur_logits[cs : cs + 64].float(), dim=-1)
                lp_chunks.append(clsm.gather(-1, targets[cs : cs + 64].unsqueeze(-1)).squeeze(-1))
                ent_chunks.append(-(clsm.exp() * clsm).sum(dim=-1))
            cur_lp = torch.cat(lp_chunks, dim=0)
            ent = torch.cat(ent_chunks, dim=0).mean()
            kl = (torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1.0).clamp(-10.0, 10.0).mean()
            pg = -(adv[g] * cur_lp.mean())
            loss_g = (pg + kl_beta * kl + F.relu(ent_floor - ent) * 0.5) / float(group_size)
            loss_g.backward()
            tr_ents.append(float(ent.detach().cpu()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    tok.padding_side = old_side
    st = _get_lora_state(model)
    base_model = model.unload()
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    info = {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "n_rollouts": len(shard) * group_size,
        "active_steps": active,
        "train_reward_mean": round(float(np.mean(tr_rewards)), 5),
        "train_rep_rate": round(float(np.mean(tr_reps)), 5),
        "train_entropy_mean": round(float(np.mean(tr_ents)), 5) if tr_ents else 0.0,
    }
    print(
        f"[{label}] rollouts={info['n_rollouts']} active={active}/{len(shard)} "
        f"rw={info['train_reward_mean']:.3f} rep={info['train_rep_rate']:.3f} "
        f"ent={info['train_entropy_mean']:.3f} t={info['train_seconds']:.1f}s",
        flush=True,
    )
    return st, info


def _distill_consensus_kl(
    base_model: Any,
    tok: Any,
    worker_states: list[dict[str, torch.Tensor]],
    avg_state: dict[str, torch.Tensor],
    calib_items: list[dict[str, str]],
    device: torch.device,
    lr: float = 1.0e-5,
) -> tuple[dict[str, torch.Tensor], float]:
    """Output-space symmetric logit-KL consensus distillation to worker-mean teacher probs."""
    t0 = time.perf_counter()
    model = _make_lora(base_model)
    # 1. Generate 1 short completion per calib prompt from avg_state,
    # then cache worker-mean probabilities on response tokens.
    _load_lora_state(model, avg_state)
    model.eval()
    seqs: list[tuple[torch.Tensor, int]] = []
    with torch.no_grad():
        for row in calib_items:
            enc = tok(row["prompt"], return_tensors="pt", truncation=True, max_length=256).to(
                device
            )
            in_len = enc["input_ids"].shape[1]
            # Fast 64-token teacher probe sequence for output-distribution consensus
            gen = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
            seqs.append((gen[0:1, : min(gen.shape[1], in_len + 64)], in_len))

    mean_probs: list[torch.Tensor] = []
    with torch.no_grad():
        for wi, wst in enumerate(worker_states):
            _load_lora_state(model, wst)
            model.eval()
            for idx, (seq, in_len) in enumerate(seqs):
                logits = model(input_ids=seq, use_cache=False).logits[0, in_len - 1 : -1, :].float()
                p = F.softmax(logits, dim=-1).to(torch.bfloat16).cpu()
                if wi == 0:
                    mean_probs.append(p.float() / float(len(worker_states)))
                else:
                    mean_probs[idx] = mean_probs[idx] + p.float() / float(len(worker_states))

    # 2. Distill student (initialized at avg_state) to match worker-mean distribution
    _load_lora_state(model, copy.deepcopy(avg_state))
    model.train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0
    )
    for epoch in range(2):
        for idx, (seq, in_len) in enumerate(seqs):
            opt.zero_grad(set_to_none=True)
            s_logits = model(input_ids=seq, use_cache=False).logits[0, in_len - 1 : -1, :]
            t_p = mean_probs[idx].to(device=device, dtype=torch.float32).clamp_min(1e-8)
            loss_sum = torch.tensor(0.0, device=device)
            t_len = s_logits.shape[0]
            for cs in range(0, t_len, 32):
                slp = F.log_softmax(s_logits[cs : cs + 32].float(), dim=-1)
                sp = slp.exp()
                tp_c = t_p[cs : cs + 32]
                tlp_c = tp_c.log()
                kl_f = (tp_c * (tlp_c - slp)).sum(dim=-1).sum()
                kl_r = (sp * (slp - tlp_c)).sum(dim=-1).sum()
                loss_sum = loss_sum + 0.5 * (kl_f + kl_r)
            loss = loss_sum / float(max(1, t_len))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    out_state = _get_lora_state(model)
    base_model = model.unload()
    del opt, mean_probs
    gc.collect()
    torch.cuda.empty_cache()
    dt = round(time.perf_counter() - t0, 2)
    print(
        f"[P_repfree_kl] consensus distilled on {len(seqs)} disjoint prompts x 2 ep in {dt}s",
        flush=True,
    )
    return out_state, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=627)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-train", type=int, default=512)
    ap.add_argument("--math-eval-n", type=int, default=128)
    ap.add_argument("--gsm-eval-n", type=int, default=128)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("/workspace/b14_parallel_pilot_receipt.json"))
    args = ap.parse_args()

    t_glob = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"B14 Parallel Pilot | GPU={gpu_name} | seed={args.seed} | 32xG={args.group_size} "
        f"= 128 rollouts/arm | eval MATH={args.math_eval_n}@1024 GSM={args.gsm_eval_n}@512",
        flush=True,
    )

    tr_items, calib_items, math_ev, gsm_ev = _load_data(
        args.math_eval_n, args.gsm_eval_n, args.seed
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    results: dict[str, Any] = {}
    pre_m = _eval_split(
        base_model, tok, math_ev, "math", max_new=1024, bs=args.eval_bs, device=device
    )
    pre_g = _eval_split(base_model, tok, gsm_ev, "gsm", max_new=512, bs=args.eval_bs, device=device)
    results["PRE"] = {"math": pre_m, "gsm": pre_g}
    print(
        f"[PRE] MATH={pre_m['acc']:.3f} rep={pre_m['rep_loop_rate']:.3f} | "
        f"GSM={pre_g['acc']:.3f} rep={pre_g['rep_loop_rate']:.3f}",
        flush=True,
    )

    # 1. Sequential S_repfree (32 prompts = 128 rollouts)
    s_state, s_info = _train_grpo_shard(
        base_model,
        tok,
        tr_items,
        "S_repfree",
        args.group_size,
        args.max_new_train,
        lr=2.0e-5,
        kl_beta=0.04,
        ent_floor=0.15,
        seed=args.seed,
        device=device,
    )
    m_tmp = _make_lora(base_model)
    _load_lora_state(m_tmp, s_state)
    s_m = _eval_split(m_tmp, tok, math_ev, "math", max_new=1024, bs=args.eval_bs, device=device)
    s_g = _eval_split(m_tmp, tok, gsm_ev, "gsm", max_new=512, bs=args.eval_bs, device=device)
    base_model = m_tmp.unload()
    results["S_repfree"] = {"train": s_info, "math": s_m, "gsm": s_g}
    print(
        f"[EVAL S_repfree] MATH={s_m['acc']:.3f} rep={s_m['rep_loop_rate']:.3f} | "
        f"GSM={s_g['acc']:.3f} rep={s_g['rep_loop_rate']:.3f}",
        flush=True,
    )

    # 2. 4 parallel workers (8 disjoint prompts each = 128 total rollouts = exact 1.00x parity!)
    worker_states, worker_infos = [], []
    for wi in range(4):
        shard = tr_items[wi * 8 : (wi + 1) * 8]
        wst, winfo = _train_grpo_shard(
            base_model,
            tok,
            shard,
            f"P_w{wi}",
            args.group_size,
            args.max_new_train,
            lr=2.0e-5,
            kl_beta=0.04,
            ent_floor=0.15,
            seed=args.seed + wi + 1,
            device=device,
        )
        worker_states.append(wst)
        worker_infos.append(winfo)

    # 2a. Naive average merge
    avg_state = {k: sum(ws[k].float() for ws in worker_states) / 4.0 for k in worker_states[0]}
    m_tmp = _make_lora(base_model)
    _load_lora_state(m_tmp, avg_state)
    pa_m = _eval_split(m_tmp, tok, math_ev, "math", max_new=1024, bs=args.eval_bs, device=device)
    pa_g = _eval_split(m_tmp, tok, gsm_ev, "gsm", max_new=512, bs=args.eval_bs, device=device)
    base_model = m_tmp.unload()
    results["P_repfree_avg"] = {"workers": worker_infos, "math": pa_m, "gsm": pa_g}
    print(
        f"[EVAL P_repfree_avg] MATH={pa_m['acc']:.3f} rep={pa_m['rep_loop_rate']:.3f} | "
        f"GSM={pa_g['acc']:.3f} rep={pa_g['rep_loop_rate']:.3f}",
        flush=True,
    )

    # 2b. Output-space logit-KL consensus distillation merge
    kl_state, distill_s = _distill_consensus_kl(
        base_model, tok, worker_states, avg_state, calib_items, device, lr=1.0e-5
    )
    m_tmp = _make_lora(base_model)
    _load_lora_state(m_tmp, kl_state)
    pk_m = _eval_split(m_tmp, tok, math_ev, "math", max_new=1024, bs=args.eval_bs, device=device)
    pk_g = _eval_split(m_tmp, tok, gsm_ev, "gsm", max_new=512, bs=args.eval_bs, device=device)
    base_model = m_tmp.unload()
    results["P_repfree_kl"] = {
        "workers": worker_infos,
        "distill_seconds": distill_s,
        "math": pk_m,
        "gsm": pk_g,
    }
    print(
        f"[EVAL P_repfree_kl] MATH={pk_m['acc']:.3f} rep={pk_m['rep_loop_rate']:.3f} | "
        f"GSM={pk_g['acc']:.3f} rep={pk_g['rep_loop_rate']:.3f}",
        flush=True,
    )

    paired = {
        "pkl_vs_srf": {
            "math_acc": _mcnemar_exact(pk_m["hits"], s_m["hits"]),
            "math_rep": _mcnemar_exact(pk_m["reps"], s_m["reps"]),
            "gsm_acc": _mcnemar_exact(pk_g["hits"], s_g["hits"]),
            "gsm_rep": _mcnemar_exact(pk_g["reps"], s_g["reps"]),
        },
        "pkl_vs_pavg": {
            "math_acc": _mcnemar_exact(pk_m["hits"], pa_m["hits"]),
            "math_rep": _mcnemar_exact(pk_m["reps"], pa_m["reps"]),
            "gsm_acc": _mcnemar_exact(pk_g["hits"], pa_g["hits"]),
            "gsm_rep": _mcnemar_exact(pk_g["reps"], pa_g["reps"]),
        },
        "pavg_vs_srf": {
            "math_acc": _mcnemar_exact(pa_m["hits"], s_m["hits"]),
            "gsm_acc": _mcnemar_exact(pa_g["hits"], s_g["hits"]),
        },
    }
    gates = {
        "KG_PP_MATCHED_ROLLOUTS": bool(
            s_info["n_rollouts"] == sum(w["n_rollouts"] for w in worker_infos)
        ),
        "KG_PP_NO_COLLAPSE": bool(pk_m["rep_loop_rate"] <= 0.15),
        "KG_PP_BEATS_S_REPFREE_MATH": bool(pk_m["acc"] >= s_m["acc"] + 0.015),
        "KG_PP_KL_BEATS_AVG_MERGE": bool(pk_m["acc"] > pa_m["acc"]),
        "KG_PP_NO_GSM_REGRESSION": bool(pk_g["acc"] >= pre_g["acc"] - 0.02),
    }
    receipt: dict[str, Any] = {
        "schema": "neo.b14_repfree.parallel_pilot.v1",
        "claim_ceiling": "LocalDevelopmentUnreviewed",
        "scope_note": (
            "Fresh Qwen/Qwen3-8B-Base 1.00x-rollout parallel vs sequential pilot with "
            "output-space symmetric logit-KL consensus (no W_618/Q_621, 1 seed)."
        ),
        "gpu_name": gpu_name,
        "model_id": MODEL_ID,
        "seed": args.seed,
        "total_wall_seconds": round(time.perf_counter() - t_glob, 2),
        "arms": results,
        "paired_stats": paired,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "gates": gates,
                "all_gates_passed": receipt["all_gates_passed"],
                "paired_stats": paired,
                "sha256": receipt["receipt_sha256"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
