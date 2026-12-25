"""B14 H-RepFree 2-Arm Online RLVR Mechanism Smoke (S_repfree vs S_raw).

Tests the training-time intervention from PREREGISTRATION_H_REPFREE.md on fresh
Qwen/Qwen3-8B-Base (seed 627, zero W_618/Q_621 cached weights):
  - PRE:       unedited Qwen/Qwen3-8B-Base
  - S_raw:     online GRPO (LoRA r=16, G=4, kl_beta=0.04 to PRE) with binary exact-match reward
  - S_repfree: identical GRPO + hard 8-gram loop barrier (>=3x repeated 8-gram or truncated
               repeating suffix -> reward=0.0) + token-entropy floor (min_tok_entropy >= 0.15 nats)

Mandatory eval horizon from step 0: MATH max_new=1024 (n=128), GSM8K max_new=512 (n=128).
Explicit scope: 2-arm mechanism smoke on fresh Qwen3-8B-Base (no W_618/Q_621, no parallel arm).
"""

from __future__ import annotations

import argparse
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
    """Hard 8-gram loop barrier per PREREGISTRATION_H_REPFREE.md (>=3x repeated 8-gram)."""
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
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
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
                            "\\boxed{}.\n\nProblem: "
                            + row["problem"].strip()
                            + "\n\nSolution:"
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
                            "\\boxed{}.\n\nProblem: "
                            + row["problem"].strip()
                            + "\n\nSolution:"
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
                    "prompt": "Solve step by step and end with #### <number>.\n\nQuestion: "
                    + row["question"].strip()
                    + "\n\nAnswer:",
                    "gold": g,
                }
            )
    return tr_items[:512], te_items[:math_eval_n], gsm_ev[:gsm_eval_n]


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


def _train_grpo_arm(
    base_model: Any,
    tok: Any,
    tr_items: list[dict[str, str]],
    arm_name: str,
    repfree: bool,
    steps: int,
    group_size: int,
    max_new_train: int,
    lr: float,
    kl_beta: float,
    ent_floor: float,
    seed: int,
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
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
    model = get_peft_model(base_model, lcfg)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0
    )
    old_side = tok.padding_side
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    t0 = time.perf_counter()
    tr_rewards, tr_reps, tr_ents, tr_kls = [], [], [], []
    for step in range(steps):
        row = tr_items[step % len(tr_items)]
        # 1. Sample G rollouts on-policy (no grad)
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
        rewards = []
        resp_lens = []
        rep_flags = []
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
            r_val = 0.0 if (repfree and is_rep) else ok
            rewards.append(r_val)
            resp_lens.append(n_tok)
            rep_flags.append(1.0 if is_rep else 0.0)
        tr_rewards.extend(rewards)
        tr_reps.extend(rep_flags)

        r_t = torch.tensor(rewards, device=device, dtype=torch.float32)
        if r_t.std().item() < 1e-6:
            # Skip zero-contrast groups cleanly.
            continue
        adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)

        # 2. Compute reference log-probs via adapter-disabled forward (zero extra VRAM!)
        tok.padding_side = old_side
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for g in range(group_size):
            seq_len = in_len + resp_lens[g]
            seq = gen[g : g + 1, :seq_len]
            targets = seq[0, in_len:seq_len]
            with torch.no_grad(), model.disable_adapter():
                ref_logits = (
                    model(input_ids=seq, use_cache=False)
                    .logits[0, in_len - 1 : seq_len - 1, :]
                    .float()
                )
                ref_lp = (
                    F.log_softmax(ref_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                )
            cur_logits = (
                model(input_ids=seq, use_cache=False).logits[0, in_len - 1 : seq_len - 1, :].float()
            )
            cur_lsm = F.log_softmax(cur_logits, dim=-1)
            cur_lp = cur_lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            # Token entropy H = -sum p log p (sampled chunks if long)
            cur_p = cur_lsm.exp()
            ent = -(cur_p * cur_lsm).sum(dim=-1).mean()
            kl = (torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1.0).clamp(-10.0, 10.0).mean()
            pg = -(adv[g] * cur_lp.mean())
            ent_pen = (
                (F.relu(ent_floor - ent) * 0.5) if repfree else torch.tensor(0.0, device=device)
            )
            loss_g = (pg + kl_beta * kl + ent_pen) / float(group_size)
            loss_g.backward()
            total_loss += float(loss_g.detach().cpu())
            tr_ents.append(float(ent.detach().cpu()))
            tr_kls.append(float(kl.detach().cpu()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 6 == 0 or step == 0:
            ent_m = float(np.mean(tr_ents[-12:])) if tr_ents else 0.0
            kl_m = float(np.mean(tr_kls[-12:])) if tr_kls else 0.0
            print(
                f"[{arm_name}] step {step + 1}/{steps} rw={np.mean(tr_rewards[-24:]):.3f} "
                f"rep={np.mean(tr_reps[-24:]):.3f} ent={ent_m:.3f} kl={kl_m:.4f}",
                flush=True,
            )
        rng.random()

    tok.padding_side = old_side
    train_s = round(time.perf_counter() - t0, 2)
    stats = {
        "train_seconds": train_s,
        "train_reward_mean": round(float(np.mean(tr_rewards)), 5),
        "train_rep_rate": round(float(np.mean(tr_reps)), 5),
        "train_entropy_mean": round(float(np.mean(tr_ents)), 5) if tr_ents else 0.0,
        "train_kl_mean": round(float(np.mean(tr_kls)), 5) if tr_kls else 0.0,
        "active_steps": int(len(tr_ents) // group_size),
    }
    return model, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=627)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-train", type=int, default=512)
    ap.add_argument("--math-eval-n", type=int, default=128)
    ap.add_argument("--gsm-eval-n", type=int, default=128)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("/workspace/b14_smoke_receipt.json"))
    args = ap.parse_args()

    t_glob = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"B14 Smoke | GPU={gpu_name} | seed={args.seed} | steps={args.steps} "
        f"| G={args.group_size} | MATH={args.math_eval_n}@1024 GSM={args.gsm_eval_n}@512",
        flush=True,
    )

    tr_items, math_ev, gsm_ev = _load_data(args.math_eval_n, args.gsm_eval_n, args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)

    pre_math = _eval_split(
        base_model, tok, math_ev, "math", max_new=1024, bs=args.eval_bs, device=device
    )
    pre_gsm = _eval_split(
        base_model, tok, gsm_ev, "gsm", max_new=512, bs=args.eval_bs, device=device
    )
    print(
        f"[PRE] MATH={pre_math['acc']:.3f} rep={pre_math['rep_loop_rate']:.3f} | "
        f"GSM={pre_gsm['acc']:.3f} rep={pre_gsm['rep_loop_rate']:.3f}",
        flush=True,
    )

    results: dict[str, Any] = {"PRE": {"math": pre_math, "gsm": pre_gsm}}
    for arm_name, repfree in [("S_raw", False), ("S_repfree", True)]:
        peft_m, tr_st = _train_grpo_arm(
            base_model,
            tok,
            tr_items,
            arm_name,
            repfree=repfree,
            steps=args.steps,
            group_size=args.group_size,
            max_new_train=args.max_new_train,
            lr=2.0e-5,
            kl_beta=0.04,
            ent_floor=0.15,
            seed=args.seed,
            device=device,
        )
        m_ev = _eval_split(
            peft_m, tok, math_ev, "math", max_new=1024, bs=args.eval_bs, device=device
        )
        g_ev = _eval_split(peft_m, tok, gsm_ev, "gsm", max_new=512, bs=args.eval_bs, device=device)
        print(
            f"[{arm_name}] MATH={m_ev['acc']:.3f} rep={m_ev['rep_loop_rate']:.3f} "
            f"trunc={m_ev['trunc_rate']:.3f} | GSM={g_ev['acc']:.3f} "
            f"rep={g_ev['rep_loop_rate']:.3f} tr={tr_st['train_seconds']:.1f}s",
            flush=True,
        )
        results[arm_name] = {"train": tr_st, "math": m_ev, "gsm": g_ev}
        # Cleanly unwrap adapter so S_repfree starts from exact same untouched base_model!
        base_model = peft_m.unload()
        gc.collect()
        torch.cuda.empty_cache()

    paired = {
        "repfree_vs_raw": {
            "math_acc": _mcnemar_exact(
                results["S_repfree"]["math"]["hits"], results["S_raw"]["math"]["hits"]
            ),
            "math_rep": _mcnemar_exact(
                results["S_repfree"]["math"]["reps"], results["S_raw"]["math"]["reps"]
            ),
            "gsm_acc": _mcnemar_exact(
                results["S_repfree"]["gsm"]["hits"], results["S_raw"]["gsm"]["hits"]
            ),
            "gsm_rep": _mcnemar_exact(
                results["S_repfree"]["gsm"]["reps"], results["S_raw"]["gsm"]["reps"]
            ),
        },
        "repfree_vs_pre": {
            "math_acc": _mcnemar_exact(
                results["S_repfree"]["math"]["hits"], results["PRE"]["math"]["hits"]
            ),
            "math_rep": _mcnemar_exact(
                results["S_repfree"]["math"]["reps"], results["PRE"]["math"]["reps"]
            ),
        },
    }
    gates = {
        "KG_SMOKE_MATH_REP_LE_15": bool(results["S_repfree"]["math"]["rep_loop_rate"] <= 0.15),
        "KG_SMOKE_REPFREE_BEATS_OR_TIES_RAW_MATH": bool(
            results["S_repfree"]["math"]["acc"] >= results["S_raw"]["math"]["acc"]
        ),
        "KG_SMOKE_NO_GSM_REGRESSION": bool(
            results["S_repfree"]["gsm"]["acc"] >= results["PRE"]["gsm"]["acc"] - 0.02
        ),
        "KG_SMOKE_CUTS_MATH_REP_VS_RAW": bool(
            results["S_repfree"]["math"]["rep_loop_rate"]
            <= results["S_raw"]["math"]["rep_loop_rate"]
        ),
    }
    receipt: dict[str, Any] = {
        "schema": "neo.b14_repfree.smoke.v1",
        "claim_ceiling": "LocalDevelopmentUnreviewed",
        "scope_note": (
            "2-arm training-time loop-barrier mechanism smoke on fresh Qwen/Qwen3-8B-Base "
            "(no W_618/Q_621 cached weights, no parallel P_repfree arm)."
        ),
        "gpu_name": gpu_name,
        "model_id": MODEL_ID,
        "seed": args.seed,
        "steps": args.steps,
        "group_size": args.group_size,
        "max_new_train": args.max_new_train,
        "math_eval_n": len(math_ev),
        "gsm_eval_n": len(gsm_ev),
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
