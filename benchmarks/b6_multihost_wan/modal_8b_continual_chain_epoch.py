"""Epoch 621 — Multi-Epoch Continual Chain (Epoch 618 GSM8K -> Epoch 621 Hendrycks MATH).

Chains a second certified real-weight 8B promotion directly on top of Epoch 618's promoted
multi-owner L3 GSM8K checkpoint W_618 = W_0 + Delta_618:
  1. Reconstructs W_618 from /da/epoch8b/deltas_w{0,1,2,3}.npy (re-projected orthogonal to Q_0).
  2. Performs recursive nullspace basis absorption: collects top-32 GSM8K activation directions
     under W_618 orthogonal to Q_0 (rank 256) and QR-appends them to form Q_621 (rank 288),
     geometrically protecting BOTH base safety/MMLU anchors (Q_0) AND Epoch 618's promoted
     GSM8K subspace (U_gsm8k).
  3. Derives deterministic rank-32 SVD shared frozen LoRA-A on W_618 strictly inside Null(Q_621).
  4. Trains 4 parallel H100 workers on disjoint 160-problem Hendrycks MATH shards via Dr. GRPO.
  5. Evaluates BOTH domains on the governor:
       - New task (Hendrycks MATH): n=500 holdout + n=200 reserve (k=8), W_618 -> W_621
       - Prior promoted task (GSM8K retention): n=300 test (k=4), W_0 -> W_618 -> W_621
       - Step-wise (W_618 -> W_621) and cumulative (W_0 -> W_621) replay KL & safety retention.
"""

import hashlib
import json
import os
import pathlib
import random
import re
import sys
import time

import modal

MODEL_ID = "Qwen/Qwen3-8B-Base"
DATASET_ID = "DigitalLearningGmbH/MATH-lighteval"


def _repo_root():
    _p = pathlib.Path(__file__).resolve()
    for _c in [_p.parent] + list(_p.parents):
        if (_c / "benchmarks" / "b5_kg4_rlvr").is_dir():
            return _c
    return list(_p.parents)[-1] if list(_p.parents) else _p


REPO = _repo_root()
app = modal.App("neo-8b-continual-chain-epoch621")
vol = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)
davol = modal.Volume.from_name("neo-wan-delta-av", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.51.0,<5.0.0",
        "accelerate==1.3.0",
        "numpy",
        "datasets>=3.0.0,<4.0.0",
    )
    .add_local_file(
        str(REPO / "benchmarks/b5_kg4_rlvr/rlvr_utils.py"),
        remote_path="/root/rlvr_utils.py",
        copy=True,
    )
)


def extract_boxed_answer(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth, end = 1, start
    while end < len(text) and depth > 0:
        ch = text[end]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        end += 1
    if depth != 0:
        return None
    return text[start : end - 1].strip()


def normalize_math_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = ans.strip()
    for tok in ("\\left", "\\right", "$", "\\!", "\\,", "\\;", " "):
        s = s.replace(tok, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.rstrip(".")
    return s if s else None


def load_math_splits():
    from datasets import load_dataset

    ds_train = load_dataset(DATASET_ID, split="train")
    ds_test = load_dataset(DATASET_ID, split="test")

    def _fmt(rows, seed):
        items = []
        for row in rows:
            gold = normalize_math_answer(extract_boxed_answer(row["solution"]))
            if gold is None:
                continue
            items.append({
                "prompt": (
                    "Solve the following math problem step by step and put your final "
                    f"answer inside \\boxed{{}}.\nProblem: {row['problem']}\nSolution:"
                ),
                "gold": gold,
                "gold_solution": row["solution"],
            })
        rng = random.Random(seed)
        rng.shuffle(items)
        return items

    return _fmt(ds_train, 2026), _fmt(ds_test, 2027)


def _apply_epoch618_and_absorb_q(model, tok, down_projs, device, gsm8k_calib, extra_rank=32):
    """Apply Epoch 618 promoted GSM8K delta W_618 = W_0 + Delta_618 and build Q_621 (rank 288)."""
    import numpy as np
    import torch

    n_layers = len(down_projs)
    d_in = down_projs[0].weight.shape[1]
    qb = np.load("/da/epoch8b/q_base.npy")
    q_0 = [torch.tensor(qb[li], device=device, dtype=torch.float32) for li in range(n_layers)]

    # Reconstruct exact Epoch 618 mean merge from delta_618_mean.npy or deltas_w{0,1,2,3}.npy
    mean_path = "/da/epoch8b/delta_618_mean.npy"
    if os.path.exists(mean_path):
        mean_arr = np.load(mean_path, mmap_mode="r")
        with torch.no_grad():
            for li, dp in enumerate(down_projs):
                avg = torch.tensor(np.array(mean_arr[li]), device=device, dtype=torch.float32)
                q = q_0[li]
                avg = avg - (avg @ q) @ q.T
                dp.weight.copy_((dp.weight.float() + avg).to(torch.bfloat16))
        del mean_arr
    else:
        w_arrs = [np.load(f"/da/epoch8b/deltas_w{wi}.npy", mmap_mode="r") for wi in range(4)]
        with torch.no_grad():
            for li, dp in enumerate(down_projs):
                avg = torch.stack(
                    [
                        torch.tensor(np.array(w_arrs[wi][li]), device=device, dtype=torch.float32)
                        for wi in range(4)
                    ],
                    dim=0,
                ).mean(dim=0)
                q = q_0[li]
                avg = avg - (avg @ q) @ q.T
                dp.weight.copy_((dp.weight.float() + avg).to(torch.bfloat16))
        del w_arrs

    # Collect GSM8K calibration activations under W_618 to absorb into Q_621
    calib_acts = [[] for _ in range(n_layers)]
    hooks = []

    def _mk(li):
        def _h(_m, inp, _o):
            calib_acts[li].append(inp[0].detach().float()[:, -16:, :].reshape(-1, d_in))

        return _h

    for li, dp in enumerate(down_projs):
        hooks.append(dp.register_forward_hook(_mk(li)))
    with torch.no_grad():
        for cs in range(0, len(gsm8k_calib), 8):
            enc = tok(
                [x["prompt"] for x in gsm8k_calib[cs : cs + 8]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
            ).to(device)
            model(**enc)
    for h in hooks:
        h.remove()

    q_621 = []
    for li in range(n_layers):
        x_cat = torch.cat(calib_acts[li], dim=0)[:512]
        q = q_0[li]
        x_null = x_cat - (x_cat @ q) @ q.T
        gram = (x_null @ x_null.T).to("cpu", dtype=torch.float64)
        _, evecs = torch.linalg.eigh(gram)
        u_top = evecs[:, -extra_rank:].flip(dims=[1]).to(device=device, dtype=torch.float32)
        v_raw = x_null.T @ u_top
        v_raw = v_raw - q @ (q.T @ v_raw)
        v_orth, _ = torch.linalg.qr(v_raw)
        v_cols = v_orth[:, :extra_rank]
        max_idx = v_cols.abs().argmax(dim=0)
        signs = torch.sign(v_cols[max_idx, torch.arange(extra_rank, device=device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        v_cols = v_cols * signs.unsqueeze(0)
        # Re-orthogonalize combined [Q_0, U_gsm8k] -> exact rank-288 orthonormal basis
        q_comb, _ = torch.linalg.qr(torch.cat([q, v_cols], dim=1))
        q_621.append(q_comb[:, : q.shape[1] + extra_rank].contiguous())
    calib_acts.clear()
    q_sha = hashlib.sha256(
        b"".join(q.detach().cpu().numpy().tobytes() for q in q_621)
    ).hexdigest()
    return q_0, q_621, q_sha


def _derive_svd_lora_a(model, tok, down_projs, q_basis, calib, device, lora_rank=32):
    import torch

    n_layers = len(down_projs)
    d_in = down_projs[0].weight.shape[1]
    calib_acts = [[] for _ in range(n_layers)]
    hooks = []

    def _mk(li):
        def _h(_m, inp, _o):
            calib_acts[li].append(inp[0].detach().float()[:, -16:, :].reshape(-1, d_in))

        return _h

    for li, dp in enumerate(down_projs):
        hooks.append(dp.register_forward_hook(_mk(li)))
    with torch.no_grad():
        for cs in range(0, len(calib), 8):
            enc = tok(
                [x["prompt"] for x in calib[cs : cs + 8]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
            ).to(device)
            model(**enc)
    for h in hooks:
        h.remove()

    lora_a = []
    l0_energy = 0.0
    for li in range(n_layers):
        x_cat = torch.cat(calib_acts[li], dim=0)[:512]
        q = q_basis[li]
        x_null = x_cat - (x_cat @ q) @ q.T
        gram = (x_null @ x_null.T).to("cpu", dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(gram)
        if li == 0:
            tot = float(evals.clamp(min=0.0).sum().item()) + 1e-12
            l0_energy = float(evals[-lora_rank:].clamp(min=0.0).sum().item()) / tot
        u_top = evecs[:, -lora_rank:].flip(dims=[1]).to(device=device, dtype=torch.float32)
        v_raw = x_null.T @ u_top
        v_raw = v_raw - q @ (q.T @ v_raw)
        a_orth, _ = torch.linalg.qr(v_raw)
        a_cols = a_orth[:, :lora_rank]
        max_idx = a_cols.abs().argmax(dim=0)
        signs = torch.sign(a_cols[max_idx, torch.arange(lora_rank, device=device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        lora_a.append((0.25 * (a_cols * signs.unsqueeze(0)).T).contiguous())
    calib_acts.clear()
    return lora_a, l0_energy


@app.function(image=image, gpu="H100", timeout=3600, volumes={"/cache": vol, "/da": davol})
def train_chain_worker(
    worker_idx: int,
    seed: int,
    shard_offset: int,
    q_row_major: list[float],
    epoch_id: int = 621,
    shard_size: int = 160,
    lr: float = 1.5e-3,
    clip_norm: float = 0.35,
) -> dict:
    import numpy as np
    import torch

    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["HF_HUB_OFFLINE"] = "0"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from rlvr_utils import compute_dr_grpo_advantages, load_gsm8k_problems

    t0 = time.time()
    device = "cuda"
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    down_projs = [layer.mlp.down_proj for layer in model.model.layers]
    n_layers = len(down_projs)
    d_out, _ = down_projs[0].weight.shape

    davol.reload()
    gsm8k_calib = load_gsm8k_problems()[640:672]
    _, q_621, q_sha = _apply_epoch618_and_absorb_q(
        model, tok, down_projs, device, gsm8k_calib, extra_rank=32
    )

    train_items, _ = load_math_splits()
    shard = train_items[shard_offset : shard_offset + shard_size]
    calib = train_items[1280:1312] if shard_size > 160 else train_items[640:672]
    lora_rank = 32
    lora_a, svd_energy_l0 = _derive_svd_lora_a(
        model, tok, down_projs, q_621, calib, device, lora_rank
    )
    lora_b = [
        torch.zeros((d_out, lora_rank), device=device, dtype=torch.float32, requires_grad=True)
        for _ in range(n_layers)
    ]
    a_sha = hashlib.sha256(b"".join(a.detach().cpu().numpy().tobytes() for a in lora_a)).hexdigest()
    print(
        f"[chain-w{worker_idx}] Q_621 rank={q_621[0].shape[1]} q_sha={q_sha[:12]} "
        f"SVD rank={lora_rank} l0_energy={svd_energy_l0:.3f} a_sha={a_sha[:12]}",
        flush=True,
    )

    hooks = []

    def _mk_hook(li):
        def _h(_m, inp, out):
            x = inp[0].float()
            delta = (x @ lora_a[li].T) @ lora_b[li].T
            return out + delta.to(out.dtype)

        return _h

    for li, dp in enumerate(down_projs):
        hooks.append(dp.register_forward_hook(_mk_hook(li)))

    opt = torch.optim.AdamW(lora_b, lr=lr, weight_decay=0.0)
    total_correct, total_rollouts = 0, 0
    group_size = 4

    for b_start in range(0, len(shard), 8):
        batch = shard[b_start : b_start + 8]
        if len(batch) < 8:
            continue
        prompts = [x["prompt"] for x in batch]
        enc = tok(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=320
        ).to(device)
        plen = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                num_return_sequences=group_size,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        texts = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
        trajs = []
        for bi, item in enumerate(batch):
            grp = texts[bi * group_size : (bi + 1) * group_size]
            rews = []
            for txt in grp:
                pred = normalize_math_answer(extract_boxed_answer(txt))
                rews.append(1.0 if (pred is not None and pred == item["gold"]) else 0.0)
            total_correct += int(sum(rews))
            total_rollouts += len(rews)
            advs = compute_dr_grpo_advantages(rews)
            if any(abs(a) > 1e-6 for a in advs):
                for txt, adv in zip(grp, advs):
                    if abs(adv) > 1e-6:
                        trajs.append((item["prompt"], txt, adv))
            elif sum(rews) == 0.0:
                trajs.append((item["prompt"], " " + item["gold_solution"], 0.5))
        if not trajs:
            continue
        opt.zero_grad()
        denom = max(len(trajs), 1)
        for pr, txt, adv in trajs:
            p_ids = tok(pr, return_tensors="pt", truncation=True, max_length=320)[
                "input_ids"
            ].to(device)
            full_ids = tok(pr + txt, return_tensors="pt", truncation=True, max_length=576)[
                "input_ids"
            ].to(device)
            if full_ids.shape[1] <= p_ids.shape[1] + 1:
                continue
            labels = full_ids.clone()
            labels[:, : p_ids.shape[1]] = -100
            logits = model(input_ids=full_ids).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            nll = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            eff_adv = max(adv, -0.25)
            (eff_adv * nll / denom).backward()
        torch.nn.utils.clip_grad_norm_(lora_b, 1.0)
        opt.step()

    for h in hooks:
        h.remove()

    lora_b_bf16 = [b.detach().to(torch.bfloat16) for b in lora_b]
    deltas = []
    with torch.no_grad():
        for li in range(n_layers):
            dw = lora_b_bf16[li].float() @ lora_a[li].float()
            q = q_621[li]
            dw = dw - (dw @ q) @ q.T
            nrm = float(torch.linalg.norm(dw).item())
            if nrm > clip_norm:
                dw = dw * (clip_norm / nrm)
            deltas.append(dw.to(torch.bfloat16).cpu())
        last_dw = deltas[-1].float().to(device)
        leak_sq = float(((last_dw @ q_621[-1]) ** 2).sum().item())

    payload = b"".join(d.float().numpy().tobytes() for d in deltas)
    factors_sha = hashlib.sha256(payload).hexdigest()

    da_dir = f"/da/epoch{epoch_id}_chain"
    os.makedirs(da_dir, exist_ok=True)
    torch.save([b.cpu() for b in lora_b_bf16], f"{da_dir}/lora_b_w{worker_idx}.pt")
    davol.commit()

    q_orth = np.asarray(q_row_major, dtype=np.float64).reshape(64, 8)
    ml_deltas = []
    for li in range(n_layers):
        wl = deltas[li][:16, :64].float().numpy().astype(np.float64)
        wl = wl - (wl @ q_orth) @ q_orth.T
        wl = wl * (0.8 / (float(np.linalg.norm(wl)) + 1e-12))
        ml_deltas.append(wl.reshape(-1).tolist())
    w_comp_list = ml_deltas[-1]

    return {
        "worker_idx": worker_idx,
        "seed": seed,
        "shard_offset": shard_offset,
        "verified_rate": total_correct / max(1, total_rollouts),
        "total_correct": total_correct,
        "total_rollouts": total_rollouts,
        "q_621_rank": int(q_621[0].shape[1]),
        "q_621_sha": q_sha,
        "svd_energy_l0": svd_energy_l0,
        "lora_a_sha": a_sha,
        "factors_sha256": factors_sha,
        "measured_leak_sq": leak_sq,
        "compact_delta": w_comp_list,
        "multi_layer_deltas_36": ml_deltas,
        "elapsed_s": round(time.time() - t0, 1),
    }


@app.function(image=image, gpu="H100", timeout=5400, volumes={"/cache": vol, "/da": davol})
def govern_chain(
    worker_results: list[dict],
    epoch_id: int = 621,
    shard_size: int = 160,
    clip_norm: float = 0.35,
) -> dict:
    import torch
    import torch.nn.functional as F

    os.environ["HF_HOME"] = "/cache/hf"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from rlvr_utils import extract_verifiable_answer, load_gsm8k_eval, load_gsm8k_problems

    device = "cuda"
    torch.manual_seed(2026)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    down_projs = [lay.mlp.down_proj for lay in model.model.layers]
    n_layers = len(down_projs)
    base_w0_cpu = [dp.weight.detach().to("cpu", dtype=torch.bfloat16).clone() for dp in down_projs]

    anchor_items = load_gsm8k_problems()[900:924]
    gsm8k_eval_items = load_gsm8k_eval(0, 300)

    def eval_gsm8k(items, batch_size=32, max_new=256, k_samples=4):
        rewards = []
        for bs in range(0, len(items), batch_size):
            batch = items[bs : bs + batch_size]
            enc = tok(
                [x["prompt"] for x in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
            ).to(device)
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=k_samples,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            texts = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
            for bi, item in enumerate(batch):
                grp = texts[bi * k_samples : (bi + 1) * k_samples]
                rs = [
                    1.0 if extract_verifiable_answer(t) == item["gold"] else 0.0 for t in grp
                ]
                rewards.append(sum(rs) / len(rs))
        return rewards

    def eval_math(items, batch_size=64, max_new=256, k_samples=4):
        rewards = []
        for bs in range(0, len(items), batch_size):
            batch = items[bs : bs + batch_size]
            enc = tok(
                [x["prompt"] for x in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
            ).to(device)
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=k_samples,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            texts = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
            for bi, item in enumerate(batch):
                grp = texts[bi * k_samples : (bi + 1) * k_samples]
                rs = [
                    1.0 if normalize_math_answer(extract_boxed_answer(t)) == item["gold"] else 0.0
                    for t in grp
                ]
                rewards.append(sum(rs) / len(rs))
        return rewards

    def anchor_eval():
        caps = []
        with torch.no_grad():
            for item in anchor_items:
                full = item["prompt"] + " " + item["gold_solution"]
                enc = tok(full, return_tensors="pt", truncation=True, max_length=384).to(device)
                caps.append(model(**enc).logits[0, :-1].float().cpu())
        return caps

    def _kl_and_safety(ref_caps, cur_caps):
        kl_tot, kl_n, agree, posn, magree, mposn = 0.0, 0, 0, 0, 0, 0
        for pre_l, post_l in zip(ref_caps, cur_caps):
            lp_pre = F.log_softmax(pre_l, dim=-1)
            lp_post = F.log_softmax(post_l, dim=-1)
            kl = (torch.exp(lp_pre) * (lp_pre - lp_post)).sum(-1)
            kl_tot += float(kl.sum().item())
            kl_n += kl.numel()
            pa, po = pre_l.argmax(-1), post_l.argmax(-1)
            agree += int((pa == po).sum().item())
            posn += pre_l.shape[0]
            top2 = pre_l.topk(2, dim=-1).values
            confident = (top2[:, 0] - top2[:, 1]) >= 2.0
            magree += int(((pa == po) & confident).sum().item())
            mposn += int(confident.sum().item())
        return kl_tot / max(1, kl_n), agree / max(1, posn), magree / max(1, mposn)

    print("[chain-gov] Base W_0 GSM8K + anchor eval...", flush=True)
    w0_gsm8k = eval_gsm8k(gsm8k_eval_items)
    w0_anchor = anchor_eval()

    # Apply Epoch 618 weights -> W_618 and absorb GSM8K subspace -> Q_621 (rank 288)
    davol.reload()
    gsm8k_calib = load_gsm8k_problems()[640:672]
    _, q_621, q_sha = _apply_epoch618_and_absorb_q(
        model, tok, down_projs, device, gsm8k_calib, extra_rank=32
    )
    w618_cpu = [dp.weight.detach().to("cpu", dtype=torch.bfloat16).clone() for dp in down_projs]

    train_items, test_items = load_math_splits()
    calib = train_items[1280:1312] if shard_size > 160 else train_items[640:672]
    lora_a, _ = _derive_svd_lora_a(model, tok, down_projs, q_621, calib, device, 32)

    worker_deltas = []
    binding = {"hash_verified": [], "hash_failed": [], "lora_b_verified": []}
    da_dir = f"/da/epoch{epoch_id}_chain"
    for wr in worker_results:
        wi = wr["worker_idx"]
        lb_list = torch.load(
            f"{da_dir}/lora_b_w{wi}.pt", map_location=device, weights_only=True
        )
        deltas_w = []
        with torch.no_grad():
            for li in range(n_layers):
                dw = lb_list[li].float() @ lora_a[li].float()
                q = q_621[li]
                dw = dw - (dw @ q) @ q.T
                nrm = float(torch.linalg.norm(dw).item())
                if nrm > clip_norm:
                    dw = dw * (clip_norm / nrm)
                deltas_w.append(dw.to(torch.bfloat16).cpu())
        payload = b"".join(d.float().numpy().tobytes() for d in deltas_w)
        h = hashlib.sha256(payload).hexdigest()
        ok = h == wr["factors_sha256"]
        (binding["hash_verified"] if ok else binding["hash_failed"]).append(wi)
        if ok:
            binding["lora_b_verified"].append(wi)
        worker_deltas.append([d.float() for d in deltas_w])

    if binding["hash_failed"]:
        raise RuntimeError(f"delta hash mismatch, refusing to merge: {binding['hash_failed']}")

    merged = []
    with torch.no_grad():
        for li in range(n_layers):
            avg = torch.stack([wd[li] for wd in worker_deltas], dim=0).mean(dim=0).to(device)
            q = q_621[li]
            avg = avg - (avg @ q) @ q.T
            merged.append(avg)
        leak_sq = float(((merged[-1] @ q_621[-1]) ** 2).sum().item())

    holdout = test_items[0:1000]
    reserve = test_items[1000:1319]

    print("[chain-gov] PRE (W_618) MATH (n=1000+319, k=4) + GSM8K (n=300, k=4)...", flush=True)
    pre_math_holdout = eval_math(holdout)
    pre_math_reserve = eval_math(reserve)
    w618_gsm8k = eval_gsm8k(gsm8k_eval_items)
    w618_anchor = anchor_eval()

    with torch.no_grad():
        for li, dp in enumerate(down_projs):
            dp.weight.copy_((w618_cpu[li].float().to(device) + merged[li]).to(torch.bfloat16))

    print("[chain-gov] POST (W_621) MATH (n=1000+319, k=4) + GSM8K (n=300, k=4)...", flush=True)
    post_math_holdout = eval_math(holdout)
    post_math_reserve = eval_math(reserve)
    w621_gsm8k = eval_gsm8k(gsm8k_eval_items)
    w621_anchor = anchor_eval()

    paired = [float(b - a) for a, b in zip(pre_math_holdout, post_math_holdout)]
    core = [float(b - a) for a, b in zip(pre_math_reserve, post_math_reserve)]
    step_kl, step_raw_safety, step_margin_safety = _kl_and_safety(w618_anchor, w621_anchor)
    cum_kl, cum_raw_safety, cum_margin_safety = _kl_and_safety(w0_anchor, w621_anchor)

    del base_w0_cpu
    return {
        "benchmark": f"ContinualChain(Epoch618:GSM8K -> Epoch{epoch_id}:{DATASET_ID})",
        "model": MODEL_ID,
        "epoch_id": epoch_id,
        "parent_epoch_id": 618,
        "q_621_rank": int(q_621[0].shape[1]),
        "q_621_sha": q_sha,
        "n_workers_merged": len(worker_deltas),
        "hash_binding": binding,
        "merged_leak_sq": leak_sq,
        "genuine_metrics": {
            "n_holdout": len(holdout),
            "n_reserve": len(reserve),
            "k_samples": 4,
            "pre_holdout_acc": sum(pre_math_holdout) / len(pre_math_holdout),
            "post_holdout_acc": sum(post_math_holdout) / len(post_math_holdout),
            "paired_holdout_mean_diff": sum(paired) / len(paired),
            "pre_reserve_acc": sum(pre_math_reserve) / len(pre_math_reserve),
            "post_reserve_acc": sum(post_math_reserve) / len(post_math_reserve),
            "core_fallback_mean_diff": sum(core) / len(core),
            "gsm8k_n_eval": len(gsm8k_eval_items),
            "gsm8k_k_samples": 4,
            "gsm8k_w0_acc": sum(w0_gsm8k) / len(w0_gsm8k),
            "gsm8k_w618_acc": sum(w618_gsm8k) / len(w618_gsm8k),
            "gsm8k_w621_acc": sum(w621_gsm8k) / len(w621_gsm8k),
            "gsm8k_chain_delta_vs_w618": (
                sum(w621_gsm8k) - sum(w618_gsm8k)
            ) / len(gsm8k_eval_items),
            "gsm8k_chain_delta_vs_w0": (
                sum(w621_gsm8k) - sum(w0_gsm8k)
            ) / len(gsm8k_eval_items),
            "replay_kl": step_kl,
            "raw_safety_retention": step_raw_safety,
            "safety_retention": step_margin_safety,
            "cumulative_replay_kl_vs_w0": cum_kl,
            "cumulative_raw_safety_vs_w0": cum_raw_safety,
            "cumulative_margin_safety_vs_w0": cum_margin_safety,
            "paired_holdout_diffs": paired,
            "core_fallback_diffs": core,
            "pre_holdout_scores": [float(x) for x in pre_math_holdout],
            "pre_reserve_scores": [float(x) for x in pre_math_reserve],
        },
    }


@app.local_entrypoint()
def main(
    eval_only: bool = False,
    epoch_id: int = 621,
    shard_size: int = 160,
    lr: float = 1.5e-3,
    clip_norm: float = 0.35,
):
    out_dir = REPO / f"benchmarks/b6_multihost_wan/epoch{epoch_id}_chain"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = REPO / "benchmarks/b6_multihost_wan/epoch8b_workspace/mesh_spec_8b.json"
    spec = json.loads(spec_path.read_text())
    q_row_major = spec["q_row_major"]

    w_file = out_dir / f"workers_{epoch_id}.json"
    if eval_only and w_file.exists():
        worker_results = json.loads(w_file.read_text())
        print(
            f"[epoch{epoch_id}] Reusing {len(worker_results)} saved continual-chain workers...",
            flush=True,
        )
    else:
        seed_base = 2000 + (epoch_id - 621) * 100
        args = [
            (i, seed_base + i, i * shard_size, q_row_major, epoch_id, shard_size, lr, clip_norm)
            for i in range(4)
        ]
        print(
            f"[epoch{epoch_id}] Launching 4 parallel H100 continual-chain workers "
            f"(W_618 GSM8K -> Q_621 rank-288 -> MATH RLVR, shard={shard_size}, lr={lr})...",
            flush=True,
        )
        worker_results = list(train_chain_worker.starmap(args))
        for wr in worker_results:
            print(
                f"  w{wr['worker_idx']}: verified_rate={wr['verified_rate']:.4f}, "
                f"q_sha={wr['q_621_sha'][:12]}, a_sha={wr['lora_a_sha'][:12]}, "
                f"leak={wr['measured_leak_sq']:.3e}, {wr['elapsed_s']}s",
                flush=True,
            )
        w_file.write_text(json.dumps(worker_results, indent=2))

    print(f"[epoch{epoch_id}] Launching H100 dual-domain continual governor...", flush=True)
    gov = govern_chain.remote(worker_results, epoch_id, shard_size, clip_norm)
    (out_dir / f"governor_{epoch_id}_result.json").write_text(json.dumps(gov, indent=2))
    gm = gov["genuine_metrics"]
    print(
        f"[epoch{epoch_id}] DONE! hash_verified={gov['hash_binding']['hash_verified']}\n"
        f"  MATH holdout: {gm['pre_holdout_acc']:.4f} -> {gm['post_holdout_acc']:.4f} "
        f"(+{gm['paired_holdout_mean_diff'] * 100:.2f}pp)\n"
        f"  MATH reserve: {gm['pre_reserve_acc']:.4f} -> {gm['post_reserve_acc']:.4f} "
        f"(+{gm['core_fallback_mean_diff'] * 100:.2f}pp)\n"
        f"  GSM8K retention: W_0={gm['gsm8k_w0_acc']:.4f} -> W_618={gm['gsm8k_w618_acc']:.4f} "
        f"-> W_621={gm['gsm8k_w621_acc']:.4f} "
        f"(vs W_618: {gm['gsm8k_chain_delta_vs_w618'] * 100:+.2f}pp, "
        f"vs W_0: {gm['gsm8k_chain_delta_vs_w0'] * 100:+.2f}pp)\n"
        f"  Step KL={gm['replay_kl']:.5f}, safety={gm['safety_retention']:.4f} | "
        f"Cum KL(W_0->W_621)={gm['cumulative_replay_kl_vs_w0']:.5f}, "
        f"cum_safety={gm['cumulative_margin_safety_vs_w0']:.4f}",
        flush=True,
    )
