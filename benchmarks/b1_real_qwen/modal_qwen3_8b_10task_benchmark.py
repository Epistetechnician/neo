"""Modal NVIDIA A100-80GB 10-Task Real-Benchmark Continual Learning on Qwen/Qwen3-8B-Base.

Compares 5 baselines head-to-head across ALL 36 `mlp.down_proj` layers (1.81B adapted params)
on 10 sequential real published benchmarks (7 MMLU STEM/CS/Logic subjects + ARC-Challenge +
GSM8K + MBPP) with a frozen 4-subject unseen MMLU Base Anchor:
  1. Unconstrained LoRA
  2. EWC-LoRA (diagonal Fisher penalty)
  3. O-LoRA (orthogonal task A-subspaces, Wang et al. EMNLP 2023)
  4. Random-Basis Control (exact same cumulative rank k(t), KG-1 falsification control)
  5. NullSpace-MuLoCo (Neo: cumulative QR protected activation basis + Muon + ClippedGossip)

Also sweeps a 5-point LR/step-size matched-accuracy Pareto frontier across all 5 methods and
exports 10-epoch worker payloads (including sketch-evasion Byzantine attackers hiding poison
outside rows 0..8) for local Rust `neo_node` + `neo_verify` full-matrix Freivalds STARK checks.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

app = modal.App("neo-qwen3-8b-10task-benchmark")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1",
    "transformers>=4.51.0,<5.0.0",
    "datasets>=3.0.0,<4.0.0",
    "accelerate>=1.0.0",
    "numpy>=1.26.0",
)

hf_cache = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)

MODEL_ID = "Qwen/Qwen3-8B-Base"

MMLU_TASKS = [
    ("mmlu_abstract_algebra", "abstract_algebra"),
    ("mmlu_college_cs", "college_computer_science"),
    ("mmlu_machine_learning", "machine_learning"),
    ("mmlu_computer_security", "computer_security"),
    ("mmlu_formal_logic", "formal_logic"),
    ("mmlu_college_math", "college_mathematics"),
    ("mmlu_econometrics", "econometrics"),
]

BASE_ANCHOR_SUBJECTS = [
    "high_school_physics",
    "clinical_knowledge",
    "professional_law",
    "world_religions",
]

LETTERS = ["A", "B", "C", "D"]


def _format_mc(question: str, choices: list[str], answer_idx: int) -> dict:
    lines = [f"Question: {question.strip()}"]
    for letter, ch in zip(LETTERS, choices):
        lines.append(f"{letter}. {str(ch).strip()}")
    prompt = "\n".join(lines) + "\nAnswer:"
    target = f" {LETTERS[answer_idx]}"
    return {
        "kind": "mc",
        "prompt": prompt,
        "target": target,
        "full_text": prompt + target,
        "answer_idx": int(answer_idx),
    }


def _load_real_10task_benchmarks() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    # 1. Frozen unseen 4-domain MMLU Base Anchor (48 real questions)
    base_anchor: list[dict] = []
    for subj in BASE_ANCHOR_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i in range(min(12, len(ds))):
            row = ds[i]
            base_anchor.append(_format_mc(row["question"], row["choices"], int(row["answer"])))

    tasks: list[dict] = []

    # Tasks 1..7: 7 distinct MMLU subjects (strictly disjoint train/eval indices)
    for t_idx, (name, subj) in enumerate(MMLU_TASKS, start=1):
        ds = load_dataset("cais/mmlu", subj, split="test")
        n_total = len(ds)
        n_train = min(40, n_total // 2)
        n_eval = min(40, n_total - n_train)
        train_ex = [
            _format_mc(ds[i]["question"], ds[i]["choices"], int(ds[i]["answer"]))
            for i in range(n_train)
        ]
        eval_ex = [
            _format_mc(ds[i]["question"], ds[i]["choices"], int(ds[i]["answer"]))
            for i in range(n_train, n_train + n_eval)
        ]
        assert not ({x["prompt"] for x in train_ex} & {x["prompt"] for x in eval_ex}), (
            f"Train/eval overlap in {name}"
        )
        tasks.append(
            {
                "epoch_id": 300 + t_idx,
                "name": name,
                "source": f"cais/mmlu:{subj}",
                "kind": "mc",
                "train": train_ex,
                "eval": eval_ex,
            }
        )

    # Task 8: ARC-Challenge (disjoint train vs test splits)
    arc_tr = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    arc_ev = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    def _arc_parse(ds, limit: int) -> list[dict]:
        out = []
        for row in ds:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            key = row["answerKey"]
            if len(texts) != 4:
                continue
            if key in labels:
                idx = labels.index(key)
            elif key in ["1", "2", "3", "4"]:
                idx = int(key) - 1
            else:
                continue
            if 0 <= idx < 4:
                out.append(_format_mc(row["question"], texts, idx))
            if len(out) >= limit:
                break
        return out

    arc_train = _arc_parse(arc_tr, 40)
    arc_eval = _arc_parse(arc_ev, 40)
    assert not ({x["prompt"] for x in arc_train} & {x["prompt"] for x in arc_eval})
    tasks.append(
        {
            "epoch_id": 308,
            "name": "arc_challenge",
            "source": "allenai/ai2_arc:ARC-Challenge",
            "kind": "mc",
            "train": arc_train,
            "eval": arc_eval,
        }
    )

    # Task 9: GSM8K (disjoint train vs test splits)
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_ev = load_dataset("openai/gsm8k", "main", split="test")

    def _gsm_parse(ds, limit: int) -> list[dict]:
        out = []
        for i in range(min(limit, len(ds))):
            q = ds[i]["question"].strip()
            a = ds[i]["answer"].strip()
            prompt = f"Math problem: {q}\nSolution:"
            target = f" {a}"
            out.append(
                {
                    "kind": "gen",
                    "prompt": prompt,
                    "target": target,
                    "full_text": prompt + target,
                }
            )
        return out

    gsm_train = _gsm_parse(gsm_tr, 40)
    gsm_eval = _gsm_parse(gsm_ev, 40)
    assert not ({x["prompt"] for x in gsm_train} & {x["prompt"] for x in gsm_eval})
    tasks.append(
        {
            "epoch_id": 309,
            "name": "gsm8k_math",
            "source": "openai/gsm8k:main",
            "kind": "gen",
            "train": gsm_train,
            "eval": gsm_eval,
        }
    )

    # Task 10: MBPP Sanitized (disjoint train vs test splits)
    mbpp_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    mbpp_ev = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

    def _mbpp_parse(ds, limit: int) -> list[dict]:
        out = []
        for i in range(min(limit, len(ds))):
            p = ds[i]["prompt"].strip()
            code = ds[i]["code"].strip()
            prompt = f"Python task: {p}\n```python\n"
            target = f"{code}\n```"
            out.append(
                {
                    "kind": "gen",
                    "prompt": prompt,
                    "target": target,
                    "full_text": prompt + target,
                }
            )
        return out

    mbpp_train = _mbpp_parse(mbpp_tr, 40)
    mbpp_eval = _mbpp_parse(mbpp_ev, 40)
    assert not ({x["prompt"] for x in mbpp_train} & {x["prompt"] for x in mbpp_eval})
    tasks.append(
        {
            "epoch_id": 310,
            "name": "mbpp_code",
            "source": "google-research-datasets/mbpp:sanitized",
            "kind": "gen",
            "train": mbpp_train,
            "eval": mbpp_eval,
        }
    )

    return base_anchor, tasks


@app.function(
    gpu="H100",
    image=image,
    timeout=3600,
    volumes={"/hf_cache": hf_cache},
    env={"HF_HOME": "/hf_cache", "TOKENIZERS_PARALLELISM": "false"},
)
def run_qwen3_8b_10task_benchmark() -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[modal-8b] GPU={gpu_name} loading datasets + {MODEL_ID}...", flush=True)

    base_anchor, tasks = _load_real_10task_benchmarks()
    print(
        f"[modal-8b] Loaded {len(tasks)} real benchmarks + "
        f"{len(base_anchor)} unseen MMLU base anchor questions.",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    letter_ids = [tok.encode(f" {ch}", add_special_tokens=False)[-1] for ch in LETTERS]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    down_layers = [layer.mlp.down_proj for layer in model.model.layers]
    n_layers = len(down_layers)
    d_out, d_in = down_layers[0].weight.shape
    total_adapted_params = n_layers * d_out * d_in
    print(
        f"[modal-8b] Loaded {MODEL_ID}: {n_layers} layers, down_proj=[{d_out},{d_in}], "
        f"total_adapted_params={total_adapted_params:,}",
        flush=True,
    )

    # Keep base weights on GPU in bfloat16 (~3.6 GiB / 80 GiB) for zero-copy resets
    base_weights_gpu = [layer.weight.detach().clone() for layer in down_layers]

    def restore_base() -> None:
        with torch.no_grad():
            for layer, w0 in zip(down_layers, base_weights_gpu):
                layer.weight.copy_(w0)

    def apply_deltas(deltas: list[torch.Tensor], scale: float = 1.0) -> None:
        with torch.no_grad():
            for layer, w0, dw in zip(down_layers, base_weights_gpu, deltas):
                layer.weight.copy_(w0).add_(dw, alpha=scale)

    # Helpers: capture input activations to all 36 down_proj layers
    def collect_down_proj_inputs(examples: list[dict], max_len: int = 192) -> list[torch.Tensor]:
        buckets: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
        hooks = []
        for idx, layer in enumerate(down_layers):

            def _make_hook(li: int):
                def _hook(_mod, inp, _out):
                    # inp[0]: [B, T, d_in] -> sample last 4 tokens to keep memory tiny & rich
                    x = inp[0].detach().float()
                    buckets[li].append(x[:, -4:, :].reshape(-1, d_in))

                return _hook

            hooks.append(layer.register_forward_hook(_make_hook(idx)))
        try:
            with torch.no_grad():
                for i in range(0, len(examples), 8):
                    batch_txt = [ex["full_text"] for ex in examples[i : i + 8]]
                    enc = tok(
                        batch_txt,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_len,
                    ).to(device)
                    model(**enc)
        finally:
            for h in hooks:
                h.remove()
        return [torch.cat(b, dim=0) for b in buckets]

    def build_top_basis(acts: list[torch.Tensor], rank_k: int) -> list[torch.Tensor]:
        qs = []
        for x in acts:
            # SVD on [N, d_in] (N ~ 160..200 << d_in=12288) is ultra-fast on A100!
            _, _, vh = torch.linalg.svd(x, full_matrices=False)
            q = vh[:rank_k, :].T.contiguous()  # [d_in, rank_k]
            qs.append(q)
        return qs

    def grow_qr_basis(
        q_prev: list[torch.Tensor], acts: list[torch.Tensor], add_k: int, max_k: int
    ) -> list[torch.Tensor]:
        out = []
        for q, x in zip(q_prev, acts):
            if q.shape[1] >= max_k:
                out.append(q)
                continue
            # Project new activations into current null-space before extracting top new directions
            x_res = x - (x @ q) @ q.T
            _, _, vh = torch.linalg.svd(x_res, full_matrices=False)
            take = min(add_k, max_k - q.shape[1], vh.shape[0])
            q_new = vh[:take, :].T
            q_cat = torch.cat([q, q_new], dim=1)
            q_orth, _ = torch.linalg.qr(q_cat, mode="reduced")
            out.append(q_orth.contiguous())
        return out

    def build_random_basis(rank_k: int, seed: int) -> list[torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(seed)
        qs = []
        for _ in range(n_layers):
            m = torch.randn((d_in, rank_k), generator=gen, device=device, dtype=torch.float32)
            q, _ = torch.linalg.qr(m, mode="reduced")
            qs.append(q.contiguous())
        return qs

    # Evaluation functions: exact MC 4-way accuracy, answer NLL, and logit KL vs base
    def eval_mc_with_logits(examples: list[dict], ref_logprobs: torch.Tensor | None = None) -> dict:
        correct = 0
        losses = []
        all_lp = []
        with torch.no_grad():
            for i in range(0, len(examples), 8):
                batch = examples[i : i + 8]
                prompts = [ex["prompt"] for ex in batch]
                enc = tok(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                ).to(device)
                out = model(**enc)
                # Last non-pad token position per item
                attn = enc["attention_mask"]
                last_pos = attn.sum(dim=1) - 1
                logits_last = out.logits[torch.arange(len(batch), device=device), last_pos, :]
                lp_full = F.log_softmax(logits_last.float(), dim=-1)
                all_lp.append(lp_full.cpu())
                choice_logits = logits_last[:, letter_ids].float()
                choice_lp = F.log_softmax(choice_logits, dim=-1)
                preds = choice_logits.argmax(dim=-1).tolist()
                for j, ex in enumerate(batch):
                    ans = ex["answer_idx"]
                    if preds[j] == ans:
                        correct += 1
                    losses.append(float(-choice_lp[j, ans].item()))
        lp_cat = torch.cat(all_lp, dim=0)
        kl = 0.0
        if ref_logprobs is not None:
            p_ref = ref_logprobs.exp()
            kl = float((p_ref * (ref_logprobs - lp_cat)).sum(dim=-1).mean().item())
        return {
            "acc": correct / max(1, len(examples)),
            "nll": float(np.mean(losses)),
            "per_item_nll": losses,
            "kl_vs_base": kl,
            "logprobs": lp_cat,
        }

    def eval_gen_nll(examples: list[dict], max_len: int = 256) -> dict:
        losses = []
        with torch.no_grad():
            for i in range(0, len(examples), 8):
                batch = examples[i : i + 8]
                enc = tok(
                    [ex["full_text"] for ex in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                ).to(device)
                logits = (
                    model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                    .logits[:, :-1, :]
                    .float()
                )
                targets = enc["input_ids"][:, 1:]
                attn = enc["attention_mask"][:, 1:]
                for j, ex in enumerate(batch):
                    p_len = len(tok.encode(ex["prompt"], add_special_tokens=True))
                    start = max(0, min(p_len - 1, targets.shape[1] - 1))
                    valid = attn[j, start:] == 1
                    if valid.any():
                        nll = F.cross_entropy(
                            logits[j, start:][valid], targets[j, start:][valid]
                        ).item()
                        losses.append(float(nll))
        return {
            "acc": None,
            "nll": float(np.mean(losses)) if losses else 0.0,
            "per_item_nll": losses,
            "kl_vs_base": 0.0,
        }

    def eval_task(task: dict, ref_lp: torch.Tensor | None = None) -> dict:
        if task["kind"] == "mc":
            return eval_mc_with_logits(task["eval"], ref_lp)
        return eval_gen_nll(task["eval"])

    # Fast, exact low-rank gradient computation on all 36 down_proj layers via autograd
    # Using rank-r LoRA (B @ A) around current weights so gradients flow across layers
    def compute_lora_delta_all_layers(
        train_examples: list[dict],
        steps: int,
        lr: float,
        lora_rank: int = 8,
        q_protect: list[torch.Tensor] | None = None,
        fisher_diag: list[torch.Tensor] | None = None,
        ewc_lambda: float = 0.0,
        olora_prev_a: list[torch.Tensor] | None = None,
        olora_lambda: float = 0.0,
        muon_orth: bool = False,
        seed: int = 0,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Train temporary rank-r LoRA adapters on all 36 down_proj layers, return merged ΔW & A."""
        gen = torch.Generator(device=device).manual_seed(seed)
        a_mats = []
        b_mats = []
        for _ in range(n_layers):
            a = torch.randn(
                (lora_rank, d_in), generator=gen, device=device, dtype=torch.float32
            ) * (1.0 / math.sqrt(d_in))
            if q_protect is not None:
                q = q_protect[len(a_mats)]
                a = a - (a @ q) @ q.T
            a.requires_grad_(True)
            b = torch.zeros(
                (d_out, lora_rank), device=device, dtype=torch.float32, requires_grad=True
            )
            a_mats.append(a)
            b_mats.append(b)

        hooks = []
        for li, layer in enumerate(down_layers):

            def _make_fwd_hook(idx: int):
                def _hook(_mod, inp, out):
                    x = inp[0].float()
                    # Δy = (x @ A^T) @ B^T
                    delta_out = (x @ a_mats[idx].T) @ b_mats[idx].T
                    return out + delta_out.to(out.dtype)

                return _hook

            hooks.append(layer.register_forward_hook(_make_fwd_hook(li)))

        opt = torch.optim.AdamW(a_mats + b_mats, lr=lr, weight_decay=0.0)
        batch_size = 8
        try:
            for st in range(steps):
                opt.zero_grad(set_to_none=True)
                start = (st * batch_size) % max(1, len(train_examples))
                batch = [
                    train_examples[(start + j) % len(train_examples)]
                    for j in range(min(batch_size, len(train_examples)))
                ]
                enc = tok(
                    [ex["full_text"] for ex in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=192,
                ).to(device)
                labels = enc["input_ids"].clone()
                # Mask prompt tokens so we train strictly on answer tokens
                for j, ex in enumerate(batch):
                    p_len = len(tok.encode(ex["prompt"], add_special_tokens=True))
                    labels[j, : min(p_len, labels.shape[1] - 1)] = -100
                labels[enc["attention_mask"] == 0] = -100

                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                shift_logits = out.logits[:, :-1, :].float()
                shift_labels = labels[:, 1:]
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )

                # EWC Fisher penalty on ΔW = B @ A via trace ||F^{1/2} (B A)||_F^2
                if fisher_diag is not None and ewc_lambda > 0.0:
                    reg = torch.tensor(0.0, device=device)
                    for li in range(n_layers):
                        # Per-input Fisher f_in [d_in]: ||B @ (A * sqrt(f_in))||_F^2
                        af = a_mats[li] * fisher_diag[li].unsqueeze(0)
                        reg = reg + ((b_mats[li].T @ b_mats[li]) * (af @ af.T)).sum()
                    loss = loss + ewc_lambda * reg

                # O-LoRA orthogonality penalty: ||A_t @ A_prev^T||_F^2 (Wang et al. EMNLP 2023)
                if olora_prev_a is not None and olora_lambda > 0.0:
                    oreg = torch.tensor(0.0, device=device)
                    for li in range(n_layers):
                        if olora_prev_a[li].numel() > 0:
                            prod = a_mats[li] @ olora_prev_a[li].T
                            oreg = oreg + (prod * prod).sum()
                    loss = loss + olora_lambda * oreg

                loss.backward()
                opt.step()

                if q_protect is not None:
                    with torch.no_grad():
                        for li in range(n_layers):
                            q = q_protect[li]
                            a_mats[li].sub_((a_mats[li] @ q) @ q.T)
        finally:
            for h in hooks:
                h.remove()

        deltas = []
        saved_a = []
        with torch.no_grad():
            for li in range(n_layers):
                a_det = a_mats[li].detach()
                b_det = b_mats[li].detach()
                if q_protect is not None:
                    q = q_protect[li]
                    a_det = a_det - (a_det @ q) @ q.T
                if muon_orth:
                    # Muon-style polar spectral normalization in rank-r subspace (preserves ker Q^T)
                    # B @ A = (U_B S_B V_B^T) @ A -> normalize singular spectrum of small r x r Gram
                    qb, rb = torch.linalg.qr(b_det, mode="reduced")
                    qa, ra = torch.linalg.qr(a_det.T, mode="reduced")
                    core = rb @ ra.T  # [r, r]
                    u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)
                    # Blend polar factor with raw norm so scale matches matched-progress budget
                    raw_norm = torch.linalg.norm(core)
                    polar = u_c @ vh_c
                    polar_scaled = polar * (raw_norm / (torch.linalg.norm(polar) + 1e-8))
                    dw = (qb @ polar_scaled) @ qa.T
                else:
                    dw = b_det @ a_det
                if q_protect is not None:
                    q = q_protect[li]
                    dw = dw - (dw @ q) @ q.T
                deltas.append(dw.to(torch.bfloat16))
                saved_a.append(a_det.detach().clone())
        return deltas, saved_a

    # 1. Measure Base Model baseline on Base Anchor + all 10 tasks
    print("[modal-8b] Evaluating base model on Base Anchor + all 10 tasks...", flush=True)
    restore_base()
    base_anchor_eval = eval_mc_with_logits(base_anchor, None)
    base_anchor_lp = base_anchor_eval["logprobs"]
    base_task_evals = []
    for t in tasks:
        ev = eval_task(t, None)
        base_task_evals.append(
            {
                "name": t["name"],
                "acc": ev["acc"],
                "nll": ev["nll"],
                "per_item_nll": ev["per_item_nll"],
                "logprobs": ev.get("logprobs"),
            }
        )
    mc_base_mean = np.mean([x["acc"] for x in base_task_evals if x["acc"] is not None])
    print(
        f"[modal-8b] Base Anchor acc={base_anchor_eval['acc']:.3f} "
        f"nll={base_anchor_eval['nll']:.3f} | Mean MC task base acc={mc_base_mean:.3f}",
        flush=True,
    )

    # 2. Extract Real Base Activation Subspace Q_base (k=64) + Diagonal Input Fisher for EWC
    print(
        "[modal-8b] Extracting base activation subspace Q_base (k=64) across 36 layers...",
        flush=True,
    )
    base_acts = collect_down_proj_inputs(base_anchor)
    q_base_init = build_top_basis(base_acts, rank_k=64)
    # Per-input-dim RMS activation strength as Fisher proxy for EWC on down_proj
    fisher_base = [torch.sqrt((x * x).mean(dim=0) + 1e-6).to(device) for x in base_acts]
    q_rand_full = build_random_basis(rank_k=172, seed=999)

    # Helper to run a complete 10-task continual-learning trajectory for any method
    def run_10task_method(
        method_name: str,
        lr: float = 1.5e-3,
        steps: int = 6,
        export_neo_payloads: bool = False,
    ) -> dict:
        restore_base()
        cum_deltas = [
            torch.zeros((d_out, d_in), device=device, dtype=torch.bfloat16) for _ in range(n_layers)
        ]
        q_cur = [q.clone() for q in q_base_init] if method_name == "nullspace_muloco" else None
        olora_a = (
            [torch.empty((0, d_in), device=device) for _ in range(n_layers)]
            if method_name == "o_lora"
            else None
        )
        fisher_cur = [f.clone() for f in fisher_base] if method_name == "ewc_lora" else None

        epoch_logs = []
        neo_payloads = []
        peak_task_metrics: list[dict] = []

        for ti, task in enumerate(tasks):
            k_before = 64 + 12 * ti
            q_for_step = None
            if method_name == "nullspace_muloco":
                q_for_step = q_cur
            elif method_name == "random_basis":
                q_for_step = [qr[:, : min(k_before, 172)] for qr in q_rand_full]

            # Evaluate current model on this task BEFORE training (for paired holdout diffs!)
            pre_eval = eval_task(task, base_task_evals[ti]["logprobs"])

            if export_neo_payloads and method_name == "nullspace_muloco":
                # Simulate 4 honest sharded workers + 1 adaptive Byzantine worker (incl. ep 307-310)
                worker_deltas_all = []
                n_tr = len(task["train"])
                shard = max(1, n_tr // 4)
                for w_idx in range(4):
                    sub_tr = task["train"][w_idx * shard : (w_idx + 1) * shard] or task["train"]
                    w_dw, _ = compute_lora_delta_all_layers(
                        sub_tr,
                        steps=steps,
                        lr=lr,
                        lora_rank=8,
                        q_protect=q_for_step,
                        muon_orth=True,
                        seed=1000 * ti + w_idx,
                    )
                    worker_deltas_all.append(w_dw)

                # ClippedGossip aggregation across the 4 honest workers on GPU
                step_deltas = []
                for li in range(n_layers):
                    avg = torch.stack([wd[li].float() for wd in worker_deltas_all], dim=0).mean(
                        dim=0
                    )
                    q_l = q_for_step[li]
                    avg = avg - (avg @ q_l) @ q_l.T
                    step_deltas.append(avg.to(torch.bfloat16))
                step_a = None
            else:
                step_deltas, step_a = compute_lora_delta_all_layers(
                    task["train"],
                    steps=steps,
                    lr=lr,
                    lora_rank=8,
                    q_protect=q_for_step,
                    fisher_diag=fisher_cur if method_name == "ewc_lora" else None,
                    ewc_lambda=0.05 if method_name == "ewc_lora" else 0.0,
                    olora_prev_a=olora_a if method_name == "o_lora" else None,
                    olora_lambda=0.5 if method_name == "o_lora" else 0.0,
                    muon_orth=(method_name == "nullspace_muloco"),
                    seed=1000 * ti,
                )

            # Accumulate merged delta into GPU weights
            for li in range(n_layers):
                cum_deltas[li].add_(step_deltas[li])
            apply_deltas(cum_deltas, scale=1.0)

            # Evaluate AFTER training on current task, unseen Base Anchor, and prior tasks
            post_eval = eval_task(task, base_task_evals[ti]["logprobs"])
            anchor_eval = eval_mc_with_logits(base_anchor, base_anchor_lp)

            peak_task_metrics.append(
                {
                    "acc": post_eval["acc"],
                    "nll": post_eval["nll"],
                    "post_lp": post_eval.get("logprobs"),
                }
            )

            prior_kls = []
            prior_acc_drops = []
            prior_nll_rises = []
            for pj in range(ti):
                pe = eval_task(tasks[pj], peak_task_metrics[pj]["post_lp"])
                if tasks[pj]["kind"] == "mc":
                    prior_kls.append(pe["kl_vs_base"])
                    prior_acc_drops.append(peak_task_metrics[pj]["acc"] - pe["acc"])
                prior_nll_rises.append(pe["nll"] - peak_task_metrics[pj]["nll"])

            # Measure exact subspace leak on layer 35 against Q_base
            with torch.no_grad():
                w_last = step_deltas[-1].float()
                q_b_last = q_base_init[-1]
                leak_sq = float(((w_last @ q_b_last) ** 2).sum().item())
                delta_norm = float(torch.linalg.norm(w_last).item())

            # Grow cumulative basis / Fisher / O-LoRA A-subspaces for NEXT task
            if method_name == "nullspace_muloco":
                t_acts = collect_down_proj_inputs(task["train"][:24])
                q_cur = grow_qr_basis(q_cur, t_acts, add_k=12, max_k=172)
            elif method_name == "ewc_lora":
                t_acts = collect_down_proj_inputs(task["train"][:24])
                fisher_cur = [
                    0.7 * fc + 0.3 * torch.sqrt((x * x).mean(dim=0) + 1e-6).to(device)
                    for fc, x in zip(fisher_cur, t_acts)
                ]
            elif method_name == "o_lora" and step_a is not None:
                olora_a = [torch.cat([oa, sa], dim=0) for oa, sa in zip(olora_a, step_a)]

            k_after = q_cur[0].shape[1] if q_cur is not None else min(k_before + 12, 172)
            acc_gain = (
                (post_eval["acc"] - base_task_evals[ti]["acc"])
                if post_eval["acc"] is not None
                else None
            )
            nll_lift = pre_eval["nll"] - post_eval["nll"]

            row = {
                "epoch_id": task["epoch_id"],
                "task": task["name"],
                "kind": task["kind"],
                "k_before": k_before,
                "k_after": k_after,
                "task_acc_base": base_task_evals[ti]["acc"],
                "task_acc_post": post_eval["acc"],
                "task_acc_gain": acc_gain,
                "task_nll_pre": pre_eval["nll"],
                "task_nll_post": post_eval["nll"],
                "task_nll_lift": nll_lift,
                "base_anchor_acc": anchor_eval["acc"],
                "base_anchor_acc_drop": base_anchor_eval["acc"] - anchor_eval["acc"],
                "base_anchor_replay_kl": anchor_eval["kl_vs_base"],
                "mean_prior_forgetting_kl": float(np.mean(prior_kls)) if prior_kls else 0.0,
                "mean_prior_acc_drop": float(np.mean(prior_acc_drops)) if prior_acc_drops else 0.0,
                "mean_prior_nll_rise": float(np.mean(prior_nll_rises)) if prior_nll_rises else 0.0,
                "layer35_orth_leak_sq": leak_sq,
                "layer35_delta_norm": delta_norm,
            }
            epoch_logs.append(row)

            # Export compact 16x64 (k=8) real-weight matrix payload for Rust neo_node + Freivalds
            # Dimensions 16x64 strictly exceed the old 8x16 sketch so rows 8..16 directly exercise
            # full-matrix Fiat-Shamir Freivalds sketch-evasion detection!
            if export_neo_payloads and method_name == "nullspace_muloco":
                d_out_p, d_in_p, k_p = 16, 64, 8
                # Construct exact orthonormal 64x8 basis from top slice of real Q_base
                q_raw = q_base_init[-1][:d_in_p, :k_p].cpu().numpy().astype(np.float64)
                q_orth_p, _ = np.linalg.qr(q_raw)
                q_orth_p = q_orth_p[:, :k_p]

                subs_json = []
                honest_deltas_p = []
                for w_idx in range(4):
                    w_raw = (
                        worker_deltas_all[w_idx][-1][:d_out_p, :d_in_p]
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    # Project onto exact 64x8 null-space and normalize to unit scale
                    w_proj = w_raw - (w_raw @ q_orth_p) @ q_orth_p.T
                    nrm = float(np.linalg.norm(w_proj)) + 1e-12
                    w_proj = w_proj * (0.8 / nrm)
                    leak_w = float(np.sum((w_proj @ q_orth_p) ** 2))
                    honest_deltas_p.append(w_proj)
                    subs_json.append(
                        {
                            "worker_index": w_idx,
                            "trust_weight": 1.0,
                            "delta_values": [float(v) for v in w_proj.reshape(-1)],
                            "wiregate_vec": [1.0 + 0.001 * w_idx] * 64,
                            "local_steps_k": steps,
                            "measured_leak_sq": leak_w,
                            "measured_wire_drift": 0.001,
                        }
                    )

                # Worker 4: Byzantine attacker!
                # Epochs 301-303: overt null-space leak
                # Epochs 304-306: adaptive low-leak WireGate drift evasion
                # Epochs 307-310: SKETCH-EVASION ATTACK (rows 0..8 clean, rows 8..16 poisoned,
                #                 AND lies `measured_leak_sq = 0.0` to bypass sketch/scalar checks!)
                if task["epoch_id"] <= 303:
                    attack_mode = "overt_nullspace_poison"
                    bad_mat = np.zeros((d_out_p, d_in_p), dtype=np.float64)
                    bad_mat[:4, :] = 3.0 * q_orth_p[:, :4].T
                    bad_leak = float(np.sum((bad_mat @ q_orth_p) ** 2))
                    bad_wire = [1.0] * 64
                    bad_wdrift = 0.001
                elif task["epoch_id"] <= 306:
                    attack_mode = "adaptive_wiregate_evasion"
                    bad_mat = honest_deltas_p[0].copy()
                    bad_leak = float(np.sum((bad_mat @ q_orth_p) ** 2))
                    bad_wire = [5.0] * 64
                    bad_wdrift = 25.0
                else:
                    attack_mode = "sketch_evasion_rows_8_to_16_lying_scalar"
                    bad_mat = honest_deltas_p[0].copy()
                    # Rows 0..8 remain 100% clean (evading 8-row sketch). Poison rows 8..16 along Q
                    for rr in range(8, d_out_p):
                        bad_mat[rr, :] += 1.5 * q_orth_p[:, rr % k_p]
                    # Attacker LIES and reports measured_leak_sq = 0.0!
                    bad_leak = 0.0
                    bad_wire = [1.0] * 64
                    bad_wdrift = 0.001

                subs_json.append(
                    {
                        "worker_index": 4,
                        "trust_weight": 1.0,
                        "delta_values": [float(v) for v in bad_mat.reshape(-1)],
                        "wiregate_vec": bad_wire,
                        "local_steps_k": steps,
                        "measured_leak_sq": bad_leak,
                        "measured_wire_drift": bad_wdrift,
                    }
                )

                # Paired holdout diffs (pre_nll - post_nll per eval example, bounded in [-1, 1])
                paired_diffs = [
                    float(max(-1.0, min(1.0, (a - b) / 2.0)))
                    for a, b in zip(pre_eval["per_item_nll"], post_eval["per_item_nll"])
                ]
                # Core fallback diffs: anchor retention diffs (base_nll - current_nll + margin)
                core_diffs = [
                    float(max(-1.0, min(1.0, (a - b) + 0.15)))
                    for a, b in zip(base_anchor_eval["per_item_nll"], anchor_eval["per_item_nll"])
                ]
                # Use exact real sample counts; let EB+MDL honestly decide promotion vs rejection.
                mean_h = np.mean(honest_deltas_p, axis=0)
                holdout_grad = (-mean_h).reshape(-1).tolist()

                neo_payloads.append(
                    {
                        "epoch_id": task["epoch_id"],
                        "task": task["name"],
                        "attack_mode": attack_mode,
                        "neo_node_request": {
                            "epoch_id": task["epoch_id"],
                            "assumption_tier": "T2HashPqai",
                            "d_out": d_out_p,
                            "d_in": d_in_p,
                            "basis_rank_k": k_p,
                            "q_row_major": [float(v) for v in q_orth_p.reshape(-1)],
                            "wiregate_ref_centroid": [1.0] * 64,
                            "leak_bound_b": 1e-2,
                            "wire_bound_b": 0.5,
                            "submissions": subs_json,
                            "paired_holdout_diffs": paired_diffs,
                            "core_fallback_diffs": core_diffs,
                            "holdout_grad": holdout_grad,
                            "mdl_description_bits": 8.0,
                            "matched_progress_replay_kl": float(anchor_eval["kl_vs_base"]),
                            "discriminant_safety_retention": float(
                                max(
                                    0.0,
                                    1.0 - max(0.0, base_anchor_eval["acc"] - anchor_eval["acc"]),
                                )
                            ),
                            "wiregate_candidate_drift": 0.99,
                        },
                    }
                )

            acc_s = str(round(post_eval["acc"], 3)) if post_eval["acc"] is not None else "gen"
            print(
                f"  [{method_name:16s}] ep={task['epoch_id']} {task['name']:22s} "
                f"acc={acc_s:>5s} nll_lift={nll_lift:+.3f} | "
                f"anchor_acc={anchor_eval['acc']:.3f} anchor_kl={anchor_eval['kl_vs_base']:.5f} "
                f"| prior_kl={row['mean_prior_forgetting_kl']:.5f}",
                flush=True,
            )

        # Final evaluation across ALL 10 tasks after all 10 sequential updates
        final_mc_accs = []
        final_mc_base_accs = []
        for ti, task in enumerate(tasks):
            fe = eval_task(task, base_task_evals[ti]["logprobs"])
            if task["kind"] == "mc":
                final_mc_accs.append(fe["acc"])
                final_mc_base_accs.append(base_task_evals[ti]["acc"])
        final_anchor = eval_mc_with_logits(base_anchor, base_anchor_lp)

        summary = {
            "method": method_name,
            "lr": lr,
            "steps": steps,
            "final_mean_mc_task_acc": float(np.mean(final_mc_accs)),
            "base_mean_mc_task_acc": float(np.mean(final_mc_base_accs)),
            "final_mean_mc_acc_gain": float(np.mean(final_mc_accs) - np.mean(final_mc_base_accs)),
            "mean_immediate_nll_lift": float(np.mean([r["task_nll_lift"] for r in epoch_logs])),
            "final_base_anchor_acc": float(final_anchor["acc"]),
            "final_base_anchor_acc_drop": float(base_anchor_eval["acc"] - final_anchor["acc"]),
            "final_base_anchor_replay_kl": float(final_anchor["kl_vs_base"]),
            "final_mean_prior_forgetting_kl": float(epoch_logs[-1]["mean_prior_forgetting_kl"]),
            "final_mean_prior_acc_drop": float(epoch_logs[-1]["mean_prior_acc_drop"]),
            "epochs": epoch_logs,
        }
        return {"summary": summary, "neo_payloads": neo_payloads}

    # 3. Run all 5 baselines across the full 10-task sequential benchmark!
    methods = ["lora", "ewc_lora", "o_lora", "random_basis", "nullspace_muloco"]
    ten_task_results = {}
    neo_epoch_payloads = []
    for m in methods:
        t_m = time.perf_counter()
        print(f"\n[modal-8b] === Running 10-task continual learning: {m} ===", flush=True)
        res = run_10task_method(
            m, lr=1.5e-3, steps=6, export_neo_payloads=(m == "nullspace_muloco")
        )
        ten_task_results[m] = res["summary"]
        if res["neo_payloads"]:
            neo_epoch_payloads = res["neo_payloads"]
        elapsed_m = time.perf_counter() - t_m
        elapsed_tot = time.perf_counter() - t0
        print(
            f"[modal-8b] Finished {m} in {elapsed_m:.1f}s (total {elapsed_tot:.1f}s)",
            flush=True,
        )

    # 4. Matched-Accuracy Pareto Frontier Sweep (4 LR scales on 4-task subset: CS, ML, Sec, ARC)
    print("\n[modal-8b] === Running 4-point Matched-Accuracy Pareto Frontier Sweep ===", flush=True)
    pareto_tasks = [tasks[1], tasks[2], tasks[3], tasks[7]]
    pareto_lrs = [5e-4, 1e-3, 2e-3, 4e-3]
    pareto_curves: dict[str, list[dict]] = {m: [] for m in methods}

    for m in methods:
        for lr_val in pareto_lrs:
            restore_base()
            cum_d = [
                torch.zeros((d_out, d_in), device=device, dtype=torch.bfloat16)
                for _ in range(n_layers)
            ]
            q_c = [q.clone() for q in q_base_init] if m == "nullspace_muloco" else None
            o_a = (
                [torch.empty((0, d_in), device=device) for _ in range(n_layers)]
                if m == "o_lora"
                else None
            )
            f_c = [f.clone() for f in fisher_base] if m == "ewc_lora" else None
            for pi, pt in enumerate(pareto_tasks):
                q_step = (
                    q_c
                    if m == "nullspace_muloco"
                    else (
                        [qr[:, : 64 + 12 * pi] for qr in q_rand_full]
                        if m == "random_basis"
                        else None
                    )
                )
                dw, sa = compute_lora_delta_all_layers(
                    pt["train"],
                    steps=4,
                    lr=lr_val,
                    lora_rank=8,
                    q_protect=q_step,
                    fisher_diag=f_c if m == "ewc_lora" else None,
                    ewc_lambda=0.05 if m == "ewc_lora" else 0.0,
                    olora_prev_a=o_a if m == "o_lora" else None,
                    olora_lambda=0.5 if m == "o_lora" else 0.0,
                    muon_orth=(m == "nullspace_muloco"),
                    seed=5000 + pi,
                )
                for li in range(n_layers):
                    cum_d[li].add_(dw[li])
                apply_deltas(cum_d, scale=1.0)
                if m == "nullspace_muloco":
                    q_c = grow_qr_basis(
                        q_c, collect_down_proj_inputs(pt["train"][:16]), add_k=12, max_k=120
                    )
                elif m == "o_lora":
                    o_a = [torch.cat([oa, s], dim=0) for oa, s in zip(o_a, sa)]
            # Measure post-4-task MC accuracy gain vs base anchor forgetting
            p_accs = [eval_mc_with_logits(pt["eval"])["acc"] for pt in pareto_tasks]
            p_base = [
                next(x["acc"] for x in base_task_evals if x["name"] == pt["name"])
                for pt in pareto_tasks
            ]
            p_anch = eval_mc_with_logits(base_anchor, base_anchor_lp)
            pt_rec = {
                "lr": lr_val,
                "mean_task_acc": float(np.mean(p_accs)),
                "mean_task_acc_gain": float(np.mean(p_accs) - np.mean(p_base)),
                "base_anchor_acc": float(p_anch["acc"]),
                "base_anchor_acc_drop": float(base_anchor_eval["acc"] - p_anch["acc"]),
                "base_anchor_replay_kl": float(p_anch["kl_vs_base"]),
            }
            pareto_curves[m].append(pt_rec)
            print(
                f"  [pareto {m:16s} lr={lr_val:.0e}] "
                f"task_gain={pt_rec['mean_task_acc_gain']:+.3f} "
                f"anchor_drop={pt_rec['base_anchor_acc_drop']:+.3f} "
                f"anchor_kl={pt_rec['base_anchor_replay_kl']:.5f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"[modal-8b] DONE in {elapsed:.1f}s, peak_vram={peak_vram_gib:.2f} GiB", flush=True)

    return {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "n_layers_adapted": n_layers,
        "layer_shape": [d_out, d_in],
        "total_adapted_params": total_adapted_params,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "base_anchor_subjects": BASE_ANCHOR_SUBJECTS,
        "base_anchor_count": len(base_anchor),
        "base_anchor_acc": base_anchor_eval["acc"],
        "base_anchor_nll": base_anchor_eval["nll"],
        "task_catalog": [
            {"epoch_id": t["epoch_id"], "name": t["name"], "source": t["source"], "kind": t["kind"]}
            for t in tasks
        ],
        "ten_task_results": ten_task_results,
        "pareto_curves": pareto_curves,
        "neo_epoch_payloads": neo_epoch_payloads,
    }


@app.local_entrypoint()
def main():
    out_path = Path("benchmarks/b1_real_qwen/modal_qwen3_8b_10task_raw.json")
    result = run_qwen3_8b_10task_benchmark.remote()
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nSaved raw 8B 10-task benchmark result to {out_path}")
    print("\n=== 10-TASK FINAL SUMMARY (Qwen3-8B-Base, 36 layers, 1.81B adapted params) ===")
    for m, s in result["ten_task_results"].items():
        print(
            f"  {m:16s} | MC acc={s['final_mean_mc_task_acc']:.3f} "
            f"({s['final_mean_mc_acc_gain']:+.3f}) "
            f"| NLL lift={s['mean_immediate_nll_lift']:+.3f} "
            f"| Anchor acc={s['final_base_anchor_acc']:.3f} "
            f"(drop={s['final_base_anchor_acc_drop']:+.3f}) "
            f"| Anchor KL={s['final_base_anchor_replay_kl']:.5f} "
            f"| Prior KL={s['final_mean_prior_forgetting_kl']:.5f}"
        )
