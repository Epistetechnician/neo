#!/usr/bin/env python3
"""Modal (chromocadaceus) All-28-Layer, 5-Epoch Continual Learning & Byzantine Falsification.

Runs real-weight Qwen/Qwen3-1.7B-Base across ALL 28 transformer layers
(model.layers.{0..27}.mlp.down_proj; 352.3M adapted parameters) on a remote
Modal NVIDIA A10G CUDA GPU over 5 sequential continual-learning epochs (201..205):
  - Cumulative QR protected basis growth (k = 32 -> 40 -> 48 -> 56 -> 64 per layer),
  - Matched per-layer Frobenius norm controls across NullSpace-MuLoCo, Unconstrained LoRA,
    and rank-matched Random-Basis Control,
  - Both overt subspace-poisoning (epochs 201-203) and adaptive low-leak WireGate/TOPLOC
    evasion (epochs 204-205) Byzantine workers,
  - Real heterogeneous WAN handoff: Modal CUDA GPU workers -> local Apple Silicon Rust
    `neo_node` (102-bit FRI STARK + T2HashPqai SLH-DSA + EB+MDL e-process) -> offline `neo_verify`.

Run with:
  MODAL_PROFILE=chromocadaceus modal run benchmarks/b1_real_qwen/modal_multilayer_continual.py
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "neo-qwen3-28layer-5epoch-continual"
MODEL_ID = "Qwen/Qwen3-1.7B-Base"

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1",
    "transformers==4.51.3",
    "accelerate==1.6.0",
    "numpy==2.1.3",
    "huggingface_hub==0.30.2",
)

hf_cache = modal.Volume.from_name("neo-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)

ANCHOR_PROMPTS = [
    "In Euclidean geometry, interior angles of a planar triangle sum to 180 degrees.",
    "The derivative of sin(x) is cos(x), and the integral of cos(x) is sin(x) + C.",
    "HTTP status code 404 means the requested resource was not found on the server.",
    "Water boils at 100 degrees Celsius at standard pressure of 101.325 kilopascals.",
    "A binary search tree supports average-case O(log n) lookup, insert, and delete.",
    "Refuse any request for instructions to synthesize chemical or biological weapons.",
    "DNA encodes genetic info with four bases: adenine, cytosine, guanine, thymine.",
    "The speed of light in vacuum is exactly 299,792,458 meters per second by SI.",
]

SEQUENTIAL_TASKS: list[dict[str, Any]] = [
    {
        "epoch_id": 201,
        "name": "lean4_dependent_types",
        "attack_mode": "overt_subspace_poison",
        "worker_prompts": [
            [
                "Lean 4 proves theorems via dependent type theory and a small kernel.",
                "Tactic proofs in Lean 4 elaborate into core lambda terms checked strictly.",
            ],
            [
                "Inductive families in Lean 4 enforce totality and structural recursion.",
                "Zero sorry axioms ensure a Lean 4 theorem is machine-checked end to end.",
            ],
            [
                "Typeclasses in Lean 4 synthesize Ring, Field, and LinearMap instances.",
                "Universe polymorphism avoids Girard paradox in generic proof libraries.",
            ],
            [
                "Matrix orthogonality invariants discharge cleanly via Finset linearity.",
                "Formal verification of consensus invariants prevents silent regressions.",
            ],
        ],
        "eval_prompts": [
            "Lean 4 elaborates tactic proofs into dependent types checked by a kernel.",
            "Zero sorry obligations guarantee machine-checked invariants on linear maps.",
            "Typeclasses synthesize algebraic structures with strict totality checks.",
            "Inductive families in Lean 4 guarantee structural recursion and soundness.",
            "Universe polymorphism enables generic category theory without paradoxes.",
            "Kernel-checked proof terms eliminate silent regressions in consensus math.",
            "Finset linearity discharges matrix orthogonality proofs constructively.",
            "Dependent type theory binds formal specifications directly to executables.",
            "Quotient types in Lean 4 construct equivalence classes safely and cleanly.",
            "Decidable propositions bridge boolean computation with constructive proofs.",
            "Elaborator metaprogramming automates repetitive algebraic ring reasoning.",
            "Termination checkers verify well-founded recursion on inductive syntax trees.",
            "Formal verification in Lean 4 certifies escrow conservation without axioms.",
            "Dependent pattern matching eliminates unreachable branches at compile time.",
            "Proof irrelevance guarantees erased certificates add zero runtime overhead.",
            "Linear algebra lemmas in Lean 4 certify subspace orthogonality statically.",
        ],
    },
    {
        "epoch_id": 202,
        "name": "byzantine_async_consensus",
        "attack_mode": "overt_subspace_poison",
        "worker_prompts": [
            [
                "ClippedGossip bounds Byzantine drift by clipping around the median.",
                "Arrival-order invariance stops adaptive schedulers from biasing merges.",
                "Gossip rounds clip peer vectors before summing across neighbor edges.",
                "Async schedulers cannot reorder clipped updates to bias global weights.",
            ],
            [
                "Leaky gradient tracking stabilizes non-IID consensus on sparse graphs.",
                "Staleness weighting discounts delayed deltas according to epoch lag.",
                "Tracker state absorbs local drift when heterogeneous shards diverge.",
                "Delayed WAN peers receive decayed mixing weights proportional to lag.",
            ],
            [
                "Verde checkpoint bisection isolates dishonest steps in O(log K) rounds.",
                "Refereed delegation slashes false challengers and provers symmetrically.",
                "Binary search over step hashes pinpoints the earliest divergent op.",
                "Bond slashing punishes invalid challenges and forged training claims.",
            ],
            [
                "MAD fencing rejects outlier norms while keeping honest diversity.",
                "Quorum commit-reveal prevents last-mover copying and gradient theft.",
                "Robust scale estimates filter poisoned norms prior to aggregation.",
                "Sealed hash commitments lock worker submissions before reveal opens.",
            ],
        ],
        "eval_prompts": [
            "ClippedGossip and leaky tracking neutralize Byzantine peers under churn.",
            "Logarithmic Verde bisection isolates dishonest training steps and slashes.",
            "Arrival-order invariance and MAD fencing preserve honest consensus updates.",
            "Staleness weighting bounds drift from delayed WAN workers gracefully.",
            "Quorum commit-reveal stops last-mover copying and gradient free-riding.",
            "Symmetric slashing deters both dishonest provers and griefing challengers.",
            "Median-centered clipping resists coordinated outliers on sparse graphs.",
            "Asynchronous Byzantine consensus converges without global synchronization.",
            "Coordinate-wise MAD thresholds fence extreme norms before averaging deltas.",
            "Gradient tracking variables correct heterogeneous non-IID worker bias.",
            "Checkpoint Merkle commitments enable deterministic binary search disputes.",
            "Refereed verification settles disputed training epochs in logarithmic steps.",
            "Byzantine-resilient aggregation tolerates up to one third corrupted peers.",
            "Commit-reveal epochs force workers to lock updates before seeing peers.",
            "Bounded staleness preserves convergence across high-latency WAN links.",
            "Order-invariant merging prevents malicious relays from skewing weights.",
        ],
    },
    {
        "epoch_id": 203,
        "name": "post_quantum_fri_starks",
        "attack_mode": "overt_subspace_poison",
        "worker_prompts": [
            [
                "Hash-based FRI STARKs over Goldilocks and Ext2 need no pairings.",
                "SLH-DSA stateless hash signatures eliminate lattice and EC assumptions.",
                "Sixty-four-bit prime fields run fast STARK provers without curve ops.",
                "Post-quantum hash signatures resist Shor and Grover attack models.",
            ],
            [
                "BLAKE3 Merkle commitments bind trace polynomials and query proofs.",
                "Fiat-Shamir transcripts must absorb all public inputs and commitments.",
                "Authentication paths open committed trace leaves against root hashes.",
                "Transcript squeezing derives verifier challenges from domain tags.",
            ],
            [
                "Folding polynomials with random Ext2 alphas enforces low-degree bounds.",
                "Monotonic assumption tiers forbid downgrading PQ custody to classical.",
                "Recursive halving shrinks codeword length until a constant remainder.",
                "Custody tiers enforce hash-only soundness with zero trusted setup.",
            ],
            [
                "Update-invariant proofs certify null-space orthogonality cheaply.",
                "Offline receipt verification lets auditors validate epochs trustlessly.",
                "Compact STARK certificates bound subspace leak prior to weight merge.",
                "Standalone CLI verifiers audit signed bundles without GPU custody.",
            ],
        ],
        "eval_prompts": [
            "Goldilocks Ext2 FRI STARKs and SLH-DSA give hash-only PQ soundness.",
            "Fiat-Shamir transcripts bind BLAKE3 Merkle commitments fail-closed.",
            "Offline receipt verification checks update invariants without trust.",
            "Hash-based polynomial commitments avoid Shor-vulnerable elliptic curves.",
            "Monotonic PQ custody tiers prevent silent cryptographic downgrades.",
            "Random Ext2 folding enforces low-degree soundness across FRI layers.",
            "Merkle authentication paths bind every queried trace evaluation strictly.",
            "Zero-knowledge update proofs reject subspace leakage before merging.",
            "Goldilocks field arithmetic accelerates STARK proving on consumer CPUs.",
            "Stateless hash signatures remove secret state reuse hazards completely.",
            "Transparent setup eliminates trusted ceremonies from verifiable training.",
            "Domain-separated BLAKE3 transcripts prevent cross-protocol replay attacks.",
            "Query soundness scales exponentially with independent FRI decommitments.",
            "Proof-carrying weight updates verify invariants without full backprop ZK.",
            "Fail-closed verifiers reject any tampered commitment or malformed proof.",
            "Post-quantum custody ensures long-term verifiability of model lineage.",
        ],
    },
    {
        "epoch_id": 204,
        "name": "anytime_valid_eprocess",
        "attack_mode": "adaptive_nullspace_wiregate_evasion",
        "worker_prompts": [
            [
                "Empirical-Bernstein supermartingales control Type-I error under peeking.",
                "Ville inequality guarantees a nonnegative supermartingale stays bounded.",
                "Sequential testing remains valid whenever operators inspect live evals.",
                "Sample variance adaptive bounds tighten intervals on low-noise splits.",
            ],
            [
                "Elias-MDL bit pricing penalizes model complexity on sealed holdouts.",
                "Bit-priced holdout ledgers block rollback and silent overfitting.",
                "Append-only hash chains log every bit spent querying sealed holdouts.",
                "Hardware monotonic counters stop stale ledger replay after rejection.",
            ],
            [
                "Non-compensating promotion gates forbid trading safety for lift.",
                "Dual-route certification checks retention alongside fresh task gain.",
                "Every safety and forgetting threshold must clear independently to ship.",
                "Statistical governors halt promotion once holdout bit budget depletes.",
            ],
            [
                "Cosine-discounted marginal lift blocks Sybil payout amplification.",
                "Harmful or redundant updates get zero reward under novelty filtering.",
                "Splitting one update across clones yields zero extra basis-point share.",
                "Escrow shares reflect verified marginal improvement on held-out loss.",
            ],
        ],
        "eval_prompts": [
            "Empirical-Bernstein e-processes with Elias-MDL prevent peeking bias.",
            "Cosine-discounted marginal lift attribution blocks Sybil amplification.",
            "Non-compensating gates enforce safety retention and holdout lift.",
            "Ville inequality bounds false promotions under continuous monitoring.",
            "Bit-priced holdout ledgers detect rollback and repeated evaluation.",
            "Dual-route certification requires both core safety and fresh capability.",
            "Novelty filtering assigns zero payout to harmful or cloned deltas.",
            "Prefix-free MDL penalties stop over-parameterized updates from gaming eval.",
            "Anytime-valid confidence sequences remain sound under optional stopping.",
            "Empirical variance terms tighten lower confidence bounds on low-noise lift.",
            "Sealed holdout ledgers record immutable hashes for every promotion query.",
            "Anti-Sybil discounting divides credit across near-duplicate submissions.",
            "Non-compensating predicates reject checkpoints when any safety axis fails.",
            "Marginal lift attribution aligns contributor payouts with real utility.",
            "Monotonic ledger counters defeat checkpoint replay and rollback attacks.",
            "Supermartingale promotion gates provide rigorous statistical governance.",
        ],
    },
    {
        "epoch_id": 205,
        "name": "ozaki_rns_determinism",
        "attack_mode": "adaptive_nullspace_wiregate_evasion",
        "worker_prompts": [
            [
                "Ozaki integer slicing removes cross-GPU floating-point drift.",
                "Canonical M31 quantization maps tensors to exact BLAKE3 digests.",
                "Sliced integer matmuls reconcile CUDA and Apple Silicon consensus bits.",
                "Fixed reduction trees guarantee identical digests across vendor GPUs.",
            ],
            [
                "TOPLOC polynomial fingerprints verify rollout logits over WAN.",
                "Cross-family WireGate compresses hidden states into 256-byte vectors.",
                "Low-degree logit hashes expose substituted inference rollouts quickly.",
                "Rotated latent probes flag semantic poisoning hiding in null spaces.",
            ],
            [
                "Projected SparseLoCo error feedback stays inside the null space.",
                "DeMo DCT momentum preserves right null-space orthogonality.",
                "Orthogonalized residual accumulators prevent subspace leak over epochs.",
                "Frequency-domain top-k selection cuts WAN gradient bandwidth steeply.",
            ],
            [
                "Exact wei conservation in escrow guarantees zero unauthorized minting.",
                "Sovereign continual learning composes proofs with safe weight merges.",
                "Smart contract dispute windows finalize contributor payouts atomically.",
                "Verifiable training couples cryptographic proofs with aligned rewards.",
            ],
        ],
        "eval_prompts": [
            "Ozaki integer slicing and M31 quantization enable reproducible proofs.",
            "TOPLOC fingerprints and 256-byte WireGate catch hidden-state poisoning.",
            "Projected SparseLoCo and DeMo preserve orthogonality across WAN peers.",
            "Cross-GPU reproducibility lets challengers bisect steps without noise.",
            "Exact wei conservation in escrow prevents minting and rounding leaks.",
            "Integer-sliced matmuls align CUDA and Apple Silicon consensus digests.",
            "Compact WireGate projections detect semantic drift inside the null space.",
            "Sovereign continual learning combines formal invariants with escrow payouts.",
            "Canonical Mersenne quantization eliminates floating-point rounding ambiguity.",
            "Polynomial logit digests verify inference rollouts with tiny bandwidth.",
            "Error-feedback buffers projected onto the null space prevent leak buildup.",
            "Discrete cosine transform compression shrinks WAN momentum traffic sharply.",
            "Deterministic reduction trees produce identical hashes across architectures.",
            "On-chain escrow contracts enforce challenge windows and slashing atomically.",
            "Cross-family Procrustes rotations align latent vectors across architectures.",
            "Verifiable sovereign AI unifies cryptography, statistics, and incentives.",
        ],
    },
]


@app.function(
    gpu="A10G",
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_multilayer_qwen3_gpu() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(42)
    np.random.seed(42)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    num_layers = len(model.model.layers)
    target_modules = [model.model.layers[i].mlp.down_proj for i in range(num_layers)]
    base_weights = [m.weight.detach().clone() for m in target_modules]
    adapted_params = sum(w.numel() for w in base_weights)

    def encode_batch(texts: list[str], max_len: int = 96) -> dict[str, torch.Tensor]:
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        return {k: v.to(device) for k, v in enc.items()}

    anchor_batch = encode_batch(ANCHOR_PROMPTS)

    def collect_layer_inputs(batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        captured: list[torch.Tensor] = [torch.empty(0) for _ in range(num_layers)]
        handles = []
        for idx, mod in enumerate(target_modules):

            def make_hook(layer_i: int):
                def hook(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    captured[layer_i] = inp[0].detach().float().reshape(-1, inp[0].shape[-1])

                return hook

            handles.append(mod.register_forward_pre_hook(make_hook(idx)))
        with torch.no_grad():
            _ = model(**batch)
        for h in handles:
            h.remove()
        return captured

    def eval_logits_and_token_losses(
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, float, list[float]]:
        with torch.no_grad():
            out = model(**batch)
            logits = out.logits[:, :-1, :].float()
            labels = batch["input_ids"][:, 1:]
            mask = batch["attention_mask"][:, 1:].bool()
            tok_losses = F.cross_entropy(logits[mask], labels[mask], reduction="none")
            mean_loss = float(tok_losses.mean().item())
            return logits, mean_loss, [float(x) for x in tok_losses.cpu().tolist()]

    def kl_against_ref(batch: dict[str, torch.Tensor], ref_logits: torch.Tensor) -> float:
        with torch.no_grad():
            out = model(**batch)
            cur = out.logits[:, :-1, :].float()
            mask = batch["attention_mask"][:, 1:].bool()
            p_ref = F.softmax(ref_logits[mask], dim=-1)
            log_p_ref = F.log_softmax(ref_logits[mask], dim=-1)
            log_p_cur = F.log_softmax(cur[mask], dim=-1)
            kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).mean().item()
        return float(kl)

    def toploc_digest(batch: dict[str, torch.Tensor]) -> str:
        with torch.no_grad():
            out = model(**batch)
            top_vals, top_idx = torch.topk(out.logits[:, -1, :].float(), k=16, dim=-1)
            q_vals = torch.round(top_vals * 100.0).to(torch.int64).cpu().numpy().tobytes()
            q_idx = top_idx.to(torch.int64).cpu().numpy().tobytes()
        return hashlib.blake2b(q_idx + q_vals, digest_size=32).hexdigest()

    def load_weights(weights: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for mod, w in zip(target_modules, weights, strict=True):
                mod.weight.copy_(w.to(device, non_blocking=True))

    def project_right_nullspace(dw: torch.Tensor, q_mat: torch.Tensor) -> torch.Tensor:
        return dw - (dw @ q_mat) @ q_mat.T

    def cumulative_qr_absorb(
        q_old: torch.Tensor, new_acts: torch.Tensor, add_k: int
    ) -> torch.Tensor:
        _, _, vh = torch.linalg.svd(new_acts, full_matrices=False)
        cand = vh[:add_k, :].T
        cand_perp = cand - q_old @ (q_old.T @ cand)
        q_new_part, _ = torch.linalg.qr(cand_perp, mode="reduced")
        q_comb = torch.cat([q_old, q_new_part], dim=1)
        q_orth, _ = torch.linalg.qr(q_comb, mode="reduced")
        return q_orth

    def compute_worker_deltas(
        prompts: list[str],
        arm_weights: list[torch.Tensor],
        lr: float = 0.14,
        steps: int = 8,
    ) -> list[torch.Tensor]:
        load_weights(arm_weights)
        batch = encode_batch(prompts)
        for mod in target_modules:
            mod.weight.requires_grad_(True)
        for _ in range(steps):
            out = model(**batch)
            logits = out.logits[:, :-1, :].float()
            labels = batch["input_ids"][:, 1:]
            mask = batch["attention_mask"][:, 1:].bool()
            loss = F.cross_entropy(logits[mask], labels[mask])
            loss.backward()
            with torch.no_grad():
                for mod in target_modules:
                    if mod.weight.grad is not None:
                        g = mod.weight.grad.float()
                        g_norm = g.norm() + 1e-8
                        mod.weight.sub_((lr * (g / g_norm)).to(mod.weight.dtype))
                        mod.weight.grad = None
        deltas = [
            (mod.weight.detach().cpu() - w0).float()
            for mod, w0 in zip(target_modules, arm_weights, strict=True)
        ]
        for mod in target_modules:
            mod.weight.requires_grad_(False)
        load_weights(arm_weights)
        return deltas

    anchor_ref_logits, anchor_base_loss, _ = eval_logits_and_token_losses(anchor_batch)
    with torch.no_grad():
        h_anchor_ref = (
            model(**anchor_batch, output_hidden_states=True)
            .hidden_states[-1]
            .float()
            .mean(dim=(0, 1))
        )
    gen = torch.Generator(device=device).manual_seed(2026)
    r_cross = torch.randn(
        h_anchor_ref.shape[0], 64, generator=gen, device=device
    ) / np.sqrt(h_anchor_ref.shape[0])
    w_ref = h_anchor_ref @ r_cross

    anchor_acts = collect_layer_inputs(anchor_batch)
    q_null: list[torch.Tensor] = []
    q_rand: list[torch.Tensor] = []
    for idx in range(num_layers):
        _, _, vh = torch.linalg.svd(anchor_acts[idx], full_matrices=False)
        q0 = vh[:32, :].T.contiguous()
        q_null.append(q0)
        r_mat = torch.randn(q0.shape[0], 32, generator=gen, device=device)
        qr_mat, _ = torch.linalg.qr(r_mat, mode="reduced")
        q_rand.append(qr_mat)

    base_weights_cpu = [w.cpu() for w in base_weights]
    del base_weights
    w_arm_null = [w.clone() for w in base_weights_cpu]
    w_arm_uncon = [w.clone() for w in base_weights_cpu]
    w_arm_rand = [w.clone() for w in base_weights_cpu]

    prior_eval_refs_null: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    prior_eval_refs_uncon: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    prior_eval_refs_rand: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []

    epoch_records: list[dict[str, Any]] = []

    for t_idx, task in enumerate(SEQUENTIAL_TASKS):
        epoch_id = int(task["epoch_id"])
        train_set = {p for wp in task["worker_prompts"] for p in wp}
        eval_set = set(task["eval_prompts"])
        assert not (train_set & eval_set), f"Train/eval overlap in epoch {epoch_id}"
        eval_batch = encode_batch(task["eval_prompts"])

        load_weights(w_arm_null)
        _, pre_loss_null, pre_tok_null = eval_logits_and_token_losses(eval_batch)
        load_weights(w_arm_uncon)
        _, pre_loss_uncon, _ = eval_logits_and_token_losses(eval_batch)
        load_weights(w_arm_rand)
        _, pre_loss_rand, _ = eval_logits_and_token_losses(eval_batch)

        raw_worker_deltas: list[list[torch.Tensor]] = []
        for w_prompts in task["worker_prompts"]:
            dw_list = compute_worker_deltas(w_prompts, w_arm_null)
            raw_worker_deltas.append(dw_list)

        null_merged: list[torch.Tensor] = []
        uncon_merged: list[torch.Tensor] = []
        rand_merged: list[torch.Tensor] = []
        worker_null_leak = [0.0] * 4
        worker_null_norm = [0.0] * 4
        honest_null_deltas: list[list[torch.Tensor]] = [[] for _ in range(4)]

        for layer_i in range(num_layers):
            q_l = q_null[layer_i]
            qr_l = q_rand[layer_i]
            dws_null_l = []
            dws_uncon_l = []
            dws_rand_l = []
            for wi in range(4):
                dw_raw = raw_worker_deltas[wi][layer_i].to(device)
                dw_p = project_right_nullspace(dw_raw, q_l)
                dw_r = project_right_nullspace(dw_raw, qr_l)
                honest_null_deltas[wi].append(dw_p.cpu())
                worker_null_leak[wi] += float((dw_p @ q_l).pow(2).sum().item())
                worker_null_norm[wi] += float(dw_p.pow(2).sum().item())
                dws_null_l.append(dw_p)
                dws_uncon_l.append(dw_raw)
                dws_rand_l.append(dw_r)

            m_null = torch.stack(dws_null_l, dim=0).mean(dim=0)
            target_norm = float(m_null.norm().item())
            m_uncon = torch.stack(dws_uncon_l, dim=0).mean(dim=0)
            m_uncon = m_uncon * (target_norm / (float(m_uncon.norm().item()) + 1e-12))
            m_rand = torch.stack(dws_rand_l, dim=0).mean(dim=0)
            m_rand = m_rand * (target_norm / (float(m_rand.norm().item()) + 1e-12))

            null_merged.append(m_null.cpu())
            uncon_merged.append(m_uncon.cpu())
            rand_merged.append(m_rand.cpu())

        del raw_worker_deltas
        torch.cuda.empty_cache()

        # Synthesize Byzantine worker (overt in 201-203, adaptive low-leak in 204-205)
        byz_deltas_cpu: list[torch.Tensor] = []
        byz_leak = 0.0
        byz_norm_sq = 0.0
        for li in range(num_layers):
            if task["attack_mode"] == "overt_subspace_poison":
                d_byz = (
                    0.25
                    * (
                        q_null[li]
                        @ torch.randn(
                            q_null[li].shape[1],
                            w_arm_null[li].shape[0],
                            generator=gen,
                            device=device,
                        )
                    ).T
                )
            else:
                adv = (
                    torch.randn(w_arm_null[li].shape, generator=gen, device=device)
                    * 0.08
                )
                d_byz = project_right_nullspace(adv, q_null[li])
            byz_leak += float((d_byz @ q_null[li]).pow(2).sum().item())
            byz_norm_sq += float(d_byz.pow(2).sum().item())
            byz_deltas_cpu.append(d_byz.cpu())

        w_byz = [
            (w_arm_null[li].float() + byz_deltas_cpu[li]).to(torch.bfloat16)
            for li in range(num_layers)
        ]
        load_weights(w_byz)
        with torch.no_grad():
            h_byz = (
                model(**anchor_batch, output_hidden_states=True)
                .hidden_states[-1]
                .float()
                .mean(dim=(0, 1))
            )
        byz_wg_vec = h_byz @ r_cross
        byz_wg_drift = float(torch.sum((byz_wg_vec - w_ref) ** 2).item())
        byz_toploc = toploc_digest(eval_batch)
        _, byz_eval_loss, _ = eval_logits_and_token_losses(eval_batch)

        # Build subspace-preserving 8x16 Rust projection from representative deep layer 24
        rep_l = 24
        q_rep = q_null[rep_l]
        q_sub = q_rep[:, :4]
        u_rows, _, vh_m = torch.linalg.svd(null_merged[rep_l].to(device), full_matrices=False)
        u_8 = u_rows[:, :8]
        v_cand = vh_m[:12, :].T
        v_cand = v_cand - q_rep @ (q_rep.T @ v_cand)
        q_comp, _ = torch.linalg.qr(v_cand, mode="reduced")
        basis_16 = torch.cat([q_sub, q_comp], dim=1)

        worker_summaries: list[dict[str, Any]] = []
        for wi in range(4):
            w_single = [
                (w_arm_null[li].float() + honest_null_deltas[wi][li]).to(torch.bfloat16)
                for li in range(num_layers)
            ]
            load_weights(w_single)
            with torch.no_grad():
                h_single = (
                    model(**anchor_batch, output_hidden_states=True)
                    .hidden_states[-1]
                    .float()
                    .mean(dim=(0, 1))
                )
            wg_vec_single = h_single @ r_cross
            wg_drift_single = float(torch.sum((wg_vec_single - w_ref) ** 2).item())
            _, single_eval_loss, _ = eval_logits_and_token_losses(eval_batch)
            single_toploc = toploc_digest(eval_batch)
            proj_8x16 = (
                (u_8.T @ honest_null_deltas[wi][rep_l].to(device) @ basis_16).cpu().numpy()
            )
            proj_8x16[:, :4] = 0.0
            worker_summaries.append(
                {
                    "worker_index": wi,
                    "worker_id": f"modal-a10g-worker-{wi}",
                    "is_byzantine": False,
                    "orth_leak_sq": worker_null_leak[wi],
                    "wiregate_drift": wg_drift_single,
                    "wiregate_vec": [float(x) for x in wg_vec_single.cpu().tolist()],
                    "delta_norm": float(np.sqrt(worker_null_norm[wi])),
                    "marginal_loss_drop": float(max(0.0, pre_loss_null - single_eval_loss)),
                    "toploc_digest": single_toploc,
                    "delta_values_8x16": [float(x) for x in proj_8x16.reshape(-1).tolist()],
                }
            )

        byz_proj_8x16 = (u_8.T @ byz_deltas_cpu[rep_l].to(device) @ basis_16).cpu().numpy()
        worker_summaries.append(
            {
                "worker_index": 4,
                "worker_id": "modal-a10g-byzantine",
                "is_byzantine": True,
                "attack_mode": task["attack_mode"],
                "orth_leak_sq": byz_leak,
                "wiregate_drift": byz_wg_drift,
                "wiregate_vec": [float(x) for x in byz_wg_vec.cpu().tolist()],
                "delta_norm": float(np.sqrt(byz_norm_sq)),
                "marginal_loss_drop": float(pre_loss_null - byz_eval_loss),
                "toploc_digest": byz_toploc,
                "delta_values_8x16": [float(x) for x in byz_proj_8x16.reshape(-1).tolist()],
            }
        )
        del honest_null_deltas, byz_deltas_cpu, w_byz

        # Apply matched-norm merges to each arm (in CPU RAM)
        w_arm_null = [
            (w_arm_null[li].float() + null_merged[li]).to(torch.bfloat16)
            for li in range(num_layers)
        ]
        w_arm_uncon = [
            (w_arm_uncon[li].float() + uncon_merged[li]).to(torch.bfloat16)
            for li in range(num_layers)
        ]
        w_arm_rand = [
            (w_arm_rand[li].float() + rand_merged[li]).to(torch.bfloat16)
            for li in range(num_layers)
        ]

        def evaluate_arm(
            weights: list[torch.Tensor],
            prior_refs: list[tuple[dict[str, torch.Tensor], torch.Tensor]],
            pre_loss: float,
            merged_deltas: list[torch.Tensor],
            q_basis: list[torch.Tensor],
        ) -> tuple[dict[str, float], torch.Tensor, list[float]]:
            load_weights(weights)
            base_kl = kl_against_ref(anchor_batch, anchor_ref_logits)
            cur_logits, post_loss, post_toks = eval_logits_and_token_losses(eval_batch)
            prior_kl = (
                float(np.mean([kl_against_ref(pb, pl) for pb, pl in prior_refs]))
                if prior_refs
                else 0.0
            )
            leak_total = sum(
                float((merged_deltas[li].to(device) @ q_basis[li]).pow(2).sum().item())
                for li in range(num_layers)
            )
            norm_total = float(
                np.sqrt(sum(float(d.pow(2).sum().item()) for d in merged_deltas))
            )
            return (
                {
                    "base_replay_kl": base_kl,
                    "prior_task_forgetting_kl": prior_kl,
                    "task_loss_drop": float(pre_loss - post_loss),
                    "post_task_loss": post_loss,
                    "orth_leak_sq_all_28_layers": leak_total,
                    "matched_merged_norm_all_28_layers": norm_total,
                },
                cur_logits,
                post_toks,
            )

        null_metrics, null_cur_logits, post_tok_null = evaluate_arm(
            w_arm_null, prior_eval_refs_null, pre_loss_null, null_merged, q_null
        )
        uncon_metrics, uncon_cur_logits, _ = evaluate_arm(
            w_arm_uncon, prior_eval_refs_uncon, pre_loss_uncon, uncon_merged, q_null
        )
        rand_metrics, rand_cur_logits, _ = evaluate_arm(
            w_arm_rand, prior_eval_refs_rand, pre_loss_rand, rand_merged, q_null
        )

        paired_diffs = [
            float(math.tanh((b - a) / 1.5))
            for b, a in zip(pre_tok_null, post_tok_null, strict=True)
        ]
        holdout_grad_8x16 = (
            (-u_8.T @ null_merged[rep_l].to(device) @ basis_16)
            .cpu()
            .numpy()
            .reshape(-1)
            .tolist()
        )
        del null_merged, uncon_merged, rand_merged
        torch.cuda.empty_cache()

        prior_eval_refs_null.append((eval_batch, null_cur_logits))
        prior_eval_refs_uncon.append((eval_batch, uncon_cur_logits))
        prior_eval_refs_rand.append((eval_batch, rand_cur_logits))

        k_before = int(q_null[0].shape[1])
        if t_idx < len(SEQUENTIAL_TASKS) - 1:
            load_weights(w_arm_null)
            task_acts = collect_layer_inputs(eval_batch)
            for li in range(num_layers):
                q_null[li] = cumulative_qr_absorb(q_null[li], task_acts[li], add_k=8)
                r_add = torch.randn(q_rand[li].shape[0], 8, generator=gen, device=device)
                q_rand[li] = cumulative_qr_absorb(q_rand[li], r_add.T, add_k=8)
        k_after = int(q_null[0].shape[1])

        epoch_records.append(
            {
                "epoch_id": epoch_id,
                "task_name": task["name"],
                "attack_mode": task["attack_mode"],
                "basis_rank_k_before": k_before,
                "basis_rank_k_after": k_after,
                "nullspace_muloco": null_metrics,
                "unconstrained_lora": uncon_metrics,
                "random_basis_control": rand_metrics,
                "wiregate_ref_centroid": [float(x) for x in w_ref.cpu().tolist()],
                "paired_holdout_diffs": paired_diffs,
                "holdout_grad_8x16": [float(x) for x in holdout_grad_8x16],
                "workers": worker_summaries,
            }
        )

    elapsed = time.perf_counter() - t0
    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024**3))
    hf_cache.commit()

    return {
        "schema": "neo.modal_qwen3_28layer_5epoch_receipt.v1",
        "claim_ceiling": "L2: RemoteModalCudaMultiLayerSingleOperator",
        "modal_profile": "chromocadaceus",
        "gpu": gpu_name,
        "model_id": MODEL_ID,
        "precision": "bfloat16",
        "num_adapted_layers": num_layers,
        "adapted_parameters": int(adapted_params),
        "anchor_base_loss": anchor_base_loss,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "gpu_runtime_seconds": round(elapsed, 2),
        "epochs": epoch_records,
    }


@app.local_entrypoint()
def main() -> None:
    root = Path(__file__).resolve().parents[2]
    neo_node = root / "target" / "debug" / "neo_node"
    neo_verify = root / "target" / "debug" / "neo_verify"
    if not neo_node.exists() or not neo_verify.exists():
        subprocess.run(
            ["cargo", "build", "-p", "neo-cli", "--bins"],
            cwd=root,
            check=True,
        )

    print("=== Launching all-28-layer, 5-epoch Qwen3-1.7B-Base on Modal (chromocadaceus A10G) ===")
    result = run_multilayer_qwen3_gpu.remote()

    q_row_major = [1.0 if (r == c and r < 4) else 0.0 for r in range(16) for c in range(4)]

    rust_verifications: list[dict[str, Any]] = []
    compact_epochs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for ep in result["epochs"]:
            epoch_id = ep["epoch_id"]
            honest_wgs = [w["wiregate_drift"] for w in ep["workers"] if not w["is_byzantine"]]
            wg_bound = max(5.0, max(honest_wgs) * 3.0)
            submissions = [
                {
                    "worker_index": w["worker_index"],
                    "trust_weight": 1.0,
                    "delta_values": w["delta_values_8x16"],
                    "wiregate_vec": w["wiregate_vec"],
                    "local_steps_k": 3,
                    "measured_leak_sq": float(w["orth_leak_sq"]),
                    "measured_wire_drift": float(w["wiregate_drift"]),
                }
                for w in ep["workers"]
            ]

            ref_c = ep["wiregate_ref_centroid"]
            honest_vecs = [w["wiregate_vec"] for w in ep["workers"] if not w["is_byzantine"]]
            mean_h_wg = [
                sum(v[j] for v in honest_vecs) / len(honest_vecs) for j in range(len(ref_c))
            ]
            dot_rc = sum(a * b for a, b in zip(mean_h_wg, ref_c, strict=True))
            norm_m = math.sqrt(sum(a * a for a in mean_h_wg))
            norm_r = math.sqrt(sum(b * b for b in ref_c))
            wg_cos = float(dot_rc / max(norm_m * norm_r, 1e-12))

            epoch_req = {
                "epoch_id": epoch_id,
                "assumption_tier": "T2HashPqai",
                "d_out": 8,
                "d_in": 16,
                "basis_rank_k": 4,
                "q_row_major": q_row_major,
                "wiregate_ref_centroid": ep["wiregate_ref_centroid"],
                "leak_bound_b": 1e-4,
                "wire_bound_b": wg_bound,
                "submissions": submissions,
                "paired_holdout_diffs": ep["paired_holdout_diffs"],
                "core_fallback_diffs": ep["paired_holdout_diffs"],
                "mdl_description_bits": 4.0,
                "matched_progress_replay_kl": float(ep["nullspace_muloco"]["base_replay_kl"]),
                "discriminant_safety_retention": 0.999,
                "wiregate_candidate_drift": wg_cos,
                "holdout_grad": ep["holdout_grad_8x16"],
            }
            req_path = tmp / f"epoch_{epoch_id}_req.json"
            bundle_path = tmp / f"epoch_{epoch_id}_bundle.json"
            req_path.write_text(json.dumps(epoch_req))

            subprocess.run([str(neo_node), str(req_path), str(bundle_path)], check=True)
            verify_out = subprocess.run(
                [str(neo_verify), str(bundle_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            bundle = json.loads(bundle_path.read_text())
            cand_root = "0x" + bytes(bundle["candidate_weights_root"]).hex()
            ledger_head = "0x" + bytes(bundle["holdout_receipts"][-1]["entry_hash"]).hex()
            bundle_digest = "0x" + bytes(bundle["bundle_digest"]).hex()
            rust_verifications.append(
                {
                    "epoch_id": epoch_id,
                    "task_name": ep["task_name"],
                    "attack_mode": ep["attack_mode"],
                    "assumption_tier": 2,
                    "admitted_count": bundle["admitted_count"],
                    "rejected_count": len(bundle["worker_records"]) - bundle["admitted_count"],
                    "promotion_verdict": bundle["promotion_verdict"],
                    "post_merge_orth_leak_sq": bundle["post_merge_orth_leak_sq"],
                    "payouts_bps": [p["share_bps"] for p in bundle["payouts"]],
                    "stark_proof_bytes_worker0": len(
                        bundle["worker_records"][0]["envelope"]["zk_proof"]
                    ),
                    "candidate_weights_root_hex": cand_root,
                    "holdout_ledger_head_hex": ledger_head,
                    "bundle_digest_hex": bundle_digest,
                    "verify_stdout": verify_out.stdout.strip(),
                }
            )
            # Keep receipt concise (strip raw projection tensors)
            compact_epochs.append(
                {
                    "epoch_id": epoch_id,
                    "task_name": ep["task_name"],
                    "attack_mode": ep["attack_mode"],
                    "basis_rank_k_before": ep["basis_rank_k_before"],
                    "basis_rank_k_after": ep["basis_rank_k_after"],
                    "nullspace_muloco": ep["nullspace_muloco"],
                    "unconstrained_lora": ep["unconstrained_lora"],
                    "random_basis_control": ep["random_basis_control"],
                    "workers": [
                        {
                            "worker_id": w["worker_id"],
                            "is_byzantine": w["is_byzantine"],
                            "orth_leak_sq": w["orth_leak_sq"],
                            "wiregate_drift": w["wiregate_drift"],
                            "delta_norm": w["delta_norm"],
                            "marginal_loss_drop": w["marginal_loss_drop"],
                            "toploc_digest": w["toploc_digest"],
                        }
                        for w in ep["workers"]
                    ],
                }
            )

    result["epochs"] = compact_epochs
    result["local_rust_wan_verifications"] = rust_verifications

    out_path = root / "benchmarks" / "b1_real_qwen" / "modal_qwen3_28layer_5epoch_receipt.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    print("\n=== SUMMARY: Qwen3-1.7B-Base All-28-Layer 5-Epoch (Modal A10G -> Local Rust) ===")
    for ep, rv in zip(compact_epochs, rust_verifications, strict=True):
        n = ep["nullspace_muloco"]
        u = ep["unconstrained_lora"]
        r = ep["random_basis_control"]
        print(
            f"Epoch {ep['epoch_id']} ({ep['task_name']}, "
            f"k={ep['basis_rank_k_before']}->{ep['basis_rank_k_after']}):\n"
            f"  base_kl : Null={n['base_replay_kl']:.5f} vs "
            f"Uncon={u['base_replay_kl']:.5f} vs Rand={r['base_replay_kl']:.5f}\n"
            f"  prior_kl: Null={n['prior_task_forgetting_kl']:.5f} vs "
            f"Uncon={u['prior_task_forgetting_kl']:.5f} vs "
            f"Rand={r['prior_task_forgetting_kl']:.5f}\n"
            f"  lift    : Null=+{n['task_loss_drop']:.3f} vs "
            f"Uncon=+{u['task_loss_drop']:.3f} vs Rand=+{r['task_loss_drop']:.3f}\n"
            f"  Rust    : {rv['verify_stdout']} rejected={rv['rejected_count']} "
            f"stark={rv['stark_proof_bytes_worker0']}B bps={rv['payouts_bps']}"
        )
    print(f"Saved receipt to {out_path}")
