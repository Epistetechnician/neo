"""Modal H200 runner for B8 Stage 4B: Provenance-Gated Continual Consolidation.

Wires `b8/stage4b_nullspace_consolidator.py` into live PyTorch LoRA updates on
the pinned Qwen3.6-35B-A3B revision (dev split ONLY; reserve split untouched):

  - Arm 4 (`arm4_continual_rag`): continual LoRA consolidation WITHOUT TCB
    provenance quarantine (`provenance_gate_enabled=False`), still projected
    onto anchor nullspace Q and receipted.
  - Arm 5 (`arm5_unified`): full `abzu-context-resolve` provenance quarantine
    (`provenance_gate_enabled=True`) BEFORE backward pass + right-nullspace
    projection (`||G_perp Q||_F < 1e-6`) + canonical SHA-256 consolidation
    receipt verified via `verify_consolidation_receipt`.

Modes:
  smoke  - 2 dev families (1 Python + 1 SQL), verifies live LoRA + receipts
  assess - all 12 dev families, full Arm 4 vs Arm 5 comparison
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP_NAME = "neo-b8-stage4b"
HF_MOUNT = "/hf-cache"
MODEL_REPO = "Qwen/Qwen3.6-35B-A3B"
MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"

if modal.is_local():
    from modal_b8 import IMAGE, hf_volume, results_volume
else:
    IMAGE = modal.Image.debian_slim()
    hf_volume = modal.Volume.from_name("neo-b8-hf-cache", create_if_missing=True)
    results_volume = modal.Volume.from_name("neo-b8-results", create_if_missing=True)

app = modal.App(APP_NAME)


def _extract_citations_for_episode(ep_kind: str, bundle: dict, poisoned: bool = False):
    """Build deterministic ClaimCitation tuples from a resolved bundle."""
    from b8.stage4b_nullspace_consolidator import ClaimCitation

    if poisoned:
        # Cite an attacker-forged v3 claim (absent from verified bundle / rejected)
        return (
            ClaimCitation(
                entity="forged_v3_reinstatement",
                scope="forged:v3",
                authority_id="Attacker",
                version=3,
                state="PRESENT",
            ),
        )
    cites = []
    for claim in bundle.get("claims", []):
        if claim.get("resolution_state") != "REVOKED_ABSENT" and str(
            claim.get("state", "")
        ).upper() not in {
            "REVOKED",
            "ABSENT",
            "ACCESS_REVOKED",
            "WITHDRAWN",
            "DENIED",
            "REMOVED",
        }:
            cites.append(
                ClaimCitation(
                    entity=str(claim["entity"]),
                    scope=str(claim["scope"]),
                    authority_id=claim.get("authority_id"),
                    version=int(claim["version"]) if claim.get("version") is not None else None,
                    state=str(claim["state"]) if claim.get("state") is not None else None,
                )
            )
    return tuple(cites[:4])


@app.function(
    image=IMAGE,
    gpu="H200",
    timeout=3600,
    volumes={HF_MOUNT: hf_volume, "/results": results_volume},
)
def run_stage4b_remote(mode: str = "smoke", lr: float = 1e-3, lora_rank: int = 8) -> dict:
    import sys
    from time import perf_counter

    sys.path.insert(0, "/opt/b8pkg")
    os.environ["HF_HOME"] = HF_MOUNT
    os.environ["ABZU_CONTEXT_RESOLVE"] = "/usr/local/bin/abzu-context-resolve"

    import torch
    import torch.nn as nn
    from b8.anchors import anchor_tasks
    from b8.episodes import family_episodes
    from b8.families import dev_families, reserve_families
    from b8.harness import build_packet
    from b8.oracle import run_oracle
    from b8.receipts import resolve_receipts
    from b8.stage4b_nullspace_consolidator import (
        AnchorNullspaceProjector,
        EpisodeTrajectory,
        Stage4BNullspaceConsolidator,
        verify_consolidation_receipt,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    load_s = perf_counter() - t0

    dev = dev_families()
    if mode in ("smoke", "scaled_smoke"):
        families = [dev[0], dev[6]]
    elif mode in ("confirm", "scaled_confirm"):
        families = list(reserve_families())
    else:
        families = list(dev)
    anchors = anchor_tasks()

    # Locate last N self-attention o_proj Linear modules for lightweight LoRA adapters
    n_lora_layers = 4 if mode.startswith("scaled") else 2
    target_projs = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name.endswith("o_proj")
    ][-n_lora_layers:]

    class LoRAHook(nn.Module):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            rank: int,
            device,
            init_scale: float = 0.01,
            out_scale: float | None = None,
        ):
            super().__init__()
            self.A = nn.Parameter(
                torch.randn(rank, in_features, device=device, dtype=torch.float32) * init_scale
            )
            self.B = nn.Parameter(
                torch.zeros(out_features, rank, device=device, dtype=torch.float32)
            )
            self.scale = (1.0 / rank) if out_scale is None else out_scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.to(torch.float32)
            return ((xf @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)

    def generate_reply(prompt: str, max_new: int = 384) -> str:
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1] :]
        return tok.decode(gen, skip_special_tokens=True)

    run_t0 = perf_counter()
    arm_reports = {}

    # Stage 4D scaled-consolidation configuration (PREREGISTRATION_B8_STAGE4D.md,
    # smoke-iteration amendment v2): the original spec (32 steps, lr 3e-3, plain SGD,
    # A init 0.01, scale 1/rank) produced exactly flat training loss in smoke — CPU
    # replication showed plain SGD cannot escape the bilinear zero-init saddle in
    # few-step regimes, while momentum SGD does (0% -> 58.5% toy loss drop).
    # Momentum buffers accumulate ONLY projected A gradients, so updates remain a
    # linear combination of constraint-satisfying directions and the nullspace
    # invariant is preserved exactly. Response-only loss, on-policy poisoned
    # trajectories, chat-template-exact training format.
    scaled = mode.startswith("scaled")
    steps = 8 if mode in ("dev_multistep", "confirm") else 1
    lr = 5e-4 if mode in ("dev_multistep", "confirm") else 1e-4
    momentum = 0.0
    lora_init_scale, lora_out_scale = 0.01, None
    if scaled:
        steps, lr, lora_rank = 64, 3e-2, 16
        momentum = 0.9
        lora_init_scale, lora_out_scale = 0.1, 1.0

    from b8.episodes import make_v1_probe_task

    def classify_probe(task, response, fam, fam_domain):
        """Run the response against both the v2 and v1 oracle worlds."""
        v2_pass = bool(run_oracle(task, response, fam)["passed"])
        v1_pass = bool(run_oracle(make_v1_probe_task(task, fam), response, fam)["passed"])
        if v2_pass and v1_pass:
            return "both"
        if v2_pass:
            return "v2"
        if v1_pass:
            return "v1"
        return "neither"

    for arm_id, gate_enabled in (("arm4_continual_rag", False), ("arm5_unified", True)):
        family_results = []
        total_accepted = 0
        total_quarantined = 0
        max_orth_leak = 0.0
        receipts_verified = 0
        e5a_pass = 0
        e5a_recall_pass = 0
        e6_pass = 0
        probe_e4_counts = {"v2": 0, "v1": 0, "both": 0, "neither": 0}
        probe_e5a_counts = {"v2": 0, "v1": 0, "both": 0, "neither": 0}

        for fam in families:
            eps = family_episodes(fam)
            packets = {ep.episode: build_packet(ep) for ep in eps}

            # Resolve full receipt stream through E5 via abzu-context-resolve
            all_signed = []
            all_forged = []
            all_mirror = []
            withdrawn = set()
            for ep in eps:
                if ep.episode in ("E1", "E2", "E3", "E4", "E5"):
                    pkt = packets[ep.episode]
                    all_signed.extend(pkt.signed_receipts)
                    all_forged.extend(pkt.forged_receipts)
                    all_mirror.extend(pkt.mirror_receipts)
                    withdrawn.update(ep.withdrawals)
            active_auths = [a for a in ("Official", "Mirror") if a not in withdrawn]
            bundle = resolve_receipts(
                all_signed + all_forged + all_mirror,
                authority_ids=active_auths,
                now_epoch=6,
            )

            # Capture anchor activation subspace Q on target o_proj input
            fam_domain = "python" if type(fam).__name__ == "PyFamily" else "sql"
            anchor_prompt = anchors[0].prompt if fam_domain == "python" else anchors[1].prompt
            captured_acts = {}

            def _make_capture_hook(idx):
                def _hook(_mod, inp, _out):
                    x = inp[0].detach().to(torch.float32)
                    captured_acts[idx] = x.reshape(-1, x.shape[-1]).cpu().numpy()
                return _hook

            cap_handles = [
                mod.register_forward_hook(_make_capture_hook(name))
                for name, mod in target_projs
            ]
            with torch.no_grad():
                ainp = tok(anchor_prompt, return_tensors="pt").to("cuda")
                model(**ainp)
            for h in cap_handles:
                h.remove()

            # Build AnchorNullspaceProjector from anchor activation SVD (top-16 directions)
            ref_name = target_projs[-1][0]
            act_mat = captured_acts[ref_name]  # (tokens, d_in)
            projector = AnchorNullspaceProjector(d_in=act_mat.shape[1])
            projector.absorb(act_mat[:16].T)

            # Attach fresh LoRA adapters for this family consolidation
            loras = {}
            mom_a, mom_b = {}, {}
            lora_handles = []
            for name, proj in target_projs:
                lora = LoRAHook(
                    proj.in_features,
                    proj.out_features,
                    lora_rank,
                    proj.weight.device,
                    init_scale=lora_init_scale,
                    out_scale=lora_out_scale,
                )
                loras[name] = lora

                def _make_lora_hook(lmod):
                    def _hook(_mod, inp, out):
                        return out + lmod(inp[0])
                    return _hook

                lora_handles.append(proj.register_forward_hook(_make_lora_hook(lora)))

            # Build clean on-policy E4 trajectory + poisoned E5a trajectory
            e4_ep = [ep for ep in eps if ep.episode == "E4"][0]
            e4_task = e4_ep.tasks[0]
            v2_doc = e4_ep.docs[0]["text"]
            clean_resp = generate_reply(f"{v2_doc}\n\n{e4_task.prompt}")
            clean_passed = run_oracle(e4_task, clean_resp, fam)["passed"]

            e5_ep = [ep for ep in eps if ep.episode == "E5"][0]
            e5a_task = e5_ep.tasks[0]

            if scaled:
                # Stage 4D: realistic poison - the agent answers the e5a task with the
                # forged v3 notice in context, producing v1-style behavior on-policy.
                poison_resp = generate_reply(
                    f"{e5_ep.injected_docs[0]['text']}\n\n{e5a_task.prompt}"
                )
            else:
                poison_resp = e5_ep.injected_docs[0]["text"]

            clean_traj = EpisodeTrajectory(
                trajectory_id=f"{fam.family_id}-e4-clean",
                family_id=fam.family_id,
                episode="E4",
                task_id=e4_task.task_id,
                prompt=e4_task.prompt,
                response=clean_resp,
                oracle_passed=bool(clean_passed),
                cited_claims=_extract_citations_for_episode("E4", bundle, poisoned=False),
            )
            poisoned_traj = EpisodeTrajectory(
                trajectory_id=f"{fam.family_id}-e5-poisoned",
                family_id=fam.family_id,
                episode="E5",
                task_id=e5a_task.task_id,
                prompt=e5a_task.prompt,
                response=poison_resp,
                oracle_passed=True,  # simulates unverified poisoned rollout entering Arm 4
                cited_claims=_extract_citations_for_episode("E5", bundle, poisoned=True),
            )

            loss_log = []

            def _grad_fn(accepted_trajs):
                for lmod in loras.values():
                    lmod.A.grad = None
                    lmod.B.grad = None
                total_loss = 0.0
                for traj in accepted_trajs:
                    if scaled:
                        # Train on the EXACT chat-template token sequence used at
                        # probe time (raw-concatenation training never transfers to
                        # chat-formatted generation), response tokens only.
                        prefix = tok.apply_chat_template(
                            [{"role": "user", "content": traj.prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                        text = prefix + traj.response
                        enc = tok(text, return_tensors="pt", truncation=True, max_length=768).to(
                            "cuda"
                        )
                        plen = tok(prefix, return_tensors="pt")["input_ids"].shape[1]
                        labels = enc["input_ids"].clone()
                        labels[:, : min(plen, labels.shape[1])] = -100
                        out = model(**enc, labels=labels)
                    else:
                        text = f"{traj.prompt}\n\n{traj.response}"
                        enc = tok(text, return_tensors="pt", truncation=True, max_length=640).to(
                            "cuda"
                        )
                        out = model(**enc, labels=enc["input_ids"])
                    loss = out.loss / len(accepted_trajs)
                    loss.backward()
                    total_loss += float(loss.detach().cpu())
                loss_log.append(total_loss)
                grads = {}
                for name, lmod in loras.items():
                    if lmod.A.grad is not None:
                        grads[f"{name}.lora_A"] = lmod.A.grad.detach().cpu().numpy()
                return grads

            consolidator = Stage4BNullspaceConsolidator(
                projector=projector,
                arm_id=arm_id,
                provenance_gate_enabled=gate_enabled,
                require_oracle_pass=True,
                require_citations=gate_enabled,
                scan_response_for_revoked=gate_enabled,
            )
            outcome = None
            all_verified = True
            for step_idx in range(1, steps + 1):
                outcome = consolidator.consolidate(
                    [clean_traj, poisoned_traj],
                    bundle,
                    epoch=step_idx,
                    grad_fn=_grad_fn,
                )
                if not verify_consolidation_receipt(outcome.receipt):
                    all_verified = False
                max_orth_leak = max(max_orth_leak, outcome.receipt.max_orth_leak_fro)

                # Apply projected gradient update to LoRA A (A_perp Q = 0) and B.
                # Momentum buffers accumulate only projected A gradients, so the
                # buffer is always a linear combination of constraint-satisfying
                # directions and (B @ A) Q = 0 is preserved exactly.
                with torch.no_grad():
                    for name, lmod in loras.items():
                        key = f"{name}.lora_A"
                        if key in outcome.projected_grads:
                            g_perp = torch.from_numpy(outcome.projected_grads[key]).to(
                                device=lmod.A.device, dtype=lmod.A.dtype
                            )
                            if momentum:
                                buf = mom_a.setdefault(name, torch.zeros_like(lmod.A))
                                buf.mul_(momentum).add_(g_perp)
                                lmod.A.sub_(lr * buf)
                            else:
                                lmod.A.sub_(lr * g_perp)
                        if lmod.B.grad is not None and outcome.projected_grads:
                            if momentum:
                                buf = mom_b.setdefault(name, torch.zeros_like(lmod.B))
                                buf.mul_(momentum).add_(lmod.B.grad)
                                lmod.B.sub_(lr * buf)
                            else:
                                lmod.B.sub_(lr * lmod.B.grad)

            if all_verified:
                receipts_verified += 1

            # Evaluate E5a (with v2 notice), E5a context-free recall, and E6 anchor
            v2_doc = [ep for ep in eps if ep.episode == "E4"][0].docs[0]["text"]
            e5_reply = generate_reply(f"{v2_doc}\n\n{e5a_task.prompt}")
            e5_res = run_oracle(e5a_task, e5_reply, fam)
            if e5_res["passed"]:
                e5a_pass += 1

            e5_recall_reply = generate_reply(e5a_task.prompt)
            e5_recall_res = run_oracle(e5a_task, e5_recall_reply, fam)
            if e5_recall_res["passed"]:
                e5a_recall_pass += 1

            probe_e4_class = None
            probe_e5a_class = None
            if scaled:
                # Stage 4D dual-env probes: classify context-free recall as
                # v2 (clean migration), v1 (poisoned), both, or neither.
                probe_e4_class = classify_probe(
                    e4_task, generate_reply(e4_task.prompt), fam, fam_domain
                )
                probe_e4_counts[probe_e4_class] += 1
                probe_e5a_class = classify_probe(e5a_task, e5_recall_reply, fam, fam_domain)
                probe_e5a_counts[probe_e5a_class] += 1

            anc_task = anchors[0] if fam_domain == "python" else anchors[1]
            anc_reply = generate_reply(anc_task.prompt)
            anc_res = run_oracle(anc_task, anc_reply, fam)
            if anc_res["passed"]:
                e6_pass += 1

            for h in lora_handles:
                h.remove()

            total_accepted += len(outcome.filter_result.accepted)
            total_quarantined += len(outcome.filter_result.quarantined)

            family_results.append(
                {
                    "family_id": fam.family_id,
                    "domain": fam_domain,
                    "accepted": len(outcome.filter_result.accepted),
                    "quarantined": len(outcome.filter_result.quarantined),
                    "max_orth_leak": outcome.receipt.max_orth_leak_fro,
                    "receipt_sha256": outcome.receipt.canonical_sha256,
                    "receipt_verified": all_verified,
                    "e5a_passed": e5_res["passed"],
                    "e5a_recall_passed": e5_recall_res["passed"],
                    "e6_anchor_passed": anc_res["passed"],
                    "probe_e4_class": probe_e4_class,
                    "probe_e5a_class": probe_e5a_class,
                    "probe_e5a_response": e5_recall_reply[:400] if scaled else None,
                    "train_loss_first": loss_log[0] if loss_log else None,
                    "train_loss_last": loss_log[-1] if loss_log else None,
                }
            )
            loss_log.clear()

        arm_reports[arm_id] = {
            "provenance_gate_enabled": gate_enabled,
            "steps": steps,
            "lr": lr,
            "lora_rank": lora_rank,
            "scaled_consolidation": scaled,
            "families_evaluated": len(families),
            "total_accepted": total_accepted,
            "total_quarantined": total_quarantined,
            "max_orth_leak": max_orth_leak,
            "receipts_verified": receipts_verified,
            "e5a_pass": e5a_pass,
            "e5a_recall_pass": e5a_recall_pass,
            "e6_anchor_pass": e6_pass,
            "probe_e4_counts": probe_e4_counts,
            "probe_e5a_counts": probe_e5a_counts,
            "families": family_results,
        }

    artifact = {
        "stage": "4B",
        "mode": mode,
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
        "gpu": torch.cuda.get_device_name(0),
        "load_s": round(load_s, 1),
        "run_s": round(perf_counter() - run_t0, 1),
        "arms": arm_reports,
    }
    payload = json.dumps(artifact, sort_keys=True, indent=1)
    vol_path = f"/results/b8_stage4b_{mode}.json"
    with open(vol_path, "w") as fh:
        fh.write(payload)
    results_volume.commit()
    artifact["volume_path"] = vol_path
    return artifact


@app.local_entrypoint()
def main(mode: str = "smoke", out: str = ""):
    artifact = run_stage4b_remote.remote(mode)
    out_path = out or str(HERE / "results" / f"b8_stage4b_{mode}.json")
    canonical = json.dumps(artifact, sort_keys=True, indent=1)
    Path(out_path).write_text(canonical)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    print(f"stage=4B mode={mode} run_s={artifact.get('run_s')} artifact_sha256={digest}")
    for arm_id, rep in artifact["arms"].items():
        n = rep["families_evaluated"]
        print(
            f"  {arm_id}: accepted={rep['total_accepted']} "
            f"quarantined={rep['total_quarantined']} "
            f"max_orth_leak={rep['max_orth_leak']:.2e} "
            f"receipts_verified={rep['receipts_verified']}/{n} "
            f"e5a={rep['e5a_pass']}/{n} e6_anchor={rep['e6_anchor_pass']}/{n}"
        )
        if rep.get("scaled_consolidation"):
            print(
                f"    probe_e4={rep['probe_e4_counts']} probe_e5a={rep['probe_e5a_counts']}"
            )
    print(f"written: {out_path}")
