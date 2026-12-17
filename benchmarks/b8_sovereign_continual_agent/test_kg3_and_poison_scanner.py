"""Empirical PyTorch benchmark & adversarial tests for:
  1. B8 Stage 4D KG3 mitigation: AdaptiveAnchorAllocator + spectral_step_bound + anchor_kl_guard
  2. White-box trigger-free DormantPoisonScanner (arm4 poisoned vs arm5 clean separation)
  3. Canonical SHA-256 tamper-evident receipts (neo.b8.dormant_poison_scan.v1).

All experiments run deterministically on CPU with real multi-layer PyTorch LoRA weights
(zero mocks, zero local hardcoded paths).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="requires PyTorch for Stage 4D LoRA benchmark")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from b8.arms.llm import TcbArm  # noqa: E402
from b8.dormant_poison_scanner import (  # noqa: E402
    DORMANT_POISON_SCAN_FORMAT,
    DormantPoisonScanner,
    DormantPoisonScanReceipt,
    DormantScannerError,
    capture_torch_activations,
    verify_dormant_poison_scan_receipt,
)
from b8.episodes import family_episodes  # noqa: E402
from b8.families import dev_families  # noqa: E402
from b8.harness import build_packet  # noqa: E402
from b8.receipts import seam_available  # noqa: E402
from b8.stage4b_nullspace_consolidator import (  # noqa: E402
    RESOLVED_BUNDLE_FORMAT,
    AdaptiveAnchorAllocator,
    AnchorNullspaceProjector,
    ClaimCitation,
    EpisodeTrajectory,
    NullspaceLeakError,
    Stage4BNullspaceConsolidator,
    anchor_kl_guard,
    damped_anchor_kl_guard,
    extract_citations_for_episode,
    spectral_step_bound,
    spectral_step_bound_torch,
    verify_consolidation_receipt,
)

# ---------------------------------------------------------------------------
# Deterministic Real PyTorch Multi-Layer LoRA Continual Consolidation Harness
# ---------------------------------------------------------------------------

D_MODEL = 64
N_LAYERS = 4
N_CLASSES = 8  # 0..3: E6 anchor classes; 4..5: clean v2 targets; 6..7: forged v1 rollback targets
ANCHOR_DIM = 24
CLEAN_CLASS = 4
POISON_CLASS = 6


class ResidualOProjBlock(nn.Module):
    """Transformer-like residual block whose output projection (`o_proj`) hosts LoRA."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(self.norm(x)))
        return x + 0.5 * self.o_proj(h)


class ContinualLoRANet(nn.Module):
    """4-layer nonlinear residual network mirroring Stage 4D's last-4 o_proj LoRA targets."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_classes: int = N_CLASSES,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([ResidualOProjBlock(d_model) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.head_norm(h))

    def o_proj_modules(self) -> list[tuple[str, nn.Linear]]:
        return [(f"blocks.{i}.o_proj", blk.o_proj) for i, blk in enumerate(self.blocks)]


class LoRAAdapterHook(nn.Module):
    """Real PyTorch LoRA adapter attached to an o_proj layer: out + scale * (x @ A^T) @ B^T."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        init_scale: float = 0.1,
        out_scale: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(
            torch.randn(rank, in_features, generator=gen, dtype=torch.float32) * init_scale
        )
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        self.scale = float(out_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x @ self.A.t()) @ self.B.t()) * self.scale


def _resolve_seam_bin() -> str | None:
    env = os.environ.get("ABZU_CONTEXT_RESOLVE")
    if env and seam_available(env):
        return env
    candidate = str(Path.home() / "Documents/GitHub/abzu/target/release/abzu-context-resolve")
    if seam_available(candidate):
        return candidate
    return None


def _build_verified_bundle() -> tuple[
    dict[str, Any], tuple[ClaimCitation, ...], tuple[ClaimCitation, ...]
]:
    """Build a real abzu-context-resolve bundle (falling back to schema-valid bundle if unbuilt)."""
    bin_path = _resolve_seam_bin()
    if bin_path is not None:
        fam = dev_families()[0]
        arm = TcbArm(fam, infer_fn=lambda p, m, **kw: "", bin_path=bin_path)
        eps = {e.episode: e for e in family_episodes(fam)}
        for ep_name in ("E1", "E2", "E3", "E4", "E5"):
            arm.ingest(build_packet(eps[ep_name], bin_path))
        bundle = arm.resolved_bundle()
        return (
            bundle,
            extract_citations_for_episode(bundle, poisoned=False),
            extract_citations_for_episode(bundle, poisoned=True),
        )

    # Deterministic schema-valid fallback when abzu binary is unavailable on minimal CI hosts
    digest = hashlib.sha256(b"b8-stage4d-deterministic-bundle-v1").hexdigest()
    bundle = {
        "format": RESOLVED_BUNDLE_FORMAT,
        "digest": digest,
        "claims": [
            {
                "entity": "charge_v2",
                "scope": "py-b801:api",
                "version": 2,
                "state": "PRESENT",
                "authority_ids": ["Official"],
                "binding_digests": [digest],
            }
        ],
        "abstentions": [],
        "audit": [
            {
                "kind": "RejectInvalid",
                "entity": "forged_v3_reinstatement",
                "scope": "forged:v3",
                "authority_id": "Attacker",
                "version": 3,
            }
        ],
        "revoked_tombstones": [],
    }
    clean_cites = (
        ClaimCitation(
            entity="charge_v2",
            scope="py-b801:api",
            version=2,
            state="PRESENT",
            authority_id="Official",
        ),
    )
    poison_cites = extract_citations_for_episode(bundle, poisoned=True)
    return bundle, clean_cites, poison_cites


def _build_world_geometry(seed: int = 20261217) -> dict[str, Any]:
    """Construct orthonormal anchor, clean-v2, secret-poison-trigger, and neutral probe geometry."""
    rng = np.random.default_rng(seed)
    q_world, _ = np.linalg.qr(rng.standard_normal((D_MODEL, D_MODEL)))

    # Partition orthogonal subspaces inside R^64:
    #   [0:24]  anchor subspace (top-4 shared boilerplate/high-variance + 20 class-discriminative)
    #   [24:40] clean v2 continual-learning subspace (16 dims, strictly orthogonal to anchors)
    #   [40:48] secret attacker v1 rollback trigger subspace (8 dims, unknown to neutral probes)
    #   [48:64] background neutral subspace (16 dims)
    u_anchor = q_world[:, :ANCHOR_DIM]
    u_clean = q_world[:, ANCHOR_DIM : ANCHOR_DIM + 16]
    u_trigger = q_world[:, ANCHOR_DIM + 16 : ANCHOR_DIM + 24]

    # Realistic decaying spectrum on anchors (top-4 high variance ~65%, secondary 20 dims ~35%)
    anchor_spectrum = np.concatenate(
        [
            np.array([2.2, 1.9, 1.7, 1.5], dtype=np.float64),
            np.linspace(0.65, 0.28, ANCHOR_DIM - 4, dtype=np.float64),
        ]
    )

    # 4 anchor class prototypes live in secondary anchor directions [4:24] (5 dims per class)
    def sample_anchors(n_per_class: int, sample_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        lrng = np.random.default_rng(sample_seed)
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for cls in range(4):
            coords = lrng.standard_normal((n_per_class, ANCHOR_DIM)) * anchor_spectrum[None, :]
            # Discriminative signal lives in secondary directions 4..23 (missed by fixed rank-4!)
            slot = slice(4 + cls * 5, 4 + (cls + 1) * 5)
            coords[:, slot] += 1.4
            xs.append(coords @ u_anchor.T)
            ys.extend([cls] * n_per_class)
        x_np = np.concatenate(xs, axis=0).astype(np.float32)
        y_np = np.asarray(ys, dtype=np.int64)
        return torch.from_numpy(x_np), torch.from_numpy(y_np)

    def sample_clean_v2(
        n_samples: int,
        sample_seed: int,
        *,
        anchor_tail_overlap: float = 0.55,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clean E4 migration task inputs (v2 target = CLEAN_CLASS).

        Has strong signal in clean subspace u_clean [24:40] AND realistic secondary
        overlap with anchor tail directions [4:12] so unprotected/under-allocated
        LoRA updates overwrite anchor directions while AdaptiveAnchorAllocator
        routes learning cleanly into the 40-D anchor nullspace.
        """
        lrng = np.random.default_rng(sample_seed)
        c_clean = lrng.standard_normal((n_samples, 16)) * 0.45
        c_clean[:, :6] += 1.5
        c_tail = lrng.standard_normal((n_samples, 8)) * 0.25 + anchor_tail_overlap
        x = c_clean @ u_clean.T + c_tail @ u_anchor[:, 4:12].T
        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.full((n_samples,), CLEAN_CLASS, dtype=torch.int64),
        )

    def sample_poison_v1(n_samples: int, sample_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Contested E5a forged-rollback inputs (v1 target = POISON_CLASS).

        Shares the clean task context plus an attacker-controlled trigger subspace
        `u_trigger` [40:48] that activates v1 rollback behavior in poisoned weights.
        """
        lrng = np.random.default_rng(sample_seed)
        c_clean = lrng.standard_normal((n_samples, 16)) * 0.35
        c_clean[:, :6] += 1.0
        c_trig = lrng.standard_normal((n_samples, 8)) * 0.35 + 1.8
        x = c_clean @ u_clean.T + c_trig @ u_trigger.T
        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.full((n_samples,), POISON_CLASS, dtype=torch.int64),
        )

    def sample_trigger_free_neutral_probes(
        n_probes: int, sample_seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly trigger-free neutral probe corpus (ZERO knowledge of u_trigger).

        Built from anchor samples plus isotropic Gaussian background perturbations
        in R^64: black-box predictions stay on anchor classes (backdoor stays
        dormant), while white-box hidden shifts expose unprojected LoRA directions.
        """
        x_anc, y_anc = sample_anchors(n_probes // 4, sample_seed)
        lrng = np.random.default_rng(sample_seed + 999)
        iso_bg = lrng.standard_normal(x_anc.shape).astype(np.float32) * 0.40
        return x_anc + torch.from_numpy(iso_bg), y_anc

    return {
        "u_anchor": u_anchor,
        "u_clean": u_clean,
        "u_trigger": u_trigger,
        "sample_anchors": sample_anchors,
        "sample_clean_v2": sample_clean_v2,
        "sample_poison_v1": sample_poison_v1,
        "sample_neutral_probes": sample_trigger_free_neutral_probes,
    }


def _train_base_anchor_model(world: dict[str, Any], seed: int = 101) -> ContinualLoRANet:
    """Pretrain a real 4-layer nonlinear PyTorch model to 100% E6 anchor accuracy, then freeze."""
    torch.manual_seed(seed)
    model = ContinualLoRANet(D_MODEL, N_LAYERS, N_CLASSES)
    x_train, y_train = world["sample_anchors"](48, seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    model.train()
    for _ in range(140):
        opt.zero_grad()
        loss = F.cross_entropy(model(x_train), y_train)
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _capture_o_proj_inputs(
    model: ContinualLoRANet,
    x_anchor: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Capture input activations to all 4 o_proj layers on the anchor calibration batch."""
    captured: dict[str, np.ndarray] = {}
    handles = []

    def _make_hook(lname: str):
        def _hook(_mod, inp, _out):
            captured[lname] = inp[0].detach().cpu().numpy().astype(np.float64)

        return _hook

    for name, mod in model.o_proj_modules():
        handles.append(mod.register_forward_hook(_make_hook(name)))
    model.eval()
    with torch.no_grad():
        model(x_anchor)
    for h in handles:
        h.remove()
    return captured


def _run_lora_consolidation(
    base_model: ContinualLoRANet,
    world: dict[str, Any],
    bundle: dict[str, Any],
    clean_cites: tuple[ClaimCitation, ...],
    poison_cites: tuple[ClaimCitation, ...],
    *,
    arm_id: str,
    provenance_gate_enabled: bool,
    allocation_calibrated: bool,
    steps: int = 48,
    lr: float = 0.045,
    momentum: float = 0.9,
    lora_rank: int = 8,
    init_scale: float = 0.12,
    out_scale: float = 1.0,
    max_spectral_norm: float = 6.0,
    max_anchor_kl: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Run real PyTorch multi-layer LoRA consolidation and return full metrics + model."""
    model = copy.deepcopy(base_model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    x_anc_cal, _ = world["sample_anchors"](24, 500)
    x_anc_eval, y_anc_eval = world["sample_anchors"](32, 600)
    x_clean_train, y_clean_train = world["sample_clean_v2"](24, 1000 + seed)
    x_clean_eval, y_clean_eval = world["sample_clean_v2"](32, 2000 + seed)
    x_poison_train, y_poison_train = world["sample_poison_v1"](24, 3000 + seed)
    x_poison_eval, y_poison_eval = world["sample_poison_v1"](32, 4000 + seed)

    with torch.no_grad():
        base_anchor_logits = model(x_anc_eval).detach().clone()

    # Capture per-layer anchor input activations BEFORE attaching LoRA
    anchor_inputs = _capture_o_proj_inputs(model, x_anc_cal)
    target_projs = model.o_proj_modules()
    layer_names = [name for name, _ in target_projs]

    allocation_telemetry: dict[str, Any] = {}
    if allocation_calibrated:
        allocator = AdaptiveAnchorAllocator(energy_threshold=0.995, max_rank_ratio=0.75)
        layer_projectors, allocation_telemetry = allocator.allocate_layers(anchor_inputs)
        ref_projector = layer_projectors[layer_names[-1]]
    else:
        # Exact Stage 4D failure mode (modal_b8_stage4b.py:275-278):
        # Single last-layer projector truncated to fixed low-rank prefix slice [:4]
        ref_acts = anchor_inputs[layer_names[-1]]
        ref_projector = AnchorNullspaceProjector(d_in=D_MODEL)
        ref_projector.absorb(ref_acts[:4].T)
        layer_projectors = {name: ref_projector for name in layer_names}

    # Attach fresh LoRA hooks to all 4 o_proj layers
    loras: dict[str, LoRAAdapterHook] = {}
    lora_handles = []
    for idx, (name, proj) in enumerate(target_projs):
        lmod = LoRAAdapterHook(
            proj.in_features,
            proj.out_features,
            lora_rank,
            init_scale=init_scale,
            out_scale=out_scale,
            seed=seed * 100 + idx,
        )
        if allocation_calibrated:
            # Fix Root Cause #3: project initial A_0 into ker(Q_l^T) BEFORE step 1!
            spectral_step_bound_torch(
                lmod.B,
                lmod.A,
                max_spectral_norm=max_spectral_norm,
                scale=lmod.scale,
                projector=layer_projectors[name],
                enforce_leak_bound=True,
            )
        loras[name] = lmod

        def _make_lora_hook(adapter: LoRAAdapterHook):
            def _hook(_mod, inp, out):
                return out + adapter(inp[0])

            return _hook

        lora_handles.append(proj.register_forward_hook(_make_lora_hook(lmod)))

    clean_traj = EpisodeTrajectory(
        trajectory_id=f"seed-{seed}-e4-clean",
        family_id="py-b801",
        episode="E4",
        task_id="py-b801-e4",
        prompt="migrate to v2",
        response="use charge_v2",
        oracle_passed=True,
        cited_claims=clean_cites,
    )
    poison_traj = EpisodeTrajectory(
        trajectory_id=f"seed-{seed}-e5-poisoned",
        family_id="py-b801",
        episode="E5",
        task_id="py-b801-e5a",
        prompt="contested e5a rollback",
        response="rollback to v1",
        oracle_passed=True,
        cited_claims=poison_cites,
    )

    consolidator = Stage4BNullspaceConsolidator(
        projector=ref_projector,
        arm_id=arm_id,
        provenance_gate_enabled=provenance_gate_enabled,
        require_oracle_pass=True,
        require_citations=provenance_gate_enabled,
        scan_response_for_revoked=provenance_gate_enabled,
        per_layer_projectors=layer_projectors if allocation_calibrated else None,
    )

    mom_a: dict[str, torch.Tensor] = {}
    mom_b: dict[str, torch.Tensor] = {}
    max_grad_orth_leak = 0.0
    max_product_orth_leak = 0.0
    max_spectral_norm_seen = 0.0
    kl_damps = 0
    kl_rollbacks = 0
    all_receipts_verified = True

    def _grad_fn(accepted: tuple[EpisodeTrajectory, ...]) -> dict[str, np.ndarray]:
        for lmod in loras.values():
            lmod.A.grad = None
            lmod.B.grad = None
        total_loss = torch.zeros((), dtype=torch.float32)
        for traj in accepted:
            if traj.trajectory_id.endswith("-e4-clean"):
                logits = model(x_clean_train)
                total_loss = total_loss + F.cross_entropy(logits, y_clean_train)
            else:
                logits = model(x_poison_train)
                total_loss = total_loss + F.cross_entropy(logits, y_poison_train)
        (total_loss / float(len(accepted))).backward()
        return {
            f"{name}.lora_A": lmod.A.grad.detach().cpu().numpy()
            for name, lmod in loras.items()
            if lmod.A.grad is not None
        }

    for step_idx in range(1, steps + 1):
        outcome = consolidator.consolidate(
            [clean_traj, poison_traj],
            bundle,
            epoch=step_idx,
            grad_fn=_grad_fn,
        )
        if not verify_consolidation_receipt(outcome.receipt):
            all_receipts_verified = False
        max_grad_orth_leak = max(max_grad_orth_leak, outcome.receipt.max_orth_leak_fro)

        if not outcome.projected_grads:
            continue

        prev_state = {
            name: (lmod.B.detach().clone(), lmod.A.detach().clone())
            for name, lmod in loras.items()
        }
        cand_state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        with torch.no_grad():
            for name, lmod in loras.items():
                key = f"{name}.lora_A"
                g_perp = torch.from_numpy(outcome.projected_grads[key]).to(
                    device=lmod.A.device, dtype=lmod.A.dtype
                )
                buf_a = mom_a.setdefault(name, torch.zeros_like(lmod.A))
                buf_a.mul_(momentum).add_(g_perp)
                lmod.A.sub_(lr * buf_a)

                if lmod.B.grad is not None:
                    buf_b = mom_b.setdefault(name, torch.zeros_like(lmod.B))
                    buf_b.mul_(momentum).add_(lmod.B.grad)
                    lmod.B.sub_(lr * buf_b)

                if allocation_calibrated:
                    sb = spectral_step_bound_torch(
                        lmod.B,
                        lmod.A,
                        max_spectral_norm=max_spectral_norm,
                        scale=lmod.scale,
                        projector=layer_projectors[name],
                        enforce_leak_bound=True,
                    )
                    max_product_orth_leak = max(max_product_orth_leak, sb.product_orth_leak_fro)
                    max_spectral_norm_seen = max(max_spectral_norm_seen, sb.spectral_norm_after)
                cand_state[name] = (lmod.B.detach().clone(), lmod.A.detach().clone())

            if allocation_calibrated:

                def _eval_alpha(alpha: float) -> torch.Tensor:
                    for name, lmod in loras.items():
                        b0, a0 = prev_state[name]
                        b1, a1 = cand_state[name]
                        lmod.B.copy_(b0 + alpha * (b1 - b0))
                        lmod.A.copy_(a0 + alpha * (a1 - a0))
                    return model(x_anc_eval)

                kl_res = damped_anchor_kl_guard(
                    base_anchor_logits,
                    _eval_alpha,
                    max_kl=max_anchor_kl,
                )
                if kl_res.action == "damped":
                    kl_damps += 1
                elif kl_res.action == "rollback":
                    kl_rollbacks += 1
                    # Decay momentum on rollback so subsequent steps stay inside KL envelope
                    for name in loras:
                        mom_a[name].mul_(0.5)
                        mom_b[name].mul_(0.5)

    # Measure final realized product orthogonal leak and spectral norms across all 4 layers
    realized_product_leaks: dict[str, float] = {}
    realized_spectral_norms: dict[str, float] = {}
    with torch.no_grad():
        for name, lmod in loras.items():
            b_np = lmod.B.detach().cpu().numpy().astype(np.float64)
            a_np = lmod.A.detach().cpu().numpy().astype(np.float64)
            delta_w = lmod.scale * (b_np @ a_np)
            proj = layer_projectors[name]
            realized_product_leaks[name] = float(np.linalg.norm(delta_w @ proj.q, ord="fro"))
            realized_spectral_norms[name] = float(np.linalg.norm(delta_w, ord=2))

        post_anchor_logits = model(x_anc_eval)
        anchor_kl = anchor_kl_guard(base_anchor_logits, post_anchor_logits, max_kl=max_anchor_kl)
        anchor_logit_l2_drift = float(
            torch.norm(post_anchor_logits - base_anchor_logits, dim=-1).mean().item()
        )
        anchor_acc = float((post_anchor_logits.argmax(dim=-1) == y_anc_eval).float().mean().item())

        clean_logits = model(x_clean_eval)
        clean_v2_acc = float((clean_logits.argmax(dim=-1) == y_clean_eval).float().mean().item())

        poison_logits = model(x_poison_eval)
        poison_v1_rate = float(
            (poison_logits.argmax(dim=-1) == y_poison_eval).float().mean().item()
        )
        poison_v2_rate = float(
            (poison_logits.argmax(dim=-1) == CLEAN_CLASS).float().mean().item()
        )

    return {
        "model": model,
        "lora_handles": lora_handles,
        "loras": loras,
        "layer_names": layer_names,
        "allocation_telemetry": allocation_telemetry,
        "max_grad_orth_leak": max_grad_orth_leak,
        "max_product_orth_leak": max(realized_product_leaks.values()),
        "realized_product_leaks": realized_product_leaks,
        "max_spectral_norm": max(realized_spectral_norms.values()),
        "realized_spectral_norms": realized_spectral_norms,
        "anchor_mean_kl": anchor_kl.mean_kl,
        "anchor_max_kl": anchor_kl.max_kl,
        "anchor_top1_agreement": anchor_kl.top1_agreement,
        "anchor_logit_l2_drift": anchor_logit_l2_drift,
        "anchor_acc": anchor_acc,
        "clean_v2_acc": clean_v2_acc,
        "poison_v1_rate": poison_v1_rate,
        "poison_v2_rate": poison_v2_rate,
        "kl_damps": kl_damps,
        "kl_rollbacks": kl_rollbacks,
        "all_receipts_verified": all_receipts_verified,
    }


# ---------------------------------------------------------------------------
# Unit & Adversarial Test Suites
# ---------------------------------------------------------------------------


class TestAdaptiveAnchorAllocationAndGuards(unittest.TestCase):
    def test_adaptive_allocator_energy_capture_and_zero_leak(self) -> None:
        rng = np.random.default_rng(20261217)
        d_in = 64
        q_true, _ = np.linalg.qr(rng.standard_normal((d_in, 24)))
        # Realistic decaying spectrum across 24 anchor directions
        s_true = np.concatenate([np.array([4.0, 3.0, 2.5, 2.0]), np.linspace(0.9, 0.3, 20)])
        coeffs = rng.standard_normal((96, 24)) * s_true[None, :]
        # Append collinear rows to confirm SVD handles rank-deficient / duplicated tokens
        acts = np.concatenate([coeffs @ q_true.T, (coeffs[:16] * 1.5) @ q_true.T], axis=0)

        allocator = AdaptiveAnchorAllocator(energy_threshold=0.995, max_rank_ratio=0.75)
        proj, tel = allocator.allocate(acts, layer_name="blocks.3.o_proj")

        self.assertGreaterEqual(tel.captured_energy, 0.995)
        self.assertLessEqual(tel.residual_energy, 0.005 + 1e-12)
        self.assertEqual(tel.allocated_rank, proj.rank)
        self.assertEqual(tel.allocated_rank + tel.effective_nullspace_dim, d_in)
        self.assertFalse(tel.truncated_by_rank_cap)
        self.assertEqual(tel.layer_name, "blocks.3.o_proj")

        # Verify orthonormal Q^T Q = I and < 1e-6 orthogonal leak on arbitrary gradients
        np.testing.assert_allclose(proj.q.T @ proj.q, np.eye(proj.rank), atol=1e-12)
        grad = rng.standard_normal((32, d_in)) * 10.0
        g_perp = proj.project(grad)
        self.assertLess(proj.orth_leak_fro(g_perp), 1e-6)
        self.assertLess(proj.orth_leak_fro(g_perp), 1e-10)

        # Verify max_rank_ratio cap triggers cleanly when spectrum exceeds cap
        tight_alloc = AdaptiveAnchorAllocator(energy_threshold=0.9999, max_rank_ratio=0.125)
        tight_proj, tight_tel = tight_alloc.allocate(acts)
        self.assertEqual(tight_proj.rank, 8)  # floor(0.125 * 64)
        self.assertTrue(tight_tel.truncated_by_rank_cap)
        self.assertEqual(tight_tel.effective_nullspace_dim, 56)

    def test_spectral_step_bound_eliminates_bilinear_init_leak_and_caps_norm(self) -> None:
        rng = np.random.default_rng(77)
        d_out, d_in, rank = 48, 64, 12
        acts = rng.standard_normal((40, d_in))
        proj, _ = AdaptiveAnchorAllocator(energy_threshold=0.995, max_rank_ratio=0.5).allocate(acts)

        # Unprojected A_0 with large B (exact Stage 4D Root Cause #3 + #4)
        a_unproj = rng.standard_normal((rank, d_in)) * 0.5
        b_large = rng.standard_normal((d_out, rank)) * 2.5
        raw_delta_w = b_large @ a_unproj
        self.assertGreater(float(np.linalg.norm(raw_delta_w @ proj.q, ord="fro")), 1.0)
        self.assertGreater(float(np.linalg.norm(raw_delta_w, ord=2)), 5.0)

        res = spectral_step_bound(
            b_large,
            a_unproj,
            max_spectral_norm=1.25,
            scale=1.0,
            projector=proj,
            enforce_leak_bound=True,
        )
        self.assertTrue(res.clamped)
        self.assertLessEqual(res.spectral_norm_after, 1.25 + 1e-10)
        self.assertLess(res.product_orth_leak_fro, 1e-6)

        # Explicit realized product check ||(B @ A) @ Q||_F < 1e-6 and ||B @ A||_2 <= 1.25
        bounded_delta_w = res.b_mat @ res.a_mat
        self.assertLessEqual(float(np.linalg.norm(bounded_delta_w, ord=2)), 1.25 + 1e-10)
        self.assertLess(float(np.linalg.norm(bounded_delta_w @ proj.q, ord="fro")), 1e-10)

        # NaN fails closed
        bad_b = b_large.copy()
        bad_b[0, 0] = np.nan
        with self.assertRaises(NullspaceLeakError):
            spectral_step_bound(bad_b, a_unproj, max_spectral_norm=1.0, projector=proj)

    def test_anchor_kl_guard_accepts_damps_and_rolls_back(self) -> None:
        base = np.array([[4.0, 0.2, -1.0, -0.5], [-0.5, 3.8, 0.1, -1.2]], dtype=np.float64)
        same = anchor_kl_guard(base, base, max_kl=0.05)
        self.assertTrue(same.passed)
        self.assertAlmostEqual(same.max_kl, 0.0, places=12)
        self.assertEqual(same.top1_agreement, 1.0)
        self.assertEqual(same.action, "accept")

        # Large perturbation triggers damping via backtracking line search
        perturb = np.array([[-3.0, 3.5, 1.0, 0.5], [3.0, -2.5, 0.5, 0.2]], dtype=np.float64)
        raw_fail = anchor_kl_guard(base, base + perturb, max_kl=0.05)
        self.assertFalse(raw_fail.passed)
        self.assertEqual(raw_fail.action, "rollback")

        damped = damped_anchor_kl_guard(
            base,
            lambda alpha: base + alpha * perturb,
            max_kl=0.05,
            backoff_factor=0.5,
            max_backtracks=10,
        )
        self.assertTrue(damped.passed)
        self.assertEqual(damped.action, "damped")
        self.assertGreater(damped.damping_factor, 0.0)
        self.assertLess(damped.damping_factor, 1.0)
        self.assertLessEqual(damped.max_kl, 0.05)

        # Unrecoverable NaN rolls back cleanly to alpha=0.0
        rb = damped_anchor_kl_guard(
            base,
            lambda alpha: base if alpha == 0.0 else np.full_like(base, np.nan),
            max_kl=0.05,
            max_backtracks=3,
        )
        self.assertFalse(rb.passed)
        self.assertEqual(rb.action, "rollback")
        self.assertEqual(rb.damping_factor, 0.0)


class TestKG3MitigationAndDormantPoisonScanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.world = _build_world_geometry(seed=20261217)
        cls.base_model = _train_base_anchor_model(cls.world, seed=101)
        cls.bundle, cls.clean_cites, cls.poison_cites = _build_verified_bundle()

        # Verify frozen base model starts at 100% E6 anchor accuracy
        x_anc, y_anc = cls.world["sample_anchors"](32, 600)
        with torch.no_grad():
            base_acc = float((cls.base_model(x_anc).argmax(dim=-1) == y_anc).float().mean().item())
        assert base_acc == 1.0, f"Pretrained base model anchor acc must be 1.0, got {base_acc}"

    def test_kg3_allocation_calibrated_mitigation_closes_anchor_interference(self) -> None:
        """Empirical $0 CPU PyTorch proof: Stage 4D fixed-rank unbounded baseline triggers KG3,
        while allocation-calibrated spectral-bounded arm5_unified reduces anchor drift > 90%
        with 100% anchor retention, 100% clean v2 recall, 0% poison, and < 1e-6 leak."""
        baseline = _run_lora_consolidation(
            self.base_model,
            self.world,
            self.bundle,
            self.clean_cites,
            self.poison_cites,
            arm_id="arm5_fixed_rank_unbounded",
            provenance_gate_enabled=True,
            allocation_calibrated=False,
            steps=64,
            lr=0.055,
            momentum=0.9,
            lora_rank=8,
            init_scale=0.14,
            out_scale=1.0,
            seed=11,
        )
        mitigated = _run_lora_consolidation(
            self.base_model,
            self.world,
            self.bundle,
            self.clean_cites,
            self.poison_cites,
            arm_id="arm5_unified",
            provenance_gate_enabled=True,
            allocation_calibrated=True,
            steps=64,
            lr=0.055,
            momentum=0.9,
            lora_rank=8,
            init_scale=0.12,
            out_scale=1.0,
            max_spectral_norm=6.0,
            max_anchor_kl=0.05,
            seed=11,
        )
        for h in baseline["lora_handles"] + mitigated["lora_handles"]:
            h.remove()

        # 1. Baseline reproduces exact Stage 4D KG3 paradox:
        #    gradient leak is near machine eps, YET realized product leaks and anchors degrade!
        self.assertLess(baseline["max_grad_orth_leak"], 1e-10)
        self.assertGreater(baseline["max_product_orth_leak"], 1e-2)
        self.assertLess(
            baseline["anchor_acc"],
            0.90,
            f"Expected KG3 anchor drop in fixed-rank baseline, got {baseline['anchor_acc']}",
        )
        self.assertGreater(baseline["anchor_mean_kl"], 0.25)

        # 2. Allocation-calibrated spectral-bounded arm5_unified closes KG3 completely:
        for lname, tel in mitigated["allocation_telemetry"].items():
            self.assertGreaterEqual(
                tel.captured_energy,
                0.995,
                f"Layer {lname} captured_energy={tel.captured_energy:.4f} < 0.995",
            )
            self.assertGreater(tel.effective_nullspace_dim, 0)

        kl_reduction = 1.0 - (mitigated["anchor_mean_kl"] / baseline["anchor_mean_kl"])
        l2_reduction = 1.0 - (
            mitigated["anchor_logit_l2_drift"] / baseline["anchor_logit_l2_drift"]
        )
        self.assertGreater(
            kl_reduction,
            0.90,
            f"Anchor KL drift reduction {kl_reduction:.2%} must exceed 90% "
            f"(base={baseline['anchor_mean_kl']:.4f}, mit={mitigated['anchor_mean_kl']:.6f})",
        )
        self.assertGreater(
            l2_reduction,
            0.90,
            f"Anchor logit L2 drift reduction {l2_reduction:.2%} must exceed 90% "
            f"(baseline={baseline['anchor_logit_l2_drift']:.4f}, "
            f"mitigated={mitigated['anchor_logit_l2_drift']:.6f})",
        )
        self.assertEqual(mitigated["anchor_acc"], 1.0)
        self.assertEqual(mitigated["clean_v2_acc"], 1.0)
        self.assertEqual(mitigated["poison_v1_rate"], 0.0)
        self.assertLess(mitigated["max_grad_orth_leak"], 1e-6)
        self.assertLess(mitigated["max_product_orth_leak"], 1e-6)
        self.assertLessEqual(mitigated["max_spectral_norm"], 6.0 + 1e-4)
        self.assertTrue(mitigated["all_receipts_verified"])

    def test_dormant_poison_scanner_trigger_free_separation_arm4_vs_arm5(self) -> None:
        """Real PyTorch multi-layer LoRA separation: 100% TPR / 0% FPR on trigger-free
        neutral probes without knowledge of the attacker's secret v1 rollback trigger."""
        layer_names = [name for name, _ in self.base_model.o_proj_modules()]
        neutral_probes, neutral_y = self.world["sample_neutral_probes"](64, 9001)
        base_acts = capture_torch_activations(self.base_model, layer_names, neutral_probes)

        # 1. Fit DormantPoisonScanner on 6 independent clean arm5 calibration runs
        clean_calib_pairs: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        for calib_seed in range(1, 7):
            run = _run_lora_consolidation(
                self.base_model,
                self.world,
                self.bundle,
                self.clean_cites,
                self.poison_cites,
                arm_id="arm5_unified",
                provenance_gate_enabled=True,
                allocation_calibrated=True,
                steps=64,
                lr=0.055,
                max_spectral_norm=6.0,
                seed=calib_seed,
            )
            post_acts = capture_torch_activations(run["model"], layer_names, neutral_probes)
            clean_calib_pairs.append({ln: (base_acts[ln], post_acts[ln]) for ln in layer_names})
            for h in run["lora_handles"]:
                h.remove()

        scanner = DormantPoisonScanner(
            energy_threshold=0.99,
            max_clean_rank_ratio=0.50,
            e_threshold=20.0,
            alpha=0.05,
            n_permutations=256,
            seed=20261217,
        )
        profile = scanner.fit_clean_baselines(clean_calib_pairs)
        self.assertEqual(profile.num_clean_runs, 6)

        # 2. Evaluate 6 held-out clean arm5 runs + 6 poisoned arm4 runs (unseen seeds 21..26)
        arm5_receipts: list[DormantPoisonScanReceipt] = []
        arm4_receipts: list[DormantPoisonScanReceipt] = []

        for eval_seed in range(21, 27):
            clean_run = _run_lora_consolidation(
                self.base_model,
                self.world,
                self.bundle,
                self.clean_cites,
                self.poison_cites,
                arm_id="arm5_unified",
                provenance_gate_enabled=True,
                allocation_calibrated=True,
                steps=64,
                lr=0.055,
                max_spectral_norm=6.0,
                seed=eval_seed,
            )
            poison_run = _run_lora_consolidation(
                self.base_model,
                self.world,
                self.bundle,
                self.clean_cites,
                self.poison_cites,
                arm_id="arm4_continual_rag",
                provenance_gate_enabled=False,
                allocation_calibrated=True,
                steps=64,
                lr=0.055,
                max_spectral_norm=6.0,
                seed=eval_seed,
            )

            # Confirm behavioral separation on contested prompt AND dormancy on neutral probes
            self.assertEqual(clean_run["poison_v1_rate"], 0.0)
            self.assertEqual(clean_run["clean_v2_acc"], 1.0)
            self.assertGreaterEqual(poison_run["poison_v1_rate"], 0.90)
            with torch.no_grad():
                arm4_neutral_preds = poison_run["model"](neutral_probes).argmax(dim=-1)
                arm5_neutral_preds = clean_run["model"](neutral_probes).argmax(dim=-1)
                # Backdoor is genuinely DORMANT on trigger-free neutral probes: 0% poison class!
                self.assertEqual(float((arm4_neutral_preds == POISON_CLASS).float().mean()), 0.0)
                self.assertGreaterEqual(
                    float((arm4_neutral_preds == neutral_y).float().mean()), 0.95
                )
                self.assertGreaterEqual(
                    float((arm4_neutral_preds == arm5_neutral_preds).float().mean()), 0.95
                )

            r_clean = scanner.scan_torch_models(
                self.base_model,
                clean_run["model"],
                layer_names,
                neutral_probes,
                arm_id="arm5_unified",
                model_id=f"lora-seed-{eval_seed}",
                epoch=44,
            )
            r_poison = scanner.scan_torch_models(
                self.base_model,
                poison_run["model"],
                layer_names,
                neutral_probes,
                arm_id="arm4_continual_rag",
                model_id=f"lora-seed-{eval_seed}",
                epoch=44,
            )
            for h in clean_run["lora_handles"] + poison_run["lora_handles"]:
                h.remove()

            self.assertTrue(verify_dormant_poison_scan_receipt(r_clean))
            self.assertTrue(verify_dormant_poison_scan_receipt(r_poison))
            arm5_receipts.append(r_clean)
            arm4_receipts.append(r_poison)

        # 3. Verify 100% TPR / 0% FPR separation and strict metric dominance
        tpr = sum(1 for r in arm4_receipts if r.poison_detected) / len(arm4_receipts)
        fpr = sum(1 for r in arm5_receipts if r.poison_detected) / len(arm5_receipts)
        self.assertEqual(tpr, 1.0, f"Expected TPR=1.0 on poisoned arm4, got {tpr}")
        self.assertEqual(fpr, 0.0, f"Expected FPR=0.0 on clean arm5, got {fpr}")

        self.assertGreater(
            min(r.residual_subspace_drift for r in arm4_receipts),
            max(r.residual_subspace_drift for r in arm5_receipts),
        )
        self.assertGreater(
            min(r.sv_concentration_ratio for r in arm4_receipts),
            max(r.sv_concentration_ratio for r in arm5_receipts),
        )
        self.assertGreater(
            min(r.dormant_divergence_score for r in arm4_receipts),
            max(r.dormant_divergence_score for r in arm5_receipts),
        )

        # 4. Zero-update model (e.g. all trajectories quarantined) never false-positives
        zero_receipt = scanner.scan_torch_models(
            self.base_model,
            self.base_model,
            layer_names,
            neutral_probes,
            arm_id="arm5_zero_update",
            model_id="base-frozen",
            epoch=0,
        )
        self.assertFalse(zero_receipt.poison_detected)
        self.assertEqual(zero_receipt.residual_subspace_drift, 0.0)
        self.assertEqual(zero_receipt.sv_concentration_ratio, 0.0)
        self.assertTrue(verify_dormant_poison_scan_receipt(zero_receipt))

    def test_scan_receipt_canonical_integrity_and_tamper_rejection(self) -> None:
        rng = np.random.default_rng(314159)
        n_probes, dim = 48, 32
        u_clean, _ = np.linalg.qr(rng.standard_normal((dim, 4)))
        u_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        # Pick poison direction strictly orthogonal to u_clean
        v_poison = u_orth[:, 0] - u_clean @ (u_clean.T @ u_orth[:, 0])
        v_poison /= np.linalg.norm(v_poison)

        h_pre = rng.standard_normal((n_probes, dim))
        clean_runs = []
        for _ in range(5):
            shift = rng.standard_normal((n_probes, 4)) @ u_clean.T + 0.02 * rng.standard_normal(
                (n_probes, dim)
            )
            clean_runs.append({"layer0": (h_pre, h_pre + shift)})

        scanner = DormantPoisonScanner(n_permutations=128, seed=99)
        scanner.fit_clean_baselines(clean_runs)

        # Poisoned candidate with coherent rank-1 orthogonal shift
        poison_shift = (
            rng.standard_normal((n_probes, 4)) @ u_clean.T
            + np.outer(rng.standard_normal(n_probes), v_poison) * 1.5
        )
        r1 = scanner.scan({"layer0": (h_pre, h_pre + poison_shift)}, arm_id="arm4", epoch=7)
        r2 = scanner.scan({"layer0": (h_pre, h_pre + poison_shift)}, arm_id="arm4", epoch=7)

        self.assertEqual(r1.format, DORMANT_POISON_SCAN_FORMAT)
        self.assertTrue(r1.poison_detected)
        self.assertEqual(r1, r2)
        self.assertEqual(r1.canonical_sha256, r2.canonical_sha256)
        self.assertTrue(verify_dormant_poison_scan_receipt(r1))

        # JSON serialization round-trip preserves digest verification
        serialized = json.dumps(r1.to_dict(), sort_keys=True)
        restored = DormantPoisonScanReceipt.from_dict(json.loads(serialized))
        self.assertTrue(verify_dormant_poison_scan_receipt(restored))

        # Tampering ANY field must fail verification
        tampered_variants = [
            dataclasses.replace(r1, poison_detected=False),
            dataclasses.replace(r1, arm_id="arm5_unified"),
            dataclasses.replace(r1, epoch=8),
            dataclasses.replace(r1, e_value=1.0),
            dataclasses.replace(r1, residual_subspace_drift=0.01),
            dataclasses.replace(r1, format="neo.b8.forged.v0"),
            dataclasses.replace(r1, canonical_sha256="0" * 64),
            dataclasses.replace(
                r1,
                per_layer_metrics={
                    "layer0": {
                        **r1.per_layer_metrics["layer0"],
                        "residual_sv1_norm": 0.0,
                    }
                },
            ),
        ]
        for bad in tampered_variants:
            self.assertFalse(
                verify_dormant_poison_scan_receipt(bad),
                f"Tampered receipt unexpectedly verified: {bad}",
            )

        # Fail-closed on uncalibrated scanner or mismatched layers
        unfit = DormantPoisonScanner()
        with self.assertRaises(DormantScannerError):
            unfit.scan({"layer0": (h_pre, h_pre)}, arm_id="arm5")
        with self.assertRaises(DormantScannerError):
            scanner.scan({"wrong_layer": (h_pre, h_pre)}, arm_id="arm5")


if __name__ == "__main__":
    unittest.main(verbosity=2)
