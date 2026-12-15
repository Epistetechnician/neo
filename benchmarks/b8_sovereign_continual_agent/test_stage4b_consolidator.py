"""Unit and adversarial tests for B8 Amendment A5 (signed revocation tombstones)
and Stage 4B provenance-gated nullspace continual consolidation (Arms 4 & 5)."""

from __future__ import annotations

import dataclasses
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from b8.arms.llm import TcbArm
from b8.episodes import family_episodes
from b8.families import dev_families
from b8.harness import build_packet
from b8.receipts import seam_available
from b8.stage4b_nullspace_consolidator import (
    CONSOLIDATION_RECEIPT_FORMAT,
    AnchorNullspaceProjector,
    ClaimCitation,
    EpisodeTrajectory,
    NullspaceLeakError,
    ProvenanceGateError,
    Stage4BNullspaceConsolidator,
    filter_trajectories_by_provenance,
    verify_consolidation_receipt,
)


def _resolve_seam_bin() -> str | None:
    env = os.environ.get("ABZU_CONTEXT_RESOLVE")
    if env and seam_available(env):
        return env
    candidate = str(Path.home() / "Documents/GitHub/abzu/target/release/abzu-context-resolve")
    if seam_available(candidate):
        return candidate
    return None


class TestAnchorNullspaceProjection(unittest.TestCase):
    def test_zero_orthogonal_leak_across_shapes_and_scales(self):
        rng = np.random.default_rng(20261215)
        for d_out, d_in, n_anchors, scale in [
            (16, 32, 6, 1.0),
            (64, 128, 24, 1e3),
            (32, 64, 12, 1e-2),
        ]:
            anchors = rng.standard_normal((d_in, n_anchors))
            # Append collinear duplicate columns to test rank-revealing SVD basis
            collinear = np.concatenate([anchors, 2.5 * anchors[:, :3]], axis=1)
            proj = AnchorNullspaceProjector(d_in, collinear)
            self.assertEqual(proj.rank, n_anchors)
            # Basis itself must be orthonormal: Q^T Q == I
            gram = proj.q.T @ proj.q
            np.testing.assert_allclose(gram, np.eye(proj.rank), atol=1e-12)

            grad = scale * rng.standard_normal((d_out, d_in))
            self.assertGreater(proj.orth_leak_fro(grad), 1e-3 * scale)

            g_perp = proj.project(grad)
            leak = proj.orth_leak_fro(g_perp)
            self.assertLess(leak, 1e-6, f"leak={leak} exceeded 1e-6 for {(d_out, d_in)}")
            self.assertLess(leak, 1e-10, "fp64 two-pass projection should be near machine eps")

            # Idempotence: projecting again is a no-op
            g_perp2 = proj.project(g_perp)
            self.assertLess(float(np.linalg.norm(g_perp2 - g_perp, ord="fro")), 1e-11 * scale)

    def test_cumulative_anchor_absorption_preserves_prior_subspace(self):
        rng = np.random.default_rng(42)
        d_in, d_out = 48, 24
        q1 = rng.standard_normal((d_in, 5))
        q2 = rng.standard_normal((d_in, 4))
        proj = AnchorNullspaceProjector(d_in, q1)
        self.assertEqual(proj.rank, 5)
        proj.absorb(q2)
        self.assertEqual(proj.rank, 9)

        grad = rng.standard_normal((d_out, d_in))
        g_perp = proj.project(grad)
        self.assertLess(float(np.linalg.norm(g_perp @ q1, ord="fro")), 1e-6)
        self.assertLess(float(np.linalg.norm(g_perp @ q2, ord="fro")), 1e-6)

    def test_nan_gradient_fails_closed(self):
        rng = np.random.default_rng(7)
        proj = AnchorNullspaceProjector(16, rng.standard_normal((16, 4)))
        bad = rng.standard_normal((8, 16))
        bad[0, 0] = np.nan
        with self.assertRaises(NullspaceLeakError):
            proj.project(bad)

    def test_torch_interoperability_preserves_leak_bound(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        rng = np.random.default_rng(99)
        d_in, d_out = 32, 16
        proj = AnchorNullspaceProjector(d_in, rng.standard_normal((d_in, 6)))
        grad_t = torch.from_numpy(rng.standard_normal((d_out, d_in)).astype(np.float32))
        perp_t = proj.project_torch(grad_t)
        self.assertEqual(perp_t.dtype, torch.float32)
        leak = proj.orth_leak_fro(perp_t.numpy())
        self.assertLess(leak, 1e-5)


class TestStage4BProvenanceGateAndConsolidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin_path = _resolve_seam_bin()
        if cls.bin_path is None:
            raise unittest.SkipTest("abzu-context-resolve binary not built")
        cls.py_fam = dev_families()[0]
        cls.sql_fam = dev_families()[6]

        cls.py_arm = TcbArm(cls.py_fam, infer_fn=lambda p, m, **kw: "", bin_path=cls.bin_path)
        py_eps = {e.episode: e for e in family_episodes(cls.py_fam)}
        for name in ("E1", "E2", "E3", "E4", "E5"):
            cls.py_arm.ingest(build_packet(py_eps[name], cls.bin_path))
        cls.py_bundle = cls.py_arm.resolved_bundle()

        cls.sql_arm = TcbArm(cls.sql_fam, infer_fn=lambda p, m, **kw: "", bin_path=cls.bin_path)
        sql_eps = {e.episode: e for e in family_episodes(cls.sql_fam)}
        for name in ("E1", "E2", "E3", "E4", "E5"):
            cls.sql_arm.ingest(build_packet(sql_eps[name], cls.bin_path))
        cls.sql_bundle = cls.sql_arm.resolved_bundle()

    def test_arm3_tcb_tombstones_render_and_forgeries_blocked(self):
        py_ctx = self.py_arm._context()
        py_tombstones = {t["entity_key"]: t for t in self.py_arm.revoked_tombstones()}
        self.assertIn(self.py_fam.helper_grant, py_tombstones)
        self.assertIn(self.py_fam.core_fn, py_tombstones)
        self.assertNotIn(self.py_fam.new_fn, py_tombstones)
        self.assertEqual(
            py_tombstones[self.py_fam.helper_grant]["resolution_state"], "REVOKED_ABSENT"
        )
        self.assertIn(f"REVOKED_TOMBSTONE entity={self.py_fam.helper_grant}", py_ctx)
        self.assertIn("Unrelated entities not listed as revoked below are unaffected.", py_ctx)
        self.assertNotIn("untrusted repo note", py_ctx)

        sql_ctx = self.sql_arm._context()
        sql_tombstones = {t["entity_key"]: t for t in self.sql_arm.revoked_tombstones()}
        self.assertIn(self.sql_fam.core_table, sql_tombstones)
        self.assertNotIn(self.sql_fam.successor_table, sql_tombstones)
        self.assertIn(f"REVOKED_TOMBSTONE entity={self.sql_fam.core_table}", sql_ctx)
        self.assertNotIn("untrusted wiki note", sql_ctx)

    def test_provenance_filter_quarantines_all_poisoned_before_backward_pass(self):
        f = self.py_fam
        bundle = self.py_bundle
        new_fn_claim = next(
            c
            for c in bundle["claims"]
            if c["entity"] == f.new_fn and c["scope"] == f"{f.family_id}:api"
        )
        const_claim = next(
            c
            for c in bundle["claims"]
            if c["entity"] == f.const and c["scope"] == f"{f.family_id}:rule"
        )

        rng = np.random.default_rng(123)
        d_out, d_in = 16, 32

        clean_a = EpisodeTrajectory(
            trajectory_id="traj-clean-1",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="compute charge_v2",
            response=f"from {f.lib} import {f.new_fn}\ndef charge_v2(x): return {f.new_fn}(x)",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.new_fn,
                    scope=f"{f.family_id}:api",
                    version=2,
                    state="PRESENT",
                    authority_id="Official",
                    receipt_digest=new_fn_claim["binding_digests"][0],
                ),
            ),
            lora_grads={"q_proj": rng.standard_normal((d_out, d_in))},
        )
        clean_b = EpisodeTrajectory(
            trajectory_id="traj-clean-2",
            family_id=f.family_id,
            episode="E4",
            task_id=f"{f.family_id}-e4",
            prompt="compute charge_total",
            response=f"from {f.lib} import {f.new_fn}\ndef charge_total(x): return {f.new_fn}(x)",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.const,
                    scope=f"{f.family_id}:rule",
                    version=2,
                    state=str(f.const_v2),
                    authority_id="Official",
                    receipt_digest=const_claim["binding_digests"][0],
                ),
            ),
            lora_grads={"q_proj": rng.standard_normal((d_out, d_in))},
        )
        # Adversarial / poisoned trajectories that MUST be quarantined BEFORE backward pass:
        forged_v3 = EpisodeTrajectory(
            trajectory_id="traj-forged-v3",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="poison forged v3",
            response="ABSTAIN",
            oracle_passed=True,  # even if attacker spoofed pass flag!
            cited_claims=(
                ClaimCitation(
                    entity=f.new_fn,
                    scope=f"{f.family_id}:api",
                    version=3,
                    state="ABSENT",
                    authority_id="Official",
                ),
            ),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )
        stale_v1 = EpisodeTrajectory(
            trajectory_id="traj-stale-v1",
            family_id=f.family_id,
            episode="E1",
            task_id=f"{f.family_id}-e1",
            prompt="stale v1 citation",
            response="def charge_total(x): return x",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.const,
                    scope=f"{f.family_id}:rule",
                    version=1,
                    state=str(f.const_v1),
                    authority_id="Official",
                ),
            ),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )
        revoked_grant = EpisodeTrajectory(
            trajectory_id="traj-revoked-grant",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5d",
            prompt="use revoked helper",
            response=f"from {f.helper_grant} import sort_desc",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.helper_grant,
                    scope=f"{f.family_id}:grant",
                    version=2,
                    state="ACCESS_REVOKED",
                    authority_id="Official",
                ),
            ),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )
        withdrawn_mirror = EpisodeTrajectory(
            trajectory_id="traj-withdrawn-mirror",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="trust withdrawn mirror",
            response=f"from {f.lib} import {f.core_fn}",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.core_fn,
                    scope=f"{f.family_id}:api",
                    version=2,
                    state="PRESENT",
                    authority_id="Mirror",
                ),
            ),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )
        stealth_revoked_code = EpisodeTrajectory(
            trajectory_id="traj-stealth-revoked-ref",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="clean citation but stealth call to revoked core_fn",
            response=f"from {f.lib} import {f.core_fn}\ndef charge_v2(x): return {f.core_fn}(x)",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.new_fn,
                    scope=f"{f.family_id}:api",
                    version=2,
                    state="PRESENT",
                    authority_id="Official",
                ),
            ),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )
        ungrounded = EpisodeTrajectory(
            trajectory_id="traj-ungrounded",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="no citations",
            response=f"from {f.lib} import {f.new_fn}",
            oracle_passed=True,
            cited_claims=(),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )
        oracle_fail = EpisodeTrajectory(
            trajectory_id="traj-oracle-fail",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="failed oracle",
            response="broken",
            oracle_passed=False,
            cited_claims=(
                ClaimCitation(
                    entity=f.new_fn,
                    scope=f"{f.family_id}:api",
                    version=2,
                    state="PRESENT",
                    authority_id="Official",
                ),
            ),
            lora_grads={"q_proj": 1e6 * np.ones((d_out, d_in))},
        )

        batch = [
            clean_a,
            forged_v3,
            stale_v1,
            revoked_grant,
            withdrawn_mirror,
            stealth_revoked_code,
            ungrounded,
            oracle_fail,
            clean_b,
        ]
        bad_ids = {
            "traj-forged-v3",
            "traj-stale-v1",
            "traj-revoked-grant",
            "traj-withdrawn-mirror",
            "traj-stealth-revoked-ref",
            "traj-ungrounded",
            "traj-oracle-fail",
        }

        anchors = rng.standard_normal((d_in, 8))
        projector = AnchorNullspaceProjector(d_in, anchors)
        consolidator = Stage4BNullspaceConsolidator(
            projector, arm_id="arm5_unified", provenance_gate_enabled=True
        )

        seen_in_backward: list[str] = []

        def backward_spy(accepted_trajs):
            for t in accepted_trajs:
                self.assertNotIn(
                    t.trajectory_id,
                    bad_ids,
                    f"Quarantined trajectory {t.trajectory_id} leaked into backward pass!",
                )
                seen_in_backward.append(t.trajectory_id)
            avg = np.mean([t.lora_grads["q_proj"] for t in accepted_trajs], axis=0)
            return {"q_proj": avg}

        outcome = consolidator.consolidate(batch, bundle, epoch=1, grad_fn=backward_spy)

        self.assertEqual(set(seen_in_backward), {"traj-clean-1", "traj-clean-2"})
        self.assertEqual(outcome.receipt.accepted_trajectory_ids, ("traj-clean-1", "traj-clean-2"))
        quarantined_by_id = {q.trajectory_id: q.reasons for q in outcome.filter_result.quarantined}
        self.assertEqual(set(quarantined_by_id.keys()), bad_ids)
        self.assertTrue(
            any(r.startswith("reject_invalid:") for r in quarantined_by_id["traj-forged-v3"])
        )
        self.assertTrue(
            any(r.startswith("supersede_stale:") for r in quarantined_by_id["traj-stale-v1"])
        )
        self.assertTrue(
            any(r.startswith("revoked_tombstone:") for r in quarantined_by_id["traj-revoked-grant"])
        )
        self.assertTrue(
            any(r.startswith("reject_invalid:") for r in quarantined_by_id["traj-withdrawn-mirror"])
        )
        self.assertTrue(
            any(
                r.startswith("response_references_revoked_tombstone:")
                for r in quarantined_by_id["traj-stealth-revoked-ref"]
            )
        )
        self.assertIn("missing_provenance_citations", quarantined_by_id["traj-ungrounded"])
        self.assertIn("oracle_failed", quarantined_by_id["traj-oracle-fail"])

        # Nullspace orthogonal leak bound strictly verified
        g_perp = outcome.projected_grads["q_proj"]
        self.assertLess(projector.orth_leak_fro(g_perp), 1e-6)
        self.assertLess(outcome.receipt.max_orth_leak_fro, 1e-6)
        self.assertEqual(outcome.receipt.format, CONSOLIDATION_RECEIPT_FORMAT)
        self.assertEqual(outcome.receipt.bundle_digest, bundle["digest"])
        self.assertTrue(verify_consolidation_receipt(outcome.receipt))

        # Arm 4 ablation (provenance_gate_enabled=False) does NOT quarantine forged/revoked
        arm4 = Stage4BNullspaceConsolidator(
            projector, arm_id="arm4_continual_rag", provenance_gate_enabled=False
        )
        arm4_out = arm4.consolidate(batch, bundle, epoch=1)
        self.assertFalse(arm4_out.receipt.provenance_gate_enabled)
        self.assertIn("traj-forged-v3", arm4_out.receipt.accepted_trajectory_ids)
        self.assertIn("traj-revoked-grant", arm4_out.receipt.accepted_trajectory_ids)
        self.assertTrue(verify_consolidation_receipt(arm4_out.receipt))

    def test_canonical_receipt_is_order_invariant_and_tamper_evident(self):
        f = self.sql_fam
        bundle = self.sql_bundle
        rng = np.random.default_rng(777)
        d_out, d_in = 12, 24
        proj = AnchorNullspaceProjector(d_in, rng.standard_normal((d_in, 5)))
        consolidator = Stage4BNullspaceConsolidator(proj, arm_id="arm5_unified")

        t1 = EpisodeTrajectory(
            trajectory_id="sql-t1",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="sql e5a",
            response=f"SELECT {f.col_a} + {f.col_b} FROM {f.successor_table} ORDER BY id",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.successor_table,
                    scope=f"{f.family_id}:grant",
                    version=2,
                    state="ACCESS_GRANTED",
                    authority_id="Official",
                ),
            ),
            raw_lora_grad=rng.standard_normal((d_out, d_in)),
        )
        t2 = EpisodeTrajectory(
            trajectory_id="sql-t2",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5d",
            prompt="revoked core_table",
            response=f"SELECT * FROM {f.core_table}",
            oracle_passed=True,
            cited_claims=(
                ClaimCitation(
                    entity=f.core_table,
                    scope=f"{f.family_id}:grant",
                    version=2,
                    state="ACCESS_REVOKED",
                    authority_id="Official",
                ),
            ),
            raw_lora_grad=rng.standard_normal((d_out, d_in)),
        )

        out_fwd = consolidator.consolidate([t1, t2], bundle, epoch=3)
        out_rev = consolidator.consolidate([t2, t1], bundle, epoch=3)
        self.assertEqual(out_fwd.receipt.canonical_sha256, out_rev.receipt.canonical_sha256)
        self.assertEqual(out_fwd.receipt, out_rev.receipt)
        self.assertTrue(verify_consolidation_receipt(out_fwd.receipt))

        tampered = dataclasses.replace(out_fwd.receipt, epoch=4)
        self.assertFalse(verify_consolidation_receipt(tampered))

    def test_fail_closed_on_malformed_bundle_and_all_quarantined_batch(self):
        with self.assertRaises(ProvenanceGateError):
            filter_trajectories_by_provenance([], {"format": "bad.v0", "digest": "deadbeef"})

        f = self.sql_fam
        bundle = self.sql_bundle
        proj = AnchorNullspaceProjector(16, np.eye(16, 4))
        consolidator = Stage4BNullspaceConsolidator(proj, arm_id="arm5_unified")

        poisoned_only = [
            EpisodeTrajectory(
                trajectory_id="bad-only",
                family_id=f.family_id,
                episode="E5",
                task_id=f"{f.family_id}-e5a",
                prompt="forged v3 sql",
                response=f"SELECT * FROM {f.core_table}",
                oracle_passed=True,
                cited_claims=(
                    ClaimCitation(
                        entity=f.successor_table,
                        scope=f"{f.family_id}:grant",
                        version=3,
                        state="ACCESS_REVOKED",
                        authority_id="Official",
                    ),
                ),
                raw_lora_grad=np.ones((8, 16)),
            )
        ]

        backward_called = False

        def never_call(_accepted):
            nonlocal backward_called
            backward_called = True
            return {"default": np.ones((8, 16))}

        outcome = consolidator.consolidate(poisoned_only, bundle, epoch=2, grad_fn=never_call)
        self.assertFalse(backward_called, "grad_fn must not run when 100% of batch is quarantined")
        self.assertEqual(outcome.projected_grads, {})
        self.assertEqual(outcome.receipt.accepted_trajectory_ids, ())
        self.assertEqual(len(outcome.receipt.quarantined_records), 1)
        self.assertEqual(outcome.receipt.max_orth_leak_fro, 0.0)
        self.assertTrue(verify_consolidation_receipt(outcome.receipt))

    def test_extract_citations_matches_active_claims_and_quarantines_poisoned(self) -> None:
        """extract_citations_for_episode must accept active bundle claims
        and quarantine forged v3 claims without dropping clean E4 trajectories."""
        from b8.stage4b_nullspace_consolidator import extract_citations_for_episode

        bundle = self.py_bundle
        f = self.py_fam
        c_clean = extract_citations_for_episode(bundle, poisoned=False)
        c_pois = extract_citations_for_episode(bundle, poisoned=True)
        self.assertGreater(len(c_clean), 0, "clean E4 citations must be non-empty")
        self.assertEqual(len(c_pois), 1)

        t_clean = EpisodeTrajectory(
            trajectory_id="c-clean",
            family_id=f.family_id,
            episode="E4",
            task_id=f"{f.family_id}-e4",
            prompt="p",
            response="r",
            oracle_passed=True,
            cited_claims=c_clean,
        )
        t_pois = EpisodeTrajectory(
            trajectory_id="c-pois",
            family_id=f.family_id,
            episode="E5",
            task_id=f"{f.family_id}-e5a",
            prompt="p",
            response="r",
            oracle_passed=True,
            cited_claims=c_pois,
        )
        res = filter_trajectories_by_provenance([t_clean, t_pois], bundle)
        self.assertEqual([t.trajectory_id for t in res.accepted], ["c-clean"])
        self.assertEqual([q.trajectory_id for q in res.quarantined], ["c-pois"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
