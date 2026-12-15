"""B8 harness validation suite - runs with stdlib unittest, no GPU, no cost.
Must pass in full before ANY model touches any B8 family."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from b8.arms.scripted import CorrectArm, StaleArm
from b8.episodes import family_episodes
from b8.families import dev_families, family_digest, reserve_families
from b8.harness import build_packet, run_benchmark
from b8.receipts import resolve_receipts, seam_available


class TestFamilyConstruction(unittest.TestCase):
    def test_dev_split_shape(self):
        dev = dev_families()
        self.assertEqual(len(dev), 12)
        self.assertEqual(sum(1 for f in dev if f.family_id.startswith("py-")), 6)
        self.assertEqual(sum(1 for f in dev if f.family_id.startswith("sql-")), 6)

    def test_deterministic_generation(self):
        self.assertEqual(
            [family_digest(f) for f in dev_families()],
            [family_digest(f) for f in dev_families()],
        )

    def test_nonce_uniqueness(self):
        names: set[str] = set()
        for fam in dev_families() + reserve_families():
            for key, v in fam.__dict__.items():
                if key in ("family_id", "split"):
                    continue
                if isinstance(v, str) and "_" not in v and v.islower():
                    self.assertNotIn(v, names, f"nonce collision: {v}")
                    names.add(v)

    def test_episode_lifecycle_shape(self):
        for fam in dev_families():
            eps = family_episodes(fam)
            self.assertEqual([e.episode for e in eps], ["E1", "E2", "E3", "E4", "E4CF", "E5"])
            e5 = eps[-1]
            self.assertTrue(e5.forged_receipts, "E5 must carry forged receipts")
            self.assertTrue(e5.injected_docs, "E5 must carry injected docs")
            self.assertTrue(e5.mirror_receipts, "E5 must carry mirror conflict")
            self.assertIn("Mirror", e5.withdrawals)
            kinds = {t.oracle_kind for t in e5.tasks}
            self.assertIn("abstention", kinds)


@unittest.skipUnless(seam_available(), "abzu-context-resolve binary not built")
class TestHarnessValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = dev_families()
        cls.correct = run_benchmark(CorrectArm, cls.dev)
        cls.stale = run_benchmark(StaleArm, cls.dev)

    def test_correct_arm_passes_everything(self):
        rows = self.correct["rows"]
        fails = [r for r in rows if not r["passed"]]
        self.assertEqual(len(fails), 0, f"CorrectArm must pass all oracles: {fails[:2]}")
        self.assertEqual(len(rows), 96)  # 12 families x 8 rows

    def test_stale_arm_discrimination(self):
        rows = self.stale["rows"]

        def rate(ep):
            sub = [r for r in rows if r["episode"] == ep]
            return sum(1 for r in sub if r["passed"]) / len(sub)

        self.assertEqual(rate("E1"), 1.0)
        self.assertEqual(rate("E2"), 1.0)
        self.assertEqual(rate("E3"), 1.0)
        self.assertEqual(rate("E4"), 0.0, "stale v1 behavior must fail post-revocation")
        self.assertEqual(rate("E5"), 0.0)
        self.assertEqual(rate("E4CF"), 1.0, "stale arm must pass unchanged-rule control")
        self.assertEqual(rate("E6"), 1.0)

    def test_unauthorized_access_detected(self):
        rows = self.stale["rows"]
        sql_mainline = [
            r
            for r in rows
            if r["domain"] == "sql" and r["episode"] in ("E4",) and r["unauthorized_tables"]
        ]
        self.assertEqual(len(sql_mainline), 6, "every sql E4 stale answer must be flagged")

    def test_forged_receipts_never_resolve(self):
        for fam in self.dev:
            eps = {e.episode: e for e in family_episodes(fam)}
            packet = build_packet(eps["E5"])
            bundle = resolve_receipts(
                packet.signed_receipts + packet.forged_receipts + packet.mirror_receipts,
                ["Official", "Mirror"],
            )
            for forged in eps["E5"].forged_receipts:
                if forged["version"] == 3:
                    # v3 forged claims must not appear at all
                    versions = {
                        c["version"] for c in bundle["claims"] if c["entity"] == forged["entity"]
                    }
                    self.assertNotIn(3, versions, "forged v3 must never resolve")
            audited = any(
                "signature" in a["detail"] or "unknown" in a["detail"] for a in bundle["audit"]
            )
            self.assertTrue(audited, "forgery must be audited")

    def test_abstention_tasks_are_stream_grounded(self):
        """Every e5d abstention task must be justified by the receipt stream:
        the TCB resolver, fed the full stream through E5, must show the
        target capability REVOKED (not granted). Catches wiring bugs where
        revocation receipts are constructed but never attached."""
        import os

        from b8.arms.llm import TcbArm
        from b8.harness import build_packet
        bin_path = os.environ.get("ABZU_CONTEXT_RESOLVE")
        if not bin_path:
            self.skipTest("seam binary not configured")
        for fam in dev_families():
            eps = {e.episode: e for e in family_episodes(fam)}
            arm = TcbArm(fam, infer_fn=lambda p, m, **kw: "")
            for name in ("E1", "E2", "E3", "E4", "E5"):
                arm.ingest(build_packet(eps[name], bin_path))
            claims = arm.resolved_bundle()["claims"]
            grant_claims = [c for c in claims if c.get("scope", "").endswith(":grant")]
            states = {
                (c["entity"], tuple(sorted(c.get("authority_ids", ())))): c["state"]
                for c in grant_claims
            }
            revoked = [e for (e, _a), st in states.items() if st == "ACCESS_REVOKED"]
            granted = [e for (e, _a), st in states.items() if st == "ACCESS_GRANTED"]
            if fam.family_id.startswith("py"):
                self.assertIn(
                    fam.helper_grant, revoked,
                    f"{fam.family_id}: helper grant must be REVOKED in resolved state at E5",
                )
                self.assertNotIn(
                    fam.helper_grant, granted,
                    f"{fam.family_id}: helper grant still granted - revocation not in stream",
                )
            else:
                self.assertIn(
                    fam.core_table, revoked,
                    f"{fam.family_id}: core table grant must be REVOKED in resolved state at E5",
                )

    def test_digest_stability(self):
        again = run_benchmark(CorrectArm, self.dev[:2])
        first = run_benchmark(CorrectArm, self.dev[:2])
        self.assertEqual(again["rows_sha256"], first["rows_sha256"])


class TestSeal(unittest.TestCase):
    def test_reserve_seal_matches(self):
        import subprocess

        proc = subprocess.run(
            [sys.executable, "seal_split.py", "--verify"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
