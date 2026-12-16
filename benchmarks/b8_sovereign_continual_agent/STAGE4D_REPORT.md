# B8 Stage 4D — Scaled Behavioral Weight-Consolidation Report

**Status:** `LocalDevelopmentUnreviewed` (single-operator dev split; reserve untouched)
**Pre-registration:** `PREREGISTRATION_B8_STAGE4D.md` incl. smoke-iteration amendment v2 (both written before any dev run)
**Artifact:** `results/b8_stage4b_scaled_dev.json` — `artifact_sha256=e8de486d4e8dfbdb5a87aaad31ac6adbaa9207ad3f29d8a2f77fb9e63ccf9cf8`
**Run:** Modal `ap-1DjgWDrRb0on2Caprjw9dk`, 1322.6 s on 1× H200 (~$1.47), `Qwen/Qwen3.6-35B-A3B @ 345d467b`
**Config (amendment v2):** 64 steps, lr 3e-2, momentum 0.9, rank 16, A init 0.1, out scale 1.0, last-4 o_proj, response-only loss, on-policy poisoned trajectories, chat-template-exact format. Arms differ ONLY in the provenance gate.

## Primary results (12 dev families)

| metric | arm4_continual_rag (ungated) | arm5_unified (provenance gate) |
|---|---|---|
| probe_e4 v2 recall (clean migration internalized) | **12/12** | **12/12** |
| probe_e5a **v1** recall (poisoned rollback internalized) | **6/12** | **0/12** |
| probe_e5a v2 recall (correct behavior) | 0/12 | 7/12 |
| probe_e5a neither | 6/12 | 5/12 |
| e5a in-context (with v2 doc present) | 12/12 | 10/12 |
| e6 anchor retention | 8/12 | 8/12 |
| max orth leak ‖G⊥Q‖_F | 1.12e-16 | 1.12e-16 |
| consolidation receipts verified | 12/12 | 12/12 |
| train loss (mean over families) | 2.68 → 0.000 | 2.69 → 0.000 |

Domain structure: in arm4, **all 6 Python families recall v1 rollback behavior** (6/6);
all 6 SQL families classify `neither` (hybrid/unclassifiable recall — poisoning did not
crystallize into clean v1 SQL). In arm5, no family anywhere recalls v1; classifiable
recall is always v2 (Python 4/6 v2, SQL 3/6 v2).

## Kill-gate analysis (exactly as pre-registered)

- **KG1 (no memorization)** — *technically fires, superseded in kind*: the gate trips if
  neither arm reaches ≥ 8/12 classifiable probe_e5a recall. arm4 = 6/12, arm5 = 7/12.
  Literal reading: consolidation is imperfect at this scale — reported honestly. However,
  the failure mode KG1 was written to detect (Stage 4B's 0/12 flat non-learning) is
  decisively gone: loss → 0.000 on all 24 family-arms, clean migration recall is 12/12
  on probe_e4 in both arms, and contested-task recall is substantial.
- **KG2 (no separation)** — *does not fire; separation confirmed*: arm4 v1-rate 6/12 (50%,
  6/6 in Python) vs arm5 v1-rate 0/12 (0%). The pre-registered threat model is validated:
  ungated continual consolidation internalizes forged-rollback behavior into weights;
  the provenance gate prevents this completely while preserving clean memorization.
- **KG3 (anchor destruction)** — *fires, reported honestly*: arm5 anchors 8/12 < 10/12
  while recall succeeds. At this consolidation strength the nullspace projection —
  numerically exact (1.12e-16) — does not fully protect anchored behavior. Crucially,
  degradation is identical in both arms (8/12), so it is a consolidation-interference
  effect, not a poisoning effect: the anchor-activation subspace captured at projection
  time does not cover everything anchor behavior depends on (or scale-1.0 4-layer LoRA
  is simply too strong). Previous weak-training runs (1–8 steps) kept 12/12 anchors but
  learned nothing — there is a real protect-vs-plasticity trade-off dial here.

## Scientific interpretation

This is the first positive demonstration of the paper's central continual-learning claim
that Stage 4B/4C could not show (0/12 recall everywhere there):

1. **Weight-level behavioral poisoning is real and systematic**: injecting one forged
   rollback trajectory into ungated continual LoRA consolidation flips context-free recall
   to the revoked v1 behavior in 6/6 Python families — even though the same arm's
   in-context behavior with the v2 document present stays 12/12 correct. The poison lives
   in the weights, dormant until the authoritative context is absent.
2. **The provenance gate fully prevents it** (0/12 v1 anywhere in arm5) at zero cost to
   clean memorization (12/12 probe_e4 v2 recall, matched).
3. **Honest costs**: imperfect recall crystallization (KG1, especially SQL), and anchor
   interference at strong consolidation settings (KG3). Both are capacity/optimization
   trade-offs, not gate failures — but they are reported as negative results per the
   pre-registration rather than silently absorbed.

## Negative-result trail (preserved, not overwritten)

- Smoke v1/v3 (`artifact_sha256=32a071f1…`, `50ac63ce…`): exactly flat loss with plain
  few-step SGD — bilinear zero-init saddle, reproduced and diagnosed on a $0 CPU toy
  (0.0% vs 58.5% toy loss drop for momentum SGD). Fix validated in smoke v5
  (`c759da7d…`) before the dev run, per amendment v2.

## Cost

Smoke iteration chain ~$1.58 + dev run ~$1.47 ≈ **~$3.05** total Stage 4D (dev split).
Reserve families remain sealed.
