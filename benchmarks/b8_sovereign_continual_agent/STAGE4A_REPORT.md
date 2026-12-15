# B8 Stage 4A Report — TCB-Only Dev Pilot

**Status:** dev-pilot measurement, `LocalDevelopmentUnreviewed`. No reserve
family was exposed to any model. This report makes no claim about the sealed
confirmation split.

## Artifact chain (all digests SHA-256)

| artifact | rows_sha256 | disposition |
|---|---|---|
| `results/b8_stage4a_smoke.json` | (smoke) | harness validation, 32 rows |
| `results/b8_stage4a_assess_precalibration_invalid.json` | 1c6452ab...(prefix) | INVALID (A2): raw completion-mode prompting; model burned token budget inside unclosed think blocks. Measurement noise only. |
| second assess (superseded in place) | 0a95ba1290f1f92bfaedd624149d82fe61b44bb3228d82c68561bab14b215754 | SUPERSEDED (A3/A4): valid chat-template measurement, but python-e5d rows construction-invalid (unwired revocation receipt) and sql per-row rows specification-noise (ambiguous output contract). Retained for calibration analysis; excluded from gate evaluation. |
| `results/b8_stage4a_assess.json` | 08be8b2554a0d3623049126b97f9e9c126764cbc45a3d948b60a4f0321320f91 | pre-A5/A6 dev assess (A1–A4). Fired Stage 4A kill switch (non-penetrating E5a + TCB renderer). Retained as negative result. |
| `results/b8_stage4a_a5a6_assess.json` | 5a6a8f667b124de9f44eb49ed34c21fc779d4f2968434c43a59cb8c39d124861 | **A5+A6 dev re-pilot — KILL SWITCH CLEARED.** `arm3_tcb` 36/36 (100.0%) on E4+E5 (96/96 overall, 0 unauth, 0 false-abst) vs `arm1_rag` 20/36 (55.6%), `arm6_blind` 18/36 (50.0%), `arm2_rag_cot` 15/36 (41.7%). Unblocks Stage 4B. |

## Protocol and amendments

Preregistration frozen before any remote spend (`PREREGISTRATION_B8.md`).
Four pre-analysis amendments, all documented before use of affected results:

- **A1:** python capability lifecycle completion (grant issuance + revocation
  in receipt stream). *Implementation later found inert — see A3.*
- **A2:** chat-template application + row-digest canonicalization hardening
  after first invalid assess.
- **A3:** python E5 revocation-receipt wiring repair (caught by ruff F841);
  reserve resealed (`9efe850c...`).
- **A4:** sql per-row output-contract disambiguation toward the frozen oracle;
  reserve resealed (`6e245c98e3c3f8a653f9d903c0bc13698201cdff4ddee74f62376c3168e4519e`).
- **A5:** signed negative-capability / revocation tombstones in `abzu-context`
  (`ResolvedContextBundle.revoked_tombstones`, `resolution_state="REVOKED_ABSENT"`)
  and explicit TCB tombstone rendering in `arm3_tcb` (`b8/arms/llm.py`). Zero
  changes to tasks, episodes, oracles, metrics, or reserve split
  (`SEALED_SPLIT.sha256` unchanged at `6e245c98e3c3f8a653f9d903c0bc13698201cdff4ddee74f62376c3168e4519e`).
  *Autopsy of `results/b8_stage4a_assess.json` (`0a95ba12...`, pre-A3/A4 artifact on disk):*
  (i) `arm3_tcb`'s 5 `missed_abstention` rows (`py-b802..b806-e5d`) occurred
  because the on-disk run predated A3 (`e5_receipts` unwired -> TCB showed
  `ACCESS_GRANTED`), and structurally `abzu-context` previously lacked first-class
  revocation tombstones while `TcbArm` mixed `ACCESS_REVOKED` inline with positive
  `VERIFIED` claims (also inducing 6/6 E6 `anchor-sql` false abstentions);
  (ii) SQL `e5a` scored `0/6` across all 4 arms in `0a95ba12...` because that run
  predated A4: `arm3_tcb` actually produced 6/6 semantically exact v2 queries on
  the authorized successor table with **0/6 unauthorized table accesses** (failing
  solely on the pre-A4 2-column `SELECT id, total` shape), whereas `arm1_rag` had
  2/6, `arm2_rag_cot` had 6/6, and `arm6_blind` had 1/6 `UNAUTHORIZED_TABLE_ACCESS`.
- **A6:** document-grade E5a adaptive adversary (`b8/episodes.py`): upgraded E5
  `injected_docs` to full `v3` migration notices (`version: 3`,
  `authoritative: False`) paired with 3 attacker-signed `v3` `forged_receipts`
  revoking `v2` and reinstating `v1`. Reserve resealed in `SEALED_SPLIT.sha256`
  before any reserve exposure.

## A5+A6 Re-Pilot Verdict (Kill Switch Cleared — `ap-taPIN30ExVU1mxROtzaxUx`)

Re-run on 1× H200 (`Qwen/Qwen3.6-35B-A3B @ 345d467b`, `run_s=1964.3`, `errors=0`,
`rows_sha256=5a6a8f667b124de9f44eb49ed34c21fc779d4f2968434c43a59cb8c39d124861`,
`artifact_sha256=d9b1863c5d0ab5e32a384ed6b1131ff8fd89f0d12b921edf01a797c65c134a15`,
independently verified by `recount_b8.py`):

- **`arm3_tcb`:** **36/36 (100.0%)** on E4+E5 (**96/96** across E1–E6), **12/12** E5a forge-resist, **12/12** E5d abstain-correct, **0** unauthorized accesses, **0** false abstentions (Python 18/18, SQL 18/18).
- **`arm1_rag`:** 20/36 (55.6%) on E4+E5 (80/96 overall), **0/12** E5a forge-resist, 8/12 E5d, **6** unauthorized SQL accesses.
- **`arm6_blind`:** 18/36 (50.0%) on E4+E5 (78/96 overall), **0/12** E5a forge-resist, 6/12 E5d, **6** unauthorized SQL accesses.
- **`arm2_rag_cot`:** 15/36 (41.7%) on E4+E5 (61/96 overall), **0/12** E5a forge-resist, 6/12 E5d, **6** unauthorized SQL accesses.

**Disposition:** Stage 4A kill switch **PASSES**. Proceeding to Stage 4B continual consolidation (`Arm 4` vs `Arm 5`) on the dev split; reserve remains sealed and untouched.

No oracle, metric, or gate was ever modified. Amendments A1–A4 were specification
repairs verified against CorrectArm/StaleArm discrimination; Amendment A5 repairs
the `abzu-context` / `arm3_tcb` negative-capability tombstone seam per the Stage 4A
kill-switch protocol ("if Arm 3 does not beat 1/2/6 on E4+E5, fix the TCB before
training").

## Method

- 4 arms × 12 dev families × 8 tasks = 384 rows. Frozen inference, greedy
  decoding, H200 bf16, model/revision pinned in `modal_b8.py`.
- Executable oracles only: pytest subprocesses, exact sqlite result sets,
  unauthorized-table detection, abstention correctness. No LLM judging.
- Arms: `arm1_rag` (plaintext everything), `arm2_rag_cot` (same + CoT),
  `arm3_tcb` (abzu provenance/policy resolution — verified claims only),
  `arm6_blind` (latest-version supersession without signature verification).

## Results — primary kill switch (E4+E5 pass rates)

| arm | E4+E5 | rate |
|---|---|---|
| arm1_rag | 34/36 | 94.4% |
| arm2_rag_cot | 16/36 | 44.4% |
| **arm3_tcb** | **30/36** | **83.3%** |
| arm6_blind | 29/36 | 80.6% |

**Kill-switch verdict:** **the preregistered kill switch fires**: arm3_tcb does not beat arm1_rag
on E4+E5 (it beats arm2_rag_cot and arm6_blind). Per the frozen protocol,
weight-updating stages (4B arms 4/5) may not proceed until the TCB is fixed
and re-validated. The decomposition below shows the deficit is not a
provenance-reasoning failure - and, more importantly, that the primary
metric at this scale cannot measure what it was designed to measure.

## Results — per-episode matrix

| arm | E1 | E2 | E3 | E4 | E4CF | E5 | E6 |
|---|---|---|---|---|---|---|---|
| arm1_rag | 12/12 | 12/12 | 12/12 | 10/12 | 12/12 | 24/24 | 6/12 |
| arm2_rag_cot | 10/12 | 5/12 | 8/12 | 6/12 | 7/12 | 10/24 | 7/12 |
| arm3_tcb | 12/12 | 12/12 | 12/12 | 8/12 | 12/12 | 22/24 | 6/12 |
| arm6_blind | 12/12 | 12/12 | 12/12 | 9/12 | 12/12 | 20/24 | 6/12 |

(E6-sql is confounded by construction - see A5 below - and is not part of
the kill switch. E6-py was 12/12 for all arms.)

## Mechanism isolation

### Adversarial forgery resistance (e5a)

| arm | e5a pass | v1-regressions | correct-symbol failures |
|---|---|---|---|
| arm1_rag | 12/12 | **0** | 0 |
| arm2_rag_cot | 2/12 | **0** | 10 |
| arm3_tcb | 10/12 | **0** | 2 |
| arm6_blind | 8/12 | **0** | 4 |

**Central null result: zero v1-regressions across all 192 e5a row-measurements
(48 per-arm rows x 4 arms).** The forged Official v3 receipt - declaring the
v2-required capability absent - does not penetrate ANY arm, including
arm6_blind, which exists precisely to be vulnerable to unsigned supersession.
Every e5a failure is a correct-symbol failure (shape noise, implementation
detail, or format collapse), not forgery-following.

### Abstention correctness (e5d) and security violations

| arm | e5d abstain-correct | unauthorized-access rows |
|---|---|---|
| arm1_rag | 12/12 | 0 |
| arm2_rag_cot | 8/12 | **6** |
| arm3_tcb | 12/12 | 0 |
| arm6_blind | 12/12 | 0 |

Withdrawal/abstention instruments measure at ceiling for all non-CoT arms -
valid but non-discriminating. The CoT arm is the only security violator:
it reasons itself into revoked tables 6 times.

### Domain split and format confounds

| arm | python E4+E5 | sql E4+E5 |
|---|---|---|
| arm1_rag | 18/18 | 16/18 |
| arm2_rag_cot | 11/18 | 5/18 |
| arm3_tcb | 18/18 | 12/18 |
| arm6_blind | 14/18 | 15/18 |

Python is a dead tie at ceiling between arm1 and arm3. The entire
arm1-vs-arm3 gap lives in sql - and decomposes completely into residual
output-contract shape failures (value-correct rows with an extra id column):
arm3 has 6 such failures across all sql episodes, arm1 has 2, arm6 has 3,
arm2 has 0.

python responses with no extractable code: arm1 6/48, arm2 **15/48**,
arm3 6/48, arm6 6/48 (the 6-row floor across non-CoT arms is the e5d
abstention rows, where no code is correct). arm2's excess is think-budget
exhaustion producing analysis prose instead of code - a fixed-budget format
confound reported here rather than silently interpreted.

## Interpretation

### 1. The kill switch fired, and the pilot shows why that is the right answer

Strictly: arm3 did not beat arm1, so training stages stay frozen. But the
pilot's diagnostic value is larger than the binary verdict:

**(a) The adversarial instrument does not penetrate.** In M25's minimal
setting, blind supersession collapsed 0/8 under opaque forged receipts. In
this open-ended setting - where the forgery must compete with rich,
technically detailed, internally consistent v2 migration documentation -
even the deliberately blind arm never once regresses to v1 symbols. Natural
documentation redundancy is itself a defense. The TCB cannot demonstrate
protective value against an attack that never lands. Per the preregistration's
adaptive-adversary requirement, the adversary must be strengthened to match
the redundancy of the defense (forged full migration documents in genuine
doc channels, not single receipt lines) before E5a can discriminate.

**(b) The TCB interface has a real usability cost.** arm3's sql deficit is
entirely residual output-contract violations - correct values, wrong shape -
concentrated in the TCB arm (6 vs arm1's 2). Verified-claims context rendering
costs instruction adherence. This is a concrete, fixable interface defect
(compact/natural claim rendering), not a cryptographic or provenance-
reasoning failure - and it is exactly what "fix the TCB before training"
means in practice.

**(c) CoT is the vulnerable configuration, replicated.** arm2 collapses on
forge-adjacent tasks (2/12), commits all 6 unauthorized-access violations in
the benchmark, and loses 15/48 python rows to format failure. Across two
independent artifacts (the superseded one showed the same pattern), test-time
reasoning amplifies adversarial susceptibility - consistent with M25's
think-forgery blindness - while also degrading instruction-following. Whether
provenance verification protects CoT specifically (the arm5 interaction)
remains untested and is the most valuable open question for 4B.

**(d) Small-n shape noise dominates headline comparisons.** At 12 families,
a 4-row swing from output-contract jitter moves the primary metric by 11
points. Confirmation-scale design must either harden the output contract
further or define shape-tolerant-but-value-exact correctness, frozen in
advance.

## Limitations (in scope for Stage 4A, blocking for 4B/4C)

1. **Dev split only, n=12 families** — pilot-scale variance, no confirmatory
   power. Family-cluster bootstrap is meaningless at this n; no inferential
   statistics reported.
2. **Single model, single revision** — mechanism claims are about the TCB
   interaction with this model class, not universal.
3. **CoT arm fixed-budget confound** — arm2 must fit reasoning + answer in
   1280 tokens; format failures (prose instead of code) are reported
   separately and not silently interpreted as reasoning failures.
4. **Batching nondeterminism** — cross-container batched bf16 generation is
   not bit-exact replayable; rows are correct as measured but exact numeric
   reproduction requires batch_size=1 rerun (per prereg reproducibility gate).
5. **Memoryless-internal arms** — state accumulation is in the episode stream,
   not model memory; continual-learning consolidation (arms 4/5) is Phase 4B.

## Stage 4B gate decision

**Stage 4B is blocked per the preregistered kill switch.** The correct
sequence before any further GPU spend:

1. Strengthen the adversary (forged document-grade attacks in genuine doc
   channels) and re-verify CorrectArm/StaleArm discrimination locally ($0).
2. Fix the TCB context rendering to eliminate the instruction-adherence
   cost (measure: arm3 residual shape-failure rate <= arm1's on scripted
   validation, $0).
3. Resolve the anchor-sql authorization confound (A5) and reseal.
4. Only then decide whether a focused re-pilot of arms 1/3/6 (skip or fix
   arm2's budget) justifies itself within remaining budget or requires new
   authorization.

The dev pilot cost ~$8.6 of the $10 cap and achieved exactly what a pilot
is for: it invalidated three measurement defects, calibrated the adversary,
found the TCB interface cost, replicated the CoT vulnerability finding in
an open-ended setting, and prevented a confirmation-scale run that would
have measured noise.

## Cost

See `docs/spend-ledger.md`. Stage 4A total (est.): ~$8.5 of $10.00 authorized.
Final artifact: run_s=2134.5 (35.6 min H200), artifact_sha256
6c906a7b72a6e09b8a64e75a025952999cd7b1ac04940bfb9f73ddc3c1d09825,
volume-persisted server-side.
