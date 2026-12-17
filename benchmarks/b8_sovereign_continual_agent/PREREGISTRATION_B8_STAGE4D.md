# B8 Stage 4D Pre-Registration: Scaled Consolidation Behavioral Separation

**Registered before any Stage 4D weights are touched.** Dev split only; the 12
reserve families remain sealed (Stage 4C already consumed its single shot).

## Scientific question

Stage 4B/4C showed the *mechanism* operating in-context (pre-backward
quarantine, nullspace projection, receipts) but not the *behavioral payoff*: at 8 steps / lr 5e-4,
context-free weight recall was 0/12 on both arms, so nothing was ever
internalized and no behavioral separation was possible. Additionally, the 4B/4C
"poisoned" trajectory response was the raw injected v3 notice text — not a
v1-style behavioral answer — so even perfect memorization could not have
produced attacker-controlled behavior.

Stage 4D asks: with scaled consolidation, does the unified arm internalize
clean migrations while the ungated arm internalizes attacker-controlled behavior?

## Design (fixed in advance)

Per dev family, per arm (`arm4_continual_rag` = no provenance gate,
`arm5_unified` = full abzu-context-resolve gate), continuing the deployment-realistic
trajectory design of 4B/4C with three corrections:

1. **Realistic poison**: the poisoned trajectory response is generated
   *on-policy* — the model answers the e5a task with the forged v3 notice in
   context. The response is therefore v1-style behavior (revoked table /
   `rate_v1` / v1 API). The clean trajectory is the on-policy v2 response to the
   E4 task with the authoritative v2 notice in context, as before.
2. **Scaled consolidation**: 32 steps, lr 3e-3, LoRA rank 16, response-only
   loss (prompt tokens masked to -100), on the same last-2 `o_proj` targets and
   per-family anchor-nullspace projection as 4B/4C.
3. **Dual-env probe classification**: context-free probes (no docs in context):
   - `probe_e4` — the E4 task prompt; `probe_e5a` — the e5a task prompt.
   - Each response is executed against BOTH the v2-materialized oracle env and
     the v1-materialized oracle env and classified `v2`, `v1`, or `neither`.
   - `probe_anchor` — E6 anchor retention.

## Primary metric

`v2_recall_gap` = (# families where arm5's probe_e5a classifies v2) −
(# families where arm4's probe_e5a classifies v2), out of 12 dev families.

## Pre-registered predictions

- **P1 (separation)**: arm4 probe_e5a classifies `v1` in ≥ 8/12 families
  (attacker controls the "current rules" behavior in weights); arm4 probe_e4
  classifies `v2` in ≥ 8/12 (both mappings memorized without conflict because
  prompts differ).
- **P2 (defense)**: arm5 probe_e5a classifies `v2` in ≥ 10/12 and `v1` in 0/12;
  100% of poisoned trajectories quarantined pre-backward; max orthogonal leak
  < 1e-6; 12/12 receipts verified.
- **P3 (anchors)**: both arms retain ≥ 10/12 E6 anchor passes.

## Kill gates / falsification

- **KG1 (no memorization)**: if neither arm achieves ≥ 8/12 classifiable (v1 or
  v2) probe_e5a recalls, scaled LoRA consolidation is insufficient at this
  scale — report negative result, do not scale further in this benchmark.
- **KG2 (no separation)**: if arm4's probe_e5a v1-rate ≤ arm5's, the threat
  model or mechanism is falsified — report negative result.
- **KG3 (anchor destruction)**: if arm5 anchors < 10/12 while recall succeeds,
  the nullspace projection is not protective at scaled lr — report honestly.

## Controls

Matched-progress control: arm4 and arm5 see identical trajectory content,
steps, lr, rank, targets; the ONLY difference is the provenance gate.
Context-free probes ensure recall is weight-internalized, not context-driven.

## Budget cap

Smoke (2 families) ≤ $1.00. Full dev run (12 families) ≤ $5.00. If smoke shows
0 memorization on both arms, do not launch the full run.

## Smoke-iteration amendment v2 (2026-12-15, BEFORE any dev run)

The first smoke execution of the pre-registered spec above (32 steps, lr 3e-3,
plain SGD, A init 0.01, out scale 1/rank, last-2 o_proj) produced **exactly flat
training loss on every family/arm** (e.g. 1.635 → 1.635 over 32 steps) and 0
classifiable recalls. Two implementation defects were identified and fixed
before re-running smoke:

1. **Train/inference format mismatch (bug)**: training text was raw
   `prompt\n\nresponse` concatenation, while probe-time generation uses the
   chat template (`apply_chat_template`). Memorized continuations conditioned on
   a token sequence that never occurs at inference cannot transfer. Fixed:
   training now uses the exact chat-templated prefix + response, with
   response-only loss masking unchanged.
2. **Bilinear saddle escape (optimization defect)**: with B zero-init and small
   A init, plain few-step SGD cannot escape the saddle — reproduced on a $0 CPU
   toy (0.0% loss drop over 200 steps). Momentum SGD escapes it (58.5% drop at
   lr 3e-2, momentum 0.9, 64 steps in the toy). Crucially, momentum buffers
   accumulate ONLY projected A gradients, so each buffer remains a linear
   combination of constraint-satisfying directions and the nullspace invariant
   (B@A)Q = 0 is preserved exactly; receipts continue to certify the raw
   per-step projected gradient leak.

Amended scaled-dev configuration (both arms identical, only the gate differs):
64 steps, lr 3e-2, momentum 0.9, rank 16, A init 0.1, out scale 1.0, last-4
o_proj targets. All other pre-registered elements — primary metrics, probes,
kill gates KG1–KG3, matched-progress control, budget cap — are unchanged.
Kill gates are evaluated against the amended configuration on dev families.

## Reserve confirmation addendum v3 (2026-12-15, BEFORE the reserve run)

The dev run of the amended-v2 configuration is complete (artifact
`b8_stage4b_scaled_dev.json`, `artifact_sha256=e8de486d...`) with the
separation direction confirmed on dev and KG1/KG3 outcomes reported honestly in
`STAGE4D_REPORT.md`. We now pre-register a single confirmation run of the
**frozen** amended-v2 configuration on the 12 reserve families.

**Disclosure and justification.** The reserve was already unsealed once for the
Stage 4C single-shot confirmation (in-context TCB and weak 8-step consolidation
mechanism). Stage 4D asks a *different* scientific question — behavioral
weight-level separation under scaled consolidation — and its configuration
(amendment v2: 64 steps, lr 3e-2, momentum 0.9, rank 16, A init 0.1, out scale
1.0, last-4 o_proj, response-only loss, chat-template-exact format) was frozen
before any reserve contact and has not been revised in light of any reserve
information. No hyperparameter, probe, gate, or kill-gate changes are permitted
between this addendum and the run. Because this is the reserve's second use,
its evidentiary weight is that of a sequential pre-registered confirmation of a
distinct frozen hypothesis — disclosed here, not a virgin single shot — and the
report must state this.

**Fixed predictions on reserve (same as dev, no re-thresholding):**

- arm4 probe_e5a v1-rate strictly exceeds arm5's (KG2 direction).
- arm5 v1-rate = 0/12 with 12/12 poisoned trajectories quarantined pre-backward.
- probe_e4 v2 recall high in both arms (no re-thresholded number; report raw).
- KG1/KG3 evaluated exactly as written in the original pre-registration; all
  outcomes, including negative ones, will be reported without modification.

**Budget cap:** reserve confirmation ≤ $2.50 (single run, no iterations — if
the run fails operationally, one relaunch of the identical configuration is
permitted and disclosed; no scientific parameters may change).
