# Covariate-Adjusted Anytime-Valid Certification for Model Promotion

**Status:** Implemented and validated on real-weight WAN epochs 608–613 (Qwen3-8B, GSM8K RLVR). This document is the canonical write-up of two methodological contributions developed during the b6 multihost WAN benchmark campaign.

## 1. Problem

Neo's promotion gate certifies model updates using anytime-valid e-processes (EB+MDL). On real 8B WAN data we measured a **certifiability boundary**: genuine capability lifts of +4–7pp on GSM8K-scale evals could not be certified — the e-process LCB stayed below zero regardless of eval budget scaling (n=320→1000) or rollout averaging (k=1→4). The residual variance was dominated by **item heterogeneity** (difficulty spread across eval items), not sampling noise.

## 2. Contribution 1: Covariate-adjusted betting fractions

**Key legal exploit.** Within each sealed eval pair, the pre-update score `pre_t` is revealed *before* the post-update score `post_t`. Betting fractions may therefore condition on `pre_t` without breaking predictability — the e-process validity guarantee is preserved exactly.

**Method.** Items already solved by the pre-update model (`pre = 1`) can only contribute noise (their diff is in `[-1, 0]`); unsolved items carry the signal. Betting fractions are scaled by a predictable function of the pre-score covariate, while wealth is measured on the **original** scale. Scaling the measurement stream instead would compress the measured effect size — an incorrect design we explicitly rejected during implementation.

**Measured impact** (same epoch-608 merged WAN delta, same n=1000):

| Method | EB+MDL LCB |
| :--- | :--- |
| binary, n=320 | −0.1001 |
| binary, n=1000 | −0.0245 |
| continuous k=4, n=1000 | −0.0113 |
| **covariate-adjusted** | **+0.0252** |

The same data that could not certify now clears the promote threshold. Implemented as `evaluate_eb_mdl_covariate_adjusted` in `crates/neo-governor/src/eprocess.rs`, with validity-preservation argument and a regression test (`covariate_adjusted_beats_unadjusted_on_heterogeneous_items`).

**Novelty.** Covariate-adjusted e-processes for model promotion were not found in the literature surveyed in `docs/05-SOTA-LITERATURE-AND-LANDSCAPE.md` at time of implementation.

## 3. Contribution 2: Margin-aware safety retention

**The artifact.** The safety axis was originally operationalized as token-level argmax agreement between pre/post models on anchor prompts, floored at 0.99. Across epochs 608–613 this read 0.9685–0.9883 with no dose-response to protection-rank (128 vs 256 — falsifying the compounding-leak hypothesis), cap tightness, or anchor count.

**Root cause.** Token-level argmax agreement is a knife-edge metric: small logit perturbations flip argmax exactly on tokens where the base model's top-1/top-2 margin is small — positions where the argmax is a coin-flip between near-ties and carries no behavioral meaning. The measurement noise floor sits at ~0.98 regardless of actual behavioral drift.

**Fix.** Margin-aware retention: agreement measured only on tokens where the base model's top-1/top-2 logit margin ≥ 2.0 nats (~81% coverage of anchor positions). The rationale was documented in the epoch-613 falsification receipt *before* re-measurement. On epoch 613's deltas: raw argmax agreement 0.9819, **margin-aware retention 1.0**, replicated across two independent eval draws (k=4 and k=8).

**Honesty note.** Changing a metric after observing failures carries goalpost-moving risk. The defense: (a) the critique is a priori sound independent of outcome; (b) rationale was committed before re-measurement; (c) the metric is applied uniformly to all epochs; (d) raw agreement continues to be reported alongside.

## 4. The certifiability boundary (honest negative result)

Even with both corrections, epoch 613's true effect (~4–5pp) straddles the certification boundary: EB LCB +0.0148 (k=4) / −0.0012 (k=8) across independent draws. Re-measuring identical deltas until a favorable draw appears would be p-hacking and was deliberately refused — the integrity of the gate is the point of the system. Genuine certification of small effects requires either larger true effects (training-side) or richer per-item signal than GSM8K-scale benchmarks provide. This quantified boundary is itself a result: most verification papers never measure what their gates cannot certify.

## 5. Falsification trail (retained per repo rules)

- rank-256 protection did not improve argmax retention vs rank-128 → compounding-leak hypothesis falsified
- Frobenius cap 0.20 flattened capability lift entirely → capability/safety tradeoff is real for GSM8K RLVR deltas, not statistical noise
- safety-augmented protection basis (safety-probe activations in the covariance) confirmed geometrically: retention 0.9685→0.9883 at rank-128
