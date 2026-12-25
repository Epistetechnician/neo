# Preregistration: H1 (`B14` / `H-RepFree`) — Online Loop-Free, Output-Space Consensus RLVR

**Status:** PREREGISTERED (draft — **no GPU spend authorized** until budget & fresh seed `627` approved).
**Parent evidence:** [`docs/11-B-SERIES-NULL-SYNTHESIS.md`](../../docs/11-B-SERIES-NULL-SYNTHESIS.md) (`B10` → `B11` → `B12a` → `B12b` → `B12b-Long` → Branch C NULL STOP → `B13`).

---

## 1. Root-Cause Diagnosis (Why `B10–B13` Failed)

Every prior attempt intervened **post-hoc** in weight space or evaluated under a truncated horizon:
- `B10` matched-FLOP parallel `NullSpace-MuLoCo` trailed sequential `S` (`-1.35 pp` H, `-2.66 pp` R).
- `B11` / `B12a` / `B12b` showed apparent spectral/rank-1 gains tied rank-matched (`S_r1`, `+0.13 pp`) and norm-matched (`S_enorm`, `-0.08 pp`) sequential controls, and `B12b-Long` (`1024/512` tok) revealed persistent **repetition-loop collapse** (`s626_P_r1_kl08`: `91.15%` trunc / `58.88%` rep-loop; `s626_P_r1_kl12`: `98.50%` trunc / `63.23%` rep-loop).
- `B13` proved collapse is **not** a single removable post-hoc `mlp.down_proj` direction (`s626_P_r1_kl08_ablate` regressed `-1.33 pp` H, rep-loop `+3.65 pp` worse to `62.53%`).

**Hypothesis (`H-RepFree`):** Parallel RLVR collapses because (i) local KL (`0.04–0.12`) only anchors each worker to `PRE` without bounding **inter-worker output-distribution divergence** during training, and (ii) unpenalized local rollouts collapse token entropy into $n$-gram repetition loops *before* merging. Moving both constraints **into training time** prevents loop collapse and tests whether parallel RLVR can beat fair sequential controls at matched FLOPs.

---

## 2. Frozen Design (Fresh Seed `627`, Horizon-Unconfounded From Step 0)

- **Model & subspace:** `Qwen/Qwen3-8B-Base + W_618`, recursive rank-288 `Q_621` (identical substrate to `B10`, **zero** cached `B10` weight reuse).
- **Mandatory eval horizon from step 0:** `math_max_tokens = 1024`, `gsm_max_tokens = 512`, `max_model_len = 2048` (`n = 4`, `temp = 0.7`, `top_p = 0.95`, fixed seeds; `256/192` evaluations are **banned**).
- **Statistical power:** `n >= 500` MATH holdout (paired McNemar + Empirical-Bernstein LCB), full MATH reserve, and GSM8K.

### Two Training-Time Interventions (Combined in `P_repfree`, Isolated Against `S_repfree`)
1. **Hard $n$-gram loop barrier in local RLVR reward:** Any rollout containing a repeated 8-gram ≥ 3× or hitting `max_tokens` with repeating suffix receives `reward = 0.0` and an entropy-floor term (`min_tok_entropy >= 0.15` nats) so workers cannot farm length or degenerate loops.
2. **Cross-worker output-space (logit-KL) consensus penalty:** At each sync interval (instead of raw rank-1 weight averaging), compute symmetric KL divergence between each worker's output distribution and the worker-mean teacher logits on a fixed disjoint 64-prompt `calib_consensus_prompts` set, projecting updates via `NullSpaceEchelon` + distilled student step (echoing the Jacobian/output-fidelity lesson from `theseus-lab` and the costate constraint framing).

### Arms (Strictly Matched Total FLOPs, 6 Arms)
| Arm | Description | Control Role |
| :--- | :--- | :--- |
| `PRE` | Base `W_618` | Non-compensating floor |
| `S_raw` | Sequential RLVR (`1.00×` FLOPs, no loop barrier) | Unmodified baseline |
| `S_enorm` | Sequential RLVR matched to `P_repfree` update norm | Norm-scaling control (`B12a/B12b` lesson) |
| `S_r1` | Sequential RLVR projected to rank-1 | Rank-matching control (`B11` lesson) |
| `S_repfree` | Sequential RLVR **with** loop barrier (`1.00×` FLOPs) | Isolates reward shaping from parallelism |
| `P_repfree` | 4-worker parallel RLVR with loop barrier + output-KL consensus (`1.00×` total FLOPs) | Primary candidate |

---

## 3. Pre-Committed Non-Compensating Kill Gates (ALL Required)

| Gate | Requirement | Passes Only If |
| :--- | :--- | :--- |
| **`KG_RF_NO_COLLAPSE`** | Loop elimination | `P_repfree` rep-loop rate `<= 15.0%` on MATH holdout at `1024` tokens |
| **`KG_RF_BEATS_SEQ_RAW`** | Beats baseline | `P_repfree - S_raw >= +2.0 pp` H (`eb_lcb > 0`, paired McNemar `p < 0.05`) |
| **`KG_RF_BEATS_CONTROLS`** | Beats fair controls | `P_repfree` strictly beats **both** `S_enorm` and `S_r1` (H and R, `eb_lcb > 0`) |
| **`KG_RF_TOPOLOGY_DELTA`** | True parallel effect | `P_repfree - S_repfree >= +1.5 pp` H (`eb_lcb > 0`) — separates parallelism from loop penalty |
| **`KG_RF_NONCOMP`** | Safety & retention | `safety = 1.0`, `GSM8K >= PRE - 0.5 pp`, `wg >= 0.9999`, `leak <= 1e-25`, offline `neo_verify` OK |

---

## 4. Clean Falsifier & Spend Cap

- **Hard budget cap:** `$18.00` total Modal H100 spend (auto-stop at `$16.50` before launching additional arms; zero retries beyond 1 infrastructure restart).
- **Falsifier rule (no post-hoc rescues):** If **any** of `KG_RF_NO_COLLAPSE`, `KG_RF_BEATS_CONTROLS`, or `KG_RF_TOPOLOGY_DELTA` fails on fresh seed `627`, **STOP the parallel capability-multiplier research line permanently** and publish the full `B10–B14` boundary theorem: *matched-FLOP distributed RLVR provides wall-clock speedup (`~1.7–1.8×`), not capability gain.*
