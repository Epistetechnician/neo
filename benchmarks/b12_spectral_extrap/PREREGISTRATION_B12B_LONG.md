# Preregistration: B12b-Long — Truncation-Unconfound Re-Evaluation (`max_tokens=1024/512`)

- **Status:** Locked prior to Modal execution (zero retraining; cached checkpoints only).
- **Evidence ceiling:** `L1` local-executed / Rust-verified post-hoc diagnostic on seeds `625`/`626`. Positive gates **cannot** establish a verified compute multiplier without fresh unseen seed `627` (B12c).
- **Workspace / hardware:** Modal profile `episte2001`, 2× parallel NVIDIA H100 80GB (`$3.95/hr` modeled), zero GPU prep step.
- **Hard budget cap:** **`$4.00` total** (`$1.98` per-batch launch guard; volume-committed per arm; stops launching new arms rather than exceeding cap; `timeout=720s` per-arm hang guard).

## 1. Objective & Confound Targeted

B12b (`max_tokens=256` MATH / `192` GSM8K) exhibited severe length truncation across high-KL and parallel arms (`s626_P_r1_kl08`: `92.2%` H, `s626_S_kl25`: `89.8%` H / `34.9%` G, `s626_S_50_r1_kl12`: `73.4%` H). B12b-Long re-scores 12 cached arms from B10/B12a/B12b at **`max_tokens=1024` (MATH holdout & reserve)** and **`max_tokens=512` (GSM8K)** with `max_model_len=2048` on identical prompts, sampling parameters (`n=4`, `temperature=0.7`, `top_p=0.95`, seeds `6190/6191/6192`), and answer extractors.

## 2. Locked 12-Arm Matrix (Priority-Ordered, Balanced 6/Batch)

- **Batch 0:** `PRE`, `s625_S_raw`, `s625_S_50_r1_kl12`, `s625_S_r1_kl12`, `s626_S_kl25`, `s626_P_r1_kl08`
- **Batch 1:** `s626_S_raw`, `P8_50_r1_kl08`, `s626_S_50_r1_kl12`, `s626_S_r1_kl12`, `s625_S_kl25`, `s626_P_r1_kl12`

Reused cached artifacts on volume `neo-wan-delta-av` (no weight mutation, no re-calibration):
- `PRE`: `W_618` (`alpha=0.0`, `b_path=None`)
- `s{625,626}_S_raw`: `/da/b10_cm1_topology/seed_{625,626}/S_lora_b.pt` (`alpha=1.0`)
- `s{625,626}_S_r1_kl12`, `s626_P_r1_kl12`: `/da/b12_spectral_extrap/tensors/*.pt` (exact B12a `alpha`)
- `s{625,626}_S_kl25`, `s{625,626}_S_50_r1_kl12`, `s626_P_r1_kl08`, `P8_50_r1_kl08`: `/da/b12b_scaling/tensors/*.pt` (exact B12b `alpha`)

Expected shared-basis hashes:
- `Q_621`: `76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292`
- `shared_lora_a`: `97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c`

## 3. Primary Metrics, Matched Controls & Diagnostics

- **Primary metric:** Paired MATH holdout (`n=1000`/seed, `n=2000` pooled, 4 samples/item) difference vs matched control with 95% paired bootstrap CI across 4 links (`identity`, `logistic`, `probit`, `cloglog`) and EB+MDL lower confidence bound.
- **Secondary / retention metrics:** MATH reserve (`n=319`/seed, `n=638` pooled) and GSM8K (`n=300`/seed, `n=600` pooled).
- **Matched-progress controls:** Same-token-budget `PRE` and `S_raw` (and full-rank `S_kl25` vs rank-1 `S_r1_kl12` at matched seed).
- **Adaptive adversary / certification:** Offline Rust `neo_node` + `neo_verify` with injected Byzantine worker (`include_byzantine=True`), verifying fail-closed rejection and nullspace leak integrity (`<= 1e-12` fp32, `<= 1e-5` disk bf16).
- **Non-compensating gates (per arm):** `step_kl <= 0.05`, `cum_kl_vs_w0 <= 0.05`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, and `gsm8k_mean - pre_gsm8k_mean >= -0.02`.
- **Truncation / loop diagnostics (per split):** `mean_tokens`, `p50_tokens`, `p90_tokens`, `trunc_rate` (`finish_reason == "length"`), `pass_at_4`, `empty_box_rate` / `missing_hash_rate`, `rep_loop_rate` (fraction of truncated generations containing a repeated 40-char substring or >=4 identical non-trivial lines), and `materialize_s` / `vllm_load_s` / `vllm_gen_s` / `subprocess_s`.

## 4. Falsification Kill-Gates (Decision Rule for B12c)

Evaluated only if both compared arms completed within budget; missing arms evaluate to `False` / `incomplete` and are flagged explicitly.

1. **`KG_LONG_P_CLIFF_RESOLVED` (parallel cliff artifact test):**
   - `s626_P_r1_kl08` gains `>= +4.0 pp` on MATH holdout vs its B12b (`256`-tok) score **AND** clears non-compensating gates **AND** (`s626_P_r1_kl08 - s626_S_raw`) MATH holdout `>= 0.0 pp`. (Diagnostic comparison also reported for `s626_P_r1_kl12` and `s626_P_r1_kl08 - s626_S_kl25`.)
2. **`KG_LONG_E1_BEATS_E2` (full-rank `S_kl25` vs rank-1 `S_r1_kl12` without truncation):**
   - Both seeds of `S_kl25` pass non-compensating gates (in particular `s626_S_kl25` GSM8K `>= PRE_long - 2.0 pp`), **AND** pooled `S_kl25 - S_r1_kl12` MATH holdout `>= +1.0 pp` with `ci95_low > 0.0` **AND** reserve `>= 0.0 pp`.
3. **`KG_LONG_CM2X_SURVIVES` (`0.50×`-FLOP `S_50_r1_kl12` vs `1.00×` `S_raw`):**
   - Both seeds of `S_50_r1_kl12` pass non-compensating gates, **AND** pooled `S_50_r1_kl12 - S_raw` MATH holdout `>= +1.0 pp` with `ci95_low > 0.0` **AND** reserve `>= 0.0 pp` **AND** both individual seeds `s625` and `s626` have `S_50_r1_kl12 - S_raw >= 0.0 pp` on holdout (eliminating single-seed skew).
4. **`KG_LONG_P8_50_WINS` (`1.00×`-FLOP `K=8` parallel vs both `S_raw` seeds):**
   - `P8_50_r1_kl08` passes non-compensating gates, **AND** beats both `s625_S_raw` and `s626_S_raw` on MATH holdout (`>= +1.0 pp`, `ci95_low > 0.0`) and reserve (`>= 0.0 pp`). (Caveat retained: mixes `s625+s626` workers.)
5. **`KG_LONG_SEQ_GAIN_OVER_RAW` (sequential B12c trigger):**
   - `S_kl25` **or** `S_50_r1_kl12` clears non-compensating gates on both seeds and beats `S_raw` cleanly on both seeds (`>= 0.0 pp` each, pooled `ci95_low > 0.0` on holdout, reserve `>= 0.0 pp`).

## 5. Downstream Routing

- **Sequential winner survives (`KG_LONG_SEQ_GAIN_OVER_RAW` or `KG_LONG_CM2X_SURVIVES`):** proceed to fresh-seed `627` sequential-only B12c at `max_tokens=1024/512` using remaining budget (after Modal billing reconciliation).
- **Parallel winner survives (`KG_LONG_P_CLIFF_RESOLVED` or `KG_LONG_P8_50_WINS`):** preregister fresh-seed `627` parallel-vs-sequential B12c at `max_tokens=1024/512` (flagging budget/top-up need if > remaining balance).
- **No mechanism survives:** retain negative result; do not claim a capability-per-FLOP multiplier.
