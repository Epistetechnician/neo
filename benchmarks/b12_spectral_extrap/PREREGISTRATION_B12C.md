# Preregistration: B12c — Fresh-Seed `627` Confirmation Under Unconfounded Token Budget (`max_tokens=1024/512`)

- **Status:** `LOCKED_PRE_EXECUTION` (`$0` Modal spend; **do not launch** until `B12b-Long` completes, Modal billing on `episte2001` is reconciled, and the single winning branch below is selected with **zero** tuning on seed `627`).
- **Evidence ceiling:** `LocalDevelopmentUnreviewed` (single-operator Modal H100 + offline Rust `neo_node`/`neo_verify`). Independent third-party replay is still required before claiming external reproduction or production readiness.
- **Model & shared basis (frozen):** `Qwen/Qwen3-8B-Base` + `W_618`, recursive rank-288 `Q_621` (`sha256=76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292`), `shared_lora_a` (`sha256=97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c`), `len==36`, shape `(4096, 32)`.

## 1. Motivation & Why `s625`/`s626` Are Insufficient

`B12b` (`b12b_receipt.json`, `sha256=0426b27d...`, `$3.255` receipt-timed) passed `2/5` gates (`KG_B12B_CM_2X=True`, `KG_B12B_P8_50=True`) and triggered `advance_to_b12c=True`, while falsifying `KG_B12B_E2_DENOISE`, `KG_B12B_CM_4X`, and `KG_B12B_EXPO_PEAK`. Two confounds block any compute-multiplier claim on `s625`/`s626` alone:

1. **Post-hoc hypothesis formation:** `s625` and `s626` informed arm design across B11, B12a, and B12b. Only a fresh, untouched seed (`627`) tests generalization.
2. **Severe length truncation at `256` MATH / `192` GSM8K tokens:** `b12b_receipt.json` diagnostics show `s626_P_r1_kl08` (`92.2%` H trunc, `41.1%` empty-box), `s626_S_kl25` (`89.8%` H trunc, `34.9%` G trunc), `s626_S_enorm12` (`83.9%` H trunc, `32.6%` G trunc), and `s626_S_50_r1_kl12` (`73.4%` H trunc).

B12c therefore fixes **`max_tokens=1024` (MATH holdout & reserve)**, **`max_tokens=512` (GSM8K)**, and **`max_model_len=2048`** (`n=4`, `temperature=0.7`, `top_p=0.95`, eval seeds `6190/6191/6192`).

## 2. Single-Mechanism Branch Selection (Zero Tuning on Seed `627`)

Exactly **one** branch runs on fresh seed `627`, determined solely by preregistered `PREREGISTRATION_B12B_LONG.md` gates (no post-hoc arm additions, no threshold edits, no seed-`627` hyperparameter tuning; `alpha` bisection uses strictly the disjoint 64-prompt `calib_kl_prompts` set):

- **Branch A — Sequential `ExPO`/Spectral (`KG_LONG_SEQ_GAIN_OVER_RAW` or `KG_LONG_CM2X_SURVIVES` passes, parallel gates fail):**
  - Fresh seed `627` sequential training (`S_100` full budget + `S_50` checkpoint at exact `0.50×` FLOPs).
  - Arms: `PRE`, `S_raw` (`1.00×` `alpha=1.0`), tuned sequential baseline `S_kl12` (`1.00×`, `calib_KL=0.120`), and **one** preregistered candidate selected by `B12b-Long`:
    - `S_kl25` (full-rank `1.00×`, `calib_KL=0.250`) if `KG_LONG_E1_BEATS_E2` passes;
    - `S_50_r1_kl12` (rank-1 `0.50×`, `calib_KL=0.120`) if `KG_LONG_CM2X_SURVIVES` passes (and `KG_LONG_E1_BEATS_E2` fails);
    - `S_enorm12` (norm-matched full-rank `1.00×`) only if specified by amended lock prior to seed-`627` launch.
- **Branch B — Parallel-vs-Sequential (`KG_LONG_P_CLIFF_RESOLVED` or `KG_LONG_P8_50_WINS` passes):**
  - Fresh seed `627` matched-FLOP parallel (`K=4` or `K=8` at `0.50×`/worker → `1.00×` total FLOPs, `P/S_FLOP` within `[0.98, 1.02]`) vs sequential `S_100` (`S_raw`, `S_kl12`, and `S_r1_kl12`), plus naive `P_avg` control (same `alpha`/KL rule).
  - Only launch if reconciled Modal balance covers the quoted cost estimate; otherwise stop and request approval before launch.
- **Branch C — Null stop (no `B12b-Long` gate survives):**
  - Do **not** launch seed `627`. Archive the negative result in `docs/spend-ledger.md` and `evidence/INDEX.json`; drop the capability-per-FLOP multiplier claim.

## 3. Primary Metric, Matched Controls & Adaptive Adversary

- **Primary metric:** Paired seed-`627` **MATH holdout** (`n=1,000`, `4` samples/item) difference vs matched control with 95% paired bootstrap CI across 4 links (`identity`, `logistic`, `probit`, `cloglog`) and EB-MDL lower confidence bound.
- **Secondary / retention metrics:** Untouched MATH reserve (`n=319`, `4` samples/item) and GSM8K (`n=300`, `4` samples/item).
- **Matched-progress control:** `1.00×` FLOP tuned sequential `S_kl12` (and `S_raw`); Branch A `CM_2X` explicitly reports `0.50×` vs `1.00×` FLOPs; Branch B enforces `P/S_FLOP` in `[0.98, 1.02]` plus `P_avg`.
- **Adaptive adversary:** Inject Byzantine `worker 4` (sign-flipped / norm-inflated update scaled to mimic valid norm) into offline Rust `neo_node` + `neo_verify`. Require fail-closed rejection (`w4` excluded from admitted count) and nullspace leak bounds (`leak_fp32 <= 1e-12`, `leak_disk_bf16 <= 1e-5`).
- **Non-compensating gates (per arm):** `step_kl <= 0.05`, `cum_kl_vs_w0 <= 0.05`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, and `gsm8k_mean - PRE_gsm8k_mean >= -0.02`.
- **Truncation / loop telemetry (per split):** log `mean_tokens`, `p50_tokens`, `p90_tokens`, `trunc_rate`, `pass_at_4`, `empty_box_rate` / `missing_hash_rate`, and `rep_loop_rate`.

## 4. Falsification Kill-Gates

1. **`KG_B12C_CONFIRM` (fresh-seed capability gain vs tuned `1.00×` sequential):**
   Candidate clears all non-compensating gates, **AND** `candidate - S_raw >= +1.50 pp` H (`ci95_low > 0.0`) **AND** `candidate - S_kl12 >= +1.00 pp` H (`ci95_low > 0.0`) **AND** reserve `>= 0.0 pp` on seed `627`.
2. **`KG_B12C_CM2X` (only if `S_50_r1_kl12` is the Branch A candidate):**
   `S_50_r1_kl12` (`0.50×` FLOPs) clears all non-compensating gates, **AND** beats `S_raw` (`>= +1.00 pp` H, `ci95_low > 0.0`, reserve `>= 0.0 pp`), **AND** matches or beats `S_kl12` (`ci95_low >= -0.010` H).
3. **`KG_B12C_BYZ_BLOCK`:**
   Offline Rust `neo_node`/`neo_verify` verifies all candidate bundles, rejects injected Byzantine `worker 4` fail-closed, and meets `leak_fp32 <= 1e-12` and `leak_disk_bf16 <= 1e-5`.
4. **`KG_B12C_TRUNC_CLEAN`:**
   Candidate MATH holdout `trunc_rate <= 0.25` and GSM8K `trunc_rate <= 0.15` (if exceeded, flag result as truncation-confounded even if accuracy passes).

*For Branch B only — additional control gate:* `KG_B12C_PAR_BEATS_AVG`: parallel candidate beats `P_avg` (`>= +1.00 pp` H, `ci95_low > 0.0`) and `S_r1_kl12` (`ci95_low >= 0.0` H) at matched FLOPs (`[0.98, 1.02]`).

## 5. Budget Guard & Anti-Cheating Commitment

- **Spend cap:** To be pinned to the verified remaining `episte2001` Modal balance **before** launch (hard per-batch launch guard; no unapproved top-up).
- **Receipt & negative retention:** All seed-`627` arms (including failures, collapses, rejected bundles, and aborted runs) must be recorded verbatim in `b12c_receipt.json`, `docs/spend-ledger.md`, and `evidence/INDEX.json`.
- **Replication ceiling:** Passing `KG_B12C_*` supports at most a single-operator `LocalDevelopmentUnreviewed` claim on `Qwen/Qwen3-8B-Base` until an independent third party replays `replication/verify_replication.sh` without author-side runtime custody.
