# B12b Preregistration — Post-Hoc Compute-Multiplier Curve (`0.25× / 0.50× / 1.00×`), E1-vs-E2 Full-Rank Extrapolation, `1×`-FLOP `K=8`, and Parallel Cliff Diagnostics

- **Status:** LOCKED prior to Modal B12b execution (`episte2001`, commit `a81f132` + untracked B10/B11/B12a).
- **Evidence Ceiling Target:** `L1` local-executed / Rust-verified negative-or-positive benchmark artifact on cached B10 `Qwen/Qwen3-8B-Base` (`W_618`, `Q_621`) checkpoints. Zero retraining; zero new model downloads.
- **Hard Spend Cap:** **`$4.50` receipt-timed** (`~$3.50–$4.20` expected on 2× H100 parallel, 8 arms/batch). Remaining from `$15.00` top-up after B12a (`$3.514` receipt-timed): **`~$11.49`** (pending Modal billing reconciliation), leaving **`~$7.0–$8.0`** for a fresh-seed `627` online confirmation (**B12c**) only if B12b passes its locked kill-gates.

## 1. Motivation (From B12a Receipt `b12a_receipt.json`)

B12a (`$3.514` receipt-timed, `advance_to_b12b=True`) recorded four concrete observations on cached single-operator Modal checkpoints (fresh-seed confirmation and independent replay remain pending) that leave three sharp, unresolved hypotheses:

1. **`S_r1_kl12` beat `PRE` by `+7.17 pp` H / `+9.17 pp` R / `+0.67 pp` G (`eb_lcb=+0.0353`)** and beat full-rank `S_kl12` by `+2.22 pp` H (`+3.02` s625, `+1.42` s626) / `+1.65 pp` R (`KG_B12_HIGHKL_S=True`). However, `S_r1_kl12` had `2.0–3.6×` larger `eff_norm_f` (`11.92` s625, `6.50` s626 vs `3.27` / `3.50`), so B12a **did not** separate rank-1 denoising from pure `eff_norm_f` (`ExPO`-style) step-size scaling.
2. **Full-rank `S_enorm` (matched to `S_r1_kl04.eff_norm_f`) tied `S_r1_kl04`** (`-0.08 pp` H / `-0.94 pp` R / `-1.71 pp` G), and `s625_S_enorm` (`alpha=2.213`, `calKL=0.1864`) was the **only** arm across B10/B11/B12a to return `neo_verify decision=Promote` (`H=46.20%`, `R=45.92%`, `G=78.08%`).
3. **Across B10/B11/B12a, sequential `S` accuracy tracked `eff_norm_f` almost monotonically on both seeds**, raising the headline multiplier question: *were `S_25` (`0.25×` FLOPs) and `S_50` (`0.50×` FLOPs) and `S_100` (`1.00×` FLOPs) simply under-stepped at `alpha=1.0`, enabling a genuine `2×–4×` post-hoc `ExPO-RLVR` or `Spectral-ExPO-RLVR` compute multiplier?*
4. **`P_r1_kl12` and `P8_r1_kl12` dropped `-10.70 pp` H / `-10.85` to `-12.30 pp` R** while GSM8K *rose* (`+0.92` / `+2.58 pp`) and vLLM `gen_s` jumped `+35%–43%` (`117.7–120.5s` vs `84.4–87.0s`), pointing to MATH output truncation / length explosion (EOS suppression) rather than generic collapse.

## 2. Primary Metric, Splits, Controls & Diagnostics

- **Primary metric:** pooled 2-seed (`s625`, `s626`) MATH holdout (`n=2000`, `4` samples/item, `temp=0.7`, `top_p=0.95`, `max_tokens=256`, `seed=6190`) paired bootstrap 95% CI, corroborated by untouched MATH reserve (`n=638`) and GSM8K (`n=600`, `max_tokens=192`).
- **Four-link sensitivity:** `identity`, `logistic`, `probit`, `cloglog` on pooled primary comparisons.
- **Additional per-arm vLLM diagnostics (added in B12b):** `mean_tokens`, `trunc_rate` (fraction hitting `max_tokens`), `pass_at_4`, and `empty_box_rate` (MATH) / `missing_hash_rate` (GSM8K) on every split.
- **Strict nullspace & drift checks:** assert exact `Q_621` SHA (`76cb5eb4760c...`) and `LoRA-A` SHA (`97efe9b39764...`), `len==36`, shape `(4096, 32)`, `leak_fp32 <= 1e-12`, `leak_disk_bf16 <= 1e-5`, B11 norm parity on reused `S_r1`, and `S_r1` vs `S_tail` orthogonality if referenced.
- **Non-compensating gates (unchanged from B10/B11/B12a):** `step_kl <= 0.05`, `cum_kl_vs_w0 <= 0.05`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, `gsm8k_drift_vs_PRE >= -0.02` (`>= 0.6925`). `iso_calib_kl` is logged explicitly and *not* capped for `S_enorm12` / `S_kl25` (flagged clearly in reports as high-KL extrapolation points).
- **Calibration set:** strictly the same 64 disjoint train-split prompts (`calib_kl_prompts`) used in B10/B11/B12a. Bisection ceiling raised to `alpha <= 64.0` to accommodate smaller-norm `S_25`/`S_50` checkpoints (`hit_alpha_cap` recorded explicitly).

## 3. Exact 16-Arm Matrix (`2× H100` parallel, 8 arms/batch)

### Batch 0 (Seed 625)
1. `s625_S_enorm12`: full-rank `S_100` matched to `s625_S_r1_kl12.eff_norm_f` (`11.92`).
2. `s625_S_kl25`: full-rank `S_100` calibrated to `calib_KL = 0.250`.
3. `s625_S_r1_kl20`: rank-1 `S_100` calibrated to `calib_KL = 0.200`.
4. `s625_S_50_kl12`: full-rank `S_50` (`0.50×` FLOPs) calibrated to `calib_KL = 0.120`.
5. `s625_S_50_r1_kl12`: rank-1 `S_50` (`0.50×` FLOPs) calibrated to `calib_KL = 0.120`.
6. `s625_S_25_kl12`: full-rank `S_25` (`0.25×` FLOPs) calibrated to `calib_KL = 0.120`.
7. `s625_P_r1_kl08`: rank-1 `P4_100` calibrated to `calib_KL = 0.080`.
8. `P8_50_r1_kl04`: rank-1 mean of `s625+s626 P_w{0..3}_ckpt_50` (`8 × 0.125 = 1.00×` FLOPs, `~3.4×` theoretical parallel wall-clock) at `calib_KL = 0.040`.

### Batch 1 (Seed 626)
1. `s626_S_enorm12`: full-rank `S_100` matched to `s626_S_r1_kl12.eff_norm_f` (`6.50`).
2. `s626_S_kl25`: full-rank `S_100` calibrated to `calib_KL = 0.250`.
3. `s626_S_r1_kl20`: rank-1 `S_100` calibrated to `calib_KL = 0.200`.
4. `s626_S_50_kl12`: full-rank `S_50` (`0.50×` FLOPs) calibrated to `calib_KL = 0.120`.
5. `s626_S_50_r1_kl12`: rank-1 `S_50` (`0.50×` FLOPs) calibrated to `calib_KL = 0.120`.
6. `s626_S_25_kl12`: full-rank `S_25` (`0.25×` FLOPs) calibrated to `calib_KL = 0.120`.
7. `s626_P_r1_kl08`: rank-1 `P4_100` calibrated to `calib_KL = 0.080`.
8. `P8_50_r1_kl08`: rank-1 `P8_50` (`1.00×` FLOPs) calibrated to `calib_KL = 0.080`.

*(Reference baselines imported verbatim from B10/B11/B12a raw score JSONs on identical prompt splits: `PRE`, `S_raw`, `S_isoKL`, `S_r1_isoKL`, `S_kl12`, `S_r1_kl12`, `S_enorm`, `P_r1_isoKL`, `P_r1_kl12`, `P8_r1_kl04`, `P8_r1_kl12`.)*

## 4. Falsification Kill-Gates & Decision Rules

- **`KG_B12B_E2_DENOISE` (rank-1 genuinely beats pure full-rank norm scaling at high norm):**
  Pooled `S_r1_kl12 - S_enorm12 >= +1.50 pp` H with 95% CI excluding `0`, same sign on both seeds, **OR** `S_enorm12` fails non-compensating gates (`gsm8k < 0.6925` or `safety < 0.99` or `step_kl > 0.05` or `cum_kl_vs_w0 > 0.05`) while `S_r1_kl12` passes all gates and `S_r1_kl12 - S_enorm12 >= +0.00 pp` H.
  *(If FALSE and `S_enorm12`/`S_kl25` ties or beats `S_r1_kl12` cleanly, **E1 wins**: B11/B12a's rank-1 gain was a pure step-size / `ExPO` scaling confound, and SVD rank-1 can be dropped!)*
- **`KG_B12B_CM_2X` (genuine `>= 2×` post-hoc FLOP multiplier, `0.50×` matches/beats `1.00×`):**
  Either `S_50_kl12` or `S_50_r1_kl12` passes all non-compensating gates AND has pooled `arm - S_raw >= +0.00 pp` H and `arm - S_raw >= +0.00 pp` R (matching `1.00×` raw sequential RLVR at `0.50×` FLOPs) AND `arm - S_kl12 >= -1.00 pp` H. (Stronger variant `KG_B12B_CM_4X`: same criteria for `S_25_kl12` at `0.25×` FLOPs.)
- **`KG_B12B_EXPO_PEAK` (high-KL `S` continues climbing without GSM8K/safety failure):**
  Either `S_kl25 - S_kl12 >= +1.00 pp` H (or `S_r1_kl20 - S_r1_kl12 >= +1.00 pp` H) with 95% CI excluding `0`, non-negative reserve, and all non-compensating gates passing.
- **`KG_B12B_P8_50` (`1.00×`-FLOP `K=8` parallel matches/beats `S_100` while retaining `~3.4×` wall-clock speedup):**
  Either `P8_50_r1_kl04` or `P8_50_r1_kl08` passes all non-compensating gates, has `arm - S_isoKL >= +1.00 pp` H (95% CI > 0) and `arm - S_raw >= +0.00 pp` H and `>= +0.00 pp` R.
- **`DIAG_P_CLIFF` (non-gating mechanism diagnostic):**
  Report `trunc_rate`, `mean_tokens`, `empty_box_rate`, and `pass_at_4` across `kl=0.04 → 0.08 → 0.12` for `P_r1` and `P8_50_r1` / `P8_r1` to test whether the `-10.70 pp` drop is length/EOS truncation.
- **`advance_to_b12c`:** TRUE if **any** of `KG_B12B_E2_DENOISE`, `KG_B12B_CM_2X`, `KG_B12B_CM_4X`, `KG_B12B_EXPO_PEAK`, or `KG_B12B_P8_50` is TRUE. B12c (fresh unseen seed `627`, zero tuning on `627`) tests the **single winning mechanism** head-to-head against a tuned sequential baseline under matched FLOPs + adaptive adversary + Rust `neo_verify`.

## 5. Adaptive Adversary & Anti-Cheating Commitment

- This is a zero-retraining checkpoint study on already-audited B10 tensors; the original Byzantine `worker 4` adversary remains audited in B10/B11/B12a, and every B12b candidate arm is re-verified offline via Rust `neo_node`/`neo_verify` with `leak_sq` checks.
- **No silent cherry-picking:** `s625` and `s626` are post-hoc hypotheses formed from B12a, so even if every `KG_B12B_*` gate passes, **B12b cannot claim a verified compute multiplier without fresh-seed `627` (B12c) replication.**
- **Explicit negative retention:** all collapsed or confounded arms remain in `b12b_receipt.json` and `docs/spend-ledger.md`.
