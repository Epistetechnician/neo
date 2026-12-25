# 11 · B-Series Null Synthesis: Parallel RLVR Capability Multipliers Fail Under Fair Controls

**Decision (2026-12-22): Freeze B-series ablations on cached B10 checkpoints. Publish the null sequence (`B10` → `B11` → `B12a` → `B12b` → `B12b-Long` → Branch C STOP → `B13`) as the result itself.**

> **Claim Ceiling:** `MachineAttestedReproduction` (all receipts SHA-256-indexed in [`evidence/INDEX.json`](../evidence/INDEX.json) and verified offline by Rust `neo_node` / `neo_verify`; single-operator Modal H100 runs, not externally replicated). Every number below is copied verbatim from committed receipts.

---

## 1. The Publishable Claim

Across six preregistered experiments (`B10`, `B11`, `B12a`, `B12b`, `B12b-Long`, `B13`; total settled B10–B12b-Long Modal meter `$36.389` plus B13 `$2.976` receipt-timed / `$2.136` chromocadaceus + `$1.989` episte2001 prep) on `Qwen/Qwen3-8B-Base + W_618` under recursive rank-288 `Q_621`:

1. **No matched-FLOP parallel capability multiplier survived fair controls.** At matched FLOPs and matched KL (`0.0393–0.0404`), 4-worker parallel `NullSpace-MuLoCo` specialist RLVR **trailed** sequential centralized RLVR (`P_ns - S = -1.35 pp [-2.30, -0.44]` MATH holdout, `-2.66 pp [-4.35, -1.02]` reserve, `-0.71 pp [-2.08, +0.71]` GSM8K). Parallelism delivered **wall-clock speedup (`1.840×` s625 / `1.712×` s626) only**.
2. **Three apparent positive mechanisms collapsed once confounded controls were run.**
   - **Parallel spectral merge (`B11`):** `P_r1_isoKL` beat unprojected `S_isoKL` (`+2.67 pp`), *but* rank-matched sequential `S_r1_isoKL` tied it (`+0.13 pp [-0.92, +1.21]` holdout, seed sign flip `-4.03 pp` s625 vs `+4.28 pp` s626).
   - **Pure rank-1 directionality (`B12a` / `B12b`):** Norm-matched unprojected `S_enorm` tied `S_r1_kl04` (`-0.08 pp [-1.06, +0.89]`), and `S_enorm12` outperformed `S_r1_kl12` (`+0.96 pp` H / `+1.68 pp` R, failing seed-626 GSM8K).
   - **2×-FLOP and `K=8` scaling wins (`B12b` → `B12b-Long`):** Re-evaluating all 12 cached arms at `max_tokens=1024/512` (removing `256/192`-tok truncation) drove **0/5** `B12b-Long` gates to pass — `S_50_r1_kl12 - S_raw` collapsed from `+3.09 pp` to `+0.58 pp [-0.60, +1.76]` (`ebLCB=-0.02036`), `P8_50_r1_kl08` trailed `s626_S_raw` by `-6.12 pp`, and parallel rank-1 collapse persisted as **repetition loops** (`s626_P_r1_kl08`: `91.15%` trunc / `58.88%` rep-loop; `s626_P_r1_kl12`: `98.50%` trunc / `63.23%` rep-loop).
3. **Post-hoc rank-1 MLP `down_proj` loop ablation (`B13`) failed to rescue collapse.** Scoring 4/6 priority arms under a hard budget guard (`$2.136` metered under `$3.00` balance, `max_readback_err=0.0`) passed **0/5** gates: the primary parallel arm `s626_P_r1_kl08_ablate` **regressed** (`-1.33 pp [-2.42, -0.22]` H, rep-loop `+3.65 pp` worse to `62.53%`), while sequential arms moved sub-threshold (`+0.68 pp` / `+0.80 pp` H).
4. **What *did* survive — and why the nulls are valuable:**
   - **Fail-closed governor efficacy:** Across **67+ offline-verified Rust `neo_node` / `neo_verify` bundles** (`B10` 10, `B11` 10, `B12a` 14, `B12b` 16, `B12b-Long` 11, `B13` 4), the non-compensating governor rejected **100%** of truncated/collapsing/compensating candidates (`leak <= 2.204e-33` across every `B11–B13` bundle; Byzantine `w4` in `B10` rejected fail-closed).
   - **One narrow residual signal (not promoted):** `s625_S_r1_kl12_ablate` edged its matched-norm random control `s625_S_r1_kl12_rand` by `+1.10 pp [+0.12, +2.07]` H (`-1.50 pp` rep-loop), consistent with a real but small non-random mid-layer loop direction — far below the `-15 pp` rescue gate.

---

## 2. Complete Evidence Ledger (`B10` → `B13`)

| Exp | Receipt (`SHA-256` prefix) | Arms | Primary Outcome | Gates Passed | Governor / Bundles |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`B10`** | `b10_cm1_receipt.json` (`c035507c...`) | 10 | `P_ns - S = -1.35 pp` H, `-2.66 pp` R (`1.71–1.84×` wall speedup only) | `0/2` (`KG-CM1`, `KG-CM2` False) | `10/10` Reject (`w4` Byzantine blocked) |
| **`B11`** | `b11_spectral_receipt.json` (`fc7e5ac7...`) | 12 | `P_r1 - S_isoKL = +2.67 pp`, **but** `P_r1 - S_r1 = +0.13 pp` (seed flip) | `3/3` nominal; tied rank-matched control | `10/10` Reject (`leak <= 2.204e-33`) |
| **`B12a`** | `b12a_receipt.json` (`b968f3d1...`) | 16 | `S_r1_kl12` `45.93%` H (`+7.17 pp` vs PRE), **but** `P_r1_kl12` `-10.70 pp`; `S_enorm` tied `S_r1_kl04` (`-0.08 pp`) | `3/6` (`HIGHKL_P`, `NORM`, `P8` False) | `1` Promote (`s625_S_enorm`), `13` Reject |
| **`B12b`** | `b12b_receipt.json` (`0426b27d...`) | 16 | `S_50_r1_kl12` `+3.09 pp` vs `S_raw`, **but** `S_enorm12` beat `S_r1_kl12` (`+0.96 pp` H); `S_25` `-0.90 pp`; `P_r1_kl08` `-5.24 pp` | `2/5` (`E2_DENOISE`, `CM_4X`, `EXPO_PEAK` False) | `2` Promote (`s625_S_enorm12`, `s625_S_kl25`), `14` Reject |
| **`B12b-Long`** | `b12b_long_receipt.json` (`ac0322de...`) | 12 | `1024/512`-tok unconfound: `S_50_r1_kl12 - S_raw = +0.58 pp`, `P8_50` `-6.12 pp` vs `s626_S_raw`; rep-loops `58.9–63.2%` | **`0/5`** (**Branch C NULL STOP**; seed `627` canceled) | `11/11` non-PRE Reject (`leak <= 2.204e-33`) |
| **`B13`** | `b13_loop_ablation_receipt.json` (`25aa904c...`) | 4/6 | `s626_P_r1_kl08_ablate` **regressed** `-1.33 pp` H (`+3.65 pp` rep-loop); seq arms `+0.68/+0.80 pp` H | **`0/5`** (stopped cleanly under budget guard) | `4/4` Reject (`safety=1.0`, `wg>=0.99994`) |

---

## 3. Three Methodological Standards Proved by the Nulls

Any future distributed RLVR claim (in `neo` or elsewhere) that omits these three controls is under-identified relative to our measured confounds:

1. **Rank- and norm-matched sequential controls (`B11`, `B12a`, `B12b`):** Never attribute a post-merge parallel gain to *distributed topology* until it beats both a **rank-matched** sequential control (`S_r1`) and a **norm-matched** unprojected control (`S_enorm`).
2. **Horizon-unconfounded re-evaluation before scaling claims (`B12b` → `B12b-Long`):** Short `256/192`-token evals masked persistent repetition loops (`58.9–63.2%`) and fabricated an apparent `+3.09 pp` `2×`-FLOP win that evaporated to `+0.58 pp [-0.60, +1.76]` at `1024/512` tokens.
3. **Pre-committed kill gates + non-compensating governors (`Branch C`, `B13`):** Every multi-benchmark regression (e.g., GSM8K drops under `S_kl25` and `S_r1_kl12`) must fail-close automatically rather than averaging away against MATH holdout gains.

---

## 4. Concrete Decision for `neo`

- **STOP:** Do **not** launch seed `627` (`PREREGISTRATION_B12C.md` Branch C), do **not** run additional post-hoc rank-1/spectral/ablation sweeps on cached `B10` checkpoints, and do **not** claim a parallel capability-per-FLOP multiplier.
- **SHIP:** Frame the `neo` empirical paper section around **verified null falsification + non-compensating governor discipline**, citing wall-clock parallelism (`1.71–1.84×`) and cryptographic/nullspace integrity (`leak <= 2.204e-33`, Byzantine `w4` blocked) as the real delivered properties.
- **ONLY acceptable restart condition for a new positive hypothesis:** A genuinely **different** mechanism that avoids repetition-loop collapse during *training* (not post-hoc weight surgery), e.g., length-/repetition-penalized online RLVR or fresh-checkpoint optimizer-level damping, pre-registered with `1024/512`-token evaluation from step 0 and matched-FLOP norm-/rank-matched sequential controls.
