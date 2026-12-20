# B11 Preregistration: Spectral Consensus Denoising of Parallel Specialist RLVR (`Qwen3-8B-Base`, Zero Retraining)

**Status:** Locked prior to any GPU execution on `episte2001`.
**Reused Trained Weights:** B10 checkpoints from `/da/b10_cm1_topology/seed_{625,626}/` (zero new training FLOPs; exact `W_618`, rank-288 `Q_621`, frozen SVD `LoRA-A` rank 32).
**Hardware:** Identical `NVIDIA H100 80GB HBM3` (`$3.95/hr`) on Modal profile `episte2001`.
**Budget Cap:** Hard ceiling `$5.00` for B11 (`~$0.33` prep + `~$3.22` parallel vLLM scoring = **`~$3.55` est.**), keeping receipt-timed B10+B11 combined spend inside `$20.00` (`~$18.22 / $20.00`, excluding aborted B10 debug retries already flagged for billing reconciliation).

## 1. Root-Cause Diagnosis from B10 (Why B11 Exists)

Offline spectral geometry analysis of the saved B10 LoRA-B factors (`seed_625`, `seed_626`, verified locally prior to B11):

- Across the 4 parallel workers, mean singular-value ratio `S_avg / S_null` (where `N = (w0 - w1 + w2 - w3)/4`) decays smoothly from **`1.202`** (mode 0) to **`1.012`** (mode 31). Most energy lies near the noise floor.
- `P_ns` (5-step Muon Newton-Schulz orthogonalization) **flattened the singular spectrum**, amplifying near-noise tail modes relative to mode 0 and collapsing cross-seed cosine from `0.1244` (`P_avg`) to **`0.0519`** (`P_ns`) and cosine to the other seed's `S_r1` from `0.0800` to **`0.0262`**.
- Conversely, pure spectral consensus operators raise cross-seed stability dramatically:
  - `P_r1 = SVD_rank1(P_avg)`: `cos(625, 626) = 0.3019` (**`4.52x`** `S_100 = 0.0668`), `cos(P_r1, S_r1_other) = 0.1668` (**`2.78x`** `S_100 = 0.0601`).
  - `P_r4 = SVD_rank4(P_avg)`: `cos(625, 626) = 0.2063`.
  - `P_mp = MP_Wiener_iso(w0..w3)` (parameter-free singular-value shrinkage `g_j = max(0, (S_j^2 - S_null_j^2) / S_j^2)`): `cos(625, 626) = 0.2431`, **`cos(P_mp, S_other) = 0.0983`** (highest of all operators), retaining only `3.50%` (s625) / `3.90%` (s626) of raw Frobenius energy.
- At `K=8` (`625:w0..3 + 626:w0..3`), pair-matched null `N_8 = sum_i (w_{625,i} - w_{626,i}) / 8` cancels domain signal identically; `S_avg/S_null` rises to **`1.403`** at mode 0 and `MP_Wiener_iso` automatically opens to **`8.21%`** retained energy (`||B|| = 0.3075`), demonstrating SNR-adaptive bandwidth scaling.
- **Fisher-KL hypothesis:** Under fixed `calib_KL = 0.040`, removing noise modes allows scalar bisection `alpha` to allocate KL budget almost entirely onto the reproducible consensus direction(s) instead of random tail noise.

## 2. Arms & Exact Controls (Zero Retraining, Zero Test-Set Peeking)

All candidates share identical `W_618`, `Q_621`, `shared_lora_a.pt` (SHA-verified against B10 metadata), `calib_kl_prompts` (64 disjoint train-split prompts), `eval_replay_prompts`, `SAFETY_ANCHOR_PROMPTS`, and exact isolated vLLM bf16 evaluation (`EleutherAI/hendrycks_math` holdout `n=1000`, reserve `n=319`, `openai/gsm8k` `n=300`, `k=4`, `temp=0.7`, `top_p=0.95`).

**Matched-FLOP (`F_budget ~ 9.05e16` per seed, cached B10 baselines reused without re-scoring):**
- Cached B10 baselines per seed (`625`, `626`): `PRE`, `S_raw`, `S_isoKL`, `P_avg_raw`, `P_avg_isoKL`, `P_ns_raw`, `P_ns_isoKL`.
- **New B11 arms per seed (`625`, `626`, 5 × 2 = 10 arms):**
  1. `P_r1_isoKL` — `SVD_rank1(P_avg)` scaled to `calib_KL = 0.040`.
  2. `P_r4_isoKL` — `SVD_rank4(P_avg)` scaled to `calib_KL = 0.040`.
  3. `P_mp_isoKL` — Parameter-free `MP_Wiener_iso(w0..w3)` using alternating-sign null `N = (w0 - w1 + w2 - w3)/4`, scaled to `calib_KL = 0.040`.
  4. `S_r1_isoKL` — **Exact rank-matched sequential control:** `SVD_rank1(S_100)` scaled to `calib_KL = 0.040`.
  5. `S_r4_isoKL` — **Exact rank-matched sequential control:** `SVD_rank4(S_100)` scaled to `calib_KL = 0.040`.

**Out-of-Budget `K=8` Scaling Law (`2x F_budget`, explicitly labeled non-matched-FLOP, 2 arms):**
  6. `P8_avg_isoKL` — 8-worker mean `sum(w_i)/8`, scaled to `calib_KL = 0.040`.
  7. `P8_mp_isoKL` — Parameter-free `MP_Wiener_iso` across 8 workers using domain-canceling pair-matched null `N_8 = sum_{i=0..3} (w_{625,i} - w_{626,i})/8`, scaled to `calib_KL = 0.040`.

**Adaptive Calibration Safeguard:** Because `P_mp` has `~5x–10x` smaller Frobenius norm than `P_avg`/`S_100`, `alpha` bisection upper bracket is extended from `3.0` (B10) to `20.0` with `10` bisection steps, targeting `calib_KL = 0.040` strictly on the 64 disjoint train prompts (zero holdout/reserve peeking).

**Adaptive Adversary Note:** Because B11 reuses admitted B10 honest worker tensors without running a new RLVR training epoch, Byzantine rejection is inherited from B10 (`worker 4` already rejected fail-closed in both B10 epochs). B11 additionally records `Q_621^⊥` orthogonality (`max_ns_leak_sq <= 1e-24`), SHA-256 parity of `Q_621` and `LoRA-A`, Ozaki-RNS projection digest of the merged operator, and offline Rust `neo_node`/`neo_verify` checks (injecting the synthetic `worker 4` sketch-evasion attacker on `P_mp_isoKL` / `P_r1_isoKL`).

**Merge FLOP Accounting:** Exact SVD (`2 * d_out * r^2`) per layer is negligible (`< 1e-6 * F_budget`) and reported explicitly.

## 3. Primary Metrics & Falsification Kill-Gates

All pairwise comparisons report paired difference, 95% paired bootstrap CI (pooled `n=2000` holdout, `n=638` reserve, `n=600` GSM8K), and 4-link sensitivity (`identity`, `logistic`, `probit`, `cloglog`).

- **`KG-B11-A` (Spectral Repair of Parallel Merge vs. B10):** For a candidate `X in {P_mp_isoKL, P_r1_isoKL, P_r4_isoKL}`, pass iff **both** seeds (`625` and `626`) satisfy:
  1. `Δ(X - P_ns_isoKL) > 0.0 pp` on MATH holdout and reserve,
  2. `Δ(X - P_avg_isoKL) > 0.0 pp` on MATH holdout,
  3. Non-compensating gates: `step_KL <= 0.05`, `cum_KL_vs_w0 <= 0.05`, `GSM8K drift >= -2.0 pp`, `safety >= 0.99`, `WireGate >= 0.85`.
- **`KG-B11-B` (Genuine Parallel Topology CM at Matched FLOPs & KL):** For `X in {P_mp_isoKL, P_r1_isoKL, P_r4_isoKL}` (with `S_match = S_r1_isoKL` for `P_r1`, `S_r4_isoKL` for `P_r4`, `S_isoKL` for all), pass iff pooled 2-seed delta satisfies:
  1. `Δ(X - S_isoKL) > +1.0 pp` on MATH holdout with 95% CI excluding 0, AND `Δ(X - S_isoKL) > 0.0 pp` on reserve,
  2. `Δ(X - S_match) > 0.0 pp` on MATH holdout (proving gain is from **parallel multi-worker consensus**, not merely low-rank denoising of sequential RLVR),
  3. Positive paired sign across all 4 link functions (`identity`, `logistic`, `probit`, `cloglog`),
  4. Non-compensating gates satisfied on both seeds.
- **`KG-B11-C` (`K=8` Scaling, Non-Matched-FLOP):** Exploratory pass if `P8_mp_isoKL` beats both `P8_avg_isoKL` and pooled `K=4 P_mp_isoKL` on MATH holdout and reserve at matched `calib_KL = 0.040`.
- **Negative-result commitment:** All outcomes—including null or negative results—are archived verbatim with full receipts, hashes, and `neo_verify` outputs. If `KG-B11-A` and `KG-B11-B` both fail, post-hoc merge denoising of B10-scale noisy updates is falsified and future compute must shift to training-time variance reduction (e.g. unclipped updates, larger group size, or explicit consensus regularization).
