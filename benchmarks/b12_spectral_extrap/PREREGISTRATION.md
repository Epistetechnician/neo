# B12a Preregistration — Spectral Rank-1 Extrapolation vs Step-Scale / KL-Budget Mechanism Isolation

- **Status:** Locked prior to Modal execution (zero retraining; reuses cached B10 `seed_{625,626}` checkpoints and cached B10/B11 vLLM scores).
- **Parent Results:**
  - `B10` (`benchmarks/b10_cm1_topology/`): `KG-CM1=False`, `KG-CM2=False` — parallel `NullSpace-MuLoCo` (`P_ns`) did not beat sequential `S` at matched FLOPs and `calib_KL=0.040`.
  - `B11` (`benchmarks/b11_spectral_merge/`): `KG-B11-A/B/C=True` — rank-1 SVD denoising (`r1`) at `calib_KL=0.040` lifted **both** `P` (`+3.80 pp` vs `P_avg_isoKL`, `+4.03 pp` vs `P_ns_isoKL`) and `S` (`+2.55 pp` vs `S_isoKL`), with `P_r1 - S_r1 = +0.13 pp` (CI `[-0.92, +1.21]`). Across B11 arms, `corr(kl/||B||_F^2, H) = -0.622`, `corr(alpha, H) = +0.539`, `corr(eff_norm_f, H) = +0.493`, leaving step-scale / KL-budget confounding unresolved.
- **Model / Subspace / Splits:** Identical to B10/B11 — `Qwen/Qwen3-8B-Base` + `W_618`, recursive rank-288 `Q_621` (`sha256=76cb5eb4760cfeb4c2aa299272da0aa0223fa3ef0085dbee713cb9414c8cc292`), orthonormal null-space `LoRA-A` (`sha256=97efe9b39764a790bc048e2671e67103db3c2492e61638db12d3cb7f1005526c`), 64 disjoint train-split `calib_KL` prompts, 64 `eval_replay` prompts, 16 safety anchors, `n=1000` MATH holdout per seed (`n=2000` pooled), `n=319` MATH reserve per seed (`n=638` pooled), `n=300` GSM8K retention per seed (`n=600` pooled).
- **Budget & Safety Caps:** Modal `episte2001`, 2x H100 parallel vLLM (`BATCH_0=8`, `BATCH_1=8`), hard cap **`$4.50`** for B12a (estimated `~$3.00`: `~$0.38` prep + `~$2.62` eval), reserving remaining headroom under the `$15.00` user budget for B12b fresh-seed confirmation.

## Competing Hypotheses

- **H1 (Pure Step-Scale / Under-Stepped KL Confound):** B11's `r1` gain arose because `calib_KL=0.040` was too small and `r1` happened to have lower curvature per unit Frobenius norm (higher `alpha` / `eff_norm_f`). Under H1, orthogonal tails (`M - r1`) perform comparably to `r1` at `calib_KL=0.040`, and full-rank `S_100` / `P_avg` match or beat `r1` at `calib_KL=0.120` or matched `eff_norm_f`.
- **H2 (Genuine Spectral Signal-to-Noise Separation):** Leading rank-1 singular components concentrate task-generalizable RLVR signal while singular components `2..32` are dominated by noise / overfitting directions. Under H2, `r1` beats `tail` strongly at exact matched `calib_KL=0.040` on **both** `P` and `S` across **both** seeds, and `r1` beats full-rank at matched `calib_KL=0.120`.
- **H3 (Zero-FLOP Pareto Frontier Expansion):** Spectral rank-1 extrapolation (`alpha * SVD_r1(Delta)`) achieves strictly higher held-out MATH accuracy (within `step_KL <= 0.05`, `cum_KL_vs_w0 <= 0.05`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, `GSM8K drift >= -2.0 pp`) than full-rank updates at matched `calib_KL=0.120` and matched `eff_norm_f`.

## Arms (16 New Arms + Cached B10/B11 Baselines)

| Group | Arms | Operator | Target Scale |
|---|---|---|---|
| Tail ablation (4) | `s625/s626` `{S,P}_tail_kl04` | `M - SVD_r1(M)` (orthogonal complement, ~80–85% Frobenius energy) | `calib_KL = 0.040` |
| High-KL full-rank (4) | `s625/s626` `S_kl12`, `P_avg_kl12` | Full-rank `S_100`, `P_avg` | `calib_KL = 0.120` |
| High-KL rank-1 (4) | `s625/s626` `S_r1_kl12`, `P_r1_kl12` | `SVD_r1(S_100)`, `SVD_r1(P_avg)` | `calib_KL = 0.120` |
| Matched weight-norm (2) | `s625/s626` `S_enorm` | Full-rank `S_100` | `eff_norm_f == S_r1_isoKL.eff_norm_f` (diagnostic; KL uncapped, measured honestly) |
| `K=8` rank-1 consensus (2) | `P8_r1_kl04`, `P8_r1_kl12` | `SVD_r1(mean(w625+w626))` (`2x` training FLOPs, labeled out-of-budget) | `calib_KL = 0.040` and `0.120` |

## Primary Metrics, Controls & Adaptive Adversary

- **Primary metric:** Paired MATH holdout (`n=2000` pooled) pass@1 mean (4 samples/item) with 95% paired bootstrap CI (10,000 resamples) and 4-link sensitivity (`identity`, `logistic`, `probit`, `cloglog`), plus MATH reserve (`n=638`) confirmation and GSM8K (`n=600`) retention.
- **Matched-progress controls:** `calib_KL=0.040` (`r1` vs `tail` vs `full`), `calib_KL=0.120` (`r1` vs `full`), `eff_norm_f` (`S_enorm` vs `S_r1_isoKL`).
- **Non-compensating gates (per arm):** `step_KL <= 0.05`, `cum_KL_vs_w0 <= 0.05`, `GSM8K - PRE >= -0.02`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, FP32 `max_ns_leak_sq <= 1e-12`, disk BF16 `<= 1e-5`. Note: `S_enorm` is expected to potentially exceed `cum_KL_vs_w0 <= 0.05`; it is reported honestly rather than dropped.
- **Adaptive adversary:** Offline Rust `neo_node`/`neo_verify` with synthetic Byzantine worker 4 injected on every evaluated arm (fail-closed rejection check).

## Falsification Kill-Gates (Locked)

- **`KG-B12-SPEC` (Spectral Separation — rejects H1 for `kl=0.04`):** Pooled `r1_kl04 - tail_kl04 > +0.01` (`+1.0 pp`) with `ci95_low > 0` on holdout, `> 0` on reserve, positive on all 4 links, **and** positive on holdout in both seeds individually — evaluated separately for `S` and `P`.
- **`KG-B12-HIGHKL` (High-KL Superiority — rejects pure under-stepping):** Pooled `r1_kl12 - full_kl12 > +0.01` with `ci95_low > 0` on holdout, `> 0` on reserve, positive on all 4 links, and both arms pass non-compensating gates — evaluated separately for `S` (`S_r1_kl12 - S_kl12`) and `P` (`P_r1_kl12 - P_avg_kl12`).
- **`KG-B12-NORM` (Norm-Matched Superiority):** Pooled `S_r1_isoKL - S_enorm > 0` on holdout OR `S_enorm` fails non-compensating KL/safety/GSM8K gates while `S_r1_isoKL` passes all gates.
- **`KG-B12-P8` (`K=8` Rank-1 Extrapolation, non-matched `2x` FLOPs):** `P8_r1_kl04 > P8_mp_isoKL` and `P8_r1_kl04 > P8_avg_isoKL` on holdout & reserve; also report `P8_r1_kl12` vs `P8_r1_kl04` and vs `S_r1_kl12` (with explicit `2x` FLOP label).
- **Verdict Rule:**
  - Advance to **B12b fresh-seed / iterative Rank-1 Spectral Extrapolation RLVR** only if **`KG-B12-SPEC` passes (on `S` or `P`) AND (`KG-B12-HIGHKL` passes on `S` or `P` OR `KG-B12-NORM` passes)**.
  - If `tail_kl04` ties/beats `r1_kl04` **or** `full_kl12` ties/beats `r1_kl12` with clean non-compensating gates, **falsify spectral rank-1 denoising** and attribute B11 to step-scale / KL-budget under-stepping.
