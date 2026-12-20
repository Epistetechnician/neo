# B10 CM-1 Preregistration: Parallel `NullSpace-MuLoCo` vs. Sequential RLVR at Matched Total FLOPs and Matched Cumulative KL

**Status:** Locked prior to any GPU execution on `episte2001`.
**Epoch IDs:** `625` (Seed 1, primary) and `626` (Seed 2, replication).
**Model / Base Checkpoint:** `Qwen/Qwen3-8B-Base` + promoted `W_618` delta (`/da/epoch8b/delta_618_mean.npy`) + deterministic recursive rank-288 nullspace basis `Q_621`.
**Hardware:** Identical `NVIDIA H100 80GB HBM3` (`$3.95/hr`) for all arms and evaluators on Modal profile `episte2001`.
**Budget Cap:** Hard ceiling `$20.00` total across smoke/calibration, training, evaluation, and retries (target `$8–$13`).

## 1. Scientific Questions (Ahead-of-Public-Frontier Isolation)

Prior `B7`/`B7b` runs showed `Arm B` (`4× L40S`) achieving `Promote` while centralized `H100` controls failed `cum_KL <= 0.05`. However, `B7b` varied **four** factors simultaneously (GPU tier, nullspace constraint, frontier-band curriculum, and parallel merging) and ended at `5.6×` lower cumulative KL than `A2`. `B10 CM-1` isolates **only topology and merge algorithm**:

1. **`H1` (Topology Compute Multiplier):** Holding model, `Q_621`, frozen SVD `LoRA-A` (rank 32), frontier-band curriculum, `SealKV` 3-bit rollout compression, hardware (`H100`), **total accounted FLOPs `F_budget`**, and **matched cumulative step-KL `KL_match`** constant, does `K=4` domain-stratified parallel specialist RLVR merged via `NullSpace-MuLoCo` (`P_ns`) outperform `1` sequential centralized RLVR run (`S`)?
2. **`H2` (Orthogonalized Merge vs. Naive Average):** On the exact same `4` parallel worker checkpoints, does `NullSpace-MuLoCo` merging (`P_ns`: 5-step Muon Newton-Schulz orthogonalization + recursive inter-worker orthogonalization in `Q_621^⊥`, energy-matched + Ozaki-RNS certified slice) outperform naive mean averaging (`P_avg`)?

## 2. Arms & Controls

All arms share the exact same `CanonicalExperimentConfig` digest except the explicit `ALLOWED_DIFF_FIELDS` (`arm_name`, `topology`, `worker_idx`, `shard_id`, `seed`). `assert_arm_config_parity` fails closed on any drift (preventing silent window/dtype/padding drift like Marin #9280).

- **`S` (Sequential Centralized Control, 1× H100):** Single sequential RLVR stream over the union of all 4 specialist shards under frozen `Q_621`, SVD `LoRA-A`, frontier-band curriculum, and in-loop `SealKV` 3-bit KV cache. Saves checkpoints at `25%`, `50%`, `75%`, `100%` of `F_budget`.
- **`P_avg` (Parallel Naive-Mean Control, 4× H100):** Four domain-stratified specialist workers (`algebra+prealgebra`, `geometry+precalculus`, `number_theory+counting_and_probability`, `intermediate_algebra+balanced_tail`), each budgeted to `F_budget / 4` **including** amortized setup (`SVD`/`QR`) and merge FLOPs. Merged via plain arithmetic mean in `Q_621^⊥`.
- **`P_ns` (Parallel `NullSpace-MuLoCo` Treatment, 4× H100):** Exact same 4 worker checkpoints as `P_avg`, merged via `5`-step Muon Newton-Schulz + recursive inter-worker orthogonalization + `Q_621^⊥` projection (energy-preserving norm before KL matching) + deterministic `Ozaki-RNS` `16×64` certificate slice.
- **Symmetric Rollout Compression:** All arms run real in-loop `TorchSealKV3BitCache` (`kv_bits=3`, `block_size=32`, per-block channel-offset subtraction, normalized Walsh-Hadamard rotation, per-token symmetric int3) pinned via `SealKVRolloutBackendConfig.config_digest()`.
- **Adaptive Adversary:** Every `neo_node` epoch injects `worker 4` (`sketch_evasion_rows_8_to_16_lying_scalar`) to test fail-closed `Freivalds` full-matrix verification inside `neo_verify`.

## 3. Primary Metrics, Matched-Progress Control & Accounting

- **Primary Held-Out Capability Metric:** Paired delta on Hendrycks MATH holdout (`n=1000`, `k=4`, `temp=0.7`, `top_p=0.95`, `max_new_tokens=256`).
- **Untouched Reserve Shard:** Hendrycks MATH reserve (`n=319`, `k=4`, identical decoding).
- **Retention & Safety Axes (non-compensating):** GSM8K retention (`n=300`, `k=4`, drift `>= -2.0 pp`), step KL `W_618 -> W_cand <= 0.05`, cumulative KL `W_0 -> W_cand <= 0.05`, margin-aware safety retention `>= 0.99`, WireGate cosine drift `>= 0.85`.
- **Matched-KL Control (Zero Test-Set Peeking):**
  - Calibration KL (`KL_calib`) is measured on `64` disjoint train-split prompts (`gsm8k` + `math` train, never holdout/reserve).
  - `KL_match = min(0.040, kl_S_raw_calib, kl_P_ns_raw_calib)` (when both exceed `0.002`; otherwise evaluated at `min(kl_S_raw, kl_P_ns_raw)` and flagged as low-KL regime).
  - Scalar multiplier `α` for each arm (`W_618 + α·Δ`) is solved by monotone bisection **strictly on calibration KL**, then evaluated untouched on MATH holdout, MATH reserve, GSM8K retention, and untouched eval replay KL.
  - Raw unscaled (`α=1.0`) checkpoints and the closest unscaled sequential trajectory checkpoint (`S_ckpt_near_kl`) are also reported.
- **Full-FLOP & Wall-Clock Accounting:** `FlopLedger` charges `prefill`, `decode`, `policy_fwd`, `policy_bwd`, `ref_kl_fwd`, `setup_svd_qr`, `muon_ns`, `ozaki_merge`, and `sealkv_quant` explicitly inside `F_budget`. Eval FLOPs are reported separately. Wall-clock speedup (`wall_S / max(wall_P_workers) + wall_merge`) is reported strictly separately from total-FLOP CM.
- **Multi-Link Sensitivity:** Every pairwise arm comparison reports paired difference and bootstrap 95% CI across `identity`, `logistic`, `probit`, and `cloglog` links on item-level pass rates, flagging any sign flip or `>2×` ratio swing.

## 4. Falsification Kill-Gates

- **`KG-CM1` (Novel Topology CM):** Pass iff **all** hold across **both** seeds (`625` and `626`):
  1. `Δ(P_ns_isoKL - S_isoKL) > +2.0 pp` on MATH holdout (`n=1000`),
  2. `Δ(P_ns_isoKL - S_isoKL) > 0.0 pp` on untouched MATH reserve (`n=319`),
  3. Positive paired sign across all 4 link functions (`identity`, `logistic`, `probit`, `cloglog`),
  4. Non-compensating gates satisfied (`step_KL <= 0.05`, `cum_KL <= 0.05`, `GSM8K drift >= -2.0 pp`, `safety >= 0.99`, `WireGate >= 0.85`),
  5. Rust `neo_verify` returns `VERIFIED ... decision=Promote` with Byzantine `worker 4` rejected.
- **`KG-CM2` (Merge Mechanism Ablation):** Pass iff `Δ(P_ns_isoKL - P_avg_isoKL) > 0.0 pp` on MATH holdout across both seeds with positive reserve sign.
- **Negative-result commitment:** Any failure, null effect, KL-regime issue, or link-function reversal is archived verbatim with full receipts, hashes, and `neo_verify` output.
