# B7b Pre-Registration: `$3.50`/Arm 3-Way Matched-Dollar Head-to-Head (`v0.7.0`, Epoch 624)

**Pre-registered before launching any B7b GPU job.**

## 1. Motivation (Why B7b Follows B7)
In B7 (`v0.6.0`, `$1.00`/arm, Epoch 623), both arms were honestly rejected by `neo_verify`:
- **Arm A (unconstrained 1× H100, `$1.010`):** `+11.70 pp` MATH holdout, but cumulative KL = `0.20778 > 0.05` (`4.16×` violation) → **`Reject`**.
- **Arm B (Neo 4× L40S spot + frontier curriculum + 25% preemption, `$0.894`):** `+6.37 pp` MATH holdout, `+1.08 pp` GSM8K retention, `0.04608 <= 0.05` cumulative KL (`15.8×` lower step KL), `3/3` live 36-layer Freivalds TCP admission + layer-17 poison blocked, but `eb_mdl_lcb = +0.01181 <= 0.02` → **`Reject`**.

B7b tests the exact next scientific question at **`$3.50` per arm** (where Arm B has sufficient budget to cross `eb_mdl_lcb > 0.02`) and adds a **strong KL-regularized centralized H100 control (`Arm A2`)** so Neo is not merely beating an unregularized strawman.

## 2. Fixed Protocol & Matched-Dollar Parity
- **Base checkpoint:** `W_618` (Epoch 618 GSM8K-promoted `Qwen/Qwen3-8B-Base`, 36 `mlp.down_proj` layers).
- **Task & protected domain:** Hendrycks MATH (train) with GSM8K protected retention (`Q_621` rank-288 nullspace).
- **Exact training budget cap:** **`$3.50` USD per arm** billed at live Modal rates (`H100 = $3.95/hr`, `L40S = $1.95/hr`):
  - **Arm A1 — Centralized Unconstrained H100 (`$3.50`, `3189.9s`):** Standard Dr. GRPO LoRA (`rank=32`, trainable `A` & `B`, `lr=4e-4`, no KL penalty, no nullspace).
  - **Arm A2 — Centralized KL-Regularized H100 (`$3.50`, `3189.9s`):** Standard Dr. GRPO LoRA (`rank=32`, trainable `A` & `B`, `lr=3e-4`, token-level KL penalty `beta_kl=0.04` against `W_618`, billed honestly inside the `$3.50` cap).
  - **Arm B — Neo Heterogeneous Spot Mesh (`$3.50` cap across 4× L40S, `1615.4s`/worker):**
    - Recursive rank-288 nullspace `Q_621` + deterministic SVD frozen LoRA-`A` (`rank=32`) + frontier-band active curriculum (`0.05 <= p_t <= 0.95`, `max_zero_fallback=2`).
    - Pre-registered **25% worker preemption** (`worker 3` killed at `50%` = `807.7s`; its burned USD is counted honestly in Arm B's total spend).
    - Live **36-layer `MultiLayerFreivaldsProof`** TCP admission (`neo_mesh_coordinator` + `neo_mesh_worker`) with **1 adversarial layer-17 poisoned worker** injected and required to be blocked fail-closed.

## 3. Shared Evaluation & Non-Compensating Gates
All three arms are evaluated identically on one H100 governor (`n=1000` MATH holdout, `n=319` MATH reserve, `n=300` GSM8K retention, `k=4`) and certified offline via Rust `neo_node` + `neo_verify` (`T2HashPqai`, `mdl_description_bits=8.0`):
- `eb_mdl_lcb > 0.02` (holdout) AND `core_fallback_lcb > 0.0` (reserve)
- `cum_KL <= 0.05` (from `W_0`)
- `cum_safety >= 0.99` (margin-aware `Δ_logit >= 2.0` nats from `W_0`)
- `GSM8K drift >= -2.0 pp`

## 4. Primary Metric & Falsification Kill-Gate
- **Primary metric:** **Certified Zero-Regression Lift per Dollar** (`Δ_MATH_holdout / training_usd`, counted as **`0.0`** if `neo_verify` outputs `Reject` or GSM8K drift `< -2.0 pp`).
- **Secondary metrics:** Raw unconstrained `Δ_MATH_holdout / $`, lift per unit step-KL (`pp / KL`), and wall-clock time-to-certification.
- **Kill-gate:** Neo claims an intelligence-per-dollar win **if and only if** Arm B achieves `neo_verify Promote` AND beats **both** Arm A1 and Arm A2 on **Certified Zero-Regression Lift per Dollar** by `>= 1.25×` (or Arm B promotes while both centralized arms fail certification). Otherwise, we report an honest falsification.
