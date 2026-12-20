# B13 Pre-Registration: Nullspace-Safe Loop-Direction Ablation on Cached Qwen3-8B Checkpoints

**Status:** Pre-registered before running any B13 extraction or holdout evaluation.
**Compute Environment:** Modal `episte2001` (H100 80GB), zero new RL training/retraining.
**Hard Cost Cap:** **`$3.50` receipt-timed total** (`<= $0.60` prep + `<= $1.45` per eval batch × 2 batches).
**Claim Ceiling:** `LocalDevelopmentUnreviewed` (single-operator Modal H100) until independently replayed on third-party hardware.

---

## 1. Scientific Motivation & Scope Boundary

On the two tested seeds (`625`, `626`) at `max_tokens=1024` MATH / `512` GSM8K (`max_model_len=2048`), B12b-Long observed two single-operator findings (without testing unseen seed `627` or generation caps above `1024/512`):
1. All 5 capability-per-FLOP extrapolation gates returned `False`, and fresh-seed B12c was stopped (`Branch C NULL STOP`).
2. High-alpha extrapolated checkpoints suffered **severe MATH repetition-loop collapse** while retaining latent `pass@4` capability and crisp GSM8K behavior:
   - `s626_P_r1_kl08`: `H=36.53%`, `H_tr=91.15%`, `H_rep=58.88%`, `H_p4=65.10%`, `R=34.17%`, `G=76.08%` (`123.6` tok).
   - `s626_P_r1_kl12`: `H=36.38%`, `H_tr=98.50%`, `H_rep=63.23%`, `H_p4=64.30%`, `R=35.03%`, `G=76.92%` (`123.8` tok).
   - `s625_S_r1_kl12`: `H=51.35%`, `H_tr=57.40%`, `H_rep=41.03%`, `H_p4=70.80%`, `R=48.04%`, `G=73.92%`.
   - `s626_S_50_r1_kl12`: `H=51.05%`, `H_tr=27.20%`, `H_rep=17.20%`, `H_p4=71.30%`, `R=48.12%`, `G=75.08%`.

Motivated by MIT CSAIL's Weight-Space Programming Exp 8 (targeted MLP loop-direction removal in `Qwen3.5-0.8B`), B13 tests a **narrow, falsifiable mechanistic hypothesis**: whether subtracting a train-split-extracted repetition-loop direction from top MLP `down_proj` layers **strictly inside the `Q_621` nullspace** suppresses repetition loops and recovers accuracy across both seeds (`625` and `626`) without retraining and without regressing Reserve, GSM8K, KL, or safety.

**Explicit Non-Claims:** Even a full positive B13 result demonstrates only **post-hoc decoder/loop stabilization** (unmasking latent capability already present in trained weights). It does **not** demonstrate avoiding pretraining, replacing backpropagation, or acquiring new out-of-distribution capability.

---

## 2. Exact Mathematical Operators (Strictly Inside `Q_621` Nullspace)

Let $W_{\text{cand},\ell} = W_{618,\ell} + \alpha B_\ell A_\ell \in \mathbb{R}^{4096 \times 12288}$ be layer $\ell$'s `mlp.down_proj` weight (`0 <= l < 36`), with fixed $Q_{621,\ell} \in \mathbb{R}^{12288 \times 288}$ (`q_621_sha256 = 76cb5eb4760c...`, $Q_\ell^\top Q_\ell = I_{288}$) and nullspace projector $P_{\perp,\ell} = I - Q_\ell Q_\ell^\top$.

### 2.1 Strictly Train-Only Loop Direction Extraction
- Source split: `EleutherAI/hendrycks_math` **`train`** split only.
- Disjointness invariants (hard-asserted before generation):
  - `train_extract` (`n=64` prompts, seed `13625`) and `train_select` (`n=48` prompts, seed `13626`) have **empty intersection** with each other and with `holdout` (`n=1000`), `reserve` (`n=319`), `fixed_lora_calib` (`n=32`), and `calib_kl_math` (`n=32`).
- Rollout collection: `n=2` completions per prompt (`max_tokens=512`, `temperature=0.7`, `top_p=0.95`) on `train_extract`.
- Partitioning:
  - `LOOP`: `_is_rep_loop(text) == True` (exact B12b-Long detector; fallback if `<8` hits: `len >= 500` tokens with no `\boxed{}`).
  - `CLEAN`: `not _is_rep_loop(text)` and `extract_boxed_answer(text) is not None` (fallback if `<8` hits: shortest 25% non-loop completions).
- Teacher-forced forward pass (`torch.no_grad()`) hooking `model.model.layers[li].mlp.down_proj` captures BOTH post-LoRA `down_proj` **output** $y_\ell$ (`out`) and **input** $x_\ell$ (`inp[0]`):
  - `LOOP` rollouts average over the **last `min(128, resp_len)` generated response tokens** (active loop state).
  - `CLEAN` rollouts average over **all generated response tokens** (prompt tokens excluded).
- Difference-in-means directions & per-layer Cohen's $d$ separability:
  - Output direction: $d^{\text{out}}_\ell = \mu_{\text{loop}}(y_\ell) - \mu_{\text{clean}}(y_\ell)$, $\hat{u}_\ell = d^{\text{out}}_\ell / \|d^{\text{out}}_\ell\|_2$, scored by Cohen's $d$ ($s^{\text{out}}_\ell$) of per-rollout projections $\langle \bar{y}_{i,\ell}, \hat{u}_\ell \rangle$.
  - Nullspace input direction: $\tilde{d}^{\text{in}}_\ell = P_{\perp,\ell}(\mu_{\text{loop}}(x_\ell) - \mu_{\text{clean}}(x_\ell))$, $\hat{v}_\ell = \tilde{d}^{\text{in}}_\ell / \|\tilde{d}^{\text{in}}_\ell\|_2$, scored by Cohen's $d$ ($s^{\text{in}}_\ell$) of $\langle \bar{x}_{i,\ell}, \hat{v}_\ell \rangle$.

### 2.2 Nullspace-Safe Weight Edit Operators
- **Output-direction ablation (`out_proj`):**
  $$\Delta W^{\text{out}}_\ell = -\gamma \, \hat{u}_\ell \, \big((\hat{u}_\ell^\top W_{\text{cand},\ell}) P_{\perp,\ell}\big)$$
  Rank 1 per edited layer; $\Delta W^{\text{out}}_\ell Q_\ell = 0$ identically.
- **Input-direction ablation (`in_proj`):**
  $$\Delta W^{\text{in}}_\ell = -\gamma \, (W_{\text{cand},\ell} \hat{v}_\ell) \, \hat{v}_\ell^\top$$
  Rank 1 per edited layer; since $Q_\ell^\top \hat{v}_\ell = 0$, $\Delta W^{\text{in}}_\ell Q_\ell = 0$ identically.
- **Dual ablation (`dual_proj`):**
  $$\Delta W^{\text{dual}}_\ell = \Delta W^{\text{out}}_\ell + \Delta W^{\text{in}}_\ell$$
  Rank $\le 2$ per edited layer; $\Delta W^{\text{dual}}_\ell Q_\ell = 0$ identically.

### 2.3 Fixed Train-Only Hyperparameter Selection (Zero Holdout Peeking)
On `s626_P_r1_kl08` only, using `train_select` (`n=48` disjoint train prompts, `n=1`, `max_tokens=512`, greedy/seeded `temp=0.7`), evaluate a fixed 6-candidate menu:
1. `out_k2_g10`: `out_proj`, top-2 layers by $s^{\text{out}}_\ell$, $\gamma = 1.0$
2. `out_k4_g10`: `out_proj`, top-4 layers by $s^{\text{out}}_\ell$, $\gamma = 1.0$
3. `out_k8_g10`: `out_proj`, top-8 layers by $s^{\text{out}}_\ell$, $\gamma = 1.0$
4. `out_k4_g15`: `out_proj`, top-4 layers by $s^{\text{out}}_\ell$, $\gamma = 1.5$
5. `in_k4_g10`: `in_proj`, top-4 layers by $s^{\text{in}}_\ell$, $\gamma = 1.0$
6. `dual_k4_g10`: `dual_proj`, top-4 layers by $s^{\text{out}}_\ell$, $\gamma = 1.0$

**Frozen selection rule:** Among configs passing all prep non-compensating checks (`step_kl <= 0.05`, `cum_kl_vs_w0 <= 0.05`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, `max_ns_leak_sq <= 1e-12`), pick highest `train_select_acc`; tie-break by lowest `train_select_rep_loop_rate`, then lowest `train_select_trunc_rate`, then smallest `K`. The single winning `(op, K, gamma)` recipe is frozen and applied to all 4 target checkpoints (with `s626_P_r1_kl12` reusing `s626_P_r1_kl08`'s extracted directions to test cross-alpha transfer, and `s625_S_r1_kl12` / `s626_S_50_r1_kl12` using their own train-only extracted directions; cosine similarity between seed-626 parallel and seed-625 sequential loop directions is logged as a mechanism diagnostic).

---

## 3. Matched-Norm Random Control & Adaptive Adversaries

- **Matched-norm random control (`_rand`):** For `s626_P_r1_kl08_rand` and `s625_S_r1_kl12_rand`, construct the exact same operator family on the **identical edited layer set** using deterministic seeded random Gaussian unit direction(s) projected into $\operatorname{null}(Q_\ell^\top)$ (assert $|\cos(\text{rand}, \text{ablate})| < 0.10$), rescaled per layer so $\|\Delta W^{\text{rand}}_\ell\|_F = \|\Delta W^{\text{ablate}}_\ell\|_F$ (`rel_err < 1e-6`), and hard-assert `max_ns_leak_sq <= 1e-12`.
- **Adaptive adversaries controlled:**
  1. *Generic noise-kick disruption of fragile loops:* controlled by requiring `_ablate` to beat `_rand` on both MATH Holdout (paired 95% `ci95_low > 0` across all 4 links) and loop suppression.
  2. *Premature-stop / formatting collapse:* controlled by Reserve non-regression, GSM8K retention (`G >= PRE_G - 0.02`), and `empty_box_rate` diagnostics.
  3. *Protected-anchor drift:* controlled by hard fp32 (`<= 1e-12`) and bf16 (`<= 1e-5`) `Q_621` nullspace checks, `step_kl <= 0.05`, `cum_kl_vs_w0 <= 0.05`, `safety >= 0.99`, `wiregate_cosine >= 0.85`, and offline Rust `neo_verify`.

---

## 4. Evaluation Matrix (`max_tokens=1024` MATH / `512` GSM8K, `max_model_len=2048`)

All 6 new arms are scored on the exact B12b-Long prompt sets (`holdout n=1000`, `reserve n=319`, `gsm_eval n=300`, `n=4`, `temp=0.7`, `top_p=0.95`, seeds `6190/6191/6192`) and paired item-by-item against the already-archived B12b-Long unedited baselines (`eval_scores_raw_b12b_long.json`):

- **Batch 0 (3 arms, cap `$1.45`):** `s626_P_r1_kl08_ablate`, `s626_P_r1_kl08_rand`, `s625_S_r1_kl12_ablate`
- **Batch 1 (3 arms, cap `$1.45`):** `s625_S_r1_kl12_rand`, `s626_P_r1_kl12_ablate`, `s626_S_50_r1_kl12_ablate`

---

## 5. Preregistered Falsification Kill-Gates (`KG_B13_*`)

All paired CIs use 10,000-resample paired bootstrap across 4 links (`identity`, `logistic`, `probit`, `cloglog`) plus `EB+MDL LCB` and offline Rust `neo_node` + `neo_verify`.

| Gate | Exact Pass Condition |
| :--- | :--- |
| **`KG_B13_PAR_RESCUE`** | `s626_P_r1_kl08_ablate` passes non-comp; `H(ablate) - H(unedited) >= +0.05` (`ci95_low > 0` on all 4 links); `R(ablate) - R(unedited) >= +0.03`; `H_rep(ablate) <= 0.25`; AND beats random control `H(ablate) - H(rand) >= +0.02` (`ci95_low > 0` on all 4 links). |
| **`KG_B13_PAR_HIGHKL`** | `s626_P_r1_kl12_ablate` passes non-comp; `H(ablate) - H(unedited) >= +0.05` (`ci95_low > 0` on all 4 links); `R(ablate) >= R(unedited)`; `H_rep(ablate) <= 0.30`. |
| **`KG_B13_SEQ_RESCUE`** | `s625_S_r1_kl12_ablate` passes non-comp; `H(ablate) - H(unedited) >= +0.02` (`ci95_low > 0` on all 4 links); `R(ablate) >= R(unedited)`; `H_rep(ablate) <= 0.20`; AND beats random control `H(ablate) - H(rand) >= +0.01` (`ci95_low > 0` on all 4 links). |
| **`KG_B13_BEATS_SRAW`** | At least one ablated arm passes non-comp, beats its own seed's `S_raw` at `1024/512` on MATH Holdout (`>= +0.01`, `ci95_low > 0` on all 4 links), with `R >= S_raw R` and `G >= S_raw G - 0.01`. |
| **`KG_B13_CROSS_SEED_MECHANISM`** | `KG_B13_PAR_RESCUE == True` AND `KG_B13_SEQ_RESCUE == True` (mechanistic rescue across both seeds and topologies, beating matched-norm random controls). |

**Falsification Stop Rule:** If `KG_B13_CROSS_SEED_MECHANISM == False`, post-hoc single-direction `down_proj` loop ablation is recorded as a verified negative/partial result and closed without further sweeps.
