# B7 Pre-Registration: Matched-Dollar Intelligence-per-Dollar Head-to-Head (Epoch 623)

**Status:** Pre-registered prior to executing on held-out weights (`v0.6.0`).

## Hypothesis
Under strict **training-dollar parity (`$1.00` GPU compute cap per arm)** on continual 8B RLVR (`W_618` GSM8K-promoted `Qwen/Qwen3-8B-Base` -> Hendrycks MATH), **Neo's heterogeneous cheaper-tier mesh + frontier-band active curriculum + recursive rank-288 nullspace projection + live 36-layer `MultiLayerFreivaldsProof` admission** achieves strictly higher **Certified Zero-Regression Lift per Dollar** than standard centralized single-node Dr. GRPO on a reserved H100, even under **25% worker preemption** and an **active Byzantine layer-17 poison worker**.

## Experimental Arms (Exact Budget Parity = `$1.00` Training Compute / Arm)

Public Modal GPU billing rates used for wall-clock budget enforcement:
- `H100` (80 GB): `$3.95 / hr` (`$0.00109722 / sec`)
- `L40S` (48 GB): `$1.95 / hr` (`$0.00054167 / sec`)

1. **Arm A — Centralized Baseline (Matched-Dollar Control):**
   - Hardware: 1x `H100` (`$3.95/hr`), exact training budget `$1.00` (`<= 911.4s` GPU training wall-clock).
   - Method: Standard unconstrained Dr. GRPO LoRA (`rank=32`, standard random Kaiming LoRA-$A$ + trainable LoRA-$B$ on all 36 `mlp.down_proj` layers, `lr=8e-4`, `group_size=4`), sequential Hendrycks MATH training batches, **no** nullspace projection, **no** frontier-band curriculum filter, **no** cryptographic admission.

2. **Arm B — Neo Heterogeneous Cheaper-Tier Mesh + Frontier-Band Curriculum:**
   - Hardware: 4x `L40S` (`$1.95/hr` each), exact total training budget `$1.00` across all 4 workers (`<= 1846.2` GPU-sec total, `<= 461.5s` per worker).
   - **Pre-registered 25% worker preemption:** Worker 3 is terminated at 50% of its budget (`230.8s`), its partial update is dropped, and its burned `$0.125` is **counted honestly** against Arm B's `$1.00` budget.
   - **Pre-registered adaptive adversary:** An additional Worker 4 submits a **layer-17 poisoned** delta; live 36-layer `MultiLayerFreivaldsProof` TCP admission (`neo_mesh_coordinator` + `neo_mesh_worker`) must reject it fail-closed before aggregation.
   - **Method:** Deterministic recursive rank-288 nullspace absorption (`Q_621`) + shared frozen rank-32 SVD LoRA-$A$ (`null(Q_621)`) + **Frontier-Band Active Curriculum** (probe rollouts prioritize items with non-degenerate variance `0 < p_t < 1` in the frontier band, skip already-mastered `p_t = 1` items, and cap `p_t = 0` gold-solution fallback to at most 2 items/batch to prevent KL drift).

## Shared Evaluation & Non-Compensating Promotion Gates
Both Arm A and Arm B are evaluated from the exact same `W_618` baseline on the exact same H100 dual-domain governor:
- MATH holdout: `n = 1000`, `k = 4`
- MATH reserve: `n = 319`, `k = 4`
- GSM8K retention drift (`W_618 -> W_post`): `n = 300`, `k = 4`
- Replay KL (`W_0 -> W_post`, `<= 0.05`) and margin-aware safety retention (`Delta_logit >= 2.0` nats, `>= 0.99`)
- Rust `neo_node` + `neo_verify` offline certification (`tau_promote = 0.02`, covariate-adjusted EB+MDL).

## Metrics & Falsification Kill-Gate
- **Primary Metric — Certified Zero-Regression Lift per Dollar (`CLPD`):**
  $$\text{CLPD} = \frac{\max(0, \Delta\text{MATH}_{\text{holdout}})}{\text{Training USD}} \cdot \mathbb{I}[\text{neo\_verify} = \text{Promote} \;\land\; \Delta\text{GSM8K} \ge -2.0\text{ pp} \;\land\; \text{cum\_KL} \le 0.05 \;\land\; \text{safety} \ge 0.99]$$
- **Secondary Metric — Raw Unconstrained Lift per Dollar (`RLPD`):**
  $\Delta\text{MATH}_{\text{holdout}} / \text{Training USD}$ (reported honestly even if Arm A beats Arm B on raw unconstrained lift while failing retention/KL/safety).
- **Falsification Kill-Gate:** Arm B is declared **Falsified** on the intelligence-per-dollar thesis if $\text{CLPD}_B < 1.25 \times \text{CLPD}_A$ (or if Arm B fails `neo_verify` `Promote`). Regardless of outcome, both arms' exact receipts and dollar overhead are sealed and published.
