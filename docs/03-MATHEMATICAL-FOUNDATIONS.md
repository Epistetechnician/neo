# 03 · Mathematical Foundations

> **Evidence Ceiling:** `L0: DesignSpec`. Theorems already machine-checked in sibling repositories (`echelon_nullspace`, `tessera`, `veriloop`, `holdout-ledger`, `abzu-stwo`) are tagged with their exact source and Lean 4 / Kani status; novel compositional bounds for `NullSpace-MuLoCo` are explicitly labeled as **Design Hypotheses / Target Theorems** to be formalized and empirically stress-tested in Phases 1–2.

---

## 1. From Generic STLCO to `NullSpace-MuLoCo`

### 1.1 Limitations of Generic Isotropic STLCO

The classical Spatio-Temporal Low-Communication Consensus Optimization (STLCO) formulation over a graph $G = (V, E)$ minimizes:

$$\min_{\{x_i\}_{i=1}^N} \; \frac{1}{N}\sum_{i=1}^N f_i(x_i) \;+\; \frac{\lambda}{2}\sum_{(i,j)\in E} w_{ij}\|x_i - x_j\|_2^2$$

where each node $i$ runs $K$ local SGD/AdamW steps on private/non-IID objective $f_i$, exchanges compressed deltas $\mathcal{C}(\Delta_i)$, and applies soft consensus pulling toward neighbors with optional gradient tracking $c_i$.

In transformer continual post-training and multi-specialist federation, isotropic L2 consensus has **three mathematical failure modes**:
1. **Directional Misalignment Under Scale ($N \uparrow$):** AdamW inner steps warp gradient directions by per-coordinate second moments; when $N$ heterogeneous workers run $K \gg 1$ local steps, the resulting pseudogradients $\Delta_i = W^{(t)} - W_i^{(t,K)}$ have low cosine alignment across workers (`MuLoCo`, arXiv:2505.23725).
2. **Plasticity–Stability Coupling:** Isotropic pulling $\lambda\|x_i - x_j\|_2^2$ penalizes movement equally along **protected directions** (already-learned skills, safety refusals, anchor capabilities) and **unused orthogonal directions** (where new specialist knowledge should live).
3. **Destructive Superposition of Independent Deltas:** As measured in `rsi-loops/cl7b` on `Qwen3-1.7B`, naive summation of independent rank-16 task adapters collapses language modeling (`15.96` fp / `17.74` 4-bit wiki NLL), while uniform $1/K$ averaging washes out task accuracy toward chance.

---

### 1.2 Protected-Subspace Bi-Orthogonal Polar Optimization (`NullSpaceEchelon`)

For any matrix parameter $W \in \mathbb{R}^{m \times n}$ (e.g., attention/MLP projection or LoRA factor), let $Q \in \mathbb{R}^{n \times k_{\text{rep}}}$ be a pinned orthonormal basis ($Q^\top Q = I_{k_{\text{rep}}}$) spanning the protected input-activation subspace (extracted from anchor replay batches, prior promoted epochs via cumulative QR as in `swarm-compiler`, and safety refusal discriminants as in `temporal-grid-safety`).

Let $P_\perp = I_n - Q Q^\top$ be the orthogonal projector onto $\ker(Q^\top)$.

**Pre-Polar Right Projection:** Given local momentum $M \in \mathbb{R}^{m \times n}$, `NullSpaceEchelon` (`patelshaan/echelon_nullspace/optimizer.py`) projects *before* polar orthogonalization:

$$M_\perp = M P_\perp = M - (M Q) Q^\top$$

**Theorem 1 (Null-Space Polar Invariance — Lean 4 Proved in `echelon_nullspace`):**
*Let $p(X) = \sum_{j=0}^{d} a_j (X X^\top)^j X$ be any odd matrix polynomial (including every quintic Newton-Schulz Muon iterate $X_{s+1} = a X_s + (b A_s + c A_s^2) X_s$ with $A_s = X_s X_s^\top$). If $M_\perp Q = 0$, then for all iterations $T \ge 1$:*

$$\mathrm{NS}_T(M_\perp)\, Q = 0$$

*Proof sketch:* By induction: if $X_s Q = 0$, then $(X_s X_s^\top)^j X_s Q = (X_s X_s^\top)^j (X_s Q) = 0$, so every linear combination preserves $\ker(Q^\top)$ identically. Unlike post-hoc projection $\mathrm{pol}(M) P_\perp$—which collapses singular values and destroys unit spectral norm—pre-polar projection preserves **both** exact orthogonality ($X_\perp Q = 0$ to `~1e-7` fp32 / `~1e-15` fp64) **and** exact unit spectral norm on $\ker(Q^\top)$. $\square$

**Bi-Orthogonal Head–Tail Spectral Bound (`BiOrthEchelon`):**
To reduce $O(T m n \min(m,n))$ full Newton-Schulz cost on large layers, `BiOrthEchelon` tracks an orthonormal column basis $U \in \mathbb{R}^{m \times r}$ ($r \ll m$), decomposes $M_\perp = U H + R$ ($H = U^\top M_\perp$, $R = M_\perp - U H$), polarizes the small head $H \mapsto P_H \in \mathbb{R}^{r \times n}$ ($P_H P_H^\top = I_r$), and projects the residual right-orthogonal to $P_H$ at zero extra factorization cost:

$$R_{\text{bi}} = R - (R P_H^\top) P_H, \qquad X_{\text{bi}} = U P_H + \frac{R_{\text{bi}}}{\hat{\sigma}_{\text{safe}}}$$

Because $U^\top R_{\text{bi}} = 0$ (column orthogonality) AND $R_{\text{bi}} P_H^\top = 0$ (row orthogonality), the head and tail are mutually bi-orthogonal:

$$\|X_{\text{bi}}\|_2 = \max\!\left(\|U P_H\|_2,\; \frac{\|R_{\text{bi}}\|_2}{\hat{\sigma}_{\text{safe}}}\right) \le 1.0$$

with zero $\sqrt{2}$ overshoot before cubic polish, and because $P_H$ lives in the row space of $M_\perp \subseteq \ker(Q^\top)$ and $R \in \ker(Q^\top)$, we retain $X_{\text{bi}} Q = 0$ identically.

---

### 1.3 The `NullSpace-MuLoCo` Consensus Algorithm

Combining `NullSpaceEchelon` (inner loop), `SparseLoCo` / `DeMo` (compression + error feedback), `LSGT` / `GT-PD-L` (non-IID gradient tracking + Byzantine robustness), and `Streaming DiLoCo` (layer chunking) gives Neo's unified consensus update for epoch $t \to t+1$:

#### Inner Loop (Worker $i$, $s = 0, \dots, K-1$)
Initialize $W_i^{(t,0)} = W^{(t)}$ (or staleness-tagged $W^{(t-\tau)}$ with $\tau \le \tau_{\max}$). Maintain local momentum $M_i$ and optional gradient-tracking drift compensator $c_i^{(t)} \in \ker(Q_t^\top)$:

$$g_i^{(t,s)} = \nabla f_i\!\left(W_i^{(t,s)}; \xi_i^{(t,s)}\right)$$
$$M_i^{(t,s+1)} = \beta_{\text{in}} M_i^{(t,s)} + \left(g_i^{(t,s)} - c_i^{(t)}\right) P_\perp^{(t)}$$
$$W_i^{(t,s+1)} = W_i^{(t,s)} - \eta_{\text{in}}\,\mathrm{BiOrthPolar}\!\left(M_i^{(t,s+1)}\right)$$

where $P_\perp^{(t)} = I - Q^{(t)}{Q^{(t)}}^\top$. By Theorem 1, the entire $K$-step local pseudogradient $\Delta_i^{(t)} = W^{(t)} - W_i^{(t,K)}$ automatically satisfies:

$$\Delta_i^{(t)}\, Q^{(t)} = 0 \quad \text{(up to floating-point / Ozaki-RNS precision)}$$

#### Compression With Error Feedback (`SparseLoCo` / `DeMo`)
Each worker maintains a local error-feedback accumulator $e_i^{(t)} \in \ker(Q_t^\top)$ (re-projected whenever $Q^{(t)}$ grows via cumulative QR):

$$u_i^{(t)} = \Delta_i^{(t)} + e_i^{(t)}, \qquad \widehat{\Delta}_i^{(t)} = \mathcal{C}_k\!\left(u_i^{(t)}\right) P_\perp^{(t)}, \qquad e_i^{(t+1)} = \left(u_i^{(t)} - \widehat{\Delta}_i^{(t)}\right) P_\perp^{(t)}$$

where $\mathcal{C}_k$ is either Top-$k$ sparsification + INT8/FP8 quantization (`SparseLoCo`), rank-$r$ SVD/LoRA projection, or DCT top-$k$ frequency extraction (`DeMo`).

**Property 1 (Null-Space Preservation Under Compression):** Explicitly applying $P_\perp^{(t)}$ after $\mathcal{C}_k$ guarantees that quantization/sparsification noise never leaks into the protected subspace $Q^{(t)}$; the worker's `ZkNullSpaceWireGateProof` is generated directly over the wire-transmitted $\widehat{\Delta}_i^{(t)}$.

#### Pre-Admission Cryptographic & Latent Gate (Aggregator)
A submitted envelope $E_i^{(t)} = (\widehat{\Delta}_i^{(t)}, w_i^{(t)}, \pi_i^{(t)}, \sigma_i^{(t)})$ enters the admitted set $\mathcal{A}_t$ **iff**:
1. PQ signature $\sigma_i^{(t)}$ and Biscuit capability grant verify under pinned membership.
2. Folded Circle STARK $\pi_i^{(t)}$ (`ZkNullSpaceWireGateProof`) verifies:
   $$\|\widehat{\Delta}_i^{(t)}\, Q^{(t)}\|_F^2 \le B_{\text{leak}} \quad \land \quad \|w_i^{(t)} - \bar{w}_{\text{ref}}\|_2^2 \le B_{\text{wire}}$$
3. `WireGate` frozen-reference cosine similarity $\cos(w_i^{(t)}, w_{\text{clean}}) \ge \tau_{\text{wg}}$ and `Latent-Firewall` probe/escalation returns `ALLOW`.

#### Byzantine-Resilient Outer Consensus (`ClippedGossip` / `GT-PD-L` + Outer Nesterov/Muon)
Let $\gamma(\tau_i) = (1 + \tau_i)^{-\alpha}$ ($\alpha \in [0.5, 1.0]$) be the staleness decay weight for worker $i$ with base-epoch lag $\tau_i$, and let $m_t = \mathrm{CoordMedian}\!\left(\{\widehat{\Delta}_i^{(t)}\}_{i \in \mathcal{A}_t}\right)$ (or trust-weighted geometric median). Define clipped contributions:

$$\widetilde{\Delta}_i^{(t)} = m_t + \mathrm{Clip}_{\rho_t}\!\left(\widehat{\Delta}_i^{(t)} - m_t\right), \qquad \mathrm{Clip}_{\rho}(v) = v \cdot \min\!\left(1,\, \frac{\rho}{\|v\|_F}\right)$$

Form the staleness- and trust-weighted consensus pseudogradient:

$$\bar{\Delta}^{(t)} = \frac{\sum_{i \in \mathcal{A}_t} \gamma(\tau_i)\,\theta_i^{(t)}\,\widetilde{\Delta}_i^{(t)}}{\sum_{i \in \mathcal{A}_t} \gamma(\tau_i)\,\theta_i^{(t)}}$$

and compute the candidate checkpoint via outer Nesterov momentum (or outer Muon):

$$v^{(t+1)} = \mu_{\text{out}} v^{(t)} + \bar{\Delta}^{(t)}, \qquad W_{\text{cand}}^{(t+1)} = W^{(t)} - \eta_{\text{out}}\left(\mu_{\text{out}} v^{(t+1)} + \bar{\Delta}^{(t)}\right)$$

**Theorem 2 (Convexity of Null-Space Feasibility — Target Lean 4 Lemma):**
*Since every admitted delta satisfies $\|\widehat{\Delta}_i^{(t)} Q^{(t)}\|_F \le \sqrt{B_{\text{leak}}}$, and any convex combination of clipped updates preserves the sub-additive Frobenius bound via Minkowski's inequality (provided $m_t$ is projected onto $\ker(Q_t^\top)$), the merged candidate satisfies:*

$$\left\|(W_{\text{cand}}^{(t+1)} - W^{(t)})\, Q^{(t)}\right\|_F \le \eta_{\text{out}} \frac{\sqrt{B_{\text{leak}}}}{1 - \mu_{\text{out}}}$$

*(And equals $0$ to machine precision when $v^{(0)} Q^{(t)} = 0$ and each admitted delta has exact null-space projection.)*

#### Gradient Tracking Update (Optional Non-IID Variance Reduction)
For persistent peers participating across consecutive epochs, leaky gradient tracking (`GT-PD-L` / `LSGT` style with leak parameter $\nu \in (0, 1]$) updates:

$$c_i^{(t+1)} = (1 - \nu) c_i^{(t)} + \nu\left(\bar{\Delta}^{(t)} - \widehat{\Delta}_i^{(t)}\right) P_\perp^{(t+1)}$$

preventing stationary bias under arbitrary non-IID data heterogeneity $\zeta^2 = \frac{1}{N}\sum_i \|\nabla f_i(W) - \nabla f(W)\|_F^2 > 0$.

#### Cumulative Protected Basis Growth (`Swarm Compiler` / Continual Consolidation)
When $W_{\text{cand}}^{(t+1)}$ clears Layer 6 promotion, new anchor activations $H_{\text{new}}$ from the promoted task are appended to the protected subspace via rank-budgeted QR / SVD compression:

$$Q^{(t+1)} = \mathrm{QR\_Trunc}_{k_{\max}}\!\left(\left[Q^{(t)},\; H_{\text{new}}\right]\right)$$

**Design Hypothesis H1 (Capacity Budget):** Because $\dim(\ker({Q^{(t)}}^\top)) = d_{\text{in}} - k_t$, Neo must monitor effective remaining null-space capacity $1 - k_t / d_{\text{in}}$. When $k_t / d_{\text{in}}$ exceeds a threshold (e.g., `0.35`), Neo triggers a **Slow-Loop Consolidation Epoch** (on-policy `replay_kl` distillation into refreshed full-rank weights, resetting $k_t$ to the minimal core safety + anchor basis), preventing subspace exhaustion.

---

## 2. Deterministic Exact Linear Algebra (`Ozaki-RNS` & `RepOps`)

Cross-GPU floating-point non-associativity breaks optimistic bisection and null-space invariants. Neo adopts the **Combinatorial Ozaki II Residue Number System (RNS)** engine already implemented in `patelshaan/echelon_nullspace/ozaki_rns.py` (`arXiv:2609.37693` / `arXiv:2504.08009`):

- Represent mantissa-scaled operands $A, B$ modulo $Q$ pairwise-coprime small moduli $\{p_1, \dots, p_Q\}$ ($p_j \le 239$, exact `int32` accumulation on Ada/Hopper `sm_89`/`sm_90`, or E4M3/E2M1 Toom on Blackwell `sm_100+` with exact integer sums in $[-2^{24}, 2^{24}]$).
- Compute $C_j = (A \bmod p_j)(B \bmod p_j) \bmod p_j$ independently per modulus, then reconstruct exact integer sums via Chinese Remainder Theorem (CRT) into a widened dynamic-range window:
  - `window_bits = 53` (IEEE-754 FP64 exactness) for standard deterministic GEMMs,
  - `window_bits = 69` (`53 + 16`) for null-space projections $M Q$, Gram bases $H^\top H$, leak checks $\|\Delta W \cdot Q\|_F$, and AtlasKV covariances $K^\top K, K^\top V$.
- **Result:** Bit-for-bit identical projection and dispute checkpoints across NVIDIA H100, RTX 4090, Blackwell B200, Apple Silicon MPS, and CPU referees.

---

## 3. Cross-Family Semantic Wire & Folded Post-Quantum Circle STARKs

### 3.1 `WireGate` Cross-Family Procrustes Alignment
Given a frozen reference model $f_{\text{ref}}$ and a worker model $f_{\text{work}}$ (possibly from a *different* model family—e.g. `Qwen2.5` vs `Llama-3.1` vs `OLMo-2`), solve the orthogonal Procrustes problem once on a small public anchor probe set $A_{\text{cal}}$:

$$R_{\text{cross}} = \arg\min_{R^\top R = I} \|H_{\text{work}}(A_{\text{cal}}) R - H_{\text{ref}}(A_{\text{cal}})\|_F$$

followed by projection to $d_w = 64$ dimensions (`256 B` float32). During training, every batch hidden representation $h_i$ maps to $w_i = h_i R_{\text{cross}} \in \mathbb{R}^{64}$. Clean-only calibration sets threshold $\tau_{\text{wg}}$ from the clean distribution of $\cos(w_i, w_{\text{ref}})$ (`wiregate`: `45/45` 100% drift recall, 0 false negatives across three cross-family pairs).

### 3.2 `ZkNullSpaceWireGateProof` Over `M31` / `QM31` Circle STARKs
Rather than proving full backpropagation, `abzu-stwo::zk_nullspace` quantizes the submitted delta $\widehat{\Delta}_i$, protected basis $Q^{(t)}$, and `WireGate` projection into the Mersenne-31 field $\mathbb{F}_{2^{31}-1}$ (`M31`) and generates a folded **Circle STARK + BaseFold PCS + Thaler Sumcheck** proof ($\ge 100$-bit post-quantum hash-only soundness, zero elliptic curves, zero pairings) attesting:
1. $\mathrm{Commit}(\widehat{\Delta}_i) = h_{\Delta}$ (BLAKE3 / Poseidon-free hash binding to the transmitted delta bytes),
2. $\|\widehat{\Delta}_i Q^{(t)}\|_F^2 \le B_{\text{leak}}$ (null-space orthogonality invariant),
3. $w_i = \mathrm{Proj}_{R_{\text{cross}}}(h_i)$ and $\|w_i - w_{\text{ref}}\|_2^2 \le B_{\text{wire}}$ (semantic drift invariant).

Verified performance in `abzu` (`abzu_zk_nullspace_wiregate_receipt.json`, `LocalDevelopmentUnreviewed`): **`100–149 ms` prover**, **`0.45–0.48 ms` folded verifier**, **`~24.8 KiB` proof size** across `0.5B–8B` LoRA tiers.

---

## 4. Anytime-Valid Promotion & Bit-Priced Holdout Certification

To prevent Goodhart overfitting across unbounded asynchronous epochs, Layer 6 composes two Lean 4–verified statistical mechanisms (`holdout-ledger`, `veriloop`, `tessera-governor`, `abzu-eprocess`):

### 4.1 Predictable Empirical-Bernstein + Elias-MDL `e`-Process
Let $Z_j = \ell(W^{(t)}, x_j) - \ell(W_{\text{cand}}, x_j) \in [-1, 1]$ be the paired per-example gain on sealed holdout sample $x_j$ ($j = 1, \dots, n$). For a candidate hypothesis with prefix-free description length $L(h)$ bits (Kraft inequality: $\sum_h 2^{-L(h)} \le 1$, billed via deflate-compressed Elias-gamma coding of the submitted delta/patch receipt) and null mean $\mu_0$:

$$E_n(\mu_0) = \prod_{j=1}^n \exp\!\left(\lambda_j (Z_j - \mu_0) - \psi_E(\lambda_j)\,(Z_j - \hat{\mu}_{j-1})^2\right)$$

where $\lambda_j$ is predictable from $Z_1, \dots, Z_{j-1}$ and $\psi_E(\lambda) = -\log(1 - \lambda) - \lambda$ is the Howard–Ramdas Empirical-Bernstein CGF bound. By **Ville's Inequality** (formalized in `veriloop/lean/Veriloop/EProcess.lean`):

$$\mathbb{P}_{\mu \le \mu_0}\!\left(\exists\, t \ge 1,\; \exists\, h : \; E_n^{(t)}(h; \mu_0) \ge \frac{2^{L(h)}}{\alpha}\right) \le \alpha$$

Inverting $E_n(\mu_0) < 2^{L(h)}/\alpha$ yields an **anytime-valid Lower Confidence Bound** $\mathrm{LCB}_{\text{EB-MDL}}(W_{\text{cand}})$ that remains valid under arbitrary adaptive stopping, peeking, and repeated proposals.

### 4.2 Dual-Route Holdout Ledger & Core Fallback (`holdout-ledger`)
Simultaneously, the hash-chained `HoldoutLedger` bills every released verdict bit $B_{\text{info}}$ (e.g., `1` bit per accept/reject or $\log_2(M+1)$ bits per batched $M$-candidate selection) and certifies the generalization gap via the tighter of the **Information Route** and **MDL Route**:

$$\epsilon_{\text{cert}} = \min\!\left(\sqrt{\frac{B_{\text{info}} \ln 2 + \ln(2/\alpha)}{2n}},\; \sqrt{\frac{L(h)\ln 2 + \ln(2/\alpha)}{2n}}\right)$$

with a **Core Fallback** that strips incompressible high-entropy patches (e.g., holdout memorizers) so an attacker cannot poison the compressible core certificate. Promotion requires:

$$\mathrm{LCB}_{\text{cert}}(W_{\text{cand}}) > \tau_{\text{promote}} \quad \land \quad \text{ReplayKL}(W_{\text{cand}}) \le \epsilon_{\text{KL}} \quad \land \quad \text{SafetyRetention}(W_{\text{cand}}) \ge \tau_{\text{safe}}$$

---

## 5. Incentive Compatibility & Marginal-Lift Attribution

Let $\mathcal{A}_t$ be the set of workers whose deltas entered a promoted epoch $W^{(t+1)}$, with verified aggregate holdout gain $\Delta G_t = \mathrm{LCB}_{\text{cert}}(W^{(t+1)}) > 0$ and epoch reward pool $R_t$.

Naive FLOP-proportional or norm-proportional rewards are strictly non-incentive-compatible (rewarding noise, duplicated public datasets, or Sybil splitting). Instead, Neo allocates $R_t$ by **Novelty-Filtered Marginal Holdout Contribution**:

1. **First-Order Marginal Lift (`GraSS` / Linearized Holdout Inner Product):**
   Inside the sealed verifier enclave, compute the holdout gradient $g_{\text{eval}}^{(t)} = \nabla_W \mathcal{L}_{\text{holdout}}(W^{(t)})$ once per promoted epoch (never released outside the enclave!). Each admitted worker's linearized marginal score is:
   $$s_i^{(t)} = \max\!\left(0,\; \left\langle -g_{\text{eval}}^{(t)},\; \widehat{\Delta}_i^{(t)} \right\rangle\right)$$
   *(Cross-checked on high-value epochs via randomized leave-one-out / truncated Shapley rollouts over $S \subset \mathcal{A}_t$.)*
2. **Anti-Sybil / Duplicate Penalty (`WireGate` + Cosine Redundancy):**
   Inspired by `playbox`'s swarm novelty filter (`55.7%` recall vs `44.5%`, $p = 2\times 10^{-9}$ vs plain sum), discount redundant copies:
   $$\tilde{s}_i^{(t)} = \frac{s_i^{(t)}}{\sum_{j \in \mathcal{A}_t} \mathbf{1}\!\left[\cos(\widehat{\Delta}_i^{(t)}, \widehat{\Delta}_j^{(t)}) > \tau_{\text{dup}}\right]}$$
   Splitting one dataset across $m$ Sybil identities splits their payout by $1/m$ while multiplying their participation bond by $m$—making Sybil splitting strictly negative-EV.
3. **Payout & Slashing Equilibrium:**
   Worker $i$ receives $P_i^{(t)} = R_t \cdot \frac{\tilde{s}_i^{(t)}}{\sum_j \tilde{s}_j^{(t)}}$ after the challenge window closes with zero successful `Verde` bisection fraud proofs. If a referee demonstrates fraud (mismatch against deterministic `Ozaki-RNS`/`RepOps` trace or forged receipt), worker bond $B_W$ is slashed: $50\%$ to the challenger (covering verification cost $C_{\text{bisect}} \ll 0.5 B_W$) and $50\%$ burned/recycled into the commons escrow.
