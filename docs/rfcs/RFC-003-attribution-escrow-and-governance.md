# RFC-003 · Marginal Contribution Attribution, Escrow Settlement, & Governance

- **Status:** `Draft` (`L0: DesignSpec`)
- **Layers:** Layer 6 (Holdout Governance), Layer 7 (Incentives, Attribution & Confidential Settlement)
- **Canonical Upstream Seams:** `abzu/contracts/src/CommonsEscrow.sol`, `abzu` EIP-8288 Circle STARK verifier, `hyperAI` (`hyperai-market`, `HyperIntel`), `tessera` (`ClearingNodeDaemon`, `tessera-statebook`), `playbox` (novelty filter)

---

## 1. Abstract

Decentralized training networks collapse economically when rewards pay for **inputs** (claimed FLOPs, raw token counts, or subjective validator popularity) instead of **verified out-of-sample outputs**. This RFC specifies Neo's end-to-end economic loop: sealed-enclave marginal-lift attribution (`GraSS` + randomized leave-one-out), anti-Sybil `WireGate` novelty deduplication, stake/bond slashing parameters, dual-path settlement (`CommonsEscrow.sol` public EVM rails + `Tessera` IT-OTP confidential clearing), and public/private governance rules.

---

## 2. Value-Based Contribution Attribution (Inside Sealed Verifier Enclaves)

Attribution runs **only after** Layer 6 (`RFC-002`) certifies `PromotionDecision::PROMOTE` with positive certified holdout gain $\Delta G_t = \mathrm{LCB}_{\text{cert}}(W_{\text{cand}}^{(t+1)}) > 0$. If an epoch is rejected, epoch performance payout is **`0`** (preventing profitable spam of failed epochs).

### 2.1 Linearized Marginal Lift (`GraSS` / Holdout Gradient Inner Product)
Inside each bonded TDX Verifier enclave (so holdout gradients never leak to workers):
1. Compute the holdout loss gradient $g_{\text{eval}}^{(t)} = \nabla_W \mathcal{L}_{\text{holdout}}(W^{(t)})$ on the sealed holdout (billed as an aggregate epoch attribution query in `HoldoutLedger`, releasing **only quantized relative payout weights**—never raw gradients or per-sample scores).
2. For each admitted worker $i \in \mathcal{A}_t$ whose clipped delta $\widetilde{\Delta}_i^{(t)}$ entered the merge, compute:
   $$s_i^{(t)} = \max\!\left(0,\; \left\langle -g_{\text{eval}}^{(t)},\; \widetilde{\Delta}_i^{(t)} \right\rangle\right)$$
3. **High-Value Epoch Spot Audit (Leave-One-Out / Truncated Shapley):** On epochs whose reward pool $R_t$ exceeds `high_value_threshold` (or with random probability `p_loo = 0.1`), Verifiers additionally evaluate truncated leave-one-out perturbations $W_{\text{cand}} - w_i \widetilde{\Delta}_i$ on a disjoint attribution subset to detect second-order curvature gaming; if rank correlation between linearized $s_i$ and LOO drops below `0.7`, LOO weights override.

### 2.2 Anti-Sybil & Anti-Copy-Paste Novelty Deduplication
Even with Commit-Reveal (`RFC-001` §3.2), a Sybil operator could split one dataset or submit near-duplicate deltas under $m$ worker identities. Before normalizing payouts:
1. Build pairwise similarity matrix $S_{ij} = \cos(\widehat{\Delta}_i^{(t)}, \widehat{\Delta}_j^{(t)})$ combined with `WireGate` latent cosine $\cos(w_i^{(t)}, w_j^{(t)})$.
2. Define each worker's redundancy multiplicity:
   $$d_i^{(t)} = \sum_{j \in \mathcal{A}_t} \mathbf{1}\!\left[S_{ij} > \tau_{\text{dup}} \;\lor\; \cos(w_i, w_j) > \tau_{\text{wg\_dup}}\right] \ge 1$$
   *(Default Regime I calibration targets: $\tau_{\text{dup}} = 0.92$, $\tau_{\text{wg\_dup}} = 0.98$, refined empirically in Benchmark `B6`.)*
3. Discount redundant clones: $\tilde{s}_i^{(t)} = s_i^{(t)} / d_i^{(t)}$.
4. Normalize payout shares (quantized to fixed-point basis points `sum == 10_000` to minimize information leakage out of the sealed holdout):
   $$\text{bps}_i^{(t)} = \left\lfloor 10{,}000 \cdot \frac{\tilde{s}_i^{(t)}}{\sum_{j \in \mathcal{A}_t} \tilde{s}_j^{(t)}} \right\rfloor$$

**Economic Property (Target Lean 4 Theorem `Neo.AttributionSybil`):** Cloning an honest delta across $m$ identities yields identical aggregate weight $\sum_{c=1}^m \tilde{s}_c = m \cdot (s / m) = s$, while requiring $m \times B_W$ locked worker bonds and $m \times$ proof/gas costs—making Sybil cloning strictly negative expected value.

---

## 3. Bonds, Slashing, & Challenge-Window Economics

| Role | Minimum Bond | Earned Revenue | Provable Slashing Conditions | Slashing Split |
| :--- | :---: | :--- | :--- | :--- |
| **Worker (`W_i`)** | $B_W$ (e.g., `2×` max single-epoch payout) | `80%` of promoted epoch pool $R_t$ (scaled by $\text{bps}_i$) | Failed Tier C `Verde` bisection fraud proof; double-commit equivocation | `50%` Challenger, `50%` Commons Treasury |
| **Rollout / VPR Oracle (`O_j`)** | $B_O$ | `10%` of $R_t$ (proportional to verified trajectories used) | Forged sandbox/Lean receipt caught on deterministic re-execution | `50%` Challenger, `50%` Commons Treasury |
| **Verifier Committee (`V_k`)** | $B_V \ge 10\, B_W$ | `10%` of $R_t$ (split equally among honest quorum signers) | Conflicting PQ signatures on same `epoch_id` (equivocation); revoked/forged TDX DCAP quote; TPM counter regression | `50%` Whistleblower, `50%` burned / Commons Insurance |
| **Watchtower / Challenger (`C`)** | $B_C$ (per active dispute, $\ll 0.5 B_W$) | `50%` of slashed bond on valid fraud proof | Spurious challenge where worker's `Ozaki-RNS` step reproduces identically | `100%` to wrongly accused Worker |

**Anti-Griefing & Watchtower Profitability Invariant:**
$$C_{\text{bisect}}(\text{1 epoch}) \;\ll\; 0.5 \cdot B_W, \qquad B_C \;>\; 2 \cdot C_{\text{adjudicate}}$$
ensuring honest watchtowers profit strictly from catching cheats while malicious griefers lose money spamming false disputes.

---

## 4. Dual-Path Settlement Architecture

Neo supports **two interoperable settlement planes** sharing the exact same `PromotedCheckpointReceipt` schema:

### 4.1 Path A: Public Commons Settlement (`CommonsEscrow.sol` on EVM L2)
Directly builds on `abzu/contracts/src/CommonsEscrow.sol` (which already holds live Base Sepolia cross-objective settlement receipts) and EIP-8288 Circle STARK verification:
1. **Funding:** Model sponsors, DAOs, or `HyperAI` compute buyers fund an `ObjectiveEscrow` pool (denominated in USDC) specifying target benchmark contract, base model root, protected basis root $Q^{(0)}$, minimum `EB+MDL LCB` bar, and budget per certified gain unit.
2. **Provisional Settlement Posting:** Verifier quorum submits `PromotedCheckpointReceipt` (epoch root, lineage Merkle root, quantized `bps_i` payout Merkle root, PQ quorum signature bundle / Circle STARK aggregation proof) to `CommonsEscrow.sol`.
3. **Challenge Window ($W_{\text{chal}}$):** Escrow holds funds pending Tier C `Verde` bisection disputes or verifier equivocation proofs.
4. **Finalization & Claim:** Once $W_{\text{chal}}$ expires dispute-free, `CommonsEscrow.sol` finalizes `EpochAnchor(t+1)` on-chain and enables deterministic Merkle-proof USDC withdrawal by Workers, Oracles, and Verifiers.

### 4.2 Path B: Confidential Institutional Settlement (`Tessera` 3-Node IT-OTP Quorum)
For proprietary enterprise, medical, financial, or sovereign federations that cannot publish delta roots or contributor payout ratios on a public L2:
- Runs over **`Tessera`'s 3-node Byzantine `ClearingNodeDaemon` quorum** (`SelectiveItOtp` + `SLH-DSA-SHA2-128f` + TPM 2.0 NV monotonic rollback counters + `tessera-statebook` 8-vector non-compensating audit receipts).
- Only the final epoch lineage commitment hash is optionally anchored externally; contributor allocations settle privately via off-chain invoice/escrow rails under `T3: InfoTheoreticOtp` confidentiality.

### 4.3 `HyperAI` Buyer-Controlled Compute Integration
Following `hyperAI`'s strict ownership boundary:
- Compute market bids/quotes remain **strictly advisory** (`HyperAI` rule: asking prices or provider telemetry never prove entitlement).
- Settlement entitlement flows *exclusively* from a finalized `PromotedCheckpointReceipt` (fail-closed `UNRESOLVED` on replay divergence, `0` false settlements).

---

## 5. Governance, Holdout Rotation, & Public/Private Boundaries

### 5.1 Holdout Refresh Protocol (Preventing Eternal Holdout Exhaustion)
When `HoldoutLedger` flags `HALT_REFRESH_HOLDOUT` (bit budget exhausted):
1. Each independent Verifier Committee member contributes a fresh sealed evaluation shard committed via hash-commitment *before* reveal inside TDX enclaves.
2. Shards are deduplicated against all historical training/holdout hashes (`aligned-holistic-continual-learning` disjoint-cohort rule) and cross-calibrated on the current canonical checkpoint $W^{(t)}$ to establish the fresh baseline score.
3. A `2k > n` PQ-signed `HoldoutEpochRotation` receipt anchors the new sealed holdout Merkle root and resets the active bit counter while archiving the retired holdout ledger forever (never erased).

### 5.2 Emergency Security Escalation
- **Cryptographic Shock:** Any `1`-of-$N$ Verifier presenting a valid forge proof for an active signature/ZK scheme automatically forces `EpochAnchor.assumption_tier` upward (`T1 → T2 → T3`), failing closed on all downgraded traffic.
- **Safety Regression Circuit Breaker:** If an external red-team audit demonstrates a reproducible safety failure on promoted checkpoint $W^{(t)}$, governance may append the new failure's activation basis into $Q^{(t+1)}$ and roll back the canonical pointer to the last verified safe ancestor $W^{(t - \delta)}$ without erasing the immutable lineage audit log.

### 5.3 Public vs. Private Repository & Data Governance
- **Public (`neo`):** Open Apache-2.0 protocol specifications, RFCs, shared adapter traits, benchmark harnesses, deterministic verifier CLI (`neo-verify`), and aggregate evidence receipts.
- **Private / Custody-Bound:** Sealed holdout datasets, private training corpora, production enclave keys, TPM secrets, and proprietary institutional `Tessera` pad pools **NEVER** enter Git. Every external dataset or upstream adapter pinned in `neo` must carry an explicit commit hash, license record, and provenance digest.
