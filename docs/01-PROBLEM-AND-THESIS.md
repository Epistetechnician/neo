# 01 · Problem Statement, Structural Bottlenecks, and Neo's Thesis

> **Evidence Ceiling:** `L0: DesignSpec`. Problem analysis draws on published literature (`ExternalPublished`) and empirical measurements from sibling repositories (`LocalDevelopmentUnreviewed` / `MachineAttestedReproduction`), explicitly tagged where cited.

---

## 1. Why "Decentralized AI" Has Not Happened Yet

Public discourse around decentralized AI oscillates between two extremes:
- **Crypto-optimism** that treats recursive SNARKs, tokenized GPU markets, or speculative latent/KV-cache sharing as drop-in replacements for hyperscaler clusters.
- **Systems cynicism** that treats NVLink/InfiniBand all-reduce physics as a permanent mathematical proof that frontier intelligence must remain centralized forever.

Both extremes miss the real engineering structure. Truly decentralized, sovereign AI is blocked by **six coupled structural bottlenecks**—and solving only one or two of them fails because the remaining bottlenecks collapse the entire system.

### The Six Structural Bottlenecks

| # | Bottleneck | Why Naive Fixes Fail |
| :--- | :--- | :--- |
| **B1. WAN Communication & Non-IID Drift** | Standard synchronous DDP/FSDP requires `~100–800 Gbps` all-reduce per step. Over `100 Mbps–10 Gbps` WAN with heterogeneous GPUs and non-IID local shards, infrequent averaging (`FedAvg` / vanilla `DiLoCo`) suffers **client drift**, directional misalignment as worker count $N$ scales, and catastrophic interference when independent specialist deltas are merged. (Empirically confirmed in our `rsi-loops/cl7b` benchmark: summing independent rank-16 task deltas on `Qwen3-1.7B` blows wiki NLL up to `15.96` fp / `17.74` 4-bit, while $1/K$ averaging erases learned facts to chance.) | Isotropic consensus regularization ($\frac{\lambda}{2}\|x_i - x_j\|_2^2$, as in generic STLCO) creates a **rigid plasticity–stability trade-off**: large $\lambda$ kills specialist learning; small $\lambda$ allows destructive forgetting and model divergence. |
| **B2. Verification Asymmetry (Proving Training vs. Inference)** | Proving full forward+backward passes of a `7B–70B` transformer inside a general-purpose zkVM has $10^5\times\text{–}10^7\times$ proving overhead—economically and physically dead on arrival. Conversely, running unverified WAN workers invites free-riding (submitting random/stale/zero deltas) and stealth poisoning/backdoors. | Most systems collapse all verification into a single question ("did they run the exact backprop?"), ignoring the **4-way decomposition** into (i) execution validity, (ii) update safety/orthogonality invariants, (iii) marginal contribution usefulness, and (iv) statistical promotion & settlement. |
| **B3. Floating-Point Non-Determinism Across Heterogeneous GPUs** | Even honest peers running identical weights and batches on H100 vs. RTX 4090 vs. Apple Silicon produce different bit patterns due to non-associative FP16/BF16/FP8 tensor-core reductions. Without deterministic algebra, optimistic dispute protocols (bisection / refereed delegation) cannot distinguish a dishonest worker from hardware rounding noise. | Tolerance-based fuzzy matching ($\|\Delta_1 - \Delta_2\| < \epsilon$) leaves wide attack surfaces where stealth backdoors hide inside the floating-point tolerance band. |
| **B4. Adaptive Overfitting, Reward Hacking, & Goodhart's Law** | Open-participation post-training and RLVR loops evaluate hundreds or thousands of candidate deltas against benchmark suites. Without strict holdout accounting, iterative proposers implicitly overfit the evaluator—producing illusory gains that collapse out-of-sample (demonstrated in `holdout-ledger`: standard 95% Wald bounds are wrong in **100%** of attacked runs; and in `playbox` F3 pilot 2: an injected dev memorizer scored `+0.866` dev gain while collapsing holdout bpb to `2.203–2.434` vs `1.195` gate). | Periodic human review does not scale to autonomous multi-agent improvement; naive fixed-threshold validation leaks bits on every accept/reject verdict. |
| **B5. Data Provenance, Sybil Cabals, & Incentive Misalignment** | Compute markets without verifiable marginal-value attribution degenerate into Proof-of-Work waste (burning FLOPs on synthetic junk or recycled public datasets) or validator cartels (colluding validators upvoting each other's subnets/deltas regardless of out-of-sample generalization). | Purely subjective validator consensus (e.g., stake-weighted opinion without sealed objective anchoring) incentivizes political equilibrium over true capability lift; naive uniform payouts reward lazy stragglers equally with high-signal contributors. |
| **B6. Cryptographic Fragility, Privacy Leakage, & Custody Centralization** | Classical ECDSA/pairing SNARKs face Harvest-Now-Decrypt-Later (HNDL) and cryptographically relevant quantum computer (CRQC) exposure (our `ECDSA.fail` / `arXiv:2609.09582` work reduced reversible `secp256k1` point-addition $Q\times T$ cost by `-86.1%`), single-vendor TEEs suffer microarchitectural breaks and VM snapshot rollback, and raw gradient/KV exchange leaks proprietary user data. | Bolt-on encryption or single-operator coordinators recreate centralized choke points—defeating censorship resistance and sovereignty. |

---

## 2. The Core Insight: Why the Pieces Now Fit Together

Between 2024 and 2026, five parallel breakthroughs—both in open literature and inside our own repositories—unlocked a **realistic, mathematically grounded architecture** that resolves B1–B6 simultaneously without relying on sci-fi assumptions:

1. **Spectral/Orthogonalized Inner Optimization Fixes WAN Consensus (`MuLoCo` + `NullSpaceEchelon`):**
   - **MuLoCo** (`arXiv:2505.23725`) reported that replacing AdamW with **Muon** (Newton-Schulz orthogonalized matrix steps) as the inner optimizer in DiLoCo prevents multi-worker degradation as worker count grows, because orthogonalized steps yield directionally aligned pseudogradients across non-IID shards.
   - Our **`NullSpaceEchelon`** (`echelon_nullspace`, Lean 4–proved *Null-Space Polar Invariance Theorem*) upgrades Muon into a **Subspace-Protected Bi-Orthogonal Polar Optimizer**: right-projecting momentum into $\ker(Q^\top)$ *before* polar orthogonalization guarantees $\Delta W \cdot Q = 0$ to machine precision (`4.04e-7` leak, `7.46e-9` KL drift on a `1.48B` causal LM in `abzu`) while keeping exact unit spectral norm (`||X||_2 = 1.0`, zero $\sqrt{2}$ overshoot) on the active learning subspace.
   - **Synthesis (`NullSpace-MuLoCo`):** Putting `NullSpaceEchelon` inside a `Streaming` / `SparseLoCo` / `GT-PD-L` asynchronous consensus loop replaces blunt isotropic L2 regularization ($\lambda\|x_i - x_j\|_2^2$) with **exact geometric interference immunity**.

2. **Proof-Carrying Update Invariants + Refereed Determinism Bypass Full-Backprop ZKML (`abzu-stwo` + `WireGate` + `Ozaki-RNS` + `Verde`/`TOPLOC`):**
   - Instead of proving every backward matmul in a zkVM, Neo decomposes verification across **three cheap, composable layers**:
     - **Every delta (mandatory, ~150 ms prover / <0.5 ms verifier):** A folded 100-bit hash-based post-quantum Circle STARK (**`ZkNullSpaceWireGateProof`**, `~24.8 KiB` in `abzu-stwo`) attests that submitted delta $\Delta W$ satisfies $\|\Delta W \cdot Q\|_F^2 \le B_{\text{leak}}$ AND bounded 256-byte cross-family representation drift (`WireGate`, `45/45` 100% drift recall in `wiregate`).
     - **Every RLVR rollout (cheap, ~ms):** Locality-sensitive activation fingerprints (**`TOPLOC`**) + deterministic sandboxed execution oracles (**`VPR` / `RFC-003` CoW + Barrier Certificates**, **Lean Proof Desk**).
     - **Optimistic dispute on high-stakes steps:** Bitwise-reproducible matrix multiplication (**`Ozaki-RNS`** in `echelon_nullspace` / **`RepOps`**) enables **Verde-style refereed checkpoint bisection** + **Intel TDX DCAP** attestation (`veriloop`, `tessera`) so any disputed training segment is adjudicated in $O(\log T)$ steps without proving every step upfront.

3. **Two-Regime Latent & Compressed Communication (`SparseLoCo` / `DeMo` + `WireGate` + `AtlasKV` + `Swarm Compiler`):**
   - Raw KV caches do *not* replace pre-training gradients and obey rate-distortion bounds (`abzu` `RFC-004`).
   - Instead, Neo uses **bandwidth-matched planes**:
     - **Weight-update plane:** Top-$k$ error-feedback (`SparseLoCo`) or DCT momentum (`DeMo`) + streaming parameter chunks (`Streaming DiLoCo`) achieve `100×–1,000×` bandwidth reduction.
     - **Semantic monitor & telemetry plane:** `256 B` (`64` float32) Procrustes-aligned `WireGate` latent vectors + `64 B` int8 `Playbox` concept wires + `Latent-Firewall` two-tier cascade (`100%` TPR / `0%` FPR).
     - **Cross-family knowledge transfer plane:** Signed Parametric `AtlasKV` (`184×` token compression, `85.0%` out-of-sample exact recall in `playbox`, mandatory `blake3(X)` `RFC-004` back-pointers) and `Swarm Compiler` (50 cross-family concepts compiled into MLP weights under cumulative QR null-space protection with `1,053×` lower replay KL).

4. **Bit-Priced Anytime-Valid Promotion Closes the Goodhart Loop (`abzu-eprocess` + `veriloop` + `holdout-ledger`):**
   - No matter how persuasive a worker's proof of execution is, a checkpoint **only promotes** when it clears an **anytime-valid Empirical-Bernstein + prefix-free Elias-MDL `e`-process** over a **hash-chained, bit-priced sealed holdout ledger** (`0/59,200` violations in `holdout-ledger`, `0/250` false admits vs `219/250` for naive Wald in `veriloop`).

5. **Post-Quantum Custody & Marginal-Lift Settlement (`abzu-mesh` + `tessera` + `CommonsEscrow` + `HyperAI`):**
   - Transport runs over authenticated `iroh` QUIC with hybrid `X25519MLKEM768` + `SLH-DSA-SHA2-128f` / `Ed25519+ML-DSA-65` dual signatures (`abzu-mesh`, `playbox`, `tessera`) and monotonic PQAI upgrade tiers (`Classical → LatticePq → HashPqai → InfoTheoreticOtp`).
   - Settlement pays contributors proportionally to **verified marginal held-out lift** (never raw FLOPs or raw gradient norms) through `CommonsEscrow.sol` (already live-receipted on Base Sepolia in `abzu`) and buyer-controlled `HyperAI` outcome markets, with optional `Tessera` IT-OTP dark clearing for proprietary institutional pools.

---

## 3. Why Start With Continual Post-Training & RLVR (Regime I), Not Frontier Pre-Training?

A disciplined strategy attacks the highest-leverage regime first:

1. **Compute-to-Communication Ratio:** Post-training (RLVR / Dr. GRPO / DAPO / SFT distillation / continual LoRA specialization) spends most wall-clock time on **rollout generation, sandboxed verification (compilers, unit tests, Lean kernels), and low-rank adapter updates**—not dense 100B-parameter all-reduce. It is *naturally* embarrassingly parallel and WAN-friendly (demonstrated at 32B scale by Prime Intellect's `INTELLECT-2` and `INTELLECT-3`).
2. **Verifiable Ground-Truth Oracles:** Code execution (`SWE-bench`, `VPR` barrier certificates), formal math (`Lean 4` proof desk), and deterministic tasks give **objective, machine-checkable rewards**—eliminating subjective human-preference labeling cartels.
3. **Direct Fit With Existing Tested Primitives:** Every cryptographic and continual-learning primitive in our portfolio (`NullSpaceEchelon`, `ZkNullSpaceWireGateProof`, `WireGate`, `AtlasKV`, `abzu-eprocess`, `Veriloop`, `CommonsEscrow`) is already tested in the `0.5B–8B` post-training regime.
4. **Clean Upward Path to Regimes II & III:** Once Regime I validates multi-host WAN Byzantine resilience, non-destructive continual merging, and anti-Goodhart settlement, Regime II extends the exact same consensus/verification envelope to full-rank streaming parameter subsets (`Streaming NullSpace-MuLoCo` + `DeMo` + `Verde` bisection) at `14B–70B`, and Regime III scales horizontally across modular MoE specialist islands.

---

## 4. Explicit Non-Goals & Anti-Claims

To prevent scope drift and over-claiming, Neo explicitly commits to these boundaries:

- **NOT** claiming that Abzu or Neo can pre-train a 1T-parameter frontier dense model over consumer residential internet today.
- **NOT** claiming that full backpropagation ZKML is practical for 7B+ transformers; Neo attests *update invariants* (`ZkNullSpaceWireGateProof`) and adjudicates full-step disputes optimistically via deterministic `Ozaki-RNS`/`RepOps` + `Verde` bisection.
- **NOT** treating KV-cache or latent-vector exchange as a replacement for weight optimization; latent channels are bounded-rate semantic telemetry, routing, and distillation accelerators with mandatory `RFC-004` provenance back-pointers.
- **NOT** claiming cryptographic execution proofs substitute for data quality, objective alignment, or governance. A perfectly proved update trained on poisoned or degenerate data is still rejected by WireGate, `abzu-eprocess`, and matched-progress safety gates.
- **NOT** claiming open-web corpus curation or subjective human alignment is solved by math alone; Regime I relies on verifiable execution/proof domains and curated private/commons shards, expanding cautiously as attribution tools mature.
- **NOT** building a new standalone L1 blockchain, custom consensus token, or a 6th duplicate custody/receipt library. Neo settles on existing EVM/Rollup/HyperAI rails and reuses a consolidated Rust+Lean TCB.
