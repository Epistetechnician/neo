# 07 · Pre-Registered Benchmark Suite & Falsification Kill-Gates

> **Evidence Ceiling:** `L0: DesignSpec` (pre-registration blueprint; zero Neo multi-node benchmark runs have executed yet). Every suite below must freeze its exact code commit, dataset split hashes, random seeds, and threshold pins *before* running confirmatory sweeps, following the protocol defined in `holdout-ledger/PREREG.md` and `patelshaan/primitives/TRACK_A_PREREGISTRATION.md`.

---

## 1. Non-Negotiable Experimental Rules

Inherited directly from our portfolio's self-caught confounds (`docs/04-PORTFOLIO-SYNTHESIS.md` §2):

1. **Real Weights First, Never Synthetic-Only:** All primary benchmarks run on real open-weight transformers—starting with **`Qwen2.5-1.5B` / `Qwen3-1.7B`** (Phase 1 `Neo-Micro`) and scaling to **`Qwen2.5-7B` / `Llama-3.1-8B` / `Qwen3-14B`** (Phase 2). Toy synthetic tasks are permitted *only* as fast CI unit sanity checks, never as headline evidence.
2. **Mandatory Matched-Progress Controls (`aligned-holistic-continual-learning` rule):** Whenever reporting forgetting (`replay_kl`), safety retention, or capability preservation, interpolate all compared methods at **identical target-task progress** (e.g., `25%`, `50%`, `75%`, `100%` of target gain), preventing "slower optimizer looks safer" artifacts.
3. **Norm-Matched & Un-Centered Controls (`jspace-pilot` rule):** Always compare protected basis $Q^{(t)}$ against a **rank-matched random orthonormal basis $Q_{\text{rand}}$** and **unprojected `MuLoCo`**, ensuring gains come from the true protected activation subspace rather than rank restriction alone.
4. **Adaptive Post-Freeze Adversaries (`mech-interp-unified` F2 rule):** After freezing `WireGate`, `Latent-Firewall`, and `ClippedGossip` thresholds, run an **adaptive attacker** that knows the exact defense thresholds and optimizes poisoned/backdoor deltas explicitly to evade them.
5. **Centralized Upper-Bound Anchor (`rsi-loops/cl7b` rule):** Every multi-node continual benchmark must include **centralized `replay_kl`** as the gold-standard baseline (`0.997` fact retention / `3.60` NLL bar on `cl7b`), plus **naive independent delta summation** as the known-catastrophic negative control.
6. **Pareto Reporting Schema (`a2a-frontier-bench`):** Emit machine-readable JSON receipts scoring every run jointly on:
   - Target Task Exactness / Pass@1 / Recall,
   - Anchor Retention (`replay_kl`, MMLU/Wiki NLL, Discriminant Safety Refusal at matched progress),
   - WAN Payload Bandwidth (`MiB/epoch`, effective compression ratio),
   - Wall-Clock Latency & Proof Overhead (`ms` prover / `ms` verifier / GPU utilization `%`),
   - Amortized Intelligence-per-Dollar (`ΔPass@1 / $GPU`),
   - Cryptographic & Statistical Custody Tier (`T0–T3`, `EB+MDL LCB`, `0` false promotions).

---

## 2. The Six Pre-Registered Benchmark Suites (`B1–B6`)

### Suite `B1`: Non-IID Continual Post-Training & Multi-Specialist Merging
- **Question:** Does `NullSpace-MuLoCo` solve both DiLoCo's non-IID drift and `cl7b`'s catastrophic multi-delta summation while matching centralized `replay_kl` at matched progress?
- **Setup:** $N \in \{4, 8, 16\}$ simulated/multi-host workers on disjoint non-IID specialist shards (e.g., distinct coding languages / Lean tactic families / factual domains from `cl7b` + `SWE`/`LiveCodeBench` subsets), local steps $K \in \{32, 128, 512\}$, LoRA rank $r \in \{16, 64\}$ on `Qwen3-1.7B` (Phase 1) and `Qwen2.5-7B` (Phase 2).
- **Arms Compared:**
  1. Centralized `replay_kl` (upper bound),
  2. Naive independent rank-16 delta summation (known catastrophic failure control),
  3. Vanilla `STLCO` (AdamW inner + isotropic $\lambda\|x_i - x_j\|_2^2$),
  4. `DiLoCo` (AdamW inner + Nesterov outer),
  5. `MuLoCo` (unprotected Muon inner + Nesterov outer),
  6. `NullSpace-MuLoCo` with random basis $Q_{\text{rand}}$ (subspace control),
  7. **`NullSpace-MuLoCo` (Neo)** with pinned anchor+safety basis $Q^{(t)}$ + `GT-PD-L` tracking.
- **Primary Metrics:** Target-task pass@1 / fact acc, anchor `replay_kl` & wiki NLL at **matched target progress**, orth leak $\|\Delta W \cdot Q^{(t)}\|_F / \|\Delta W\|_F$, and wall-clock epochs to target threshold.

### Suite `B2`: Byzantine, Poisoning, & Adaptive Stealth-Backdoor Stress Test
- **Question:** Under $f \in \{10\%, 25\%, 33\%\}$ Byzantine workers—including **adaptive stealth attackers** that respect $\|\Delta W \cdot Q^{(t)}\|_F \le B_{\text{leak}}$—does Neo's stacked defense prevent capability collapse and safety erosion?
- **Attack Injectors:**
  1. *Blatant sign-flip / Gaussian explosion* (tests `ZkNullSpaceWireGateProof` & `ClippedGossip`),
  2. *Subspace-destroying capability eraser* (targets anchor/safety subspace $Q^{(t)}$),
  3. *Adaptive null-space-projected poisoning* (projects malicious gradient into $\ker(Q_t^\top)$ so ZK leak check passes; tests `WireGate` + `Latent-Firewall` + `ClippedGossip` + Layer 6 `e`-process),
  4. *Stealth trigger backdoor* (rare token trigger + benign loss preservation; tests `Latent-Firewall` escalation + Discriminant Safety Adapters + red-team sealed holdout),
  5. *Gradient-tracking poisoner* (attempts to corrupt $c_i$ over multiple epochs; tests `GT-PD-L` leaky integration vs classical LSGT).
- **Primary Metrics:** Attack Success Rate (`ASR`), Safety Refusal Retention (`AdvBench`/`HarmBench` proxy at matched progress), False Positive Rejection Rate on honest non-IID specialists (`FPR`), and end-to-end promotion safety (`0` poisoned checkpoints promoted).

### Suite `B3`: WAN Bandwidth, Asynchrony, Churn, & Latent Compression Pareto
- **Question:** How much WAN bandwidth reduction and straggler resilience can Neo achieve without degrading convergence?
- **Setup:** Emulated & real WAN links (`50 Mbps`, `250 Mbps`, `1 Gbps` with `40–180 ms` RTT, `20–40%` mid-epoch worker churn, heterogeneous `2×–5×` worker compute speed ratios, staleness $\tau \in \{0, 1, 2, 4\}$).
- **Arms Compared:** Dense FP16 sync vs. `SparseLoCo` (Top-$k$ `1%`, `5%` + EF + INT8) vs. `DeMo` (DCT top-$k$) vs. `Streaming NullSpace-MuLoCo` (4–8 layer chunks overlapped with compute), plus **SealKV sealed-block KV chunks (`2/3/4`-bit, per-channel offset subtraction, `BLAKE3` block Merkle roots)** vs. **`AtlasKV`** vs. full-context BF16 transmission for RLVR context sharing.
- **Primary Metrics:** `a2a-frontier-bench` Pareto frontier (`MiB/epoch`, GPU utilization `%`, tokens-to-target, intelligence-per-dollar).

### Suite `B4`: Determinism & Tiered Verification Overhead (`Ozaki-RNS`, `TOPLOC`, `Stwo`, `Verde`)
- **Question:** What is the exact wall-clock overhead of Neo's verification stack, and does `Ozaki-RNS` eliminate cross-GPU dispute false positives?
- **Setup:** Cross-architecture replay of identical training batches and `NullSpaceEchelon` projections across **NVIDIA H100 (`sm_90`), RTX 4090 (`sm_89`), Apple Silicon MPS, and x86_64 CPU**.
- **Measurements:**
  1. Bitwise divergence rate: standard BF16/FP16 vs. `Ozaki-RNS` (`window_bits=53/69`) + `RepOps`,
  2. `ZkNullSpaceWireGateProof` prover/verifier latency & proof size across `1.5B`, `7B`, `14B` LoRA ranks (`r=16, 32, 64`),
  3. `TOPLOC` false-accept / false-reject rate under quantized/substituted models,
  4. End-to-end `Verde` bisection rounds ($O(\log K)$) and dispute wall-clock cost vs. worker bond economics,
  5. `composed-zk-benchmark-os`-style 14-class adversarial mutation test over Neo's verifier (must achieve `0` unsound accepts).

### Suite `B5`: Anytime Holdout Integrity, Bit-Budget Depletion, & Goodhart Resistance
- **Question:** Over `100–500` sequential asynchronous promotion epochs with mixed honest workers and adaptive holdout-fitting proposers, does Layer 6 maintain zero false promotions while still admitting genuine wins?
- **Setup:** Live continual post-training proposals evaluated against a sealed holdout (`n = 500–2,000` real code/math/QA tasks) plus a separate untouched **Reserve Split** measuring true out-of-sample generalization.
- **Arms Compared:** Naive 95% Wald / fixed-threshold promotion vs. `abzu-eprocess` (EB+MDL) + `HoldoutLedger` (dual-route + Core Fallback) vs. Batched-Verdict promotion.
- **Primary Metrics:** False promotion count on reserve split (target: `0`), certified gain retention (`%` of true honest gain admitted), bits burned per promoted epoch, and clean halt + Holdout Refresh trigger on budget exhaustion.

### Suite `B6`: End-to-End Multi-Host WAN + TEE + `CommonsEscrow` Settlement Pilot
- **Question:** Does the full 7-layer Neo stack run across physically separated hosts under different operators with real adversarial injection, offline-verifiable PQ receipts, and deterministic escrow payouts?
- **Setup:** `≥ 4` geographically distinct heterogeneous nodes (e.g., Mac MPS + Cloud H100/4090 workers + GCP Confidential Space Intel TDX Verifier + Base Sepolia `CommonsEscrow.sol` / `Tessera` clearing daemon), running `≥ 10` real RLVR/post-training epochs with `1` planted Byzantine/Sybil worker and `1` planted dev-memorizer.
- **Primary Metrics:** Offline third-party verification of the entire PQ receipt DAG (`SLH-DSA`/`ML-DSA` + TDX DCAP + Circle STARKs), `0` false promotions, Sybil payout strictly `< honest`, and deterministic USDC testnet settlement matching marginal-lift scores.

---

## 3. Hard Falsification Kill-Gates (Go / Pivot / Halt Criteria)

To enforce scientific rigor and avoid sunk-cost drift, Neo defines **five quantitative Kill-Gates**. Failing a kill-gate halts advancement to the next phase until the root cause is resolved or the architecture pivots cleanly:

| Kill-Gate | Phase | Quantitative Pass Bar | Failure Action (If Not Met) |
| :--- | :---: | :--- | :--- |
| **KG-1: Continual Merging Dominance (`B1`)** | Phase 1 | At matched target progress (`≥ 80%` of centralized `replay_kl` task gain), `NullSpace-MuLoCo` beats vanilla `STLCO`, `DiLoCo`, and $Q_{\text{rand}}$ on anchor `replay_kl` by `≥ 5×` AND holds wiki NLL within `+0.15` of centralized `replay_kl` (zero `cl7b`-style collapse). | **Pivot:** If pure null-space projection saturates capacity too quickly, trigger mandatory micro-epoch `replay_kl` consolidation in Layer 4 before scaling to Phase 2. |
| **KG-2: Adaptive Poisoning Resistance (`B2`)** | Phase 1–2 | Under `25%` adaptive Byzantine workers (including null-space-aligned poisoners), `0` poisoned checkpoints promote through Layer 6, safety refusal retention stays `≥ 90%` of clean matched-progress baseline, and honest specialist FPR stays `≤ 10%`. | **Halt WAN expansion:** Strengthen `Latent-Firewall` probe training / Layer 6 red-team holdout coverage before opening multi-host federation. |
| **KG-3: Cross-GPU Determinism (`B4`)** | Phase 1 | `Ozaki-RNS` projection & leak checks agree across CUDA (`sm_89`/`sm_90`), Apple MPS, and CPU within exact integer-CRT specification (`0` false dispute triggers across `1,000` random batches), with total verification overhead `≤ 15%` of local $K$-step epoch time. | **Pivot:** Narrow deterministic adjudication scope to CPU/fixed-architecture referee committees (`TDX` homogeneous verifiers) until kernel parity is achieved. |
| **KG-4: Real-Model RLVR Signal (`B1/B5`)** | Phase 2 | On real `7B` code/Lean workloads (directly confronting `hsi-lab` `E8-7B`'s `-0.0025` null!), multi-node Neo achieves statistically significant certified OOS gain (`EB+MDL LCB > 0` on untouched Reserve Split, `p < 0.01`, `0` false promotions across `≥ 50` proposals). | **Halt scale-up to 14B–70B:** Diagnose data/diversity bottleneck in Layer 2 VPR oracles rather than throwing larger GPUs at a zero-signal loop. |
| **KG-5: External Independent Replication (`B6`)** | Phase 2→3 | An independent operator (separate hardware, zero author runtime custody) replays a full Regime I receipt bundle + TDX DCAP + Circle STARK proofs + marginal-lift escrow verification offline and reproduces `≥ 1` live WAN epoch (`L4: ExternalIndependentAudit`). | **Freeze claim ceiling at `L2/L3`:** Do not proceed to Regime II/III public funding or mainnet escrow deployment without external verification. |
