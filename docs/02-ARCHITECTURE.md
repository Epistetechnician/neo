# 02 · End-to-End System Architecture

> **Evidence Ceiling:** `L0: DesignSpec`. Sibling crate/module names indicate intended reuse and adapter targets; exact wire and state-machine contracts are specified in [`rfcs/RFC-001`](rfcs/RFC-001-neo-stlco-protocol.md), [`rfcs/RFC-002`](rfcs/RFC-002-verification-and-determinism-stack.md), and [`rfcs/RFC-003`](rfcs/RFC-003-attribution-escrow-and-governance.md).

---

## 1. Architectural Principles

1. **Four-Plane Separation:** Neo strictly separates the **Optimization Plane** (untrusted heterogeneous GPU workers), the **Verification Plane** (deterministic checkers, ZK verifiers, TEEs, referees), the **Promotion Plane** (sealed-holdout statistical governor), and the **Settlement Plane** (lineage registry, bonds, escrow payouts). No single role may self-certify or unilaterally promote state.
2. **Untrusted Proposer Doctrine:** Inherited from `veriloop` and `formasec`—every worker, trajectory generator, and aggregator proposal is treated as **potentially Byzantine** until it clears cryptographic admission and statistical promotion.
3. **Fail-Closed Monotonicity:** Every security floor—PQAI assumption tier (`Classical → LatticePq → HashPqai → InfoTheoreticOtp`), protected capability basis $Q_t$ (cumulative QR), holdout bit-budget ledger, and checkpoint epoch counter—moves monotonically and fails closed on missing evidence, replay divergence, or timeout.
4. **Adapter-First TCB Consolidation:** Neo does *not* fork `abzu`, `tessera`, `veriloop`, or `playbox`. All interactions cross **five minimal Rust/Python protocol traits**: `TransportMesh`, `UpdateProverVerifier`, `DeterminismBackend`, `PromotionGovernor`, and `SettlementAdapter`.

---

## 2. Node Roles & Trust Boundaries

Neo is a permissionless or semi-permissionless federation of five composable node roles (a single physical organization may run multiple roles, but protocol rules enforce cryptographic separation and non-self-adjudication):

| Role | Hardware Profile | Trust Assumption | Responsibilities |
| :--- | :--- | :--- | :--- |
| **Worker Node (`W_i`)** | Heterogeneous GPUs (`RTX 4090`, `A100`, `H100`, `B200`, Apple Silicon MPS) over `100 Mbps–10 Gbps` WAN | **Untrusted** (up to $f < n/3$ Byzantine or lazy) | Runs $K$ local `NullSpace-MuLoCo` steps on local/VPR/RLVR data; emits compressed $\Delta W_i$, error-feedback residual commit, `256 B` `WireGate` vector, `TOPLOC` rollout digests, and `ZkNullSpaceWireGateProof`. |
| **Rollout / Oracle Node (`O_j`)** | CPU/GPU sandboxed runners (`bwrap` / `Seatbelt` / `Landlock` / `libkrun` microVM) | **Sandboxed & Verifiable** | Executes deterministic VPR trajectories (code tests, Barrier Certificates, Lean 4 kernel checks, CPU-ARC symbolic runs), emitting signed `VprTrajectoryReceipt` shards (`playbox` / `abzu` RFC-003). |
| **Aggregator / Gossip Peer (`A_m`)** | Medium CPU/bandwidth node (no frontier GPU required) | **Byzantine-Tolerant** (replicated across mesh quorum) | Verifies `ZkNullSpaceWireGateProof` (`<0.5 ms`) and `WireGate`/`Latent-Firewall` admission *before* aggregation; runs `ClippedGossip` / `GT-PD-L` robust merging with gradient tracking $c_i$ and staleness decay; publishes `CandidateEpochDelta`. |
| **Verifier / Referee Committee (`V_k`)** | Independent CPU/GPU + optional Intel TDX / AMD SEV-SNP TEE + Lean 4 verifier | **Bonded Quorum** ($2k > n$ PQAI signatures + economic stake) | Runs sealed-holdout `abzu-eprocess` / `HoldoutLedger` evaluation, executes `Verde`-style bisection on challenged training segments using `Ozaki-RNS`/`RepOps`, verifies `TDX` DCAP quotes, and co-signs `PromotedCheckpointReceipt`. |
| **Settlement & Lineage Anchor (`S`)** | EVM L2 (`Base` / Rollup) `CommonsEscrow.sol` + optional `Tessera` 3-node confidential clearing quorum + `HyperAI` market | **Deterministic Consensus** | Anchors Merkle lineage roots, holds evaluator/worker bonds, enforces challenge windows, computes marginal-lift payouts, slashes provable fraud, and distributes USDC / commons credits. |

---

## 3. End-to-End Lifecycle of One Consensus Epoch ($t \to t+1$)

```mermaid
sequenceDiagram
    autonumber
    participant S as Settlement & Lineage Anchor
    participant W as Worker Nodes (W_1..W_N)
    participant O as VPR / Lean Oracle Sandboxes
    participant A as Gossip / Aggregator Mesh (abzu-mesh)
    participant V as Bonded Verifier Quorum (TDX + e-Process)

    S-->>W: Publish Epoch t Anchor (W_t root, Protected Basis Q_t, WireGate R_cross, Challenge Seed)
    par Heterogeneous Local Optimization (K steps)
        W->>O: Submit RLVR rollouts / proof tactics / code patches
        O-->>W: Signed VprTrajectoryReceipt + TOPLOC digest + verified rewards
        W->>W: K steps of NullSpace-MuLoCo (Bi-Orthogonal Polar in ker(Q_t^T))
        W->>W: Compress delta (SparseLoCo Top-k + EF / DeMo) + compute 256B WireGate w_i
        W->>W: Prove ZkNullSpaceWireGateProof (~25 KiB Circle STARK, ~150 ms)
    end
    W->>A: Gossip NeoDeltaEnvelope over iroh QUIC (X25519MLKEM768 + SLH-DSA)
    A->>A: Pre-Admission Gate: Verify PQ sig + Circle STARK (<0.5 ms) + WireGate / Latent-Firewall
    Note over A: Poisoned / non-orthogonal / forged deltas dropped BEFORE touching state
    A->>A: Robust Merge (ClippedGossip / GT-PD-L + gradient tracking c_i + staleness decay)
    A->>V: Submit CandidateCheckpoint (W_cand, included worker Merkle root, delta receipts)
    V->>V: Sealed-Holdout Eval + Matched-Progress & Discriminant Safety Check
    V->>V: Anytime EB+MDL e-Process + HoldoutLedger bit-billing (0 false-promotion budget)
    alt e-Process LCB > promotion_threshold AND Safety & Retention Gates Pass
        V->>S: Submit 2-of-3 / Quorum PQ-Signed PromotedCheckpointReceipt + Marginal Lift Vector
        Note over S: Challenge Window opens (Verde bisection via Ozaki-RNS / RepOps if disputed)
        S-->>S: Challenge Window closes -> Finalize Epoch t+1, update Q_{t+1}, pay CommonsEscrow
    else Holdout Gate Rejects OR Dispute Proves Fraud
        V->>S: Emit Rejection / Slashing Receipt (bits still billed to HoldoutLedger!)
        S-->>W: Roll back / slash offending bond; retain Epoch t baseline
    end
```

---

## 4. Layer-by-Layer System Design

### Layer 1 · Sovereign Transport, Identity & Sandbox TCB
- **Transport:** Built on `abzu-mesh` + `playbox-net` (`iroh` QUIC NAT-traversed P2P, hybrid `X25519MLKEM768` key exchange, `Ed25519 + ML-DSA-65 + SLH-DSA-SHA2-128f` tri-signing per `tessera-tcb` assumption ladder).
- **Hot-Path Telemetry Frames:** `48 B` `AbzuHotFrame` for liveness, heartbeat, quorum votes, and gossip metadata; `256 B` `WireGate` semantic vectors; chunked streaming blobs (`Shardcast`-style content-addressed Blake3 chunks) for compressed deltas and AtlasKV shards.
- **Capability Grants & Sandboxing:** Guest workers and oracle runners execute strictly under attenuated **Biscuit + Datalog** capability tokens (`playbox`), OS/microVM isolation (`Seatbelt`, `bwrap`, `Landlock`, `libkrun`), and zero-egress allowlists (`BOX-7` / `arc_membrane`).

### Layer 2 · Heterogeneous Worker Optimization Plane
- **Protected-Subspace Inner Optimizer (`NullSpace-MuLoCo`):**
  - Workers pull canonical checkpoint $W^{(t)}$ and pinned orthonormal protected basis $Q^{(t)} \in \mathbb{R}^{d_{\text{in}} \times k_{\text{rep}}}$ (covering prior capabilities, replay activations, and safety refusal directions).
  - For $K$ local steps (e.g., $K \in [32, 512]$ tuned to node throughput and WAN RTT), each worker updates its local copy $W_i^{(t,s)}$ using **`NullSpaceEchelon`** (`echelon_nullspace`): right-project momentum $M_\perp = M(I - Q^{(t)}{Q^{(t)}}^\top)$, apply Bi-Orthogonal Polar orthogonalization (exact $\|X\|_2 \le 1.0$), and optionally mix gradient tracking $c_i^{(t)}$ to counter non-IID drift.
  - Exactness-critical projections ($M Q$, $Q^\top Q$, and leak checks $\|\Delta W \cdot Q\|_F$) run via **`Ozaki-RNS`** (`echelon_nullspace/ozaki_rns.py`) so GPU hardware heterogeneity does not corrupt null-space orthogonality or dispute reproducibility.
- **Verifiable Local Objectives:**
  - **RLVR / Agentic Execution:** Dr. GRPO / DAPO over `VPR` barrier-certified trajectories (`abzu` RFC-003) or Lean 4 proof-desk tasks (`halo-post-training`), served by **SealKV-vLLM** (`arXiv:2612.02036`, calibration-free 3–4 bit default / 2-bit high-throughput sealed-block KV compression) so long-context `7B–14B` rollouts achieve `~2.8–3.4×` higher throughput without stale offline calibration across continual weight epochs.
  - **Fast-to-Slow Distillation:** `CPU-ARC` symbolic fast loops (`arc_membrane`, `swarm-compiler`) compiled periodically into slow adapter weights under `replay_kl` + null-space protection.
  - **Continual Safety Retention:** Frozen **Discriminant Safety Adapters** (`temporal-grid-safety`) anchored as mandatory protected vectors inside $Q^{(t)}$.

### Layer 3 · Communication & Latent Compression Plane
Three strictly typed channels prevent conflating gradients with latent telemetry:
1. **Weight-Delta Channel (`DeltaBlob`):**
   - *Regime I (LoRA / Adapter):* Rank-$r$ factors $(A_i, B_i)$ quantized to INT8/FP8 + Top-$k$ sparse residual with local **Error Feedback** (`SparseLoCo`). Typical payload: `1–16 MiB` per epoch for `7B` LoRA (`100×–500×` smaller than full dense sync).
   - *Regime II (Full-Rank Streaming):* Parameter-subset streaming (`Streaming DiLoCo`, syncing $1/P$ of layers per micro-round overlapped with compute) + `DeMo` DCT momentum compression.
2. **Semantic Monitor Channel (`WireGatePacket`, `256 B`):**
   - Training-batch hidden states projected via pinned cross-family Procrustes rotation $R_{\text{cross}}$ into $\mathbb{R}^{64}$ (`256 B` float32, or `64 B` int8 for `Playbox` concept wires).
   - Inspected by **`WireGate`** (frozen-reference cosine drift) and **`Latent-Firewall`** (local 64-D MLP probe + external guardrail escalation for ambiguous cases).
3. **Knowledge & Context Transfer Channel (`AtlasKVShard` & Sealed-Block KV Chunks):**
   - Signed Parametric `AtlasKV` shards (`184×` token compression) carrying mandatory **`RFC-004` `blake3(X)` lossless DAG back-pointers** so any peer can audit or decompress exact source context on dispute, alongside calibration-free **SealKV sealed-block KV chunks** (`2–4` bit, per-channel offset subtracted, immutable `BLAKE3` block digests) for exact-prefix incremental KV sharing.

### Layer 4 · Byzantine-Resilient Asynchronous Consensus Plane
- **Staleness-Aware Asynchronous Ingestion:** Workers operate at heterogeneous speeds (no global straggler barrier). Updates computed from base epoch $t - \tau$ ($\tau \le \tau_{\max}$) receive staleness decay $\gamma(\tau)$ and gradient-tracking correction $c_i$.
- **Pre-Aggregation Filtering:** Before any arithmetic merge occurs, aggregators drop any packet failing: (1) PQ signature / Biscuit grant, (2) `ZkNullSpaceWireGateProof` verification, (3) `WireGate` / `Latent-Firewall` anomaly gate, or (4) norm/rank bounds.
- **Robust Merging (`ClippedGossip` + `GT-PD-L`):**
  - Accepted deltas $\{\Delta_i\}_{i \in \mathcal{A}_t}$ are merged using coordinate/spectral **norm clipping** around the robust median / trust-weighted center plus **probabilistic peer mixing** (`GT-PD-L` leaky integration) so even $f < n/3$ adaptive Byzantine workers who stay *just inside* the ZK leak bound cannot hijack the outer Nesterov/Muon consensus step.
- **Anti-Catastrophic-Summation Rule:** Learned directly from `rsi-loops/cl7b` (where naive rank-16 task delta summation wrecked wiki NLL to `15.96`): Neo **never** naively sums unorthogonalized specialist deltas. Consensus merges either (a) operate inside a mutually orthogonalized null-space basis $Q^{(t)}$, or (b) run a short on-policy `replay_kl` / `Swarm Compiler` consolidation micro-pass before submission to the Promotion Plane.

### Layer 5 · Tiered Verification & Determinism Plane
Full specification in [`RFC-002`](rfcs/RFC-002-verification-and-determinism-stack.md). Summarized by cost tier:
- **Tier A (Always-On, Sub-ms / Low-ms):** `Ozaki-RNS` / `RepOps` deterministic reductions on exactness-critical ops; `TOPLOC` locality-sensitive activation hashes on RLVR rollouts; `VPR` sandbox/Lean receipt checks.
- **Tier B (Always-On Per Delta, ~150 ms prover / ~0.5 ms verifier):** Folded 100-bit hash-based Circle STARK (`ZkNullSpaceWireGateProof`, `~24.8 KiB` in `abzu-stwo`) proving $\|\Delta W \cdot Q^{(t)}\|_F^2 \le B_{\text{leak}}$ and bounded `WireGate` projection drift; optional `Maverick` $O(k(m+n))$ masked matvec checks for delegated inference spillover (`arc_membrane`).
- **Tier C (Optimistic Dispute / High-Stakes Audits):** `Verde`-style interactive bisection over deterministic step checkpoints (`O(log K)` steps), narrowing any challenged worker's training transcript to a single verifiable operator/layer; plus hardware **Intel TDX v4/v5 DCAP** + PCK X.509 / PCS CRL offline verification (`veriloop`, `tessera`) for bonded verifier nodes running sealed holdouts.
- **Tier D (Formal TCB Assurance):** Lean 4 kernel-checked invariants (`0 sorry`) + Kani CBMC bounded proofs over the minimal Rust custody, admission, e-process, and basis-invariance core.

### Layer 6 · Anytime-Valid Promotion & Goodhart Defense Plane
- **Sealed Holdout Custody:** Evaluation shards live inside hardware-attested verifier enclaves (or split-custody TDX quorums) with zero network egress during evaluation; workers never observe holdout prompts or per-item scores.
- **Bit-Priced Holdout Ledger (`holdout-ledger` + `veriloop`):** Every promotion verdict (even a 1-bit accept/reject!) bills information bits to a hash-chained ledger and computes the tighter of the **Information Route** and **Prefix-Free Elias-MDL Route** (with core fallback stripping incompressible memorizer patches).
- **Anytime Empirical-Bernstein `e`-Process (`abzu-eprocess` / `tessera-governor`):** Continuous monitoring across unbounded sequential epochs with provable Ville-inequality Type-I error control ($\alpha$-safe at arbitrary stopping times).
- **Mandatory Multi-Axis Gate (Non-Compensating):** A candidate promotes *only if ALL pass* (borrowing `tessera-statebook`'s non-compensating vector discipline):
  1. Primary capability LCB $> \tau_{\text{promote}}$ (certified after MDL/information bit billing),
  2. **Matched-Progress Control** confirms retention/safety is not merely a side effect of slower learning (`aligned-holistic-continual-learning` rule),
  3. Protected replay KL $\le \epsilon_{\text{KL}}$ and Discriminant Safety Refusal retention $\ge \tau_{\text{safe}}$ (`temporal-grid-safety`),
  4. Mechanism-change / representation-relativity sanity check (`theseus-lab` / `WireGate` drift bound).

### Layer 7 · Incentives, Attribution & Confidential Settlement Plane
Full specification in [`RFC-003`](rfcs/RFC-003-attribution-escrow-and-governance.md).
- **Value-Based Attribution (Not FLOP-Count):** Contributor rewards for a promoted epoch $t+1$ are allocated via **leave-one-out / Shapley-approximated marginal held-out lift** (using fast first-order `GraSS` / linearized delta projection + `WireGate` novelty deduplication so copy-pasted deltas earn zero).
- **Stake, Bonds & Slashing:** Workers post small anti-Sybil participation bonds; Verifiers post larger adjudication bonds. Invalid ZK proofs are rejected free at Layer 4; verified execution fraud via Tier C bisection or verifier equivocation triggers deterministic slashing in `CommonsEscrow.sol`.
- **Dual-Path Settlement:**
  - *Public Commons Pool:* `CommonsEscrow.sol` (Base / EVM L2) + EIP-8288 Circle STARK verifier anchors lineage Merkle roots and streams USDC payouts.
  - *Private / Institutional Pool:* `Tessera` 3-node Byzantine `ClearingNodeDaemon` quorum using `SelectiveItOtp` + `SLH-DSA-SHA2-128f` + TPM 2.0 NV rollback floor for confidential contribution accounting and dark settlement, interoperable with `HyperAI` buyer-controlled compute markets.

---

## 5. Shared-TCB Consolidation Boundary (Anti-Fragmentation Plan)

Our portfolio critique (`patelshaan/research-index/CRITIQUE.md` §3.2) identified five duplicated implementations of hash-chained ledgers, receipts, and capability checks across sibling repos. Neo enforces a hard consolidation boundary:

| Core Primitive | Canonical Upstream Source | Neo Adapter Trait | Never Re-Implement |
| :--- | :--- | :--- | :--- |
| PQ Crypto Ladder, Tri-Signing, Pad Ledger | `tessera-tcb` | `CustodyProvider` | Custom Ed25519/ML-DSA/SLH-DSA wrappers |
| Anytime EB+MDL `e`-Process & Holdout Ledger | `abzu-eprocess` + `veriloop-holdout` + `holdout-ledger` | `PromotionGovernor` | Ad-hoc Wald/t-test validation scripts |
| P2P Transport, Biscuit Grants, Sandboxing | `abzu-mesh` + `playbox-net` + `formasec` kernel | `MeshTransport` & `SandboxRunner` | Custom TCP sockets or ad-hoc Docker flags |
| Folded Circle STARK Update Proofs | `abzu-stwo::zk_nullspace` | `UpdateProofEngine` | New bespoke ZK circuits before Phase 2 |
| Bi-Orthogonal Null-Space Optimizer & Ozaki-RNS | `patelshaan/echelon_nullspace` | `LocalOptimizer` | Naive post-hoc `pol(M)(I - QQ^T)` projection |
| Cross-Family Latent Firewall | `wiregate` + `latent-firewall` | `SemanticFirewall` | Uncalibrated cosine thresholds |
| On-Chain Escrow & Outcome Disputes | `abzu/contracts/CommonsEscrow.sol` + `hyperAI` | `SettlementAnchor` | Custom L1 tokenomics |

---

## 6. Failure Modes & Liveness Semantics

| Failure Scenario | System Behavior | Invariant Preserved |
| :--- | :--- | :--- |
| **50% of workers drop mid-epoch (WAN churn)** | Asynchronous epoch closes once minimum quorum weight $W_{\min}$ or wall-clock window $T_{\max}$ is reached; partial honest deltas merge cleanly. | Liveness without straggler lockup. |
| **Byzantine worker sends valid-format poisoned delta** | Caught either by `ZkNullSpaceWireGateProof` (if violating protected subspace $Q_t$ or WireGate drift), `Latent-Firewall`, `ClippedGossip` norm clipping, or sealed-holdout `e`-process rejection. | Zero silent capability destruction. |
| **Verifier node suffers VM snapshot rollback** | Caught by `Tessera` leased TPM 2.0 NV monotonic counter + quorum epoch root agreement (`quorum_checkpoint_root_agreement`). | Zero holdout ledger rewind / double-spending of query bits. |
| **Holdout bit budget exhausted** | `PromotionGovernor` halts automatic promotions and triggers scheduled **Holdout Refresh Protocol** (rotating to fresh sealed evaluation shards via verifier committee DKG/attestation). | Zero silent Goodhart overfitting. |
| **Cryptographic break (ECDLP or Module-LWE)** | `Tessera`/`Abzu` monotonic `AssumptionTier` steps up (`LatticePq → HashPqai` using SHA-256/BLAKE3/SLH-DSA/Circle STARKs only, or `InfoTheoreticOtp` for confidential pools); downgraded receipts rejected fail-closed. | Post-quantum survival without protocol redesign. |
