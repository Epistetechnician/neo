# Neo

**Proof-Carrying Asynchronous Consensus Training & Sovereign Intelligence Substrate**

> **Status:** `v0.8.0-wan-epoch-governed-settled` · **Evidence Ceiling:** `L2: RemoteModalH100_8B_RLVR_CertifiedPromote_FullMatrixFreivalds_PermissionlessTestnet` (includes **KG-4 real-weight `Qwen/Qwen3-8B-Base` verifiable-reward Dr. GRPO RLVR certified `decision=Promote`** on Modal H100 [`ap-SA2suu4kVHFMbSgolX4B8y`, `n=320` sealed GSM8K holdout `0.4406 → 0.7469` with `EB+MDL LCB = +0.0593 > 0.02`, `n=320` untouched reserve `0.3812 → 0.7344` with `core_fallback LCB = +0.2361 > 0.0`, 48 unseen MMLU base anchor `KL = 0.00165`, `safety_retention = 1.0000`, offline-verified by Rust `neo_node`/`neo_verify` with `T2HashPqai` SLH-DSA + 102-bit FRI STARK + 16×64 full-matrix Freivalds catching worker 4 sketch-evasion + real-weight SealKV vs. AtlasKV KV-cache benchmark], **all-36-layer 10-task `Qwen/Qwen3-8B-Base` continual-learning benchmark** against 5 baselines [LoRA, EWC-LoRA, O-LoRA, Random-Basis, NullSpace-MuLoCo], Lean 4 `Neo.FreivaldsSoundness`, and **live governor-free `NeoCommonsEscrowV2` (`0x15E0703F91866fb9d16A0776197D58a5470D0EdE`) on Base Sepolia `chainId 84532` executed by two distinct EOAs**; and a **self-contained independent replication/audit kit** [`replication/`](replication/README.md) with a canonical offline-re-verifiable PQ-signed epoch artifact, hermetic Dockerfile, and read-only live on-chain settlement verification; multi-owner independent WAN `L3` and external third-party replication/audit `L4` remain future milestones).

> **Latest headline (`v0.7.0`, Epoch 624):** First **certified matched-dollar intelligence-per-dollar win** — in a pre-registered `$3.50`/arm 3-way head-to-head on real `Qwen3-8B-Base` continual RLVR (`W_618` → MATH, GSM8K protected retention), Neo's cheaper-tier 4× L40S spot mesh (`$3.081` incl. honestly counted preempted worker) was the **only** arm to certify `neo_verify Promote` (`+8.58 pp` MATH holdout, `+0.83 pp` GSM8K drift, cumulative KL `0.01393`, 36-layer v2 Freivalds TCP admission over `16×64` per-layer slices under 25% preemption with a tampered layer-17 proof rejected) — **2.78 vs 0.00 vs 0.00** certified zero-regression pp/`$` against centralized unconstrained *and* KL-regularized (`beta_kl=0.04`) H100 Dr. GRPO controls, which both violate the cumulative-KL trust-region (`4.19×` / `1.55×`) despite the regularized arm reaching raw-lift parity (`+8.75 pp`). Receipt: [`benchmarks/b7_matched_dollar/b7b_epoch624_matched_dollar_receipt.json`](benchmarks/b7_matched_dollar/b7b_epoch624_matched_dollar_receipt.json) · Release: [`v0.7.0`](https://github.com/Epistetechnician/neo/releases/tag/v0.7.0) · One-command audit: `./replication/verify_replication.sh`

> **Correction (2026-12-29):** Epoch 618's GSM8K gain (`49.1% → 54.7%`) is not better maths. It came from a 192-token answer limit. A padding bug also shifted both recorded scores. With 512 tokens, the base model scores 87.5% and epoch 618 56.1%. Epochs 621–624 and the B7 and B10–B12 results, which start from `W_618`, have not been rechecked. The preprint predates this. See [`epoch618_recheck`](benchmarks/b6_multihost_wan/epoch618_recheck/README.md).
>
> **Preprint:** *Neo: Covariate-Adjusted Anytime-Valid Certification and SVD-Nullspace Decentralized RLVR on Real 8B Weights* — archived at Zenodo, [doi:10.5281/zenodo.25302703](https://doi.org/10.5281/zenodo.25302703) · source: [`paper/neo_preprint.tex`](paper/neo_preprint.tex) · PDF: [`paper/neo_preprint.pdf`](paper/neo_preprint.pdf)

Neo is the end-to-end architectural specification, mathematical foundation, benchmark protocol, and execution roadmap for **truly decentralized, verifiable, post-quantum, censorship-resistant AI training and continual post-training**.

Most "decentralized AI" projects solve at most one leg of the problem: either low-communication WAN optimization (DiLoCo, DeMo, Prime `prime-rl`), *or* subjective incentive routing (Bittensor Yuma), *or* isolated forward-inference proofs (zkML / TOPLOC). None composes **heterogeneous WAN training**, **exact non-destructive continual merging**, **cryptographic update-invariant & refereed execution verification**, **anti-Goodhart statistical promotion**, and **post-quantum confidential economic settlement** into a single falsifiable protocol.

Neo bridges that gap by synthesizing two bodies of work:
1. **Our internal research & systems portfolio** (`abzu`, `tessera`, `veriloop`, `playbox`, `wiregate`, `latent-firewall`, `swarm-compiler`, `echelon_nullspace`, `holdout-ledger`, `temporal-grid-safety`, `formasec`, `hyperAI`, `a2a-frontier-bench`, `halo-post-training`, `arc_membrane`, `theseus-lab`, `aligned-holistic-continual-learning`, `composed-zk-benchmark-os`).
2. **Open-source SOTA & 2024–2026 literature** (MuLoCo, Streaming DiLoCo, SparseLoCo, DeMo/DisTrO, INTELLECT-2/3 `prime-rl` + `TOPLOC` + `Shardcast`, LSGT, ClippedGossip, GT-PD-L, Verde/RepOps, Maverick, Circle STARKs / BaseFold, Cache-to-Cache / LatentMAS / KVCOMM, CPU-ARC, Yuma Consensus, Vana PoC, GraSS).

---

## Core Architectural Thesis

Replacing isotropic L2 consensus penalties ($\frac{\lambda}{2}\sum_{(i,j)\in E}\|x_i - x_j\|_2^2$) with **Subspace-Protected Bi-Orthogonal Polar Optimization (`NullSpace-MuLoCo`)**, wrapping every WAN delta in a **256-byte cross-family `WireGate` latent check + ~25 KiB post-quantum Circle STARK update-invariant proof (`ZkNullSpaceWireGateProof`)**, verifying rollouts/steps via **Ozaki-RNS/RepOps determinism + TOPLOC + Verde-style refereed bisection**, gating checkpoint promotion with an **anytime-valid Empirical-Bernstein + MDL `e`-process over bit-priced sealed holdouts**, and settling marginal contribution payouts through **`CommonsEscrow` + `Tessera` PQ/IT-OTP custody** makes decentralized post-training and continual learning viable over hostile, heterogeneous WANs—without waiting for intractable full-backpropagation ZKML.

```mermaid
flowchart TB
    subgraph L7["Layer 7 · Incentives, Attribution & Confidential Settlement"]
        ATT["Marginal Holdout Lift + GraSS Attribution + WireGate Novelty Filter"]
        ESC["CommonsEscrow (EVM/USDC) · HyperAI Buyer Market · Tessera IT-OTP/SLH-DSA Custody"]
        ATT --> ESC
    end

    subgraph L6["Layer 6 · Anytime-Valid Promotion & Goodhart Defense"]
        EP["abzu-eprocess / Veriloop: Empirical-Bernstein + Elias-MDL e-Process"]
        HL["Holdout Ledger: Bit-Priced Sealed Holdouts + Core Fallback + Match-Progress Controls"]
        EP <--> HL
    end

    subgraph L5["Layer 5 · Tiered Verification & Determinism Plane"]
        V1["Tier A: Ozaki-RNS / RepOps Deterministic Algebra + TOPLOC Rollout Fingerprints"]
        V2["Tier B: ZkNullSpaceWireGateProof (~25 KiB Folded Circle STARK) + WireGate 256B / Latent-Firewall"]
        V3["Tier C: Verde-Style Refereed Checkpoint Bisection + Intel TDX / SEV-SNP DCAP Attestation"]
        V1 --> V2 --> V3
    end

    subgraph L4["Layer 4 · Byzantine-Resilient Asynchronous Consensus Plane"]
        AGG["ClippedGossip / GT-PD-L Robust Merging + Gradient Tracking c_i + Staleness Weighting"]
        QROT["Shared Pinned Protected Basis Q (Cumulative QR) + Discriminant Safety Adapters"]
        AGG <--> QROT
    end

    subgraph L3["Layer 3 · Communication & Latent Compression Plane"]
        COM["SparseLoCo Top-k + Error Feedback / DeMo DCT / Streaming Shard Sync"]
        LAT["256B WireGate Semantic Wire · Signed AtlasKV Shards (RFC-004 Back-Pointers) · Swarm Compiler"]
        COM <--> LAT
    end

    subgraph L2["Layer 2 · Heterogeneous Worker Optimization Plane"]
        OPT["NullSpace-MuLoCo Inner Loop (K Local Steps: Bi-Orthogonal Polar in ker(Q^T))"]
        DAT["Verifiable Data Oracles: VPR CoW/Barrier Sandboxes · Lean Proof Desk · Dr. GRPO/DAPO · CPU-ARC"]
        DAT --> OPT
    end

    subgraph L1["Layer 1 · Sovereign Transport, Identity & Sandbox TCB"]
        NET["abzu-mesh / Playbox: iroh QUIC + X25519MLKEM768 / SLH-DSA + 48B AbzuHotFrame + Biscuit Grants"]
        SBX["Formasec / Veriloop / Playbox Confinement: Seatbelt / bwrap / Landlock / libkrun MicroVM"]
        NET <--> SBX
    end

    L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> L7
    L6 -. "Promoted Epoch Checkpoint & Updated Q" .-> L2
```

---

## Three Escalating Regimes (Honest Scope Boundaries)

Neo explicitly rejects the false binary between "toy federated demos" and "1-trillion-parameter decentralized pre-training on Day 1":

| Regime | Target Scale & Workload | Horizon | Primary Mechanism | What Is Explicitly *Out of Scope* in This Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Regime I: Continual Post-Training & Distillation** | `0.5B–14B` models; LoRA / rank-`r` adapters; RLVR (code, Lean, math), specialist distillation, continual skill updates | Months 0–6 | `NullSpace-MuLoCo` + `SparseLoCo` EF + `ZkNullSpaceWireGateProof` + `abzu-eprocess` + `CommonsEscrow` | Full pre-training from scratch; open-web unverified corpus scraping; full-backprop ZKML |
| **Regime II: Federated Mid-Training & Async RLVR** | `14B–70B` models; Streaming parameter subsets + async agentic RL + cross-family weight compilation | Months 6–15 | Streaming `NullSpace-MuLoCo` + `DeMo` + `prime-rl`/Shardcast + `TOPLOC` + `Verde` refereed bisection + `AtlasKV` | Trillion-parameter dense all-reduce; consumer residential Wi-Fi pre-training |
| **Regime III: Sovereign Frontier Commons** | `70B+` / modular MoE frontier intelligence; open-participation data + compute + verifier commons | Months 15–30+ | Sparse MoE specialist islands + cross-family distillation/merging + PQ-ZK / Refereed markets + `Statebook` settlement | Unverified subjective alignment claims; single-vendor cloud/TEE custody |

---

## Documentation & Specification Map

| Document | Scope |
| :--- | :--- |
| [`docs/01-PROBLEM-AND-THESIS.md`](docs/01-PROBLEM-AND-THESIS.md) | The 6 structural bottlenecks blocking decentralized AI, why isolated STLCO/DiLoCo/ZKML/Yuma each fail alone, Neo's unifying thesis, and explicit Non-Goals / Anti-Claims. |
| [`docs/02-ARCHITECTURE.md`](docs/02-ARCHITECTURE.md) | Complete 7-layer system architecture, data/control/proof/settlement planes, node roles, wire envelopes, failure/churn semantics, and shared-TCB consolidation rules. |
| [`docs/03-MATHEMATICAL-FOUNDATIONS.md`](docs/03-MATHEMATICAL-FOUNDATIONS.md) | Full mathematical formulation: STLCO → `NullSpace-MuLoCo`, Null-Space Polar Invariance, Bi-Orthogonal spectral bounds, SparseLoCo/DeMo compression with error feedback, LSGT/GT-PD-L Byzantine consensus, Ozaki-RNS exact algebra, WireGate Procrustes + Circle STARK folded invariant proofs, anytime EB+MDL `e`-processes, and incentive compatibility. |
| [`docs/04-PORTFOLIO-SYNTHESIS.md`](docs/04-PORTFOLIO-SYNTHESIS.md) | Rigorous inventory of 19+ public & private sibling repositories (`abzu`, `tessera`, `veriloop`, `playbox`, `wiregate`, `latent-firewall`, `swarm-compiler`, `echelon_nullspace`, `holdout-ledger`, `temporal-grid-safety`, `formasec`, `hyperAI`, `a2a-frontier-bench`, `halo-post-training`, `arc_membrane`, `theseus-lab`, `aligned-holistic-continual-learning`, `composed-zk-benchmark-os`, `patelshaan-lab`), exact verified metrics, integration seams, and **lessons from self-caught nulls/failures**. |
| [`docs/05-SOTA-LITERATURE-AND-LANDSCAPE.md`](docs/05-SOTA-LITERATURE-AND-LANDSCAPE.md) | Critical comparative synthesis of 2024–2026 open-source SOTA & peer-reviewed/preprint literature across all 7 architectural layers. |
| [`docs/06-THREAT-MODEL-AND-VERIFICATION.md`](docs/06-THREAT-MODEL-AND-VERIFICATION.md) | Adversary taxonomy, the 4-way verification decomposition (**Execution Validity ≠ Update Invariant ≠ Contribution Usefulness ≠ Admission/Settlement**), PQAI assumption ladder, and formal verification boundaries. |
| [`docs/07-BENCHMARKS-AND-FALSIFICATION.md`](docs/07-BENCHMARKS-AND-FALSIFICATION.md) | Pre-registered 6-suite benchmark plan (`B1–B6`), mandatory matched-progress & negative controls, `a2a-frontier-bench` Pareto schema alignment, and **hard quantitative Kill-Gates**. |
| [`docs/08-ROADMAP-AND-EXECUTION.md`](docs/08-ROADMAP-AND-EXECUTION.md) | End-to-end phased execution roadmap (Phases 0–4), first vertical slice (`Neo-Micro`), shared-TCB extraction, single spend ledger discipline, and external independent replication milestones. |
| [`docs/09-COVARIATE-ADJUSTED-CERTIFICATION.md`](docs/09-COVARIATE-ADJUSTED-CERTIFICATION.md) | Complete in-depth methods & campaign report for real-weight 8B WAN epochs 607–614: covariate-adjusted anytime-valid e-processes, safety-augmented nullspace basis, margin-aware safety retention, merge-interference falsification trail, harness audit disclosures, and spend summary. |
| [`docs/rfcs/README.md`](docs/rfcs/README.md) | RFC index and formal specification lifecycle. |
| [`docs/rfcs/RFC-001-neo-stlco-protocol.md`](docs/rfcs/RFC-001-neo-stlco-protocol.md) | **RFC-001:** Proof-Carrying Asynchronous Consensus Post-Training Protocol (`NullSpace-MuLoCo` + `SparseLoCo` EF + `WireGate` 256B + `ZkNullSpaceWireGateProof` + `abzu-mesh` wire format + `ClippedGossip`/`GT-PD-L` state machine). |
| [`docs/rfcs/RFC-002-verification-and-determinism-stack.md`](docs/rfcs/RFC-002-verification-and-determinism-stack.md) | **RFC-002:** Tiered Verification & Determinism Stack (`Ozaki-RNS`/`RepOps` + `TOPLOC` + `ZkNullSpaceWireGateProof` + `Maverick` + `Verde` Refereed Bisection + Intel TDX DCAP + Lean 4/Kani TCB + `abzu-eprocess`). |
| [`docs/rfcs/RFC-003-attribution-escrow-and-governance.md`](docs/rfcs/RFC-003-attribution-escrow-and-governance.md) | **RFC-003:** Marginal Contribution Attribution, Sybil-Resistant Evaluator Bonding, `CommonsEscrow` / `HyperAI` Settlement, `Tessera` PQ/IT-OTP Confidentiality, and Public/Private Governance Boundaries. |

---

## Evidence Discipline & Design Guardrails

Neo inherits the hard-won methodological lessons documented in our portfolio's internal critique (`patelshaan/research-index/CRITIQUE.md`):

1. **Zero TCB Duplication:** Neo will *never* build a 6th bespoke receipt chain, Merkle ledger, Biscuit evaluator, or sandbox runner. It defines thin, versioned protocol traits and consolidates one shared custody crate (`neo-custody` / extracted from `tessera-tcb` + `veriloop-receipts` + `abzu-eprocess`).
2. **Real-Model Falsifiability Over Synthetic Harnesses:** Every algorithm claim must survive real-weight continual post-training (`≥ 1.5B` first, then `7B–14B`), **matched-progress controls** (preventing "learns less = forgets less" artifacts), and **adversarial adaptive attackers**—never synthetic-only Gaussians.
3. **External Replication Priority:** Upgrading a single end-to-end Regime I result to `L4: ExternalIndependentAudit` (independent operator, distinct hardware, offline-verified PQ receipt bundle) outranks adding ten new internal gates.
4. **Strict Claim Ceilings:**

| Level | Label | Meaning |
| :--- | :--- | :--- |
| `L0` | `DesignSpec` | Architecture, math, RFC, or preregistered protocol with no executed Neo run. |
| `L1` | `LocalDevelopmentUnreviewed` | Reproducible local or single-operator run with archived hashes and negative controls (**current ceiling for Phase 0/1 crates, Python worker, and synthetic B1/B2 smoke harnesses**). |
| `L2` | `MachineAttestedReproduction` | Replayed on independent hardware or attested TEE (Intel TDX / SEV-SNP DCAP) with offline-verified PQ receipts. |
| `L3` | `MultiHostWANReproduced` | Multi-owner, geographically distributed WAN run across heterogeneous hardware with live adversarial injection and settlement receipts. |
| `L4` | `ExternalIndependentAudit` | Replicated and audited by an independent external party without author-side runtime custody. |

---

## End-to-End Code Layout

- `crates/neo-protocol/` — Canonical BLAKE3 domain hashing, commit-reveal hashes, Merkle trees, canonical `M31` quantization, wire envelopes (`EpochAnchor`, `DeltaCommitFrame`, `NeoDeltaEnvelope`), monotonic `AssumptionTier` (`T0..T3`), and `neo_golden` cross-language parity binary.
- `crates/neo-stark/` — Real 102-bit post-quantum FRI STARK prover & verifier over Goldilocks (`p = 2^64 - 2^32 + 1`) + quadratic extension `Ext2` + BLAKE3 Merkle PCS proving `NeoNullSpaceWireGate` update invariants (~102 KiB proof) plus `BoundMultiLayerProof`, a Reed-Solomon column-opening proof that ties `ΔW·Q` for every layer to a signed delta commitment ([`docs/11`](docs/11-FULL-DELTA-ADMISSION.md)). The older v2 Freivalds proof is kept for archived receipts; it binds only its sampled rows.
- `crates/neo-custody/` — Fail-closed PQ custody (`T1` hybrid Ed25519 + ML-DSA-65, `T2` hash-only SLH-DSA-SHA2-128f), bit-priced `HoldoutLedger` with rollback protection and dual-route certification, and `UpdateProofEngine` backed by `neo-stark` + full-matrix Freivalds verification with 14+ adversarial mutation & sketch-evasion rejection tests.
- `crates/neo-mesh/` — Live multi-peer authenticated TCP P2P transport with PQ handshake (transcript binding + peer key verification) feeding `neo-aggregator` and rejecting Byzantine payloads & forged handshakes. The coordinator requires a full-delta proof for every declared layer unless run with `--legacy-compact-only`. Low-rank updates can instead send their exact factors: the coordinator recomputes and merges them in integers, and `neo_full_merge` lets anyone repeat the merge from the archive and check the published weights against it ([`docs/12`](docs/12-EXACT-FACTORED-MERGE.md)).
- `crates/neo-aggregator/` — 7-stage fail-closed admission pipeline + `ClippedGossip` (arrival-order-invariant MAD clipping) + leaky `GT-PD-L` gradient tracking + cumulative QR post-merge projection.
- `crates/neo-governor/` — Anytime-valid Empirical-Bernstein + Elias-MDL `e`-process, non-compensating multi-axis promotion gate, and anti-Sybil cosine-discounted marginal-lift attribution.
- `crates/neo-bisect/` — Verde-style `O(log K)` refereed checkpoint bisection isolating dishonest provers in exact `⌈log₂ K⌉` rounds and slashing false challengers.
- `crates/neo-cli/` — `neo_node` end-to-end epoch coordinator binary and standalone offline `neo_verify` PQ + 102-bit FRI STARK + bound-delta receipt-bundle verifier binary (archived bundles verify under the label `legacy-v2-sampled-rows`).
- `python/neo_worker/` — Bit-exact Rust-parity BLAKE3/protocol hashing, `NullSpace-MuLoCo` inner loop, `Ozaki-RNS` projection, Muon polar orthogonalization, `SparseLoCo` EF, 256-byte `WireGate`, real PyTorch Transformer LoRA (`NullSpaceLoRALinear` + `TinyCausalTransformer`), `TOPLOC` logit polynomial fingerprints, `DeMo` DCT momentum codec, and live Python→Rust `neo_node`/`neo_verify` orchestrator.
- `formal/lean/` — Machine-checked Lean 4 formal proofs (zero `sorry`) for `Neo.ConsensusNullSpace`, `Neo.StalenessQuorum` (including Verde bisection soundness), `Neo.AttributionSybil` (anti-Sybil non-amplification, escrow budget conservation, non-compensating safety gate), and `Neo.FreivaldsSoundness` (zero-residual completeness, multi-lane soundness, and commitment binding).
- `contracts/` — `NeoCommonsEscrow.sol` (v1) and **governor-free `NeoCommonsEscrowV2.sol`** (zero `onlyGovernor`: permissionless propose/finalize, alternating two-party interactive Verde `O(log K)` bisection, timeout slash, and deterministic on-chain single-step fraud verifier `proveFinalStepFault`), Foundry unit + 256-run fuzz tests, and live broadcast scripts (`scripts/settle_local_anvil.sh`, `scripts/settle_base_sepolia.sh`, `scripts/settle_modal_and_dispute_base_sepolia.sh`, and `scripts/settle_v2_base_sepolia.sh`; live Base Sepolia v2 two-EOA receipt at `benchmarks/b1_real_qwen/base_sepolia_v2_permissionless_receipt.json`).
- `benchmarks/` — Pre-registered `B1`–`B4` harnesses plus `b1_real_qwen/` real-weight runs: local MPS `Qwen3-1.7B-Base` (`runner.py`), remote Modal A10G 28-layer 5-epoch `Qwen3-1.7B-Base` (`modal_multilayer_continual.py`, receipt `modal_qwen3_28layer_5epoch_receipt.json`), and **remote Modal H100 all-36-layer 10-task `Qwen3-8B-Base` (1.81B params) 5-baseline + 4-LR Pareto + adaptive sketch-evasion benchmark** (`modal_qwen3_8b_10task_benchmark.py`, `verify_modal_8b_receipts.py`, receipt `modal_qwen3_8b_10task_receipt.json`).
- `scripts/check` & `scripts/settle_*` — Single-command 8-gate repository verifier (`cargo fmt`, `cargo clippy -D warnings`, `cargo test` + CLI bins, `ruff`, `pytest`, Lean 4 `lake build`, Foundry `forge test`, path-leak hygiene) plus live local Anvil and public Base Sepolia settlement & Verde bisection slashing scripts.

```bash
./scripts/check
```
