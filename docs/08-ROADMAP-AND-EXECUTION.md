# 08 · End-to-End Phased Execution Roadmap & Compute Discipline

> **Evidence Ceiling:** `L0: DesignSpec`. Concrete phase gates, engineering deliverables, compute cost envelopes, and external replication targets. All remote spend must be recorded in a single unified spend ledger (`docs/spend-ledger.md`, created upon first dollar of cloud compute).

---

## 1. Guiding Execution Strategy

Instead of building a monolithic distributed trainer before testing its core thesis—or adding another fragmented prototype repo—Neo executes in **five strictly gated phases**, where each phase delivers a verifiable, falsifiable vertical slice and must pass its assigned **Kill-Gate** (`docs/07-BENCHMARKS-AND-FALSIFICATION.md`) before the next phase opens.

```mermaid
gantt
    title Neo End-to-End Execution Roadmap (Gated Phases)
    dateFormat YYYY-MM
    axisFormat %Y-%m

    section Phase 0 · Foundation
    Scope, RFCs & Shared TCB Extraction (neo-custody)   :p0, 2026-12, 1M

    section Phase 1 · Regime I Vertical Slice
    Neo-Micro: 4-Node NullSpace-MuLoCo + Stwo + B1/B2/B4 :p1, after p0, 2M

    section Phase 2 · WAN Post-Training & External Audit
    7B-14B Async RLVR (VPR/Lean) + TDX + CommonsEscrow   :p2, after p1, 3M
    L4 Independent External Replication (KG-5)           :milestone, m1, after p2, 0d

    section Phase 3 · Regime II Federated Mid-Training
    14B-70B Streaming NullSpace-MuLoCo + DeMo + Verde    :p3, after p2, 9M

    section Phase 4 · Regime III Sovereign Commons
    70B+ Modular MoE Islands + Open Attribution Markets  :p4, after p3, 12M
```

---

## 2. Phase-by-Phase Deliverables & Exit Criteria

### Phase 0 · Scoping, Governance, & Shared TCB Extraction (Weeks 1–4)
*Goal: Eliminate portfolio custody duplication (`CRITIQUE.md` §3.2) and lock protocol contracts before writing distributed training code.*

- **Deliverables:**
  1. Complete `neo` scoping corpus (`docs/01–08`, `RFC-001`, `RFC-002`, `RFC-003`) — **Done (`L0: DesignSpec`)**.
  2. Extract / publish one minimal shared Rust + Python custody interface (**`neo-custody`** adapter crate wrapping `tessera-tcb` PQ tri-signing + `abzu-eprocess` / `holdout-ledger` EB+MDL + `abzu-stwo::zk_nullspace` verifier) with `#![forbid(unsafe_code)]` and Kani checks.
  3. Stand up `docs/spend-ledger.md` and `scripts/check` (ruff + cargo test + Lean 4 theorem check + schema lint).
  4. Preregister exact dataset/seed/commit manifests for `B1`, `B2`, and `B4`.
- **Compute Budget:** `$0` (local CPU / Mac MPS development only; strictly under 8–16 GB RAM budget).
- **Exit Gate:** Shared `neo-custody` passes deterministic golden-hash cross-language tests (Rust ↔ Python) and `0` unsound accepts against `composed-zk-benchmark-os` trace mutations.

---

### Phase 1 · `Neo-Micro`: Proof-Carrying 4-Node `NullSpace-MuLoCo` Vertical Slice (Months 1–3, Regime I)
*Goal: Test (or falsify!) the core algorithmic & cryptographic thesis on real `1.5B–1.7B` weights before paying for WAN GPU fleets.*

- **Deliverables:**
  1. **`neo-worker` (Python/PyTorch + Rust FFI):**
     - `K`-step `NullSpaceEchelon` inner loop (`echelon_nullspace/optimizer.py`),
     - `Ozaki-RNS` (`window_bits=69`) exact subspace projection & leak calculation (`ozaki_rns.py`),
     - `SparseLoCo` Top-$k$ + projected Error Feedback codec,
     - `256 B` `WireGate` projection + `abzu-stwo::zk_nullspace` (`ZkNullSpaceWireGateProof`) proving hook.
  2. **`neo-aggregator` (Rust over `abzu-mesh`):**
     - `NeoDeltaEnvelope` gossip over `iroh` QUIC (`X25519MLKEM768` + `Ed25519+ML-DSA-65`),
     - Pre-aggregation Circle STARK verify (`<0.5 ms`) + `WireGate`/`Latent-Firewall` admission,
     - `ClippedGossip` + `GT-PD-L` leaky gradient tracking + staleness decay + cumulative QR basis update $Q^{(t)} \to Q^{(t+1)}$.
  3. **`neo-governor`:** Wired to `abzu-eprocess` / `HoldoutLedger` (EB+MDL + Core Fallback) + matched-progress & `replay_kl` evaluator.
  4. **Lean 4 Proofs:** `Neo.ConsensusNullSpace` (convexity & clipping preserve null-space bound) with `0 sorry`.
  5. **Execute Benchmark Suites `B1`, `B2`, and `B4`** on `Qwen3-1.7B` / `Qwen2.5-1.5B` (4–8 workers on 1–2 rented H100s + Mac MPS / RTX 4090 cross-arch determinism test).
- **Estimated Compute Budget:** `$300–$800` (logged line-by-line in `docs/spend-ledger.md`).
- **Exit Kill-Gates:** Must pass **`KG-1`** (beat vanilla STLCO/DiLoCo/$Q_{\text{rand}}$ by `≥ 5×` on `replay_kl` at matched progress, within `+0.15` NLL of centralized `replay_kl`), **`KG-2`** (`0` poisoned promotions under `25%` adaptive attackers), and **`KG-3`** (`Ozaki-RNS` cross-GPU determinism with `≤ 15%` overhead).
- **Target Claim Ceiling Upon Exit:** `L1: LocalDevelopmentUnreviewed` → `L2: MachineAttestedReproduction`.

---

### Phase 2 · Multi-Host WAN Async Post-Training, RLVR, Settlement, & External Replication (Months 3–6, Regime I Complete)
*Goal: Run the complete 7-layer Neo stack across physically separate WAN hosts at `7B–14B` on real code & Lean RLVR workloads, settle via `CommonsEscrow`, and achieve **`L4: ExternalIndependentAudit`**.*

- **Deliverables:**
  1. **Verifiable Local Oracles & SealKV-vLLM Rollouts:** Wire `abzu` VPR CoW/Barrier sandboxes (`RFC-003`) + `halo-post-training` Lean 4 proof desk + `primitives/verified_loop` broker sanitization into `neo-worker` Dr. GRPO/DAPO loops, adopting **SealKV-vLLM** (`arXiv:2612.02036`, calibration-free 3–4 bit default / 2-bit high-throughput sealed-block KV compression) as the `7B–14B` rollout backend to cut long-context rollout GPU spend `~2.8–3.4×`.
  2. **Rollout & Safety Layer:** Add `TOPLOC` rollout fingerprints (pinned to the active SealKV block/bit config), frozen Discriminant Safety Adapters (`temporal-grid-safety`) pinned inside $Q^{(t)}$, and `AtlasKV` (`RFC-004` back-pointers) + SealKV sealed-block KV chunk context sharing across workers.
  3. **Bonded TEE Verifier Quorum:** Deploy `≥ 2` GCP Confidential Space **Intel TDX** verifier nodes (`veriloop` + `tessera` offline DCAP/PCS v4 CRL verification + leased TPM2 NV monotonic counter) running sealed `HoldoutLedger` + `GraSS` marginal-contribution attribution.
  4. **Settlement & Economic Loop:** Connect promoted epoch Merkle roots and novelty-filtered marginal-lift vectors to `CommonsEscrow.sol` (Base Sepolia testnet) + optional `Tessera` 3-node `ClearingNodeDaemon` confidential pool.
  5. **Execute Benchmark Suites `B3`, `B5`, and `B6`** on `Qwen2.5-7B` / `Llama-3.1-8B` (including live WAN churn, `25%` adaptive Byzantine worker, planted dev-memorizer, and Sybil clone test).
  6. **Independent External Replication Package:** Publish deterministic Docker/Nix artifacts + offline verifier CLI (`neo-verify`) so an independent external party replays the entire PQ receipt DAG, TDX quotes, Circle STARK proofs, and `≥ 1` live WAN epoch without author custody.
- **Estimated Compute Budget:** `$1,500–$4,000` (multi-host WAN 4–8× H100/4090 + 2× GCP `c4-standard` TDX verifiers).
- **Exit Kill-Gates:** Must pass **`KG-4`** (real `7B` code/Lean certified OOS gain `EB+MDL LCB > 0` on untouched Reserve Split—overcoming `hsi-lab`'s `E8-7B` null) and **`KG-5`** (independent external replication `L4`).
- **Target Claim Ceiling Upon Exit:** **`L3: MultiHostWANReproduced`** → **`L4: ExternalIndependentAudit`**.

---

### Phase 3 · Regime II: Federated Mid-Training, Streaming `NullSpace-MuLoCo`, & `Verde` Refereed Bisection (Months 6–15)
*Goal: Graduate from LoRA/adapters (`0.5B–14B`) to streaming full-rank parameter subsets and async agentic RL at `14B–70B` across multi-owner federations.*

- **Deliverables:**
  1. **Streaming Parameter Subsets & Dual Codecs:** Layer-chunked `Streaming NullSpace-MuLoCo` overlapped with compute + pluggable `DeMo` (DCT momentum) alongside `SparseLoCo` EF.
  2. **Async RLVR Integration:** Adapter to `prime-rl` / `Shardcast` weight distribution for elastic 32B–70B rollout fleets with off-policy importance clipping and `TOPLOC` verification.
  3. **Optimistic Refereed Bisection (`RFC-002` Tier C):** Full interactive `Verde`-style $O(\log K)$ checkpoint bisection over `Ozaki-RNS`/`RepOps` deterministic step traces, wired to permissionless watchtower dispute bounties in `CommonsEscrow.sol`.
  4. **Slow-Loop Subspace Consolidation:** Automated trigger when protected basis occupancy $k_t / d_{\text{in}} > 0.35$: runs a verified on-policy `replay_kl` / `Swarm Compiler` consolidation epoch and compacts $Q^{(t)}$ back to minimal anchor + safety basis.
  5. **Multi-Owner Federation & Compute Market:** Wire `playbox` multi-owner rooms (Biscuit grants + `libkrun` microVM isolation) and `hyperAI` buyer-controlled compute auctions (moving from mock to bounded multi-operator pilot).
  6. **Formal Proofs:** Lean 4 proofs for `Neo.StalenessQuorum` and `Neo.AttributionSybil`.
- **Target Scale:** `14B–70B` models, `16–64` heterogeneous multi-owner nodes over public internet.

---

### Phase 4 · Regime III: Sovereign Frontier Commons & Modular MoE Intelligence (Months 15–30+)
*Goal: Enable open-participation frontier capability accumulation without requiring hyperscaler NVLink centralization.*

- **Deliverables:**
  1. **Modular MoE Specialist Islands:** Rather than dense 1T all-reduce over WAN, organize the network into domain-specialized expert clusters trained via Regime II `NullSpace-MuLoCo` + `Swarm Compiler` cross-family distillation, routed by a verifiable low-communication sparse gating network.
  2. **Privacy-Preserving Private-Data Pools:** Enable proprietary enterprises/cooperatives to contribute training signal without revealing raw corpora via `Tessera` `T3: InfoTheoreticOtp` clearing + `abzu` `RFC-006` PQ-ZK ciphertext transcription + `Maverick` masked matvec spillover.
  3. **Production Settlement & Governance:** Mainnet L2 `CommonsEscrow` with EIP-8288 native PQ/Circle STARK verification, multi-vendor TEE committees (Intel TDX + AMD SEV-SNP), rotating cryptographic sealed-holdout DKG refreshes, and `Statebook` 8-vector non-compensating public telemetry.
  4. **Independent Security & Cryptographic Audits:** External third-party audits of `neo-custody`, `abzu-stwo` circuits, `CommonsEscrow.sol`, and `Verde` bisection game theory.

---

## 3. Immediate Next Action (First Concrete Implementation Step)

Once this scoping corpus is reviewed, the highest-leverage next step is **Phase 0 → Phase 1 (`Neo-Micro`)**:
1. Initialize the minimal Cargo + Python workspace at the repository root (`crates/neo-protocol`, `crates/neo-aggregator`, `python/neo_worker`, `benchmarks/b1_continual_merge/`).
2. Implement `NullSpace-MuLoCo` + `SparseLoCo` EF + `ClippedGossip`/`GT-PD-L` + `ZkNullSpaceWireGateProof` FFI bridge.
3. Run **Suite `B1` + `B2` (`Neo-Micro` on `Qwen3-1.7B`)** to test Kill-Gates **`KG-1`** and **`KG-2`** on real model weights immediately—letting empirical falsification, not speculation, steer everything that follows.
