# 05 · SOTA Literature & Open-Source Landscape Synthesis (2024–2026)

> **Evidence Ceiling:** `ExternalPublished` for cited papers and public open-source repositories; comparative mappings to Neo are `L0: DesignSpec`.

Neo does not reinvent distributed optimization, RL infrastructure, or cryptographic verification from scratch. Below is a critical synthesis of the exact open-source systems and research papers across all seven layers—what each solves, where each breaks, and how Neo adopts, adapts, or improves upon it.

---

## 1. Low-Communication Distributed & Decentralized Optimization

| System / Paper | Core Mechanism | What It Solves | Remaining Gap That Neo Addresses |
| :--- | :--- | :--- | :--- |
| **DiLoCo** (Douillard et al., DeepMind, 2023/2024) | $H \approx 500$ local AdamW inner steps + outer Nesterov momentum over pseudogradients $\Delta_i$. | `~500×` communication reduction; strong quality up to ~8 workers over WAN. | Degrades as worker count $N$ scales; assumes honest peers; suffers client drift on extreme non-IID continual splits; synchronous barrier stalls on stragglers. |
| **OpenDiLoCo** (Prime Intellect, 2024) | Open-source Hivemind DHT + FP16 all-reduce DiLoCo across continents (`90–95%` compute utilization). | Proved global intercontinental DiLoCo training in open source. | Honest-but-curious worker model; no cryptographic verification or Byzantine defense. |
| **Streaming DiLoCo** (DeepMind, `arXiv:2501.18512`) | Synchronizes parameter subsets (layer chunks) sequentially, overlapping WAN transfer with local compute + FP4/INT8 quantization. | Eliminates peak bandwidth spikes (`100×` peak BW reduction) and straggler pause walls. | Still needs non-destructive continual merging and adversarial robustness. Adopted into Neo Layer 3 for Regime II (`14B–70B`). |
| **MuLoCo** (`arXiv:2505.23725`) | Replaces AdamW with **Muon** (Newton-Schulz orthogonalized matrix updates) as the DiLoCo inner optimizer. | **Key breakthrough for Neo:** Fixes DiLoCo's scaling degradation as worker count $N$ increases by producing directionally aligned pseudogradients across shards. | Lacks protected-subspace orthogonality ($\Delta W \cdot Q = 0$), so continual/multi-task updates still interfere with safety/anchor capabilities. Neo upgrades MuLoCo via **`NullSpaceEchelon`** → **`NullSpace-MuLoCo`**. |
| **SparseLoCo** (2025) | Combines DiLoCo with **Top-$k$ sparsification + local Error Feedback (EF)** and quantization. | Achieves extreme communication compression (`100×–1,000×` beyond DiLoCo) with minimal perplexity loss. | Unconstrained EF residuals can accumulate drift into protected subspaces. Neo projects EF residuals through $P_\perp^{(t)}$ (`RFC-001`). |
| **DeMo / DisTrO** (Nous Research, `Psyche` / `Consilience 40B`, 2024–2025) | Extracts fast-moving momentum components via 2D Discrete Cosine Transform (DCT) top-$k$ frequencies; decouples momentum across workers (`100×–1,000×` BW reduction); `Psyche` adds Solana-coordinated decentralized runs. | Demonstrated real decentralized multi-billion-parameter runs (up to 40B) over commodity internet. | Lacks post-quantum update-invariant proofs, anytime holdout certification, and subspace continual protection. Neo supports `DeMo` as a pluggable Layer 3 codec alongside `SparseLoCo`. |
| **LSGT** (Local Stochastic Gradient Tracking) & **Dec-FedTrack** | Maintains local gradient-tracking variables $c_i$ across $K$ local steps over arbitrary gossip graphs. | Eliminates steady-state client-drift bias under arbitrary non-IID data heterogeneity $\zeta^2 > 0$. | Assumes honest peers and unbounded precision. Neo composes leaky gradient tracking with `NullSpaceEchelon` and `GT-PD-L` clipping. |

---

## 2. Asynchronous Globally Distributed Post-Training & RLVR

| System / Paper | Core Mechanism | What It Solves | Integration / Comparison With Neo |
| :--- | :--- | :--- | :--- |
| **INTELLECT-2** (Prime Intellect, 2025) | First globally distributed asynchronous RL run on a 32B reasoning model combining `prime-rl`, `TOPLOC` verification, and `Shardcast` HTTP/CDN weight broadcast. | Proved asynchronous RLVR scales across permissionless heterogeneous GPUs worldwide because rollout generation dominates communication. | Validates Neo's **Regime I/II strategy** (start with async RLVR/post-training). Neo adds `NullSpace-MuLoCo` continual protection, `ZkNullSpaceWireGateProof` update proofs, `abzu-eprocess` Goodhart defense, and PQ custody. |
| **INTELLECT-3 & `prime-rl`** (Prime Intellect, 2025–2026) | High-throughput asynchronous agentic RL framework supporting elastic GPU participation, off-policy importance clipping, and **Distributed Muon** optimization. | Production-grade async RL trainer/orchestrator separation and elastic worker churn tolerance. | Candidate execution adapter for Neo Regime II (`14B–70B`), substituting Neo's `NullSpace-MuLoCo` + `abzu-mesh` + `RFC-002` verification envelope. |
| **Dr. GRPO / DAPO** | Length-unbiased, critic-free group-relative policy optimization with decoupled clipping and dynamic sampling. | Eliminates value-network memory overhead and length-bias reward hacking in RLVR. | Already integrated with `abzu` VPR (`RFC-003`, `grpo_atlaskv_worker.py`); standard local RLVR objective in Neo Layer 2, paired with **SealKV-vLLM** (`arXiv:2612.02036`) for calibration-free low-bit long-context rollouts. |

---

## 3. Byzantine-Resilient Decentralized Optimization

| System / Paper | Core Mechanism | Threat Model Covered | Role in Neo |
| :--- | :--- | :--- | :--- |
| **ClippedGossip** (He et al., 2022/2023) | Self-centered norm clipping around local state before gossip mixing on arbitrary graphs. | Tolerates Byzantine neighbors on decentralized topologies without centralized median server. | Core Layer 4 robust merge primitive for peer-to-peer gossip mode. |
| **GT-PD / GT-PD-L** (2025) | Gradient tracking with **probabilistic edge dropout**, norm clipping, dynamic trust scoring, and **leaky integration** ($\nu \in (0, 1]$). | Prevents Byzantine workers from poisoning gradient-tracking variables $c_i$ (classical GT is fragile because poisoned tracking terms integrate forever!). | **Critical fix for STLCO:** Leaky integration prevents infinite error accumulation in $c_i$ under adaptive attackers; adopted directly in `RFC-001`. |
| **Multi-Krum / Coordinate Median / Geometric Median** | Order-statistic / trimmed aggregation over accepted worker deltas. | Tolerates up to $f < n/3$ arbitrary Byzantine outliers, even when outliers pass norm and ZK leak bounds. | Layer 4 secondary defense *after* Layer 5 ZK + WireGate admission eliminates blatant poisoners. |

---

## 4. Verifiable Training, Determinism, & Hardware Attestation

| System / Paper | Core Mechanism | Overhead & Security Guarantee | Role in Neo Verification Stack (`RFC-002`) |
| :--- | :--- | :--- | :--- |
| **TOPLOC** (Prime Intellect, 2025) | Locality-sensitive polynomial hashing of final hidden-state activations on top-$k$ tokens per rollout. | Sub-millisecond verification; detects model substitution, quantization cheating, and tampered RLVR rollouts across minor FP differences. | **Tier A** always-on rollout integrity check for RLVR / Dr. GRPO workers. |
| **Verde & RepOps** (Gensyn, 2025) | **RepOps**: deterministic floating-point operators enforcing fixed reduction order across GPUs; **Verde**: interactive refereed delegation bisecting disputed ML training traces down to a single operator (`O(log T)` rounds). | Near-zero steady-state overhead when honest; cryptoeconomic fraud proofs under $1$-of-$N$ honest referee assumption. | **Tier A/C**: Combined with our **`Ozaki-RNS`** (`echelon_nullspace/ozaki_rns.py`) for exact integer-residue determinism on subspace ops + `Verde`-style bisection on disputed epochs. |
| **Circle STARKs + BaseFold / Stwo** (StarkWare / Haböck et al. / `abzu-stwo`) | Hash-based transparent STARKs over Mersenne-31 (`M31/QM31`); zero trusted setup, zero Shor-vulnerable elliptic curves. | `~100–149 ms` prove, `<0.5 ms` verify, `~25 KiB` folded proof for `ZkNullSpaceWireGateProof` (`abzu-stwo`). | **Tier B** mandatory update-invariant proof on every WAN delta. |
| **BBCGI19 32-Party GGM + Base-4 MPC-in-the-Head ZK** (`tessera-zk`) | Pure conservative-hash (BLAKE3 + SHA-256 + SLH-DSA) 128-bit ZK without even algebraic hashes (no Poseidon assumptions). | `102.6 KiB`, `13.38–17.68 ms` verify (`tessera` v0.9.0); survives breaks of ECDLP, Module-LWE, *and* algebraic hashes simultaneously. | **Tier B Fallback (`HashPqai` Shock Mode)** for verifier policy & clearing proofs. |
| **Maverick** (Yale / IC3, `arXiv:2609.10264`, prototyped in `arc_membrane`) | Masked private verifiable matrix-vector delegation `W x mod p` with $O(k(m+n))$ randomized soundness check. | Hides weights/inputs during delegated inference spillover without zkVM costs. | Optional **Tier B** primitive for private outsourced inference/eval spillover. |
| **Intel TDX DCAP / AMD SEV-SNP** (verified offline in `veriloop` & `tessera`) | Hardware-isolated Confidential VMs with offline-verifiable ECDSA-P256 DCAP quotes, PCK X.509 → Intel SGX Root CA, PCS v4 TCB/CRL, and `report_data` signer-key binding. | Protects sealed holdout confidentiality and execution privacy; *never trusted alone* (paired with ZK + TPM 2.0 rollback counters + multi-vendor quorum). | **Tier C** confidentiality & holdout-custody layer for bonded Verifier Committees. |

---

## 5. Latent, KV-Cache, & Cross-Family Agent Communication

| System / Paper | Core Mechanism | Honest Rate-Distortion Reality | Role in Neo |
| :--- | :--- | :--- | :--- |
| **Cache-to-Cache (C2C)**, **LatentMAS**, **KVCOMM** (2025–2026) | Direct latent-state or projected KV-cache transfer between agents/models instead of serialized text tokens. | Useful for bounded multi-agent context sharing and semantic coordination, *not* a replacement for pre-training gradients (rate-distortion bounds still apply; `playbox` found raw vectors `61–68%` still trail plain text `71–77%` on unconstrained tasks unless structured/gated). | Informs Neo's strict separation between **Weight-Delta Plane** (`SparseLoCo`/`DeMo`) and **Latent Context/Monitor Plane**. |
| **AtlasKV + RFC-004** (`playbox` + `abzu`) | Signed Parametric KV shards (`184×` token compression, `85.0%` out-of-sample exact recall) + mandatory `blake3(X)` lossless Merkle DAG back-pointers. | Solves the "lossy latent hallucination / un-auditable shortcut" failure mode of raw KV transfer. | Neo Layer 3 `AtlasKVShard` channel for sharing verified codebase/environment context across RLVR workers. |
| **SealKV** (Yang, Tri Dao, Netravali, Saha, Balın, `arXiv:2612.02036`, Dec 2026) | Calibration-free sealed-block trellis-coded KV-cache quantization with per-channel local offset subtraction + fused register-level dequant-attention kernels in vLLM. | Effectively lossless at `3–4` bits; at `2` bits shrinks KV memory `6.6×` (`-0.37` pts on `Qwen3-14B`) and raises 64K-context vLLM peak decode throughput `2.81×` (4-bit) / `3.44×` (2-bit) vs BF16 without offline calibration (crucial when weights mutate every epoch). | Adopted as Neo's **Phase 2 `7B–14B` RLVR rollout backend** (`SealKV-vLLM`) to cut rollout GPU spend `~2.8–3.4×`, and benchmarked as immutable `BLAKE3`-hashed sealed-block KV chunks against `AtlasKV` in Suite `B3`. Requires pinning the SealKV block/bit spec (`3–4` bit default) alongside `TOPLOC` / `Verde` verification. |
| **WireGate & Latent-Firewall** (`wiregate`, `latent-firewall`) | `256 B` cross-family Procrustes projection + frozen-reference drift check + 2-tier 64-D local probe + active guardrail escalation. | Tiny (`256 B`) WAN-viable semantic monitor that works across heterogeneous model families (`Qwen`, `Llama`, `OLMo`, `SmolLM2`). | Mandatory Layer 3/5 semantic admission signal on every worker update. |
| **CPU-ARC** (NVIDIA, `arXiv:2611.09891`, integrated in `swarm-compiler` & `arc_membrane`) | Symbolic fast-loop agent specialization (`Context`, `load`, `do`, `narrate`) before slow-loop weight consolidation. | `16.3–291.1×` compute savings vs continual weight-only adaptation. | Fast-loop worker specialization tier feeding slow-loop `NullSpace-MuLoCo` weight epochs. |

---

## 6. Data Provenance, Attribution, & Decentralized Incentives

| System / Paper | Core Mechanism | Strengths & Failure Modes | How Neo Adapts It (`RFC-003`) |
| :--- | :--- | :--- | :--- |
| **Bittensor Yuma Consensus** | Stake-weighted validator agreement matrix with bond-clipping to dampen outlying validators and slow cabal takeover. | Proven live economic flywheel and flexible subnet topology; **weakness**: purely subjective validator scoring without sealed holdouts can settle into collusive "weight-copying / cartel" equilibria. | Neo replaces subjective consensus with **sealed-holdout `abzu-eprocess` anchoring**, retaining stake-weighted bonding and clipping only for verifier liveness/availability. |
| **GraSS / FactGraSS & Influence Functions** (2024–2025) | Sparsified random-projection gradient sketches approximating leave-one-out / Shapley data attribution at $O(\text{sketch})$ cost. | Scalable first-order marginal contribution scoring without retraining $2^N$ subsets. | Core Layer 7 attribution scorer inside bonded verifier enclaves, cross-checked by randomized leave-one-out rollouts. |
| **Vana Proof of Contribution (PoC) & OpenLedger Proof of Attribution (PoA)** | Data-liquidity pools scoring contributor datasets by authenticity, uniqueness, and downstream model quality lift. | Aligns data sovereignty with recurring contributor payouts; **weakness**: vulnerable to holdout leakage if contribution scoring queries an unbilled validation set repeatedly. | Neo fixes the Goodhart vulnerability by running contribution attribution strictly behind the **bit-priced `HoldoutLedger` + `abzu-eprocess`**. |
| **HyperAI & CommonsEscrow** (`hyperAI`, `abzu`) | Buyer-controlled compute markets with frozen claims, deterministic dispute resolution (`UNRESOLVED` fail-closed on divergence), and EVM USDC settlement anchored by Circle STARK / lineage Merkle roots. | Clean separation between advisory market quotes and verified settlement entitlement. | Neo Layer 7 settlement & compute-procurement rails. |

---

## 7. Competitive Positioning Summary

| Capability | DiLoCo / Psyche | Prime (`INTELLECT-2/3`) | Gensyn (`Verde`) | Bittensor | **Neo (Target Design)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| WAN Low-Comm Optimization | Yes (DiLoCo/DeMo) | Yes (Async RL) | Partial | Subnet-defined | **Yes (`NullSpace-MuLoCo` + `SparseLoCo`/`DeMo`)** |
| Exact Continual / Safety Subspace Protection | No | No | No | No | **Yes (Lean-proved `NullSpaceEchelon` + Discriminant Adapters)** |
| Byzantine-Resilient Gradient Tracking | No | Partial (filtering) | No | Indirect | **Yes (`ClippedGossip` + `GT-PD-L` leaky tracking)** |
| Always-On PQ-ZK Update Invariants | No | No (`TOPLOC` only) | No | No | **Yes (`~25 KiB` `ZkNullSpaceWireGateProof` Circle STARK)** |
| Deterministic Cross-GPU Refereed Disputes | No | No | Yes (`RepOps`+`Verde`) | No | **Yes (`Ozaki-RNS` + `RepOps` + `Verde` bisection)** |
| Anytime-Valid Goodhart / Holdout Bit-Pricing | No | No | No | No | **Yes (`abzu-eprocess` + `HoldoutLedger` EB+MDL)** |
| Post-Quantum & IT-OTP Confidentiality Ladder | No | No | No | No | **Yes (`abzu-mesh` + `Tessera` SLH-DSA / IT-OTP / TDX)** |
| Marginal-Lift Escrow Settlement | Partial (`Psyche`) | No | Planned | Subjective (Yuma) | **Yes (`GraSS` + `WireGate` novelty + `CommonsEscrow`)** |
