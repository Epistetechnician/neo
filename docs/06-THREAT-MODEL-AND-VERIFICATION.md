# 06 · Threat Model & The Four-Way Verification Decomposition

> **Evidence Ceiling:** `L0: DesignSpec`. Security properties of reused TCB components (`tessera`, `veriloop`, `formasec`, `abzu-stwo`, `wiregate`, `latent-firewall`) inherit their documented verification boundaries (`LocalDevelopmentUnreviewed` / `MachineAttestedReproduction`).

---

## 1. The Foundational Distinction: Four Separate Questions

Most decentralized-AI security designs fail because they collapse four mathematically distinct questions into a single mechanism (usually "run a ZK proof" or "trust validator votes"). Neo enforces a **strict 4-way verification decomposition**:

| Verification Question | What Passing Proves | What Passing Does **NOT** Prove | Neo Mechanism |
| :--- | :--- | :--- | :--- |
| **1. Execution Validity** (*"Did worker $i$ genuinely compute $\Delta_i$ from $W^{(t)}$ using the declared algorithm and dataset commitment?"*) | Correct arithmetic / forward-backward trace execution; defeats lazy random-delta free-riders and model-substitution cheats. | Does **not** prove the training data was clean, non-poisoned, non-redundant, or beneficial out-of-sample. | `TOPLOC` rollout hashes + `VPR` sandbox/Lean receipts + deterministic `Ozaki-RNS`/`RepOps` + optimistic `Verde` checkpoint bisection. |
| **2. Update Invariant & Attack Detection** (*"Does $\Delta_i$ preserve protected capabilities/safety and stay inside clean representation geometry?"*) | $\|\Delta_i Q^{(t)}\|_F^2 \le B_{\text{leak}}$ AND clean cross-family `WireGate` / `Latent-Firewall` activation geometry; blocks catastrophic forgetting and overt/latent poisoning *before* aggregation. | Does **not** prove $\Delta_i$ actually improves the target benchmark or was honestly computed. | Always-on `ZkNullSpaceWireGateProof` (`~25 KiB` Circle STARK, `<0.5 ms` verify) + `WireGate` `256 B` + `Latent-Firewall` 2-tier cascade + `ClippedGossip`/`GT-PD-L`. |
| **3. Contribution Usefulness & Non-Goodhart Promotion** (*"Does the merged checkpoint genuinely improve held-out generalization without memorizing the evaluator or sacrificing safety?"*) | Anytime-valid Empirical-Bernstein + MDL certified gain over a bit-priced sealed holdout + matched-progress retention + discriminant safety refusal retention. | Does **not** prove individual worker execution honesty on its own (needs #1/#2 for attribution and anti-poisoning). | `abzu-eprocess` + `HoldoutLedger` (bit-billed, core fallback) inside attested TDX verifier quorum + matched-progress & `temporal-grid-safety` gates. |
| **4. Admission, Provenance & Settlement Custody** (*"Was every gate executed by authorized, non-rolled-back, post-quantum-authenticated actors with replayable lineage?"*) | Non-widening Biscuit capabilities, monotonic PQAI cryptographic tier, hardware attestation + TPM rollback floor, idempotent escrow settlement. | Does **not** substitute for statistical validity (#3) or objective alignment. | `tessera-tcb` (`SLH-DSA`/`ML-DSA`/`Ed25519` + TPM2 NV counter) + `formasec` admission kernel + `CommonsEscrow.sol` / `HyperAI` dispute ledger. |

**Security Axiom:** *A worker update can only affect global weights and earn economic payout when ALL FOUR layers pass in sequence. Failure at any layer fails closed.*

---

## 2. Adversary Taxonomy & Defense Matrix

Neo assumes an asynchronous WAN adversary controlling up to $f < n/3$ of participating workers (by stake/count), arbitrary network message reordering/dropping/delay up to $\tau_{\max}$, arbitrary adaptive access to public checkpoints and previous promotion verdicts, and future Cryptographically Relevant Quantum Computers (CRQC) capable of breaking ECDLP and Harvest-Now-Decrypt-Later (HNDL) captures.

| # | Adversary Class | Concrete Attack Vector | Primary Defense Layer(s) | Residual Risk / Honest Limit |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | **Overt Gradient / Delta Poisoner** | Submits large or targeted $\Delta_i$ to degrade anchor capabilities, erase safety refusals, or diverge consensus. | `ZkNullSpaceWireGateProof` (rejects $\|\Delta_i Q\|_F^2 > B_{\text{leak}}$ pre-merge), `WireGate` (`45/45` drift recall), `ClippedGossip` norm clipping, `GT-PD-L` leaky tracking. | Subspace-aligned slow drift across many epochs; mitigated by Layer 6 sealed safety & replay-KL checks. |
| **A2** | **Stealth Trigger / Backdoor Injector** | Constructs a low-norm delta lying strictly *inside* $\ker(Q_t^\top)$ that preserves clean perplexity while planting a rare trigger backdoor. | `WireGate` + `Latent-Firewall` 2-tier probe/guardrail (`100%` TPR on tested hidden backdoors), `VPR` verifiable-oracle training (no arbitrary unverified prompt text in Regime I), Discriminant Safety Adapters (`0.95–0.96` refusal retention), Layer 6 red-team sealed holdouts. | **Open research frontier:** A zero-day trigger absent from both `Latent-Firewall` probes and sealed safety suites can still evade detection. Tracked explicitly in Benchmark `B2` (adaptive stealth adversary). |
| **A3** | **Lazy / Free-Riding Worker** | Submits zero deltas, random Gaussian noise, stale checkpoints, or cheap small-model rollouts to farm epoch rewards without spending GPU compute. | `TOPLOC` rollout activation hashes (catches model/quantization substitution), `VPR` sandbox receipts, Layer 7 marginal-lift `GraSS` scoring (`0` lift → `0` payout), `Verde` bisection + bond slashing. | Cost of bisection challenges must stay strictly below $0.5 \times B_W$ (worker bond) so watchtowers remain profitable. |
| **A4** | **Sybil & Copy-Paste Delta Cartel** | Copies an honest peer's published delta (or splits one dataset across $m$ identities) to multiply payouts. | Commit-reveal envelope hashes over `abzu-mesh` (prevents front-running prior to epoch close) + Layer 7 `WireGate`/cosine novelty deduplication (splits identical delta payout by $1/m$ while multiplying bond cost by $m$). | Mildly noisy re-perturbations of copied deltas require calibrated similarity threshold $\tau_{\text{dup}}$ (tested in Benchmark `B6`). |
| **A5** | **Goodhart / Adaptive Holdout Hill-Climber** | Submits hundreds of weakly correlated noisy deltas over time, exploiting accept/reject verdict bits to overfit the sealed holdout. | `HoldoutLedger` bit-pricing (`0/59,200` violations) + `abzu-eprocess` anytime EB+MDL LCB (`0/250` false admits vs `219/250` Wald) + Core Fallback stripping incompressible patches + mandatory Holdout Refresh when bit budget nears depletion. | Once true remaining gain falls below $O(\sqrt{B/n})$ (late-regime limit measured in `holdout-ledger`), no statistical gate can certify tiny gains without larger/fresh holdouts. |
| **A6** | **Verifier Collusion, Equivocation & VM Rollback** | Compromised verifier snapshots its TDX VM to rewind the `HoldoutLedger` (hiding billed bits), signs conflicting epoch roots, or leaks sealed holdout prompts. | `Tessera` leased TPM 2.0 NV monotonic counter (blocks cross-process VM snapshot rollback fail-closed), $2k > n$ `SLH-DSA` verifier quorum (`quorum_checkpoint_root_agreement`), Intel TDX DCAP + PCS v4 CRL offline verification (`veriloop`), slashing of equivocating verifier bonds in `CommonsEscrow.sol`. | Simultaneous compromise of $>n/2$ verifier TEEs *and* their hardware TPMs breaks holdout confidentiality (triggers emergency holdout rotation). |
| **A7** | **Executor / Sandbox Escape & Proof Forgery** | Untrusted RLVR code tries network/disk escape, test tampering, or Lean `sorry`/axiom smuggling (`n + 1 = n` fake `#print axioms`). | `playbox` `libkrun` microVM / `veriloop` Seatbelt+`bwrap` / `formasec` Landlock (`0` escapes in live Codex adversarial suite), `primitives/verified_loop` broker sanitization (`83/83` test-tamper hacks caught), `halo-post-training` hardened Lean `#print axioms` parser. | Kernel-level 0-day in host Linux/hypervisor; mitigated by microVM boundary + zero-egress `BOX-7` proxy. |
| **A8** | **Quantum / Cryptographic Shock (HNDL & CRQC)** | Adversary harvests encrypted WAN traffic today or breaks ECDLP (`secp256k1` / `Ed25519`) or lattice `ML-KEM`/`ML-DSA` in the future. | `abzu-mesh` hybrid `X25519MLKEM768`, `tessera-tcb` monotonic `AssumptionTier` (`Classical → LatticePq → HashPqai → InfoTheoreticOtp`), 100-bit hash-only Circle STARKs (`abzu-stwo`), 128-bit pure conservative-hash BBCGI19 ZK (`tessera-zk`), FIPS 205 `SLH-DSA-SHA2-128f`, optional IT-OTP + Carter-Wegman MACs. | On-chain EVM L2 settlement (`CommonsEscrow.sol`) inherits L1/L2 signature assumptions until EVM native PQ account abstraction / EIP-8288 PQ verifiers are universal; off-chain lineage stays strictly `HashPqai`. |

**Live case study (December 2026):** the unvalidated machine-generated subexponential classical ECDLP preprint (Kaiyi Zhang, \(L[1/2, \sqrt{12}]\)) is a concrete instantiation of A8 arriving *classically*, years before CRQC — and a demonstration that machine-generated cryptanalysis can outpace human epistemic review. Neo's response analysis, the three-way verification gap it exposed (kernel validity vs. spec faithfulness vs. human understanding), and the resulting design upgrades are tracked in [10-ECDLP-CRYPTANALYSIS-RESPONSE.md](10-ECDLP-CRYPTANALYSIS-RESPONSE.md).

---

## 3. Monotonic Post-Quantum Assumption Ladder (`PQAI`)

Directly reusing `tessera-tcb` and `abzu` `RFC-005`, every Neo epoch receipt declares its active `AssumptionTier`. The protocol enforces monotonicity (`tier(t+1) >= tier(t)`)—a shock event permanently steps the floor upward and fails closed on downgraded artifacts:

| Tier | Signatures & Anchoring | Transport Confidentiality | ZK Proof Backend | Survives Break Of |
| :--- | :--- | :--- | :--- | :--- |
| `T0: Classical` *(dev/legacy only — disabled in Neo prod)* | `Ed25519` | `X25519` | — | Classical adversaries only |
| `T1: LatticePq` *(Regime I default)* | `Ed25519 + ML-DSA-65` | `X25519MLKEM768` | Circle STARK (`M31` + BaseFold, `~25 KiB`) | Classical + Shor/ECDLP |
| `T2: HashPqai` *(High-assurance / Lattice-shock default)* | `SLH-DSA-SHA2-128f` (FIPS 205) + `BLAKE3/SHA-256` | Symmetric 256-bit `BLAKE3-XOF` / QKD-seeded | Circle STARK (`abzu-stwo`) or 32-party GGM+Base-4 BBCGI19 (`tessera-zk`, `102.6 KiB`, conservative hashes only) | ECDLP + Module-LWE + Algebraic Hashes |
| `T3: InfoTheoreticOtp` *(Confidential Institutional Clearing)* | `SLH-DSA-SHA2-128f` + Carter-Wegman $\mathrm{GF}(2^{128})$ IT-MAC | `k-of-k` XOR `PadPool` + ETSI GS QKD 014 / NVMe pad drop + TPM2 NV counter | Same as `T2` | All computational assumptions for payload confidentiality |

---

## 4. Formal Verification Scope & Honest TCB Boundaries

Learning from `composed-zk-benchmark-os` (where ~80 Aeneas Rust-to-Lean extraction attempts stalled on tooling while handwritten kernel models succeeded cleanly in `tessera`, `veriloop`, `playbox`, `formasec`, and `echelon_nullspace`), Neo fixes a **pragmatic, two-tier formal assurance boundary**:

1. **Lean 4 Kernel-Checked Specifications (`0 sorry`, standard axioms only):**
   - *Reused:* `NullSpaceEchelon` polar invariance (`echelon_nullspace`); `PadLedger`, `AssumptionLadder`, `quorum_checkpoint_root_agreement`, `base4_digit_poly_exact` (`tessera`); `EProcess` Ville's inequality & `HoldoutLedger` monotonicity (`veriloop`, `holdout-ledger`); `RoomLog` & grant attenuation (`playbox`, `formasec`).
   - *New in Neo (Phase 1–2):* `Neo.ConsensusNullSpace` (convexity & clipping preserve null-space bound across outer Nesterov/Muon steps), `Neo.StalenessQuorum` (asynchronous epoch liveness and no-double-spend on epoch roots), and `Neo.AttributionSybil` (payout invariance/strict loss under identical-delta Sybil cloning).
2. **Kani CBMC Bounded Proofs on Compiled Rust TCB:**
   - Memory safety (`#![forbid(unsafe_code)]`), overflow/NaN freedom in clipping/staleness/e-process arithmetic, zero nonce/pad reuse, and monotonic epoch/counter enforcement.
3. **Explicit Non-Claims:** Formal proofs over models and Rust arithmetic cores do **not** prove PyTorch/CUDA kernel absence of bugs, silicon side-channel immunity in Intel TDX, or semantic alignment of natural-language datasets. Those risks are handled empirically via `Ozaki-RNS` cross-checks, adversarial mutation testing (`composed-zk-benchmark-os` methodology), and external replication (`L4`).
