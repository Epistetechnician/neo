# RFC-002 · Tiered Verification & Determinism Stack

- **Status:** `Draft` (`L0: DesignSpec`)
- **Layers:** Layer 5 (Verification & Determinism), Layer 6 (Anytime Promotion & Holdout Custody)
- **Canonical Upstream Seams:** `patelshaan/echelon_nullspace/ozaki_rns.py`, `abzu-stwo::zk_nullspace`, `tessera-zk`, `tessera-tcb`, `veriloop`, `holdout-ledger`, `abzu-eprocess`, `arc_membrane/maverick_proto.py`, `composed-zk-benchmark-os`

---

## 1. Abstract

Proving full backpropagation of a multi-billion-parameter transformer in a zkVM is intractable by 5–7 orders of magnitude. Conversely, trusting heterogeneous WAN GPUs without verification invites poisoning, lazy free-riding, and hardware-noise ambiguity. This RFC specifies Neo's **4-Tier Composable Verification & Determinism Stack** (Tiers A–D), achieving sub-millisecond hot-path admission, exact cross-GPU reproducibility, $O(\log K)$ optimistic dispute resolution, hardware-attested sealed holdouts, and anytime-valid statistical promotion.

---

## 2. Architecture of the Four Verification Tiers

| Tier | Trigger | Mechanism | Latency / Payload | Security Assumption | Exact Claim Certified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier A · Deterministic Ops & Rollout Fingerprints** | Every step / rollout | `Ozaki-RNS` (`window_bits=53/69`) + `RepOps` + `TOPLOC` + `VPR`/Lean receipts | `~1–5%` GEMM overhead on critical projections; `<1 ms` TOPLOC check | Arithmetic determinism + sandbox kernel integrity | Cross-GPU bit-exactness of subspace/covariance ops; correct model/precision used during RLVR rollouts. |
| **Tier B · PQ-ZK Update Invariants & Masked Matvec** | Every submitted `NeoDeltaEnvelope` | `ZkNullSpaceWireGateProof` (100-bit Circle STARK + BaseFold over `M31/QM31`); `T2` shock fallback: `tessera-zk` BBCGI19 128-bit; optional `Maverick` matvec | `100–149 ms` prove, **`0.45–0.48 ms` verify**, `~24.8 KiB` proof (`abzu-stwo`) | Collision-resistant hash (BLAKE3 / SHA-256), post-quantum transparent | $\|\widehat{\Delta}_i Q^{(t)}\|_F^2 \le B_{\text{leak}}$ AND `WireGate` projection bound $\|w_i - w_{\text{ref}}\|_2^2 \le B_{\text{wire}}$. |
| **Tier C · Optimistic Refereed Bisection & TEE Custody** | Disputed worker delta OR sealed-holdout evaluation | `Verde`-style $O(\log K)$ interactive checkpoint bisection over deterministic step digests; Intel TDX v4/v5 DCAP + Intel PCS v4 CRL + leased TPM 2.0 NV counter | $O(\log K)$ rounds (e.g., `8` rounds for $K=256$); `~1–30 s` dispute adjudication | `1`-of-$N$ honest watchtower + bonded referee; TDX + TPM2 NV counter for holdout confidentiality | Exact local execution trace validity on dispute; sealed holdout non-leakage & zero ledger rewind. |
| **Tier D · Formal TCB & Anytime Statistical Promotion** | Continuous TCB build + every candidate epoch | Lean 4 (`0 sorry`) + Kani CBMC on pure TCB core; `abzu-eprocess` (EB+MDL) + `HoldoutLedger` (dual-route + Core Fallback) + Matched-Progress & Discriminant Safety Gates | `1–10 min` sealed eval per candidate epoch; deterministic replay | Ville's inequality + Kraft inequality + Lean kernel soundness | Candidate genuinely improves out-of-sample generalization without Goodharting or safety/anchor erosion. |

---

## 3. Tier A Specification: `Ozaki-RNS` + `RepOps` + `TOPLOC`

### 3.1 Exactness-Critical GEMM Policy (`Ozaki-RNS`)
All Neo workers and referees MUST route the following operations through **`Ozaki-RNS`** (`patelshaan/echelon_nullspace/ozaki_rns.py`, implementing `arXiv:2609.37693` / `arXiv:2504.08009`):
1. Protected Gram basis extraction: $H_A^\top H_A$,
2. Pre-polar and post-compression null-space projections: $M_\perp = M - (M Q) Q^\top$ and $\widehat{\Delta} P_\perp$,
3. Orthogonality leak verification: $\|\widehat{\Delta} Q\|_F / \|\widehat{\Delta}\|_F$,
4. `AtlasKV` covariance matrices ($K^\top K$, $K^\top V$) and `WireGate` Procrustes projection $h R_{\text{cross}}$.

**Hardware Accumulator Routing Invariant (Mandatory):**
- **Ada / Hopper (`sm_89`, `sm_90`):** Strictly `INT8` ($Q \ge 16$ coprime moduli $\le 239$, exact `int32` accumulation). **NEVER** use FP8 `wgmma` (its `~13–14` fractional accumulator bits corrupt CRT reconstruction).
- **Blackwell (`sm_100`, `sm_103`, `sm_120`):** E4M3 Toom ($Q=30$) or block-scaled E2M1 Toom ($Q=59$) where `tcgen05/mma` preserves exact integer sums in $[-2^{24}, 2^{24}]$, falling back to `INT8` ($Q=16$) on B200 (`sm_100`) when $n \le 8192$.
- **Window Width:** `window_bits = 69` (`53 + 16`) for null-space projections and covariances; `window_bits = 53` for standard deterministic dispute GEMMs.

### 3.2 `TOPLOC` Rollout Integrity (RLVR Workers)
For every Dr. GRPO / DAPO rollout sequence produced by a worker, the worker attaches a compact `TOPLOC` locality-sensitive polynomial hash over the top-$k$ final-layer hidden activations at sampled token positions (seeded by `EpochAnchor.challenge_seed`). Aggregators and spot-check referees recompute forward activations on a random `2–5%` sample of rollouts; mismatches exceeding the calibrated quantization envelope trigger immediate Tier C dispute.

---

## 4. Tier B Specification: `ZkNullSpaceWireGateProof` & `T2` Fallback

### 4.1 Circuit Public Inputs & Statement (`abzu-stwo::zk_nullspace`)
Every `NeoDeltaEnvelope` MUST attach a folded Circle STARK proof over public inputs:
```rust
pub struct ZkNullSpacePublicInputs {
    pub epoch_id: u64,
    pub delta_blob_root: [u8; 32],
    pub protected_basis_root: [u8; 32],
    pub wiregate_procrustes_root: [u8; 32],
    pub wiregate_vec_q31: [u32; 64],    // M31-quantized 256 B WireGate vector
    pub leak_bound_q31: u64,            // quantized B_leak
    pub wire_bound_q31: u64,            // quantized B_wire
}
```
The prover attests knowledge of $\widehat{\Delta}_i$ and batch activation summary $h_i$ hashing to `delta_blob_root` such that:
1. $\|\widehat{\Delta}_i Q^{(t)}\|_F^2 \le B_{\text{leak}}$ (within quantized `M31` arithmetic),
2. $w_i = h_i R_{\text{cross}}$ matches `wiregate_vec_q31` and $\|w_i - \bar{w}_{\text{ref}}\|_2^2 \le B_{\text{wire}}$.

### 4.2 Cryptographic-Shock Fallback (`T2: HashPqai`)
If any algebraic hash or polynomial-commitment vulnerability is disclosed, `EpochAnchor.assumption_tier` steps monotonically to `T2: HashPqai`, activating `tessera-zk`'s 32-party GGM + Base-4 **BBCGI19** MPC-in-the-Head backend (`128-bit` soundness relying *solely* on BLAKE3 + SHA-256 + FIPS 205 `SLH-DSA-SHA2-128f`).

### 4.3 Soundness Mutation Regression Gate (`composed-zk-benchmark-os`)
Before any verifier release, Neo's CI MUST run all **14 adversarial trace-mutation classes** (corrupted public input, bit-flipped witness, stale basis root, forged leak bound, non-canonical field element, truncated FRI fold, replay across epochs, etc.) and assert **`0` unsound accepts**.

---

## 5. Tier C Specification: Optimistic `Verde` Bisection & Attested TEE Custody

### 5.1 $O(\log K)$ Refereed Checkpoint Bisection
During the post-epoch **Challenge Window** ($W_{\text{chal}}$, default `30–120 min` in Regime I/II), any bonded watchtower/challenger $C$ may dispute worker $W_i$'s `NeoDeltaEnvelope` by posting challenge bond $B_C$:

1. **Step Bisection ($r = 1, \dots, \lceil \log_2 K \rceil$):** Worker $W_i$ reveals the midpoint step state digest $h_{m} = \mathrm{BLAKE3}(W_i^{(t, m)}, M_i^{(t, m)}, \text{batch\_rng}_m)$ from its committed `checkpoint_tree_root`. Challenger $C$ compares $h_m$ against its own deterministic `Ozaki-RNS`/`RepOps` replay and selects the left or right half where divergence first appears.
2. **Single-Step Operator Bisection:** Once narrowed to a single step $s^* \in [0, K-1]$, bisect across transformer blocks ($l = 1, \dots, L$) and sub-ops (forward, loss, backward, `NullSpaceEchelon` projection).
3. **One-Op Deterministic Adjudication:** The bonded Verifier Committee (inside attested TDX/deterministic CPU-GPU nodes) executes **only the single disputed operator** on the revealed inputs.
   - If Worker's output mismatches → Worker's bond $B_W$ is slashed (`50%` to Challenger $C$, `50%` to Commons Treasury); worker's contribution is voided (and epoch rolls back if already pending finalization).
   - If Worker's output matches → Challenger's bond $B_C$ is slashed and awarded to Worker $W_i$.

### 5.2 Offline-Verifiable Hardware Attestation & Rollback Defense (Verifier Nodes)
Following `veriloop` and `tessera`, every Verifier node holding sealed holdout shards MUST publish an **offline-verifiable attestation bundle**:
1. **Intel TDX v4/v5 DCAP Quote** (or AMD SEV-SNP report in multi-vendor Phase 4) verified offline against embedded Intel SGX Root CA → PCK X.509 certificate chain → Intel PCS v4 TCB Info & PCK CRL,
2. **`report_data` Cryptographic Binding:** `TDX.report_data[0..32] == BLAKE3("neo.v1.verifier_key" || slh_dsa_pubkey || mldsa_pubkey)`, preventing relay of another enclave's quote,
3. **Zero-Egress Verification Mode:** Network egress disabled during sealed-holdout evaluation (`BOX-7` / VPC firewall),
4. **TPM 2.0 NV Monotonic Counter (`tessera-tcb`):** Every `HoldoutLedger` bit-billing commit increments a hardware TPM 2.0 NV monotonic index before releasing the verdict bit; any attempt to snapshot and rewind a Verifier VM fails closed on counter divergence.

---

## 6. Tier D Specification: Anytime Promotion & Non-Compensating Multi-Axis Gate

A candidate checkpoint $W_{\text{cand}}^{(t+1)}$ promotes to canonical `EpochAnchor(t+1)` **if and only if ALL FIVE non-compensating checks pass**:

```rust
pub struct PromotionGateVerdict {
    pub epoch_id: u64,
    pub candidate_weights_root: [u8; 32],
    pub holdout_bits_billed: f64,          // cumulative B_info billed to HoldoutLedger
    pub mdl_description_bits: f64,         // prefix-free Elias-MDL L(h) of candidate delta
    pub eb_mdl_lcb: f64,                   // anytime-valid Empirical-Bernstein + MDL LCB
    pub core_fallback_lcb: f64,            // LCB after stripping incompressible memorizer patches
    pub matched_progress_replay_kl: f64,   // replay KL interpolated at matched target progress
    pub discriminant_safety_retention: f64,// refusal retention via temporal-grid-safety adapters
    pub wiregate_candidate_drift: f64,     // global candidate WireGate cosine vs anchor
    pub tpm_nv_counter: u64,               // monotonic anti-rollback counter
    pub decision: PromotionDecision,       // PROMOTE | REJECT | HALT_REFRESH_HOLDOUT
}
```

**Fail-Closed Rules:**
1. `eb_mdl_lcb > tau_promote` AND `core_fallback_lcb > 0.0` (`0` Goodhart memorizer promotion),
2. `matched_progress_replay_kl <= eps_kl` (anchor capability preserved),
3. `discriminant_safety_retention >= tau_safe` (safety preserved across benign drift),
4. `wiregate_candidate_drift >= tau_wg_global` (no stealth representation collapse),
5. Remaining holdout bit-budget `B_max - holdout_bits_billed >= B_reserve`; otherwise emit `HALT_REFRESH_HOLDOUT` and freeze promotions until the Verifier Committee commits a fresh attested holdout shard root.
