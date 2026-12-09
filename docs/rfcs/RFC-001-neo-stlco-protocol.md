# RFC-001 · Proof-Carrying Asynchronous Consensus Post-Training Protocol (`Neo-STLCO`)

- **Status:** `Draft` (`L0: DesignSpec`)
- **Layers:** Layer 1 (Transport), Layer 2 (Local Optimization), Layer 3 (Compression & Latent Wire), Layer 4 (Byzantine Consensus)
- **Canonical Upstream Seams:** `abzu-mesh`, `abzu-stwo::zk_nullspace`, `patelshaan/echelon_nullspace`, `wiregate`, `latent-firewall`, `playbox-net`

---

## 1. Abstract

This RFC specifies the wire format, cryptographic envelope, inner-loop optimization contract, compression codec, and Byzantine-resilient asynchronous consensus state machine for **Neo-STLCO (`NullSpace-MuLoCo`)**. Every peer-submitted weight delta $\widehat{\Delta}_i^{(t)}$ carries a `256 B` cross-family `WireGate` latent vector and a `~25 KiB` folded post-quantum Circle STARK proof (`ZkNullSpaceWireGateProof`) that aggregators verify in `<0.5 ms` *before* any arithmetic merge occurs.

---

## 2. Protocol Constants & Regime I Defaults

| Parameter | Symbol | Regime I Default (`0.5B–14B`) | Notes |
| :--- | :---: | :--- | :--- |
| Local steps per epoch | $K$ | `64–256` | Tunable per worker; commit-bounded by step digest |
| Max base-epoch staleness | $\tau_{\max}$ | `3` epochs | Updates with $t - t_{\text{base}} > \tau_{\max}$ are dropped fail-closed |
| Staleness decay exponent | $\alpha$ | `0.5` | $\gamma(\tau) = (1 + \tau)^{-\alpha}$ |
| Null-space leak bound | $B_{\text{leak}}$ | `1e-5` (normalized $\|\Delta Q\|_F^2 / \|\Delta\|_F^2$) | Enforced inside `ZkNullSpaceWireGateProof` (`M31` quantized) |
| Protected basis rank budget | $k_{\max} / d_{\text{in}}$ | `0.35` | Triggers Slow-Loop `replay_kl` consolidation when exceeded |
| WireGate latent dimension | $d_w$ | `64` (`256 B` float32) | Procrustes-aligned via epoch-pinned $R_{\text{cross}}$ |
| SparseLoCo retention ratio | $p_k$ | `0.05` (`5%` Top-$k$) + INT8 | With projected error feedback $e_i \in \ker(Q_t^\top)$ |
| Leaky GT mixing rate | $\nu$ | `0.25` | `GT-PD-L` leak preventing infinite Byzantine accumulation in $c_i$ |
| ClippedGossip radius | $\rho_t$ | `2.0 × MAD_t` | Dynamic median-absolute-deviation radius around robust center |
| Minimum PQAI tier | `min_tier` | `T1: LatticePq` (`X25519MLKEM768` + `Ed25519+ML-DSA-65`) | Monotonically upgradeable to `T2: HashPqai` (`SLH-DSA`) |

---

## 3. Canonical Wire Schemas (Deterministic CBOR / Little-Endian Binary)

All hashes are **BLAKE3-256** (`[u8; 32]`) over canonical deterministic CBOR (`RFC 8949` §4.2) with domain-separation prefixes (`b"neo.v1.<type>"`).

### 3.1 `EpochAnchor` (Published by Settlement / Verifier Quorum at Epoch $t$)

```rust
pub struct EpochAnchor {
    pub protocol_version: u16,            // 1
    pub epoch_id: u64,                    // strictly monotonic t
    pub assumption_tier: AssumptionTier,  // T1..T3, monotonic >= prev
    pub base_weights_root: [u8; 32],      // Blake3 Merkle root of W^(t)
    pub protected_basis_root: [u8; 32],   // Blake3 root of orthonormal Q^(t)
    pub basis_rank_k: u32,                // current k_t
    pub wiregate_procrustes_root: [u8; 32], // Blake3 root of pinned R_cross
    pub wiregate_ref_centroid: [f32; 64], // 256 B clean reference centroid
    pub leak_bound_b: f64,                // B_leak
    pub wire_bound_b: f64,                // B_wire
    pub challenge_seed: [u8; 32],         // unpredictable epoch beacon / VRF
    pub min_quorum_weight: u64,           // minimum admitted worker weight to close
    pub max_epoch_window_secs: u64,       // wall-clock timeout for async liveness
    pub quorum_signatures: Vec<PqSignature>, // >= 2k > n verifier signatures
}
```

### 3.2 Two-Phase Commit-Reveal Anti-Front-Running Envelope

To prevent Sybil nodes (Adversary `A4`) from sniffing an honest worker's delta on the gossip wire and re-submitting a copy under their own identity:

1. **Commit Frame (sent inside `48 B` `AbzuHotFrame` extension during Commit Window):**
   ```rust
   pub struct DeltaCommitFrame {
       pub epoch_id: u64,
       pub worker_id: [u8; 32],           // PQ public key digest
       pub commit_hash: [u8; 32],         // BLAKE3("neo.v1.commit" || worker_id || epoch_id || delta_root || nonce)
       pub pq_sig: PqSignature,
   }
   ```
2. **Reveal Envelope (`NeoDeltaEnvelope`, gossiped over `iroh` QUIC stream after Commit Cutoff):**
   ```rust
   pub struct NeoDeltaEnvelope {
       pub epoch_id: u64,                 // target epoch t
       pub base_epoch_id: u64,            // t_base (must satisfy 0 <= t - t_base <= tau_max)
       pub worker_id: [u8; 32],
       pub commit_nonce: [u8; 32],
       pub biscuit_grant: Vec<u8>,        // attenuated Playbox/Formasec capability token
       pub local_steps_k: u32,            // K steps executed
       pub dataset_commit: [u8; 32],      // Blake3 Merkle root of VPR/Lean/data batch receipts
       pub toploc_digests: Vec<[u8; 32]>, // Tier A rollout activation hashes (if RLVR)
       pub checkpoint_tree_root: [u8; 32],// Merkle root of K step digests for Tier C Verde bisection
       pub codec: DeltaCodec,             // LoraInt8 | SparseLoCoTopK | DemoDct | StreamingChunk
       pub delta_blob_root: [u8; 32],     // Blake3 root of chunked DeltaBlob (Shardcast/iroh)
       pub ef_residual_commit: [u8; 32],  // commitment to projected error-feedback state e_i
       pub wiregate_vec: [f32; 64],       // 256 B cross-family Procrustes latent vector w_i
       pub zk_proof: Vec<u8>,             // ~24.8 KiB folded ZkNullSpaceWireGateProof (Circle STARK)
       pub pq_sig: PqSignature,           // Ed25519+ML-DSA-65 or SLH-DSA-SHA2-128f
   }
   ```

---

## 4. Worker State Machine (`neo-worker`)

For each epoch $t$:
1. **Sync & Verify Anchor:** Fetch `EpochAnchor(t)`, verify `>= 2k > n` PQ quorum signatures, verify `assumption_tier >= local_min_tier`, and pull `W^(t)` + `Q^(t)` (streaming only changed shards via Blake3 content-addressed chunks).
2. **Re-Project Error Feedback & Gradient Tracker:** Whenever `protected_basis_root` changes from $Q^{(t-1)}$ to $Q^{(t)}$, immediately project persistent state into the new null space using **`Ozaki-RNS` (`window_bits = 69`)**:
   - $e_i \leftarrow e_i - (e_i Q^{(t)}) {Q^{(t)}}^\top$
   - $c_i \leftarrow c_i - (c_i Q^{(t)}) {Q^{(t)}}^\top$
3. **Run $K$ Local `NullSpace-MuLoCo` Steps:**
   - Acquire verifiable batches (VPR CoW/Barrier trajectories, Lean 4 verified proofs, or local supervised shards) inside a sandboxed runner (`bwrap`/`Seatbelt`/`libkrun`).
   - Emit `TOPLOC` hashes for RLVR rollouts.
   - Update local weights via `NullSpaceEchelon` (`BiOrthPolar` after pre-polar right projection $M_\perp = M - (MQ^{(t)}){Q^{(t)}}^\top$ with `Ozaki-RNS`), incorporating leaky drift compensator $c_i^{(t)}$.
   - Record periodic step hashes (every `K / 16` steps) into a Blake3 Merkle tree (`checkpoint_tree_root`) to enable $O(\log K)$ `Verde` bisection if challenged.
4. **Compress & Generate Proof:**
   - Form $u_i = (W^{(t_{\text{base}})} - W_i^{(t,K)}) + e_i$.
   - Apply codec $\mathcal{C}_k$ (`SparseLoCo` Top-$k$ + INT8 or LoRA INT8 or `DeMo` DCT), then apply post-compression projection $P_\perp^{(t)}$ via `Ozaki-RNS` to obtain $\widehat{\Delta}_i^{(t)}$ and updated residual $e_i^{(t+1)} = (u_i - \widehat{\Delta}_i^{(t)}) P_\perp^{(t)}$.
   - Project training-batch hidden activations via $R_{\text{cross}}$ to produce `wiregate_vec` (`256 B`).
   - Invoke the `abzu-stwo::zk_nullspace` prover (`~100–149 ms`) producing `zk_proof` bound to `delta_blob_root`, `protected_basis_root`, `wiregate_procrustes_root`, and `wiregate_vec`.
5. **Commit → Reveal:** Broadcast `DeltaCommitFrame` before `T_commit`; upon commit window close, stream `NeoDeltaEnvelope` + `DeltaBlob` chunks over `abzu-mesh`.

---

## 5. Aggregator Admission & Consensus State Machine (`neo-aggregator`)

Aggregators are **untrusted-by-default replicated peers** (every output is deterministically recomputable from the admitted envelope set $\mathcal{A}_t$ and later checked by Layer 6 Verifiers).

### 5.1 Pre-Admission Gate (Fail-Closed, Order-Optimized by Cost)
For each incoming `NeoDeltaEnvelope`, execute checks in strict ascending cost order—dropping immediately on first failure with a logged `RejectReason`:

| Order | Check | Approx Cost | Reject Code |
| :---: | :--- | :---: | :--- |
| 1 | Staleness check: `0 <= t - base_epoch_id <= tau_max` | `<1 µs` | `ERR_STALE_EPOCH` |
| 2 | Prior `DeltaCommitFrame` match (`commit_hash` valid & pre-cutoff) | `<5 µs` | `ERR_UNCOMMITTED_OR_LATE` |
| 3 | PQ signature (`Ed25519+ML-DSA-65` / `SLH-DSA`) + Biscuit grant validity | `0.1–2 ms` | `ERR_AUTH_OR_GRANT` |
| 4 | `DeltaBlob` Blake3 Merkle root matches `delta_blob_root` + rank/size bounds | `~0.2 ms` | `ERR_BLOB_DIGEST` |
| 5 | **`ZkNullSpaceWireGateProof` verification** (`abzu-stwo::zk_nullspace::verify`) | **`0.45–0.48 ms`** | `ERR_ZK_INVARIANT_FAIL` |
| 6 | **`WireGate` + `Latent-Firewall`** 2-tier semantic check on `wiregate_vec` | `0.1–31 ms` | `ERR_SEMANTIC_FIREWALL` |
| 7 | `TOPLOC` / `VPR` receipt signature & schema check (if RLVR epoch) | `~1 ms` | `ERR_ROLLOUT_INTEGRITY` |

### 5.2 Robust Consensus Merge (`ClippedGossip` + `GT-PD-L` + Outer Momentum)
Once `sum(weight(A_t)) >= min_quorum_weight` OR `now >= T_epoch_close` (with `|A_t| >= min_workers`):

1. **Deterministic Ordering:** Sort $\mathcal{A}_t$ lexicographically by `worker_id` so every aggregator produces bit-identical merge results (using `Ozaki-RNS` / deterministic FP32 reduction).
2. **Robust Center:** Compute coordinate-wise median $m_t = \mathrm{CoordMedian}(\{\widehat{\Delta}_i\}_{i \in \mathcal{A}_t})$, then project $m_t \leftarrow m_t P_\perp^{(t)}$.
3. **Self-Centered Clipping:** Compute median absolute deviation $\mathrm{MAD}_t = \mathrm{median}_i \|\widehat{\Delta}_i - m_t\|_F$, set $\rho_t = 2.0 \cdot \mathrm{MAD}_t$ (floored by `rho_min`), and clip:
   $$\widetilde{\Delta}_i = m_t + (\widehat{\Delta}_i - m_t) \cdot \min\!\left(1,\, \frac{\rho_t}{\|\widehat{\Delta}_i - m_t\|_F}\right)$$
4. **Staleness & Trust Weighting:** Combine with staleness weight $\gamma(t - t_{\text{base}, i})$ and historical trust weight $\theta_i^{(t)} \in [0.1, 1.0]$ (decayed on prior rejected envelopes, restored slowly on promoted epochs):
   $$\bar{\Delta}^{(t)} = \frac{\sum_{i \in \mathcal{A}_t} \gamma(\tau_i)\,\theta_i^{(t)}\,\widetilde{\Delta}_i}{\sum_{i \in \mathcal{A}_t} \gamma(\tau_i)\,\theta_i^{(t)}}$$
5. **Outer Step & Candidate Emission:** Apply outer Nesterov (or outer Muon in Regime II) to form $W_{\text{cand}}^{(t+1)}$, broadcast `CandidateEpochBundle` (containing `W_cand_root`, Merkle root of $\mathcal{A}_t$, all `zk_proof` digests, and $\bar{\Delta}^{(t)}$ digest for worker $c_i$ leaky updates) to the Layer 6 Verifier Committee.

---

## 6. Conformance & Failure Handling

- **Zero-Unorthogonalized-Sum Rule:** Implementations MUST reject any configuration attempting to merge specialist LoRAs across disjoint workers without an active pinned basis $Q^{(t)}$ (unless explicitly running the `B1` negative control arm).
- **Consolidation Trigger:** When `basis_rank_k / d_in > 0.35`, the Verifier Committee sets `EpochAnchor.mode = ConsolidationReplayKl`, pausing new specialist intake for one scheduled on-policy `replay_kl` distillation epoch that compacts $Q^{(t)}$ back to core anchor + safety vectors.
- **No Self-Promotion:** Aggregators NEVER write canonical `EpochAnchor(t+1)`. Only a `2k > n` PQ-signed `PromotedCheckpointReceipt` from Layer 6 advances the canonical epoch.
