#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const PROTOCOL_VERSION: u16 = 1;
pub const WIREGATE_DIM: usize = 64;
pub const M31_PRIME: u32 = (1u32 << 31) - 1;
pub const DEFAULT_MAX_STALENESS: u64 = 3;
pub const DEFAULT_STALENESS_ALPHA: f64 = 0.5;
pub const DEFAULT_LEAK_BOUND: f64 = 1e-5;
pub const DEFAULT_BASIS_RANK_BUDGET: f64 = 0.35;
pub const DEFAULT_LEAKY_GT_NU: f64 = 0.25;
pub const DEFAULT_CLIP_MAD_MULT: f64 = 2.0;

pub type Digest32 = [u8; 32];

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtocolError {
    #[error("assumption tier downgrade rejected: {current:?} -> {requested:?}")]
    AssumptionTierDowngrade {
        current: AssumptionTier,
        requested: AssumptionTier,
    },
    #[error("non-finite float in canonical encoding")]
    NonFiniteFloat,
    #[error("invalid wiregate vector length: expected {WIREGATE_DIM}, got {0}")]
    InvalidWireGateDim(usize),
    #[error("non-canonical M31 element: {0} >= {M31_PRIME}")]
    NonCanonicalM31(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AssumptionTier {
    T0Classical = 0,
    T1LatticePq = 1,
    T2HashPqai = 2,
    T3InfoTheoreticOtp = 3,
}

impl AssumptionTier {
    pub fn check_monotonic(self, next: Self) -> Result<(), ProtocolError> {
        if next < self {
            return Err(ProtocolError::AssumptionTierDowngrade {
                current: self,
                requested: next,
            });
        }
        Ok(())
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EpochMode {
    Normal = 0,
    ConsolidationReplayKl = 1,
}

impl EpochMode {
    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DeltaCodec {
    LoraInt8 = 0,
    SparseLoCoTopK = 1,
    DemoDct = 2,
    StreamingChunk = 3,
}

impl DeltaCodec {
    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PqSignatureScheme {
    Ed25519MlDsa65 = 1,
    SlhDsaSha2128f = 2,
    TriSigned = 3,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqSignature {
    pub scheme: PqSignatureScheme,
    pub signer_id: Digest32,
    pub ed25519_sig: Option<Vec<u8>>,
    pub ml_dsa_65_sig: Option<Vec<u8>>,
    pub slh_dsa_128f_sig: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpochAnchor {
    pub protocol_version: u16,
    pub epoch_id: u64,
    pub assumption_tier: AssumptionTier,
    pub mode: EpochMode,
    pub base_weights_root: Digest32,
    pub protected_basis_root: Digest32,
    pub basis_rank_k: u32,
    pub wiregate_procrustes_root: Digest32,
    pub wiregate_ref_centroid: Vec<f32>,
    pub leak_bound_b: f64,
    pub wire_bound_b: f64,
    pub challenge_seed: Digest32,
    pub min_quorum_weight: u64,
    pub max_epoch_window_secs: u64,
    pub quorum_signatures: Vec<PqSignature>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaCommitFrame {
    pub epoch_id: u64,
    pub worker_id: Digest32,
    pub commit_hash: Digest32,
    pub pq_sig: PqSignature,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullDeltaDeclaration {
    pub num_layers: u32,
    pub commitment: Digest32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeoDeltaEnvelope {
    pub epoch_id: u64,
    pub base_epoch_id: u64,
    pub worker_id: Digest32,
    pub commit_nonce: Digest32,
    pub biscuit_grant: Vec<u8>,
    pub local_steps_k: u32,
    pub dataset_commit: Digest32,
    pub toploc_digests: Vec<Digest32>,
    pub checkpoint_tree_root: Digest32,
    pub codec: DeltaCodec,
    pub delta_blob_root: Digest32,
    pub ef_residual_commit: Digest32,
    pub wiregate_vec: Vec<f32>,
    pub zk_proof: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_delta: Option<FullDeltaDeclaration>,
    pub pq_sig: PqSignature,
}

impl NeoDeltaEnvelope {
    pub fn commit_root(&self) -> Digest32 {
        delta_commit_root(&self.delta_blob_root, self.full_delta.as_ref())
    }
}

pub fn delta_commit_root(
    delta_blob_root: &Digest32,
    full_delta: Option<&FullDeltaDeclaration>,
) -> Digest32 {
    let Some(full) = full_delta else {
        return *delta_blob_root;
    };
    let mut buf = Vec::with_capacity(68);
    buf.extend_from_slice(delta_blob_root);
    buf.extend_from_slice(&full.num_layers.to_le_bytes());
    buf.extend_from_slice(&full.commitment);
    hash_domain(b"neo.v2.commit_root", &buf)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkNullSpacePublicInputs {
    pub epoch_id: u64,
    pub delta_blob_root: Digest32,
    pub protected_basis_root: Digest32,
    pub wiregate_procrustes_root: Digest32,
    pub wiregate_vec_q31: Vec<u32>,
    pub leak_bound_q31: u64,
    pub wire_bound_q31: u64,
}

impl ZkNullSpacePublicInputs {
    pub fn validate_canonical(&self) -> Result<(), ProtocolError> {
        if self.wiregate_vec_q31.len() != WIREGATE_DIM {
            return Err(ProtocolError::InvalidWireGateDim(
                self.wiregate_vec_q31.len(),
            ));
        }
        for &v in &self.wiregate_vec_q31 {
            if v >= M31_PRIME {
                return Err(ProtocolError::NonCanonicalM31(v));
            }
        }
        Ok(())
    }

    pub fn canonical_digest(&self) -> Result<Digest32, ProtocolError> {
        self.validate_canonical()?;
        let mut buf = Vec::with_capacity(8 + 32 * 3 + 4 * WIREGATE_DIM + 16);
        buf.extend_from_slice(&self.epoch_id.to_le_bytes());
        buf.extend_from_slice(&self.delta_blob_root);
        buf.extend_from_slice(&self.protected_basis_root);
        buf.extend_from_slice(&self.wiregate_procrustes_root);
        for &v in &self.wiregate_vec_q31 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.leak_bound_q31.to_le_bytes());
        buf.extend_from_slice(&self.wire_bound_q31.to_le_bytes());
        Ok(hash_domain(b"neo.v1.zk_public_inputs", &buf))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RejectReason {
    ErrStaleEpoch,
    ErrUncommittedOrLate,
    ErrAuthOrGrant,
    ErrBlobDigest,
    ErrZkInvariantFail,
    ErrSemanticFirewall,
    ErrRolloutIntegrity,
    ErrUnorthogonalizedSumForbidden,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PromotionDecision {
    Promote,
    Reject,
    HaltRefreshHoldout,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionGateVerdict {
    pub epoch_id: u64,
    pub candidate_weights_root: Digest32,
    pub holdout_bits_billed: f64,
    pub mdl_description_bits: f64,
    pub eb_mdl_lcb: f64,
    pub core_fallback_lcb: f64,
    pub matched_progress_replay_kl: f64,
    pub discriminant_safety_retention: f64,
    pub wiregate_candidate_drift: f64,
    pub tpm_nv_counter: u64,
    pub decision: PromotionDecision,
}

/// Canonical domain-separated BLAKE3-256: `BLAKE3(domain || 0x00 || payload)`.
pub fn hash_domain(domain: &[u8], payload: &[u8]) -> Digest32 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&[0u8]);
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

/// Canonical RFC-001 §3.2 commit hash:
/// `BLAKE3("neo.v1.commit" || 0x00 || worker_id || epoch_id_le8 || delta_blob_root || commit_nonce)`.
pub fn compute_commit_hash(
    worker_id: &Digest32,
    epoch_id: u64,
    delta_blob_root: &Digest32,
    commit_nonce: &Digest32,
) -> Digest32 {
    let mut buf = Vec::with_capacity(32 + 8 + 32 + 32);
    buf.extend_from_slice(worker_id);
    buf.extend_from_slice(&epoch_id.to_le_bytes());
    buf.extend_from_slice(delta_blob_root);
    buf.extend_from_slice(commit_nonce);
    hash_domain(b"neo.v1.commit", &buf)
}

/// Canonical binary Merkle root over 32-byte leaves using BLAKE3-256.
pub fn merkle_root(leaves: &[Digest32]) -> Digest32 {
    if leaves.is_empty() {
        return hash_domain(b"neo.v1.merkle.empty", &[]);
    }
    let mut level: Vec<Digest32> = leaves
        .iter()
        .map(|leaf| hash_domain(b"neo.v1.merkle.leaf", leaf))
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            let mut cat = [0u8; 64];
            cat[..32].copy_from_slice(&pair[0]);
            if pair.len() == 2 {
                cat[32..].copy_from_slice(&pair[1]);
            } else {
                cat[32..].copy_from_slice(&pair[0]);
            }
            next.push(hash_domain(b"neo.v1.merkle.node", &cat));
        }
        level = next;
    }
    level[0]
}

fn canonical_f32_bits(v: f32) -> Result<[u8; 4], ProtocolError> {
    if !v.is_finite() {
        return Err(ProtocolError::NonFiniteFloat);
    }
    let normalized = if v == 0.0 { 0.0f32 } else { v };
    Ok(normalized.to_le_bytes())
}

fn canonical_f64_bits(v: f64) -> Result<[u8; 8], ProtocolError> {
    if !v.is_finite() {
        return Err(ProtocolError::NonFiniteFloat);
    }
    let normalized = if v == 0.0 { 0.0f64 } else { v };
    Ok(normalized.to_le_bytes())
}

/// Canonical deterministic signing digest for an `EpochAnchor` (excluding signatures).
pub fn anchor_signing_digest(anchor: &EpochAnchor) -> Result<Digest32, ProtocolError> {
    if anchor.wiregate_ref_centroid.len() != WIREGATE_DIM {
        return Err(ProtocolError::InvalidWireGateDim(
            anchor.wiregate_ref_centroid.len(),
        ));
    }
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(&anchor.protocol_version.to_le_bytes());
    buf.extend_from_slice(&anchor.epoch_id.to_le_bytes());
    buf.push(anchor.assumption_tier.as_u8());
    buf.push(anchor.mode.as_u8());
    buf.extend_from_slice(&anchor.base_weights_root);
    buf.extend_from_slice(&anchor.protected_basis_root);
    buf.extend_from_slice(&anchor.basis_rank_k.to_le_bytes());
    buf.extend_from_slice(&anchor.wiregate_procrustes_root);
    for &x in &anchor.wiregate_ref_centroid {
        buf.extend_from_slice(&canonical_f32_bits(x)?);
    }
    buf.extend_from_slice(&canonical_f64_bits(anchor.leak_bound_b)?);
    buf.extend_from_slice(&canonical_f64_bits(anchor.wire_bound_b)?);
    buf.extend_from_slice(&anchor.challenge_seed);
    buf.extend_from_slice(&anchor.min_quorum_weight.to_le_bytes());
    buf.extend_from_slice(&anchor.max_epoch_window_secs.to_le_bytes());
    Ok(hash_domain(b"neo.v1.anchor", &buf))
}

/// Canonical deterministic signing digest for a `DeltaCommitFrame` (excluding signature).
pub fn commit_frame_signing_digest(frame: &DeltaCommitFrame) -> Digest32 {
    let mut buf = Vec::with_capacity(8 + 32 + 32);
    buf.extend_from_slice(&frame.epoch_id.to_le_bytes());
    buf.extend_from_slice(&frame.worker_id);
    buf.extend_from_slice(&frame.commit_hash);
    hash_domain(b"neo.v1.commit_frame", &buf)
}

/// Canonical deterministic signing digest for a `NeoDeltaEnvelope` (excluding signature).
pub fn envelope_signing_digest(env: &NeoDeltaEnvelope) -> Result<Digest32, ProtocolError> {
    if env.wiregate_vec.len() != WIREGATE_DIM {
        return Err(ProtocolError::InvalidWireGateDim(env.wiregate_vec.len()));
    }
    let toploc_root = merkle_root(&env.toploc_digests);
    let biscuit_hash = hash_domain(b"neo.v1.biscuit", &env.biscuit_grant);
    let zk_hash = hash_domain(b"neo.v1.zk_proof", &env.zk_proof);

    let mut buf = Vec::with_capacity(640);
    buf.extend_from_slice(&env.epoch_id.to_le_bytes());
    buf.extend_from_slice(&env.base_epoch_id.to_le_bytes());
    buf.extend_from_slice(&env.worker_id);
    buf.extend_from_slice(&env.commit_nonce);
    buf.extend_from_slice(&biscuit_hash);
    buf.extend_from_slice(&env.local_steps_k.to_le_bytes());
    buf.extend_from_slice(&env.dataset_commit);
    buf.extend_from_slice(&toploc_root);
    buf.extend_from_slice(&env.checkpoint_tree_root);
    buf.push(env.codec.as_u8());
    buf.extend_from_slice(&env.delta_blob_root);
    buf.extend_from_slice(&env.ef_residual_commit);
    for &x in &env.wiregate_vec {
        buf.extend_from_slice(&canonical_f32_bits(x)?);
    }
    buf.extend_from_slice(&zk_hash);
    if let Some(full) = &env.full_delta {
        buf.extend_from_slice(&full.num_layers.to_le_bytes());
        buf.extend_from_slice(&full.commitment);
        return Ok(hash_domain(b"neo.v2.envelope", &buf));
    }
    Ok(hash_domain(b"neo.v1.envelope", &buf))
}

/// Deterministic signed fixed-point quantization into canonical `M31` field element `[0, 2^31 - 2]`.
pub fn quantize_f32_to_m31(val: f32, scale: f64) -> Result<u32, ProtocolError> {
    if !val.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return Err(ProtocolError::NonFiniteFloat);
    }
    let scaled = (f64::from(val) * scale).round();
    let max_mag = (M31_PRIME / 2) as i64;
    let clamped = (scaled as i64).clamp(-max_mag, max_mag);
    let p = i64::from(M31_PRIME);
    let rem = ((clamped % p) + p) % p;
    Ok(rem as u32)
}

pub fn quantize_wiregate_q31(vec: &[f32], scale: f64) -> Result<Vec<u32>, ProtocolError> {
    if vec.len() != WIREGATE_DIM {
        return Err(ProtocolError::InvalidWireGateDim(vec.len()));
    }
    vec.iter().map(|&v| quantize_f32_to_m31(v, scale)).collect()
}

pub fn quantize_bound_q31(bound: f64, scale: f64) -> Result<u64, ProtocolError> {
    if !bound.is_finite() || bound < 0.0 || !scale.is_finite() || scale <= 0.0 {
        return Err(ProtocolError::NonFiniteFloat);
    }
    Ok((bound * scale).round().max(0.0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assumption_tier_monotonicity_enforced() {
        assert!(AssumptionTier::T1LatticePq
            .check_monotonic(AssumptionTier::T1LatticePq)
            .is_ok());
        assert!(AssumptionTier::T1LatticePq
            .check_monotonic(AssumptionTier::T2HashPqai)
            .is_ok());
        assert!(AssumptionTier::T2HashPqai
            .check_monotonic(AssumptionTier::T3InfoTheoreticOtp)
            .is_ok());
        assert_eq!(
            AssumptionTier::T2HashPqai.check_monotonic(AssumptionTier::T1LatticePq),
            Err(ProtocolError::AssumptionTierDowngrade {
                current: AssumptionTier::T2HashPqai,
                requested: AssumptionTier::T1LatticePq,
            })
        );
    }

    #[test]
    fn commit_hash_is_deterministic_and_sensitive() {
        let w = [1u8; 32];
        let b = [2u8; 32];
        let n = [3u8; 32];
        let h1 = compute_commit_hash(&w, 7, &b, &n);
        let h2 = compute_commit_hash(&w, 7, &b, &n);
        let h3 = compute_commit_hash(&w, 8, &b, &n);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn merkle_root_handles_empty_single_odd_and_even() {
        let e = merkle_root(&[]);
        let a = [0xAA; 32];
        let b = [0xBB; 32];
        let c = [0xCC; 32];
        let r1 = merkle_root(&[a]);
        let r2 = merkle_root(&[a, b]);
        let r3 = merkle_root(&[a, b, c]);
        let r3_swapped = merkle_root(&[b, a, c]);
        assert_ne!(e, r1);
        assert_ne!(r1, r2);
        assert_ne!(r2, r3);
        assert_ne!(r3, r3_swapped);
    }

    #[test]
    fn negative_zero_canonicalizes_identically_to_positive_zero() {
        let mut env1 = sample_envelope();
        let mut env2 = sample_envelope();
        env1.wiregate_vec[0] = 0.0;
        env2.wiregate_vec[0] = -0.0;
        assert_eq!(
            envelope_signing_digest(&env1).unwrap(),
            envelope_signing_digest(&env2).unwrap()
        );
    }

    #[test]
    fn non_finite_float_rejected() {
        let mut env = sample_envelope();
        env.wiregate_vec[5] = f32::NAN;
        assert_eq!(
            envelope_signing_digest(&env),
            Err(ProtocolError::NonFiniteFloat)
        );
    }

    #[test]
    fn m31_quantization_is_canonical() {
        let pos = quantize_f32_to_m31(0.25, 1024.0).unwrap();
        let neg = quantize_f32_to_m31(-0.25, 1024.0).unwrap();
        assert_eq!(pos, 256);
        assert_eq!(neg, M31_PRIME - 256);
        assert!(pos < M31_PRIME && neg < M31_PRIME);
        assert_eq!((u64::from(pos) + u64::from(neg)) % u64::from(M31_PRIME), 0);
    }

    fn sample_envelope() -> NeoDeltaEnvelope {
        NeoDeltaEnvelope {
            epoch_id: 1,
            base_epoch_id: 1,
            worker_id: [1u8; 32],
            commit_nonce: [2u8; 32],
            biscuit_grant: b"grant-v1".to_vec(),
            local_steps_k: 64,
            dataset_commit: [3u8; 32],
            toploc_digests: vec![[4u8; 32]],
            checkpoint_tree_root: [5u8; 32],
            codec: DeltaCodec::SparseLoCoTopK,
            delta_blob_root: [6u8; 32],
            ef_residual_commit: [7u8; 32],
            wiregate_vec: vec![0.125f32; WIREGATE_DIM],
            zk_proof: vec![0xDE, 0xAD, 0xBE, 0xEF],
            full_delta: None,
            pq_sig: PqSignature {
                scheme: PqSignatureScheme::Ed25519MlDsa65,
                signer_id: [1u8; 32],
                ed25519_sig: None,
                ml_dsa_65_sig: None,
                slh_dsa_128f_sig: None,
            },
        }
    }

    #[test]
    fn full_delta_declaration_is_signed_and_absent_means_v1() {
        let v1 = sample_envelope();
        assert_eq!(v1.commit_root(), v1.delta_blob_root);
        assert!(!serde_json::to_string(&v1).unwrap().contains("full_delta"));
        let mut v2 = v1.clone();
        v2.full_delta = Some(FullDeltaDeclaration {
            num_layers: 36,
            commitment: [9; 32],
        });
        let mut other = v2.clone();
        other.full_delta = Some(FullDeltaDeclaration {
            num_layers: 35,
            commitment: [9; 32],
        });
        let digests = [&v1, &v2, &other].map(|e| envelope_signing_digest(e).unwrap());
        assert!(digests[0] != digests[1] && digests[1] != digests[2]);
        assert_ne!(v2.commit_root(), v1.commit_root());
        assert_ne!(v2.commit_root(), other.commit_root());
    }
}
