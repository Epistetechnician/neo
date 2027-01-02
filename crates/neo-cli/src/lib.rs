#![forbid(unsafe_code)]

//! Epoch receipt bundle schema, live `neo-node` epoch execution, and standalone offline
//! `neo-verify` verifier (Phase 1–2 Rust↔Python bridge & external replication bundle).

use neo_aggregator::{
    AdmissionPolicy, AdmittedDelta, AggregatorState, ClippedGossipConfig, EpochAdmissions,
    ProtectedBasisMatrix, SubmissionBundle, WorkerRegistration,
};
use neo_custody::{
    CustodyProvider, DeterministicPqSigAggAdapter, HoldoutEntry, HoldoutLedger,
    NullSpaceProofWitness, PqKeypair, PqPublicIdentity, PqSigAggPolicy, PqSigAggReceipt,
    PqSigAggStatement, PqSigAggVerifier, UpdateProofEngine,
};
use neo_governor::{
    compute_marginal_attribution, evaluate_promotion, AttributionConfig, CandidateEvalInput,
    PromotionThresholds, WorkerAttribution, WorkerContribution,
};
use neo_protocol::{
    commit_frame_signing_digest, compute_commit_hash, delta_commit_root, envelope_signing_digest,
    hash_domain, quantize_bound_q31, quantize_wiregate_q31, AssumptionTier, DeltaCodec,
    DeltaCommitFrame, Digest32, EpochAnchor, EpochMode, FullDeltaDeclaration, NeoDeltaEnvelope,
    PqSignature, PromotionGateVerdict, ZkNullSpacePublicInputs, PROTOCOL_VERSION, WIREGATE_DIM,
};
use neo_stark::bound_delta::{
    prove_bound_delta, verify_bound_delta, BoundDeltaPolicy, BoundLayerPolicy,
    BoundMultiLayerProof, LayerShape,
};
use neo_stark::freivalds::{
    prove_full_matrix_nullspace_stark, verify_full_matrix_nullspace_stark,
    FreivaldsFullMatrixProof, LayerDeltaRef, LEGACY_SOUNDNESS_LABEL,
};
use neo_stark::StarkUpdateProofEngine;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod final_weights;
pub mod leak_rounding;

#[derive(Debug, Error)]
pub enum CliError {
    #[error("invalid epoch input: {0}")]
    InvalidInput(String),
    #[error("verification failed: {0}")]
    VerificationFailed(String),
}

/// JSON input produced by Python `neo_worker` (or any external worker fleet) for a live epoch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerSubmissionInput {
    pub worker_index: u8,
    pub trust_weight: f64,
    pub delta_values: Vec<f64>,
    pub wiregate_vec: Vec<f32>,
    pub local_steps_k: u32,
    pub measured_leak_sq: f64,
    pub measured_wire_drift: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochRunRequest {
    pub epoch_id: u64,
    pub assumption_tier: AssumptionTier,
    pub d_out: usize,
    pub d_in: usize,
    pub basis_rank_k: usize,
    /// Flattened `(d_in * basis_rank_k)` row-major protected basis `Q`.
    pub q_row_major: Vec<f64>,
    pub wiregate_ref_centroid: Vec<f32>,
    pub leak_bound_b: f64,
    pub wire_bound_b: f64,
    pub submissions: Vec<WorkerSubmissionInput>,
    pub paired_holdout_diffs: Vec<f64>,
    #[serde(default)]
    pub paired_pre_scores: Option<Vec<f64>>,
    #[serde(default)]
    pub core_pre_scores: Option<Vec<f64>>,
    pub core_fallback_diffs: Vec<f64>,
    pub holdout_grad: Vec<f64>,
    pub mdl_description_bits: f64,
    pub matched_progress_replay_kl: f64,
    pub discriminant_safety_retention: f64,
    pub wiregate_candidate_drift: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedWorkerRecord {
    pub worker_index: u8,
    pub public_identity: PqPublicIdentity,
    pub commit_frame: DeltaCommitFrame,
    pub envelope: NeoDeltaEnvelope,
    pub delta_blob_root_hex: String,
    pub admitted: bool,
    pub reject_reason: Option<String>,
    #[serde(default)]
    pub freivalds_proof: Option<FreivaldsFullMatrixProof>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_delta_proof: Option<BoundMultiLayerProof>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keccak_wots_pk_root: Option<Digest32>,
}

/// Self-contained, offline-verifiable Epoch Receipt Bundle (`neo-verify` input).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochReceiptBundle {
    pub protocol_version: u16,
    pub anchor: EpochAnchor,
    pub q31_scale: f64,
    pub coordinator_identity: PqPublicIdentity,
    pub worker_records: Vec<VerifiedWorkerRecord>,
    pub admitted_count: usize,
    pub clipped_count: usize,
    pub candidate_weights_root: Digest32,
    pub post_merge_orth_leak_sq: f64,
    pub promotion_verdict: PromotionGateVerdict,
    pub holdout_receipts: Vec<HoldoutEntry>,
    pub payouts: Vec<WorkerAttribution>,
    #[serde(default)]
    pub freivalds_d_out: usize,
    #[serde(default)]
    pub freivalds_d_in: usize,
    #[serde(default)]
    pub freivalds_rank_k: usize,
    #[serde(default)]
    pub freivalds_q_i32: Vec<i32>,
    #[serde(default)]
    pub freivalds_max_leak_sq: u32,
    #[serde(default)]
    pub freivalds_max_wire_sq: u32,
    #[serde(default)]
    pub freivalds_epoch_root: Digest32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_sig_agg_receipt: Option<PqSigAggReceipt>,
    pub bundle_digest: Digest32,
    pub coordinator_sig: PqSignature,
}

pub const DEV_COORDINATOR_SEED: Digest32 = [0xC0; 32];

fn env_flag_enabled(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn decode_seed_bytes(raw: &[u8]) -> Result<Digest32, CliError> {
    let seed = if raw.len() == 32 {
        let mut out = [0u8; 32];
        out.copy_from_slice(raw);
        out
    } else {
        let text = std::str::from_utf8(raw)
            .map_err(|_| {
                CliError::InvalidInput(
                    "coordinator seed file must be 32 raw bytes or 64 hex chars".into(),
                )
            })?
            .trim();
        let decoded = hex::decode(text).map_err(|_| {
            CliError::InvalidInput(
                "coordinator seed file must be 32 raw bytes or 64 hex chars".into(),
            )
        })?;
        if decoded.len() != 32 {
            return Err(CliError::InvalidInput(
                "coordinator seed must decode to exactly 32 bytes".into(),
            ));
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&decoded);
        out
    };
    if seed == DEV_COORDINATOR_SEED {
        return Err(CliError::InvalidInput(
            "refusing hardcoded dev coordinator seed".into(),
        ));
    }
    if seed.iter().all(|b| *b == seed[0]) {
        return Err(CliError::InvalidInput(
            "refusing degenerate constant coordinator seed".into(),
        ));
    }
    Ok(seed)
}

pub fn load_coordinator_keypair_from_seed_file(
    path: &std::path::Path,
) -> Result<PqKeypair, CliError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| {
        CliError::InvalidInput(format!(
            "failed to stat coordinator seed {}: {e}",
            path.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(CliError::InvalidInput(format!(
            "coordinator seed {} must be a regular non-symlink file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(CliError::InvalidInput(format!(
                "coordinator seed {} must not be group/world accessible (expected 0600 or 0400)",
                path.display()
            )));
        }
    }
    let raw = std::fs::read(path).map_err(|e| {
        CliError::InvalidInput(format!(
            "failed to read coordinator seed {}: {e}",
            path.display()
        ))
    })?;
    let seed = decode_seed_bytes(&raw)?;
    Ok(PqKeypair::from_seed(seed))
}

pub fn resolve_coordinator_keypair() -> Result<PqKeypair, CliError> {
    let require_pinned = env_flag_enabled("NEO_REQUIRE_PINNED_COORDINATOR");
    match std::env::var("NEO_COORDINATOR_SEED_FILE") {
        Ok(raw) if !raw.trim().is_empty() => {
            load_coordinator_keypair_from_seed_file(std::path::Path::new(raw.trim()))
        }
        _ if require_pinned => Err(CliError::InvalidInput(
            "NEO_COORDINATOR_SEED_FILE is required when NEO_REQUIRE_PINNED_COORDINATOR is set"
                .into(),
        )),
        _ => Ok(PqKeypair::from_seed(DEV_COORDINATOR_SEED)),
    }
}

pub fn verify_pinned_coordinator_ed25519_pk(
    bundle: &EpochReceiptBundle,
    expected_pk_hex: &str,
) -> Result<(), CliError> {
    let expected = hex::decode(expected_pk_hex.trim()).map_err(|_| {
        CliError::VerificationFailed("NEO_PINNED_COORDINATOR_ED25519_PK must be valid hex".into())
    })?;
    if expected.len() != 32 {
        return Err(CliError::VerificationFailed(
            "NEO_PINNED_COORDINATOR_ED25519_PK must be 32 bytes (64 hex chars)".into(),
        ));
    }
    let dev_pk = PqKeypair::from_seed(DEV_COORDINATOR_SEED)
        .public_identity()
        .ed25519_pk
        .clone();
    if expected == dev_pk {
        return Err(CliError::VerificationFailed(
            "refusing hardcoded dev coordinator Ed25519 public key".into(),
        ));
    }
    if bundle.coordinator_identity.ed25519_pk != expected {
        return Err(CliError::VerificationFailed(
            "coordinator Ed25519 public key does not match pinned key".into(),
        ));
    }
    Ok(())
}

pub const BOUND_DELTA_LABEL: &str = "bound-delta-v3";

impl EpochReceiptBundle {
    pub fn delta_soundness(&self) -> &'static str {
        let mut admitted = self.worker_records.iter().filter(|r| r.admitted).peekable();
        if admitted.peek().is_some() && admitted.all(|r| r.envelope.full_delta.is_some()) {
            BOUND_DELTA_LABEL
        } else {
            LEGACY_SOUNDNESS_LABEL
        }
    }

    fn bound_delta_policy(&self) -> BoundDeltaPolicy {
        BoundDeltaPolicy {
            layers: vec![BoundLayerPolicy {
                shape: LayerShape {
                    d_out: self.freivalds_d_out,
                    d_in: self.freivalds_d_in,
                    basis_rank_k: self.freivalds_rank_k,
                },
                q_row_major: self.freivalds_q_i32.clone(),
            }],
            max_layer_leak_sq: u64::from(self.freivalds_max_leak_sq),
            max_row_leak_sq: u64::from(self.freivalds_max_leak_sq),
        }
    }
}

fn bound_delta_context(
    epoch_id: u64,
    worker_id: &Digest32,
    delta_blob_root: &Digest32,
    protected_basis_root: &Digest32,
) -> Digest32 {
    let mut buf = Vec::with_capacity(104);
    buf.extend_from_slice(&epoch_id.to_le_bytes());
    buf.extend_from_slice(worker_id);
    buf.extend_from_slice(delta_blob_root);
    buf.extend_from_slice(protected_basis_root);
    hash_domain(b"neo.v3.bundle.bound_delta", &buf)
}

fn verify_record_bound_delta(
    bundle: &EpochReceiptBundle,
    policy: &BoundDeltaPolicy,
    rec: &VerifiedWorkerRecord,
) -> Result<(), String> {
    let (declared, proof) = match (&rec.envelope.full_delta, &rec.bound_delta_proof) {
        (None, None) => return Ok(()),
        (Some(declared), Some(proof)) => (declared, proof),
        (Some(_), None) => return Err("declared delta commitment has no proof".into()),
        (None, Some(_)) => return Err("bound delta proof has no signed declaration".into()),
    };
    if declared.num_layers as usize != policy.layers.len() {
        return Err("declared layer count differs from bundle policy".into());
    }
    let context = bound_delta_context(
        rec.envelope.epoch_id,
        &rec.envelope.worker_id,
        &rec.envelope.delta_blob_root,
        &bundle.anchor.protected_basis_root,
    );
    verify_bound_delta(proof, &context, &declared.commitment, policy).map_err(|e| e.to_string())
}

const FREIVALDS_QUANT_SCALE: f64 = 64.0;

fn quantize_matrix_i32(vals: &[f64]) -> Vec<i32> {
    vals.iter()
        .map(|&v| {
            let s = (v * FREIVALDS_QUANT_SCALE).round();
            s.clamp(-2048.0, 2048.0) as i32
        })
        .collect()
}

fn quantize_wire_diff_i32(wire: &[f32], centroid: &[f32]) -> Vec<i32> {
    wire.iter()
        .zip(centroid.iter())
        .map(|(&w, &c)| {
            let s = ((f64::from(w) - f64::from(c)) * FREIVALDS_QUANT_SCALE).round();
            s.clamp(-2048.0, 2048.0) as i32
        })
        .collect()
}

fn compute_freivalds_bounds(
    d_out: usize,
    d_in: usize,
    k: usize,
    leak_bound_b: f64,
    wire_bound_b: f64,
) -> (u32, u32) {
    let scale4 = FREIVALDS_QUANT_SCALE.powi(4);
    let scaled_leak = (leak_bound_b.max(0.0) * scale4).ceil() as u64;
    let quant_allowance = (d_out as u64)
        .saturating_mul(k as u64)
        .saturating_mul(d_in as u64)
        .saturating_mul(128);
    let max_leak = scaled_leak
        .saturating_add(quant_allowance)
        .clamp(1024, (1u64 << 29) - 1) as u32;
    let scaled_wire = (wire_bound_b.max(0.0) * FREIVALDS_QUANT_SCALE.powi(2)).ceil() as u64;
    let max_wire = scaled_wire.clamp(1024, (1u64 << 29) - 1) as u32;
    (max_leak, max_wire)
}

pub fn compute_bundle_digest(bundle: &EpochReceiptBundle) -> Digest32 {
    let mut buf = Vec::new();
    buf.extend_from_slice(&bundle.protocol_version.to_le_bytes());
    buf.extend_from_slice(&bundle.anchor.epoch_id.to_le_bytes());
    buf.push(bundle.anchor.assumption_tier as u8);
    buf.extend_from_slice(&bundle.candidate_weights_root);
    buf.extend_from_slice(&(bundle.admitted_count as u64).to_le_bytes());
    buf.extend_from_slice(&(bundle.clipped_count as u64).to_le_bytes());
    let leak_q31 = quantize_bound_q31(bundle.post_merge_orth_leak_sq.max(0.0), bundle.q31_scale)
        .unwrap_or(u64::MAX);
    buf.extend_from_slice(&leak_q31.to_le_bytes());
    for rec in &bundle.worker_records {
        buf.push(rec.worker_index);
        buf.push(u8::from(rec.admitted));
        buf.extend_from_slice(&rec.commit_frame.commit_hash);
        buf.extend_from_slice(&rec.envelope.delta_blob_root);
    }
    for hr in &bundle.holdout_receipts {
        buf.extend_from_slice(&hr.entry_hash);
    }
    for p in &bundle.payouts {
        buf.extend_from_slice(&p.worker_id);
        buf.extend_from_slice(&p.share_bps.to_le_bytes());
    }
    buf.extend_from_slice(&bundle.freivalds_epoch_root);
    if let Some(agg) = &bundle.pq_sig_agg_receipt {
        buf.push(1);
        buf.extend_from_slice(&agg.statement_root);
        buf.extend_from_slice(&agg.l1_pp_root);
        buf.extend_from_slice(&agg.l2_pp_root);
        buf.extend_from_slice(&agg.wire_bytes.to_le_bytes());
    }
    if bundle
        .worker_records
        .iter()
        .any(|rec| rec.keccak_wots_pk_root.is_some())
    {
        buf.extend_from_slice(b"neo.v1.keccak_wots_pk_roots");
        for rec in &bundle.worker_records {
            if let Some(pk_root) = rec.keccak_wots_pk_root {
                buf.push(rec.worker_index);
                buf.extend_from_slice(&pk_root);
            }
        }
    }
    hash_domain(b"neo.v1.epoch_receipt_bundle", &buf)
}

/// Derives the canonical ordered PQ signature aggregation statements for all admitted
/// workers in an epoch bundle (`pk_root = keccak_wots_pk_root.unwrap_or(worker_id)`,
/// `msg_hash = envelope_signing_digest`).
pub fn epoch_admitted_pq_sig_statements(
    bundle: &EpochReceiptBundle,
) -> Result<Vec<PqSigAggStatement>, CliError> {
    let mut out = Vec::with_capacity(bundle.admitted_count);
    for rec in &bundle.worker_records {
        if rec.admitted {
            let msg_hash = envelope_signing_digest(&rec.envelope)
                .map_err(|e| CliError::VerificationFailed(e.to_string()))?;
            out.push(PqSigAggStatement {
                pk_root: rec.keccak_wots_pk_root.unwrap_or(rec.envelope.worker_id),
                msg_hash,
            });
        }
    }
    Ok(out)
}

/// Executes a full end-to-end Neo epoch (commit -> PQ/ZK/WireGate admission -> ClippedGossip
/// + GT-PD-L -> HoldoutLedger EB+MDL promotion -> anti-Sybil attribution -> PQ-signed bundle).
pub fn execute_epoch(req: &EpochRunRequest) -> Result<EpochReceiptBundle, CliError> {
    if req.wiregate_ref_centroid.len() != WIREGATE_DIM {
        return Err(CliError::InvalidInput(
            "wiregate_ref_centroid must have dim 64".into(),
        ));
    }
    let dim = req.d_out * req.d_in;
    if dim == 0 || req.q_row_major.len() != req.d_in * req.basis_rank_k {
        return Err(CliError::InvalidInput(
            "invalid matrix/basis dimensions".into(),
        ));
    }
    let engine = StarkUpdateProofEngine;
    let q_bytes: Vec<u8> = req
        .q_row_major
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let basis_root = hash_domain(b"neo.v1.protected_basis", &q_bytes);

    let anchor = EpochAnchor {
        protocol_version: PROTOCOL_VERSION,
        epoch_id: req.epoch_id,
        assumption_tier: req.assumption_tier,
        mode: EpochMode::Normal,
        base_weights_root: hash_domain(b"neo.v1.base_weights", &req.epoch_id.to_le_bytes()),
        protected_basis_root: basis_root,
        basis_rank_k: req.basis_rank_k as u32,
        wiregate_procrustes_root: hash_domain(b"neo.v1.procrustes", b"neo-v1"),
        wiregate_ref_centroid: req.wiregate_ref_centroid.clone(),
        leak_bound_b: req.leak_bound_b,
        wire_bound_b: req.wire_bound_b,
        challenge_seed: hash_domain(b"neo.v1.challenge", &req.epoch_id.to_le_bytes()),
        min_quorum_weight: 1,
        max_epoch_window_secs: 300,
        quorum_signatures: vec![],
    };

    let policy = AdmissionPolicy::default();
    let mut admissions = EpochAdmissions::new(anchor.clone(), policy.clone());
    let basis = ProtectedBasisMatrix {
        d_out: req.d_out,
        d_in: req.d_in,
        rank_k: req.basis_rank_k,
        q_row_major: req.q_row_major.clone(),
    };

    let q_i32 = quantize_matrix_i32(&req.q_row_major);
    let (freivalds_max_leak_sq, freivalds_max_wire_sq) = compute_freivalds_bounds(
        req.d_out,
        req.d_in,
        req.basis_rank_k,
        req.leak_bound_b,
        req.wire_bound_b,
    );

    let mut worker_records = Vec::new();
    let mut admitted_deltas = Vec::new();
    let mut contribs = Vec::new();
    let mut freivalds_root_acc = Vec::new();

    for sub in &req.submissions {
        if sub.delta_values.len() != dim || sub.wiregate_vec.len() != WIREGATE_DIM {
            return Err(CliError::InvalidInput(format!(
                "worker {} dimension mismatch",
                sub.worker_index
            )));
        }
        let kp = PqKeypair::from_seed([sub.worker_index.wrapping_add(17); 32]);
        admissions.register_worker(WorkerRegistration {
            identity: kp.public_identity().clone(),
            trust_weight: sub.trust_weight,
        });

        let blob: Vec<u8> = sub
            .delta_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let blob_root = hash_domain(b"neo.v1.delta_blob", &blob);
        let nonce = [sub.worker_index.wrapping_add(77); 32];
        let delta_i32 = quantize_matrix_i32(&sub.delta_values);
        let context = bound_delta_context(
            req.epoch_id,
            &kp.signer_id(),
            &blob_root,
            &anchor.protected_basis_root,
        );
        let (commitment, bound_delta_proof) = prove_bound_delta(
            &context,
            &[LayerDeltaRef {
                d_out: req.d_out,
                d_in: req.d_in,
                basis_rank_k: req.basis_rank_k,
                delta_row_major: &delta_i32,
                q_row_major: &q_i32,
            }],
        )
        .map_err(|e| CliError::InvalidInput(e.to_string()))?;
        let full_delta = Some(FullDeltaDeclaration {
            num_layers: 1,
            commitment,
        });
        let commit_hash = compute_commit_hash(
            &kp.signer_id(),
            req.epoch_id,
            &delta_commit_root(&blob_root, full_delta.as_ref()),
            &nonce,
        );

        let mut frame = DeltaCommitFrame {
            epoch_id: req.epoch_id,
            worker_id: kp.signer_id(),
            commit_hash,
            pq_sig: kp
                .sign_for_tier(req.assumption_tier, b"init")
                .map_err(|e| CliError::InvalidInput(e.to_string()))?,
        };
        let f_dig = commit_frame_signing_digest(&frame);
        frame.pq_sig = kp
            .sign_for_tier(req.assumption_tier, &f_dig)
            .map_err(|e| CliError::InvalidInput(e.to_string()))?;
        admissions
            .record_commit(&frame)
            .map_err(|e| CliError::InvalidInput(e.to_string()))?;

        let pub_in = ZkNullSpacePublicInputs {
            epoch_id: req.epoch_id,
            delta_blob_root: blob_root,
            protected_basis_root: anchor.protected_basis_root,
            wiregate_procrustes_root: anchor.wiregate_procrustes_root,
            wiregate_vec_q31: quantize_wiregate_q31(&sub.wiregate_vec, policy.q31_scale)
                .map_err(|e| CliError::InvalidInput(e.to_string()))?,
            leak_bound_q31: quantize_bound_q31(anchor.leak_bound_b, policy.q31_scale)
                .map_err(|e| CliError::InvalidInput(e.to_string()))?,
            wire_bound_q31: quantize_bound_q31(anchor.wire_bound_b, policy.q31_scale)
                .map_err(|e| CliError::InvalidInput(e.to_string()))?,
        };

        let leak_q31 = quantize_bound_q31(sub.measured_leak_sq.max(0.0), policy.q31_scale)
            .unwrap_or(u64::from(u32::MAX / 4));
        let wire_q31 = quantize_bound_q31(sub.measured_wire_drift.max(0.0), policy.q31_scale)
            .unwrap_or(u64::from(u32::MAX / 4));

        // If measured invariants exceed bounds, attach an invalid proof payload so admission rejects fail-closed
        let zk_proof = engine
            .generate_proof(
                &pub_in,
                &NullSpaceProofWitness {
                    measured_leak_q31: leak_q31,
                    measured_wire_q31: wire_q31,
                    witness_commit: hash_domain(b"neo.v1.witness", &blob_root),
                },
            )
            .unwrap_or_else(|_| vec![0xDE, 0xAD, 0xBE, 0xEF]);

        let mut env = NeoDeltaEnvelope {
            epoch_id: req.epoch_id,
            base_epoch_id: req.epoch_id,
            worker_id: kp.signer_id(),
            commit_nonce: nonce,
            biscuit_grant: format!("neo-grant-epoch-{}", req.epoch_id).into_bytes(),
            local_steps_k: sub.local_steps_k,
            dataset_commit: hash_domain(b"neo.v1.dataset", &[sub.worker_index]),
            toploc_digests: vec![hash_domain(b"neo.v1.toploc", &blob_root)],
            checkpoint_tree_root: hash_domain(b"neo.v1.ckpt", &blob_root),
            codec: DeltaCodec::SparseLoCoTopK,
            delta_blob_root: blob_root,
            ef_residual_commit: hash_domain(b"neo.v1.ef", &[sub.worker_index]),
            wiregate_vec: sub.wiregate_vec.clone(),
            zk_proof,
            full_delta,
            pq_sig: frame.pq_sig.clone(),
        };
        let e_dig =
            envelope_signing_digest(&env).map_err(|e| CliError::InvalidInput(e.to_string()))?;
        env.pq_sig = kp
            .sign_for_tier(req.assumption_tier, &e_dig)
            .map_err(|e| CliError::InvalidInput(e.to_string()))?;

        let admit_res = admissions.admit(
            &engine,
            &SubmissionBundle {
                envelope: &env,
                delta_blob_bytes: &blob,
                delta_values: &sub.delta_values,
            },
        );

        match admit_res {
            Ok((tau, trust)) => {
                // Full-matrix Fiat-Shamir Freivalds + 102-bit FRI STARK check over ALL rows of DeltaW.
                // Catches sketch-evasion attackers who falsify `measured_leak_sq = 0` while hiding
                // poison outside a small prefix sketch.
                let wire_diff_i32 =
                    quantize_wire_diff_i32(&sub.wiregate_vec, &req.wiregate_ref_centroid);
                let freivalds_res = prove_full_matrix_nullspace_stark(
                    blob_root,
                    req.d_out,
                    req.d_in,
                    req.basis_rank_k,
                    &delta_i32,
                    &q_i32,
                    &wire_diff_i32,
                    freivalds_max_leak_sq,
                    freivalds_max_wire_sq,
                    u64::from(freivalds_max_leak_sq),
                );
                match freivalds_res {
                    Ok(fproof) => {
                        freivalds_root_acc.extend_from_slice(&fproof.delta_merkle_root);
                        admitted_deltas.push(AdmittedDelta {
                            worker_id: kp.signer_id(),
                            staleness_tau: tau,
                            trust_weight: trust,
                            delta: sub.delta_values.clone(),
                        });
                        contribs.push(WorkerContribution {
                            worker_id: kp.signer_id(),
                            delta: sub.delta_values.clone(),
                            wiregate_vec: sub.wiregate_vec.clone(),
                            trust_weight: trust,
                        });
                        worker_records.push(VerifiedWorkerRecord {
                            worker_index: sub.worker_index,
                            public_identity: kp.public_identity().clone(),
                            commit_frame: frame,
                            envelope: env,
                            delta_blob_root_hex: hex::encode(blob_root),
                            admitted: true,
                            reject_reason: None,
                            freivalds_proof: Some(fproof),
                            bound_delta_proof: Some(bound_delta_proof),
                            keccak_wots_pk_root: None,
                        });
                    }
                    Err(ferr) => {
                        worker_records.push(VerifiedWorkerRecord {
                            worker_index: sub.worker_index,
                            public_identity: kp.public_identity().clone(),
                            commit_frame: frame,
                            envelope: env,
                            delta_blob_root_hex: hex::encode(blob_root),
                            admitted: false,
                            reject_reason: Some(format!("freivalds full-matrix rejected: {ferr}")),
                            freivalds_proof: None,
                            bound_delta_proof: None,
                            keccak_wots_pk_root: None,
                        });
                    }
                }
            }
            Err(err) => {
                worker_records.push(VerifiedWorkerRecord {
                    worker_index: sub.worker_index,
                    public_identity: kp.public_identity().clone(),
                    commit_frame: frame,
                    envelope: env,
                    delta_blob_root_hex: hex::encode(blob_root),
                    admitted: false,
                    reject_reason: Some(err.to_string()),
                    freivalds_proof: None,
                    bound_delta_proof: None,
                    keccak_wots_pk_root: None,
                });
            }
        }
    }

    let mut agg = AggregatorState::new(dim);
    let agg_receipt = agg
        .aggregate_epoch(
            req.epoch_id,
            &admitted_deltas,
            Some(&basis),
            &ClippedGossipConfig::default(),
        )
        .map_err(|e| CliError::InvalidInput(e.to_string()))?;

    let mut ledger = HoldoutLedger::new(
        hash_domain(b"neo.v1.holdout_root", &req.epoch_id.to_le_bytes()),
        20.0,
        2.0,
        1,
    )
    .map_err(|e| CliError::InvalidInput(e.to_string()))?;

    let verdict = evaluate_promotion(
        &mut ledger,
        &PromotionThresholds::default(),
        &CandidateEvalInput {
            epoch_id: req.epoch_id,
            candidate_weights_root: agg_receipt.candidate_weights_root,
            paired_diffs: req.paired_holdout_diffs.clone(),
            paired_pre_scores: req.paired_pre_scores.clone(),
            core_pre_scores: req.core_pre_scores.clone(),
            core_fallback_diffs: req.core_fallback_diffs.clone(),
            mdl_description_bits: req.mdl_description_bits,
            matched_progress_replay_kl: req.matched_progress_replay_kl,
            discriminant_safety_retention: req.discriminant_safety_retention,
            wiregate_candidate_drift: req.wiregate_candidate_drift,
            tpm_nv_counter: 2,
            bits_to_bill: 1.0,
        },
    );

    let payouts =
        compute_marginal_attribution(&req.holdout_grad, &contribs, &AttributionConfig::default())
            .map_err(|e| CliError::InvalidInput(e.to_string()))?;

    let freivalds_epoch_root = hash_domain(b"neo.v2.freivalds.epoch_root", &freivalds_root_acc);

    let coord_kp = resolve_coordinator_keypair()?;
    let mut bundle = EpochReceiptBundle {
        protocol_version: PROTOCOL_VERSION,
        anchor,
        q31_scale: policy.q31_scale,
        coordinator_identity: coord_kp.public_identity().clone(),
        worker_records,
        admitted_count: agg_receipt.admitted_count,
        clipped_count: agg_receipt.clipped_worker_ids.len(),
        candidate_weights_root: agg_receipt.candidate_weights_root,
        post_merge_orth_leak_sq: agg_receipt.post_merge_orth_leak_sq,
        promotion_verdict: verdict,
        holdout_receipts: ledger.entries.clone(),
        payouts,
        freivalds_d_out: req.d_out,
        freivalds_d_in: req.d_in,
        freivalds_rank_k: req.basis_rank_k,
        freivalds_q_i32: q_i32,
        freivalds_max_leak_sq,
        freivalds_max_wire_sq,
        freivalds_epoch_root,
        pq_sig_agg_receipt: None,
        bundle_digest: [0u8; 32],
        coordinator_sig: coord_kp
            .sign_for_tier(req.assumption_tier, b"init")
            .map_err(|e| CliError::InvalidInput(e.to_string()))?,
    };
    let digest = compute_bundle_digest(&bundle);
    bundle.bundle_digest = digest;
    bundle.coordinator_sig = coord_kp
        .sign_for_tier(req.assumption_tier, &digest)
        .map_err(|e| CliError::InvalidInput(e.to_string()))?;

    Ok(bundle)
}

#[derive(Serialize)]
struct ExternalPqAggWorkerSignTask {
    sk_seed: Digest32,
    leaf_index: u64,
    msg_hash: Digest32,
}

#[derive(Serialize)]
struct ExternalPqAggProveRequest<'a> {
    regime: &'a str,
    workers: Vec<ExternalPqAggWorkerSignTask>,
}

#[derive(Deserialize)]
struct ExternalPqAggProveResponse {
    statements: Vec<PqSigAggStatement>,
    receipt: PqSigAggReceipt,
}

/// Executes a full Neo epoch and binds a real external two-level recursive Keccak-WOTS
/// Circle-STARK aggregation receipt (via `prover_cmd prove-statements`) over the exact
/// admitted worker `envelope_signing_digest`s before sealing `bundle_digest` and `coordinator_sig`.
pub fn execute_epoch_with_pq_agg_prover(
    req: &EpochRunRequest,
    prover_cmd: &str,
    regime: &str,
) -> Result<EpochReceiptBundle, CliError> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut bundle = execute_epoch(req)?;
    let mut tasks = Vec::with_capacity(bundle.admitted_count);
    let mut expected_msg_hashes = Vec::with_capacity(bundle.admitted_count);
    let mut admitted_indices = Vec::with_capacity(bundle.admitted_count);

    for (idx, rec) in bundle.worker_records.iter().enumerate() {
        if rec.admitted {
            let msg_hash = envelope_signing_digest(&rec.envelope)
                .map_err(|e| CliError::InvalidInput(e.to_string()))?;
            let sk_seed = hash_domain(b"neo.v1.keccak_wots_worker_seed", &[rec.worker_index]);
            tasks.push(ExternalPqAggWorkerSignTask {
                sk_seed,
                leaf_index: req.epoch_id,
                msg_hash,
            });
            expected_msg_hashes.push(msg_hash);
            admitted_indices.push(idx);
        }
    }
    if tasks.is_empty() {
        return Err(CliError::InvalidInput(
            "cannot prove PQ aggregation receipt for epoch with 0 admitted workers".into(),
        ));
    }

    let prove_req = ExternalPqAggProveRequest {
        regime,
        workers: tasks,
    };
    let payload = serde_json::to_vec(&prove_req)
        .map_err(|e| CliError::InvalidInput(format!("serialize prove request: {e}")))?;

    let mut child = Command::new(prover_cmd)
        .arg("prove-statements")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            CliError::InvalidInput(format!("failed to spawn PQ agg prover '{prover_cmd}': {e}"))
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload).map_err(|e| {
            CliError::InvalidInput(format!("failed to write prove request to stdin: {e}"))
        })?;
    }
    let output = child.wait_with_output().map_err(|e| {
        CliError::InvalidInput(format!(
            "failed to wait for PQ agg prover '{prover_cmd}': {e}"
        ))
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CliError::InvalidInput(format!(
            "PQ agg prover exited with status {}: {}",
            output.status,
            stderr.trim()
        )));
    }

    let resp: ExternalPqAggProveResponse = serde_json::from_slice(&output.stdout)
        .map_err(|e| CliError::InvalidInput(format!("invalid PQ agg prover JSON: {e}")))?;
    if resp.statements.len() != admitted_indices.len() {
        return Err(CliError::InvalidInput(format!(
            "PQ agg prover statement count mismatch: expected {}, got {}",
            admitted_indices.len(),
            resp.statements.len()
        )));
    }
    for (pos, (&rec_idx, stmt)) in admitted_indices
        .iter()
        .zip(resp.statements.iter())
        .enumerate()
    {
        if stmt.msg_hash != expected_msg_hashes[pos] {
            return Err(CliError::InvalidInput(format!(
                "PQ agg prover msg_hash mismatch at admitted worker slot {pos}"
            )));
        }
        bundle.worker_records[rec_idx].keccak_wots_pk_root = Some(stmt.pk_root);
    }
    bundle.pq_sig_agg_receipt = Some(resp.receipt);

    let coord_kp = resolve_coordinator_keypair()?;
    let digest = compute_bundle_digest(&bundle);
    bundle.bundle_digest = digest;
    bundle.coordinator_sig = coord_kp
        .sign_for_tier(req.assumption_tier, &digest)
        .map_err(|e| CliError::InvalidInput(e.to_string()))?;

    Ok(bundle)
}

/// Standalone offline verifier (`neo-verify`) — verifies an `EpochReceiptBundle` with zero
/// author runtime custody: coordinator PQ sig, bundle digest, every admitted worker's commit-reveal,
/// PQ envelope signature, ZK nullspace proof, HoldoutLedger receipt chain, payout bps sum, and any
/// attached two-level recursive Keccak-WOTS PQ signature aggregation receipt.
pub fn verify_epoch_bundle(bundle: &EpochReceiptBundle) -> Result<(), CliError> {
    verify_epoch_bundle_with_pq_agg(
        bundle,
        &DeterministicPqSigAggAdapter,
        &PqSigAggPolicy::default(),
    )
}

/// Offline epoch bundle verifier parameterized by an external [`PqSigAggVerifier`] (e.g. an
/// `abzu-stwo` Circle-STARK verifier) and [`PqSigAggPolicy`]. Fails closed if an attached
/// `pq_sig_agg_receipt` is tampered, downgraded, or does not match the admitted worker envelopes.
pub fn verify_epoch_bundle_with_pq_agg<V: PqSigAggVerifier>(
    bundle: &EpochReceiptBundle,
    pq_agg_verifier: &V,
    pq_agg_policy: &PqSigAggPolicy,
) -> Result<(), CliError> {
    if bundle.protocol_version != PROTOCOL_VERSION {
        return Err(CliError::VerificationFailed(
            "protocol version mismatch".into(),
        ));
    }
    let expected_digest = compute_bundle_digest(bundle);
    if expected_digest != bundle.bundle_digest {
        return Err(CliError::VerificationFailed(
            "bundle digest tampered".into(),
        ));
    }
    let tier = bundle.anchor.assumption_tier;
    PqKeypair::verify_for_tier(
        tier,
        &bundle.coordinator_identity,
        &bundle.bundle_digest,
        &bundle.coordinator_sig,
    )
    .map_err(|e| CliError::VerificationFailed(format!("coordinator signature invalid: {e}")))?;

    let engine = StarkUpdateProofEngine;
    let mut verified_admitted = 0usize;
    let bound_policy = bundle.bound_delta_policy();

    for rec in &bundle.worker_records {
        // Verify commit frame signature
        let f_dig = commit_frame_signing_digest(&rec.commit_frame);
        PqKeypair::verify_for_tier(tier, &rec.public_identity, &f_dig, &rec.commit_frame.pq_sig)
            .map_err(|e| {
                CliError::VerificationFailed(format!(
                    "worker {} commit sig invalid: {e}",
                    rec.worker_index
                ))
            })?;

        // Verify envelope signature
        let e_dig = envelope_signing_digest(&rec.envelope)
            .map_err(|e| CliError::VerificationFailed(e.to_string()))?;
        PqKeypair::verify_for_tier(tier, &rec.public_identity, &e_dig, &rec.envelope.pq_sig)
            .map_err(|e| {
                CliError::VerificationFailed(format!(
                    "worker {} envelope sig invalid: {e}",
                    rec.worker_index
                ))
            })?;

        // Verify commit-reveal binding
        let expected_commit = compute_commit_hash(
            &rec.envelope.worker_id,
            rec.envelope.epoch_id,
            &rec.envelope.commit_root(),
            &rec.envelope.commit_nonce,
        );
        if expected_commit != rec.commit_frame.commit_hash {
            return Err(CliError::VerificationFailed(format!(
                "worker {} commit-reveal mismatch",
                rec.worker_index
            )));
        }

        if rec.admitted {
            verified_admitted += 1;
            let pub_in = ZkNullSpacePublicInputs {
                epoch_id: rec.envelope.epoch_id,
                delta_blob_root: rec.envelope.delta_blob_root,
                protected_basis_root: bundle.anchor.protected_basis_root,
                wiregate_procrustes_root: bundle.anchor.wiregate_procrustes_root,
                wiregate_vec_q31: quantize_wiregate_q31(
                    &rec.envelope.wiregate_vec,
                    bundle.q31_scale,
                )
                .map_err(|e| CliError::VerificationFailed(e.to_string()))?,
                leak_bound_q31: quantize_bound_q31(bundle.anchor.leak_bound_b, bundle.q31_scale)
                    .map_err(|e| CliError::VerificationFailed(e.to_string()))?,
                wire_bound_q31: quantize_bound_q31(bundle.anchor.wire_bound_b, bundle.q31_scale)
                    .map_err(|e| CliError::VerificationFailed(e.to_string()))?,
            };
            engine
                .verify_proof(&pub_in, &rec.envelope.zk_proof)
                .map_err(|e| {
                    CliError::VerificationFailed(format!(
                        "worker {} zk proof invalid: {e}",
                        rec.worker_index
                    ))
                })?;

            verify_record_bound_delta(bundle, &bound_policy, rec).map_err(|e| {
                CliError::VerificationFailed(format!(
                    "worker {} bound delta proof invalid: {e}",
                    rec.worker_index
                ))
            })?;

            // Offline verify full-matrix Fiat-Shamir Freivalds + 102-bit FRI STARK proof.
            let fproof = rec.freivalds_proof.as_ref().ok_or_else(|| {
                CliError::VerificationFailed(format!(
                    "worker {} missing freivalds full-matrix proof",
                    rec.worker_index
                ))
            })?;
            if fproof.d_out != bundle.freivalds_d_out
                || fproof.d_in != bundle.freivalds_d_in
                || fproof.basis_rank_k != bundle.freivalds_rank_k
            {
                return Err(CliError::VerificationFailed(format!(
                    "worker {} freivalds matrix dimensions mismatch",
                    rec.worker_index
                )));
            }
            verify_full_matrix_nullspace_stark(
                fproof,
                &rec.envelope.delta_blob_root,
                &bundle.freivalds_q_i32,
                bundle.freivalds_max_leak_sq,
                bundle.freivalds_max_wire_sq,
                u64::from(bundle.freivalds_max_leak_sq),
            )
            .map_err(|e| {
                CliError::VerificationFailed(format!(
                    "worker {} freivalds full-matrix proof invalid: {e}",
                    rec.worker_index
                ))
            })?;
        }
    }

    let mut expected_f_acc = Vec::new();
    for rec in &bundle.worker_records {
        if rec.admitted {
            if let Some(fp) = &rec.freivalds_proof {
                expected_f_acc.extend_from_slice(&fp.delta_merkle_root);
            }
        }
    }
    if hash_domain(b"neo.v2.freivalds.epoch_root", &expected_f_acc) != bundle.freivalds_epoch_root {
        return Err(CliError::VerificationFailed(
            "freivalds_epoch_root mismatch".into(),
        ));
    }

    if verified_admitted != bundle.admitted_count {
        return Err(CliError::VerificationFailed(
            "admitted_count mismatch".into(),
        ));
    }

    // Verify HoldoutLedger hash chain linkage
    for pair in bundle.holdout_receipts.windows(2) {
        if pair[1].prev_hash != pair[0].entry_hash {
            return Err(CliError::VerificationFailed(
                "holdout receipt chain broken".into(),
            ));
        }
        if pair[1].tpm_nv_counter <= pair[0].tpm_nv_counter {
            return Err(CliError::VerificationFailed(
                "holdout TPM counter rollback".into(),
            ));
        }
    }

    // Verify payout basis-points invariant (either 0 if no positive lift, or exact 10_000 bps)
    let bps_sum: u32 = bundle.payouts.iter().map(|p| p.share_bps).sum();
    if bps_sum != 0 && bps_sum != 10_000 {
        return Err(CliError::VerificationFailed(format!(
            "invalid payout share_bps sum: {bps_sum}"
        )));
    }

    // Verify optional recursive Keccak-WOTS PQ signature aggregation receipt against the exact
    // admitted worker envelope statements (fail-closed on tamper or regime downgrade).
    if let Some(agg_receipt) = &bundle.pq_sig_agg_receipt {
        let statements = epoch_admitted_pq_sig_statements(bundle)?;
        pq_agg_verifier
            .verify_aggregated_signatures(&statements, agg_receipt, pq_agg_policy)
            .map_err(|e| {
                CliError::VerificationFailed(format!("pq_sig_agg_receipt invalid: {e}"))
            })?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::PromotionDecision;

    fn sample_request() -> EpochRunRequest {
        let mut subs = Vec::new();
        for w in 0..4u8 {
            let is_bad = w == 3;
            subs.push(WorkerSubmissionInput {
                worker_index: w,
                trust_weight: 1.0,
                delta_values: if is_bad {
                    vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]
                } else {
                    vec![
                        0.0,
                        0.1 + 0.01 * f64::from(w),
                        0.1,
                        -0.05,
                        0.0,
                        0.08,
                        -0.07,
                        0.09,
                    ]
                },
                wiregate_vec: vec![1.0f32; WIREGATE_DIM],
                local_steps_k: 16,
                measured_leak_sq: if is_bad { 50.0 } else { 0.0 },
                measured_wire_drift: 0.001,
            });
        }
        EpochRunRequest {
            epoch_id: 7,
            assumption_tier: AssumptionTier::T1LatticePq,
            d_out: 2,
            d_in: 4,
            basis_rank_k: 1,
            q_row_major: vec![1.0, 0.0, 0.0, 0.0],
            wiregate_ref_centroid: vec![1.0f32; WIREGATE_DIM],
            leak_bound_b: 1e-4,
            wire_bound_b: 1e-2,
            submissions: subs,
            paired_holdout_diffs: vec![0.25; 250],
            paired_pre_scores: None,
            core_pre_scores: None,
            core_fallback_diffs: vec![0.20; 250],
            holdout_grad: vec![0.0, -1.0, -1.0, 0.5, 0.0, -0.8, 0.7, -0.9],
            mdl_description_bits: 12.0,
            matched_progress_replay_kl: 0.005,
            discriminant_safety_retention: 0.997,
            wiregate_candidate_drift: 0.97,
        }
    }

    #[test]
    fn epoch_bundle_executes_verifies_offline_and_rejects_tampering() {
        let bundle = execute_epoch(&sample_request()).unwrap();
        assert_eq!(bundle.admitted_count, 3);
        assert_eq!(
            bundle.promotion_verdict.decision,
            PromotionDecision::Promote
        );
        assert!(verify_epoch_bundle(&bundle).is_ok());

        // Tamper 1: flip candidate_weights_root -> must fail
        let mut t1 = bundle.clone();
        t1.candidate_weights_root[0] ^= 0x01;
        assert!(verify_epoch_bundle(&t1).is_err());

        // Tamper 2: flip a worker's ZK proof byte -> must fail
        let mut t2 = bundle.clone();
        t2.worker_records[0].envelope.zk_proof[0] ^= 0xFF;
        assert!(verify_epoch_bundle(&t2).is_err());

        // Tamper 3: alter payout bps -> must fail
        let mut t3 = bundle.clone();
        t3.payouts[0].share_bps += 1;
        assert!(verify_epoch_bundle(&t3).is_err());

        // Tamper 4: flip a byte in a worker's full-matrix Freivalds proof -> must fail
        let mut t4 = bundle.clone();
        if let Some(fp) = &mut t4.worker_records[0].freivalds_proof {
            fp.delta_merkle_root[0] ^= 0x55;
        }
        assert!(verify_epoch_bundle(&t4).is_err());
    }

    #[test]
    fn bound_delta_is_mandatory_once_declared_and_legacy_is_labelled() {
        let bundle = execute_epoch(&sample_request()).unwrap();
        assert_eq!(bundle.delta_soundness(), BOUND_DELTA_LABEL);

        let mut missing = bundle.clone();
        missing.worker_records[0].bound_delta_proof = None;
        assert!(verify_epoch_bundle(&missing)
            .unwrap_err()
            .to_string()
            .contains("no proof"));

        let mut replayed = bundle.clone();
        replayed.worker_records[0].bound_delta_proof =
            replayed.worker_records[1].bound_delta_proof.clone();
        assert!(verify_epoch_bundle(&replayed).is_err());

        let mut stripped = bundle;
        stripped.worker_records[0].bound_delta_proof = None;
        stripped.worker_records[0].envelope.full_delta = None;
        assert_eq!(stripped.delta_soundness(), LEGACY_SOUNDNESS_LABEL);
        assert!(verify_epoch_bundle(&stripped).is_err());

        let archived: EpochReceiptBundle = serde_json::from_str(include_str!(
            "../../../replication/artifacts/canonical_epoch_bundle.json"
        ))
        .unwrap();
        verify_epoch_bundle(&archived).unwrap();
        assert_eq!(archived.delta_soundness(), LEGACY_SOUNDNESS_LABEL);
    }

    #[test]
    fn sketch_evasion_attacker_lying_about_measured_leak_is_caught_by_freivalds() {
        let mut req = sample_request();
        // Worker 3 lies: claims measured_leak_sq = 0.0, while delta_values still leaks along Q!
        req.submissions[3].measured_leak_sq = 0.0;
        let bundle = execute_epoch(&req).unwrap();
        assert_eq!(bundle.admitted_count, 3);
        assert!(!bundle.worker_records[3].admitted);
        assert!(bundle.worker_records[3]
            .reject_reason
            .as_deref()
            .unwrap_or("")
            .contains("freivalds"));
        assert!(verify_epoch_bundle(&bundle).is_ok());
    }

    #[test]
    fn epoch_bundle_with_attached_pq_sig_agg_receipt_verifies_and_fails_closed() {
        use neo_custody::{compute_statement_root, PqSigAggSecurityRegime, PQ_SIG_AGG_SCHEMA_V1};

        let mut bundle = execute_epoch(&sample_request()).unwrap();
        let statements = epoch_admitted_pq_sig_statements(&bundle).unwrap();
        assert_eq!(statements.len(), 3);

        let l1_pp_root = [0x11u8; 32];
        let l2_pp_root = [0x22u8; 32];
        let make_receipt =
            |regime: PqSigAggSecurityRegime, n_queries: usize, stmts: &[PqSigAggStatement]| {
                let mut r = PqSigAggReceipt {
                    schema: PQ_SIG_AGG_SCHEMA_V1.to_string(),
                    regime,
                    inner_k: 3,
                    b1: 1,
                    b2: 1,
                    inner_log_blowup: 4,
                    inner_n_queries: n_queries,
                    inner_pow_bits: 20,
                    l1_n_queries: n_queries,
                    l2_log_blowup: 4,
                    l2_n_queries: n_queries,
                    l2_pow_bits: 20,
                    l1_pp_root,
                    l2_pp_root,
                    statement_root: compute_statement_root(stmts),
                    wire_bytes: 2_000, // strictly smaller than 3 * 3_309 = 9_927 B raw ML-DSA-65
                    proof_bytes: Vec::new(),
                };
                DeterministicPqSigAggAdapter::seal_reference_envelope(&mut r);
                r
            };

        let coord_kp = PqKeypair::from_seed(DEV_COORDINATOR_SEED);
        let resign = |b: &mut EpochReceiptBundle| {
            let dig = compute_bundle_digest(b);
            b.bundle_digest = dig;
            b.coordinator_sig = coord_kp
                .sign_for_tier(b.anchor.assumption_tier, &dig)
                .unwrap();
        };

        bundle.pq_sig_agg_receipt = Some(make_receipt(
            PqSigAggSecurityRegime::FullProvenJohnson128,
            54,
            &statements,
        ));
        resign(&mut bundle);
        assert!(verify_epoch_bundle(&bundle).is_ok());

        // Custom pinned-root policy passes when roots match and fails closed when mismatched.
        let mut pinned_policy = PqSigAggPolicy {
            expected_l1_pp_root: Some(l1_pp_root),
            expected_l2_pp_root: Some(l2_pp_root),
            ..PqSigAggPolicy::default()
        };
        assert!(verify_epoch_bundle_with_pq_agg(
            &bundle,
            &DeterministicPqSigAggAdapter,
            &pinned_policy
        )
        .is_ok());
        pinned_policy.expected_l2_pp_root = Some([0xFFu8; 32]);
        assert!(verify_epoch_bundle_with_pq_agg(
            &bundle,
            &DeterministicPqSigAggAdapter,
            &pinned_policy
        )
        .is_err());

        // Regime downgrade to Conjectured128 must fail closed even if coordinator re-signs.
        let mut downgraded = bundle.clone();
        downgraded.pq_sig_agg_receipt = Some(make_receipt(
            PqSigAggSecurityRegime::Conjectured128,
            27,
            &statements,
        ));
        resign(&mut downgraded);
        assert!(verify_epoch_bundle(&downgraded).is_err());

        // Proof byte tamper must fail closed.
        let mut tampered_proof = bundle.clone();
        tampered_proof
            .pq_sig_agg_receipt
            .as_mut()
            .unwrap()
            .proof_bytes[12] ^= 0x01;
        assert!(verify_epoch_bundle(&tampered_proof).is_err());

        // Statement mismatch (receipt proven over mutated msg_hash) must fail closed.
        let mut wrong_statements = statements.clone();
        wrong_statements[0].msg_hash[0] ^= 0x80;
        let mut mismatched = bundle.clone();
        mismatched.pq_sig_agg_receipt = Some(make_receipt(
            PqSigAggSecurityRegime::FullProvenJohnson128,
            54,
            &wrong_statements,
        ));
        resign(&mut mismatched);
        assert!(verify_epoch_bundle(&mismatched).is_err());

        // Keccak-WOTS pk_root binding: setting pk_roots updates admitted statements and
        // bundle_digest; tampering a pk_root fails closed both before and after re-signing.
        let mut bound = execute_epoch(&sample_request()).unwrap();
        for rec in &mut bound.worker_records {
            if rec.admitted {
                rec.keccak_wots_pk_root = Some([0xA0 + rec.worker_index; 32]);
            }
        }
        let bound_stmts = epoch_admitted_pq_sig_statements(&bound).unwrap();
        assert_eq!(bound_stmts[0].pk_root, [0xA0; 32]);
        bound.pq_sig_agg_receipt = Some(make_receipt(
            PqSigAggSecurityRegime::FullProvenJohnson128,
            54,
            &bound_stmts,
        ));
        resign(&mut bound);
        assert!(verify_epoch_bundle(&bound).is_ok());

        let mut pk_tampered = bound.clone();
        pk_tampered.worker_records[0]
            .keccak_wots_pk_root
            .as_mut()
            .unwrap()[0] ^= 0x01;
        assert!(verify_epoch_bundle(&pk_tampered).is_err());
        resign(&mut pk_tampered);
        assert!(verify_epoch_bundle(&pk_tampered).is_err());
    }

    #[test]
    fn coordinator_seed_file_validation_and_pin_enforcement() {
        let dir = std::env::temp_dir().join(format!("neo-coord-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good_hex_path = dir.join("good_hex.seed");
        let good_seed: Digest32 = [
            0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
            0x77, 0x88, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0x01, 0x23, 0x45, 0x67,
            0x89, 0xab, 0xcd, 0xef,
        ];
        std::fs::write(&good_hex_path, format!("{}\n", hex::encode(good_seed))).unwrap();
        let raw_path = dir.join("good_raw.seed");
        std::fs::write(&raw_path, good_seed).unwrap();
        let dev_path = dir.join("dev.seed");
        std::fs::write(
            &dev_path,
            format!("{}\n", hex::encode(DEV_COORDINATOR_SEED)),
        )
        .unwrap();
        let zero_path = dir.join("zero.seed");
        std::fs::write(&zero_path, [0u8; 32]).unwrap();
        let open_path = dir.join("open.seed");
        std::fs::write(&open_path, good_seed).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in [&good_hex_path, &raw_path, &dev_path, &zero_path] {
                std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600)).unwrap();
            }
            std::fs::set_permissions(&open_path, std::fs::Permissions::from_mode(0o644)).unwrap();
            assert!(load_coordinator_keypair_from_seed_file(&open_path).is_err());

            let link_path = dir.join("link.seed");
            std::os::unix::fs::symlink(&good_hex_path, &link_path).unwrap();
            assert!(load_coordinator_keypair_from_seed_file(&link_path).is_err());
        }

        let kp_hex = load_coordinator_keypair_from_seed_file(&good_hex_path).unwrap();
        let kp_raw = load_coordinator_keypair_from_seed_file(&raw_path).unwrap();
        assert_eq!(
            kp_hex.public_identity().ed25519_pk,
            kp_raw.public_identity().ed25519_pk
        );
        assert!(load_coordinator_keypair_from_seed_file(&dev_path).is_err());
        assert!(load_coordinator_keypair_from_seed_file(&zero_path).is_err());

        let mut bundle = execute_epoch(&sample_request()).unwrap();
        let dev_pk_hex = hex::encode(&bundle.coordinator_identity.ed25519_pk);
        assert!(verify_pinned_coordinator_ed25519_pk(&bundle, &dev_pk_hex).is_err());

        bundle.coordinator_identity = kp_hex.public_identity().clone();
        let digest = compute_bundle_digest(&bundle);
        bundle.bundle_digest = digest;
        bundle.coordinator_sig = kp_hex
            .sign_for_tier(bundle.anchor.assumption_tier, &digest)
            .unwrap();
        let good_pk_hex = hex::encode(&kp_hex.public_identity().ed25519_pk);
        assert!(verify_epoch_bundle(&bundle).is_ok());
        assert!(verify_pinned_coordinator_ed25519_pk(&bundle, &good_pk_hex).is_ok());
        let other_pk_hex = hex::encode(
            &PqKeypair::from_seed([0x5A; 32])
                .public_identity()
                .ed25519_pk,
        );
        assert!(verify_pinned_coordinator_ed25519_pk(&bundle, &other_pk_hex).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
