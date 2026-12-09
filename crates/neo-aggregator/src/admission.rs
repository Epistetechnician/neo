#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use neo_custody::{CustodyProvider, PqKeypair, PqPublicIdentity, UpdateProofEngine};
use neo_protocol::{
    commit_frame_signing_digest, compute_commit_hash, envelope_signing_digest, hash_domain,
    quantize_bound_q31, quantize_wiregate_q31, DeltaCommitFrame, Digest32, EpochAnchor,
    NeoDeltaEnvelope, RejectReason, ZkNullSpacePublicInputs, DEFAULT_MAX_STALENESS, WIREGATE_DIM,
};
use thiserror::Error;

pub const DEFAULT_Q31_SCALE: f64 = 1_000_000.0;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AdmissionError {
    #[error("rejected at pre-admission gate: {0:?}")]
    Rejected(RejectReason),
}

#[derive(Debug, Clone)]
pub struct AdmissionPolicy {
    pub max_staleness_tau: u64,
    pub wiregate_cosine_floor: f64,
    pub wiregate_mad_z_cap: f64,
    pub require_toploc: bool,
    pub biscuit_prefix: Vec<u8>,
    pub q31_scale: f64,
}

impl Default for AdmissionPolicy {
    fn default() -> Self {
        Self {
            max_staleness_tau: DEFAULT_MAX_STALENESS,
            wiregate_cosine_floor: 0.70,
            wiregate_mad_z_cap: 3.5,
            require_toploc: true,
            biscuit_prefix: b"neo-grant-".to_vec(),
            q31_scale: DEFAULT_Q31_SCALE,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorkerRegistration {
    pub identity: PqPublicIdentity,
    pub trust_weight: f64,
}

pub struct SubmissionBundle<'a> {
    pub envelope: &'a NeoDeltaEnvelope,
    pub delta_blob_bytes: &'a [u8],
    pub delta_values: &'a [f64],
}

/// Deterministic per-epoch commit-reveal & 7-stage fail-closed admission table (`RFC-001` §5.1).
pub struct EpochAdmissions {
    pub anchor: EpochAnchor,
    pub policy: AdmissionPolicy,
    registry: BTreeMap<Digest32, WorkerRegistration>,
    commits: BTreeMap<Digest32, Digest32>,
    clean_wiregates: Vec<Vec<f32>>,
}

impl EpochAdmissions {
    pub fn new(anchor: EpochAnchor, policy: AdmissionPolicy) -> Self {
        Self {
            anchor,
            policy,
            registry: BTreeMap::new(),
            commits: BTreeMap::new(),
            clean_wiregates: Vec::new(),
        }
    }

    pub fn register_worker(&mut self, reg: WorkerRegistration) {
        self.registry.insert(reg.identity.signer_id, reg);
    }

    /// Record Phase 1 commit frame (verified by PQ signature before reveal opens).
    pub fn record_commit(&mut self, frame: &DeltaCommitFrame) -> Result<(), AdmissionError> {
        if frame.epoch_id != self.anchor.epoch_id {
            return Err(AdmissionError::Rejected(RejectReason::ErrStaleEpoch));
        }
        let reg = self
            .registry
            .get(&frame.worker_id)
            .ok_or(AdmissionError::Rejected(RejectReason::ErrAuthOrGrant))?;
        let digest = commit_frame_signing_digest(frame);
        PqKeypair::verify_for_tier(
            self.anchor.assumption_tier,
            &reg.identity,
            &digest,
            &frame.pq_sig,
        )
        .map_err(|_| AdmissionError::Rejected(RejectReason::ErrAuthOrGrant))?;
        self.commits.insert(frame.worker_id, frame.commit_hash);
        Ok(())
    }

    /// Run all 7 ordered pre-admission checks fail-closed (`RFC-001` §5.1).
    pub fn admit<E: UpdateProofEngine>(
        &mut self,
        engine: &E,
        sub: &SubmissionBundle<'_>,
    ) -> Result<(u64, f64), AdmissionError> {
        let env = sub.envelope;

        // 1. Staleness check (O(1))
        if env.epoch_id != self.anchor.epoch_id
            || env.base_epoch_id > self.anchor.epoch_id
            || (self.anchor.epoch_id - env.base_epoch_id) > self.policy.max_staleness_tau
        {
            return Err(AdmissionError::Rejected(RejectReason::ErrStaleEpoch));
        }
        let staleness_tau = self.anchor.epoch_id - env.base_epoch_id;

        // 2. Commit/reveal binding check (O(1))
        let expected_commit = self
            .commits
            .get(&env.worker_id)
            .ok_or(AdmissionError::Rejected(RejectReason::ErrUncommittedOrLate))?;
        let actual_commit = compute_commit_hash(
            &env.worker_id,
            env.epoch_id,
            &env.delta_blob_root,
            &env.commit_nonce,
        );
        if &actual_commit != expected_commit {
            return Err(AdmissionError::Rejected(RejectReason::ErrUncommittedOrLate));
        }

        // 3. PQ signature & Biscuit grant check
        let reg = self
            .registry
            .get(&env.worker_id)
            .ok_or(AdmissionError::Rejected(RejectReason::ErrAuthOrGrant))?;
        if !env.biscuit_grant.starts_with(&self.policy.biscuit_prefix) {
            return Err(AdmissionError::Rejected(RejectReason::ErrAuthOrGrant));
        }
        let env_digest = envelope_signing_digest(env)
            .map_err(|_| AdmissionError::Rejected(RejectReason::ErrAuthOrGrant))?;
        PqKeypair::verify_for_tier(
            self.anchor.assumption_tier,
            &reg.identity,
            &env_digest,
            &env.pq_sig,
        )
        .map_err(|_| AdmissionError::Rejected(RejectReason::ErrAuthOrGrant))?;

        // 4. Delta blob digest & numeric finiteness check
        let blob_digest = hash_domain(b"neo.v1.delta_blob", sub.delta_blob_bytes);
        if blob_digest != env.delta_blob_root
            || sub.delta_values.is_empty()
            || !sub.delta_values.iter().all(|v| v.is_finite())
        {
            return Err(AdmissionError::Rejected(RejectReason::ErrBlobDigest));
        }

        // 5. ZK update-invariant proof (`ZkNullSpaceWireGateProof`)
        let wg_q31 = quantize_wiregate_q31(&env.wiregate_vec, self.policy.q31_scale)
            .map_err(|_| AdmissionError::Rejected(RejectReason::ErrZkInvariantFail))?;
        let leak_bound_q31 = quantize_bound_q31(self.anchor.leak_bound_b, self.policy.q31_scale)
            .map_err(|_| AdmissionError::Rejected(RejectReason::ErrZkInvariantFail))?;
        let wire_bound_q31 = quantize_bound_q31(self.anchor.wire_bound_b, self.policy.q31_scale)
            .map_err(|_| AdmissionError::Rejected(RejectReason::ErrZkInvariantFail))?;
        let pub_inputs = ZkNullSpacePublicInputs {
            epoch_id: env.epoch_id,
            delta_blob_root: env.delta_blob_root,
            protected_basis_root: self.anchor.protected_basis_root,
            wiregate_procrustes_root: self.anchor.wiregate_procrustes_root,
            wiregate_vec_q31: wg_q31,
            leak_bound_q31,
            wire_bound_q31,
        };
        engine
            .verify_proof(&pub_inputs, &env.zk_proof)
            .map_err(|_| AdmissionError::Rejected(RejectReason::ErrZkInvariantFail))?;

        // 6. WireGate / 2-tier Latent-Firewall semantic check
        if env.wiregate_vec.len() != WIREGATE_DIM
            || self.anchor.wiregate_ref_centroid.len() != WIREGATE_DIM
        {
            return Err(AdmissionError::Rejected(RejectReason::ErrSemanticFirewall));
        }
        let cos = cosine_similarity_f32(&env.wiregate_vec, &self.anchor.wiregate_ref_centroid);
        if !cos.is_finite() || cos < self.policy.wiregate_cosine_floor {
            return Err(AdmissionError::Rejected(RejectReason::ErrSemanticFirewall));
        }
        if self.clean_wiregates.len() >= 3 {
            let dist_to_ref = l2_dist_f32(&env.wiregate_vec, &self.anchor.wiregate_ref_centroid);
            let mut cohort_dists: Vec<f64> = self
                .clean_wiregates
                .iter()
                .map(|w| l2_dist_f32(w, &self.anchor.wiregate_ref_centroid))
                .collect();
            let med = median_f64(&mut cohort_dists);
            let mut abs_devs: Vec<f64> = cohort_dists.iter().map(|d| (d - med).abs()).collect();
            let mad = median_f64(&mut abs_devs).max(1e-4);
            let z = (dist_to_ref - med).abs() / (1.4826 * mad);
            if z > self.policy.wiregate_mad_z_cap {
                return Err(AdmissionError::Rejected(RejectReason::ErrSemanticFirewall));
            }
        }

        // 7. Rollout / TOPLOC / checkpoint tree integrity check
        if env.local_steps_k == 0
            || env.checkpoint_tree_root == [0u8; 32]
            || (self.policy.require_toploc && env.toploc_digests.is_empty())
        {
            return Err(AdmissionError::Rejected(RejectReason::ErrRolloutIntegrity));
        }

        self.clean_wiregates.push(env.wiregate_vec.clone());
        Ok((staleness_tau, reg.trust_weight))
    }
}

pub(crate) fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

fn l2_dist_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}
