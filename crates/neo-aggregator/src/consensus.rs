#![forbid(unsafe_code)]

use neo_protocol::{
    hash_domain, Digest32, DEFAULT_BASIS_RANK_BUDGET, DEFAULT_CLIP_MAD_MULT, DEFAULT_LEAKY_GT_NU,
    DEFAULT_STALENESS_ALPHA,
};
use thiserror::Error;

use crate::admission::median_f64;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AggregationError {
    #[error("no admitted deltas to aggregate")]
    EmptyCohort,
    #[error("delta dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("invalid protected basis dimensions")]
    InvalidProtectedBasis,
    #[error("unorthogonalized multi-worker merge forbidden: protected basis required when enforce_nullspace=true")]
    UnorthogonalizedSumForbidden,
}

#[derive(Debug, Clone)]
pub struct ClippedGossipConfig {
    pub clip_mad_mult: f64,
    pub staleness_alpha: f64,
    pub leaky_gt_nu: f64,
    pub outer_lr: f64,
    pub outer_momentum: f64,
    pub basis_rank_budget: f64,
    pub enforce_nullspace: bool,
}

impl Default for ClippedGossipConfig {
    fn default() -> Self {
        Self {
            clip_mad_mult: DEFAULT_CLIP_MAD_MULT,
            staleness_alpha: DEFAULT_STALENESS_ALPHA,
            leaky_gt_nu: DEFAULT_LEAKY_GT_NU,
            outer_lr: 1.0,
            outer_momentum: 0.7,
            basis_rank_budget: DEFAULT_BASIS_RANK_BUDGET,
            enforce_nullspace: true,
        }
    }
}

/// Orthonormal protected basis `Q` of shape `(d_in, rank_k)` stored row-major.
/// Enforces right null-space projection `M_perp = M - (M * Q) * Q^T` on reshaped `(d_out, d_in)` deltas.
#[derive(Debug, Clone)]
pub struct ProtectedBasisMatrix {
    pub d_out: usize,
    pub d_in: usize,
    pub rank_k: usize,
    /// Row-major `d_in x rank_k` matrix `Q` with orthonormal columns (`Q^T Q = I_k`).
    pub q_row_major: Vec<f64>,
}

impl ProtectedBasisMatrix {
    pub fn validate(&self) -> Result<(), AggregationError> {
        if self.d_out == 0
            || self.d_in == 0
            || self.rank_k > self.d_in
            || self.q_row_major.len() != self.d_in * self.rank_k
        {
            return Err(AggregationError::InvalidProtectedBasis);
        }
        Ok(())
    }

    pub fn project_right_nullspace(&self, delta: &[f64]) -> Result<Vec<f64>, AggregationError> {
        self.validate()?;
        if delta.len() != self.d_out * self.d_in {
            return Err(AggregationError::DimensionMismatch {
                expected: self.d_out * self.d_in,
                got: delta.len(),
            });
        }
        if self.rank_k == 0 {
            return Ok(delta.to_vec());
        }
        // Compute M * Q (d_out x rank_k)
        let mut mq = vec![0.0f64; self.d_out * self.rank_k];
        for r in 0..self.d_out {
            for c in 0..self.rank_k {
                let mut acc = 0.0f64;
                for j in 0..self.d_in {
                    acc += delta[r * self.d_in + j] * self.q_row_major[j * self.rank_k + c];
                }
                mq[r * self.rank_k + c] = acc;
            }
        }
        // M_perp = M - (M * Q) * Q^T
        let mut out = delta.to_vec();
        for r in 0..self.d_out {
            for j in 0..self.d_in {
                let mut proj = 0.0f64;
                for c in 0..self.rank_k {
                    proj += mq[r * self.rank_k + c] * self.q_row_major[j * self.rank_k + c];
                }
                out[r * self.d_in + j] -= proj;
            }
        }
        Ok(out)
    }

    pub fn orth_leak_frobenius_sq(&self, delta: &[f64]) -> Result<f64, AggregationError> {
        self.validate()?;
        if delta.len() != self.d_out * self.d_in {
            return Err(AggregationError::DimensionMismatch {
                expected: self.d_out * self.d_in,
                got: delta.len(),
            });
        }
        let mut leak = 0.0f64;
        for r in 0..self.d_out {
            for c in 0..self.rank_k {
                let mut acc = 0.0f64;
                for j in 0..self.d_in {
                    acc += delta[r * self.d_in + j] * self.q_row_major[j * self.rank_k + c];
                }
                leak += acc * acc;
            }
        }
        Ok(leak)
    }

    pub fn rank_ratio(&self) -> f64 {
        (self.rank_k as f64) / (self.d_in as f64)
    }
}

#[derive(Debug, Clone)]
pub struct AdmittedDelta {
    pub worker_id: Digest32,
    pub staleness_tau: u64,
    pub trust_weight: f64,
    pub delta: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AggregationReceipt {
    pub epoch_id: u64,
    pub admitted_count: usize,
    pub clip_radius_rho: f64,
    pub clipped_worker_ids: Vec<Digest32>,
    pub raw_consensus_delta: Vec<f64>,
    pub outer_step_delta: Vec<f64>,
    pub candidate_weights_root: Digest32,
    pub post_merge_orth_leak_sq: f64,
    pub requires_consolidation: bool,
}

#[derive(Debug, Clone)]
pub struct AggregatorState {
    pub epoch_id: u64,
    pub dim: usize,
    pub outer_momentum_buf: Vec<f64>,
    pub global_gt_tracker: Vec<f64>,
}

impl AggregatorState {
    pub fn new(dim: usize) -> Self {
        Self {
            epoch_id: 0,
            dim,
            outer_momentum_buf: vec![0.0; dim],
            global_gt_tracker: vec![0.0; dim],
        }
    }

    /// Deterministic ClippedGossip + Staleness Decay + Leaky GT-PD-L + Outer Nesterov step.
    /// Canonical ordering by `worker_id` guarantees bit-exact arrival-order invariance.
    pub fn aggregate_epoch(
        &mut self,
        epoch_id: u64,
        deltas: &[AdmittedDelta],
        basis: Option<&ProtectedBasisMatrix>,
        cfg: &ClippedGossipConfig,
    ) -> Result<AggregationReceipt, AggregationError> {
        if deltas.is_empty() {
            return Err(AggregationError::EmptyCohort);
        }
        if cfg.enforce_nullspace && basis.is_none() {
            return Err(AggregationError::UnorthogonalizedSumForbidden);
        }
        for d in deltas {
            if d.delta.len() != self.dim {
                return Err(AggregationError::DimensionMismatch {
                    expected: self.dim,
                    got: d.delta.len(),
                });
            }
        }

        // Canonical deterministic ordering by worker_id (eliminates network-arrival nondeterminism)
        let mut ordered: Vec<&AdmittedDelta> = deltas.iter().collect();
        ordered.sort_by_key(|d| d.worker_id);

        // Step 1: Robust coordinate-wise median center `m`
        let mut center = vec![0.0f64; self.dim];
        let mut col = vec![0.0f64; ordered.len()];
        for (idx, c_slot) in center.iter_mut().enumerate() {
            for (i, d) in ordered.iter().enumerate() {
                col[i] = d.delta[idx];
            }
            *c_slot = median_f64(&mut col);
        }
        if let Some(q) = basis {
            center = q.project_right_nullspace(&center)?;
        }

        // Step 2: Dynamic MAD clipping radius `rho_t = med_dist + clip_mad_mult * 1.4826 * MAD(||delta_i - m||_2)`
        let dists: Vec<f64> = ordered.iter().map(|d| l2_diff(&d.delta, &center)).collect();
        let mut dists_for_med = dists.clone();
        let med_dist = median_f64(&mut dists_for_med);
        let mut abs_devs: Vec<f64> = dists.iter().map(|&x| (x - med_dist).abs()).collect();
        let mad = median_f64(&mut abs_devs);
        let rho = (med_dist + cfg.clip_mad_mult * 1.4826 * mad).max(1e-6);

        // Step 3: Self-centered clipping + staleness-decayed trust weights
        let mut weights = Vec::with_capacity(ordered.len());
        let mut weight_sum = 0.0f64;
        for d in &ordered {
            let gamma = (1.0 + (d.staleness_tau as f64)).powf(-cfg.staleness_alpha);
            let w = d.trust_weight.max(0.0) * gamma;
            weights.push(w);
            weight_sum += w;
        }
        if weight_sum <= 0.0 {
            weight_sum = ordered.len() as f64;
            weights.fill(1.0);
        }

        let mut consensus = vec![0.0f64; self.dim];
        let mut clipped_worker_ids = Vec::new();
        for ((d, &dist), &w) in ordered.iter().zip(dists.iter()).zip(weights.iter()) {
            let norm_w = w / weight_sum;
            let clip_factor = if dist > rho {
                clipped_worker_ids.push(d.worker_id);
                rho / dist
            } else {
                1.0
            };
            for idx in 0..self.dim {
                let clipped_i = center[idx] + (d.delta[idx] - center[idx]) * clip_factor;
                consensus[idx] += norm_w * clipped_i;
            }
        }

        // Step 4: Enforce exact post-merge null-space invariance (Zero-Unorthogonalized-Sum)
        let (consensus_proj, post_leak, requires_consolidation) = if let Some(q) = basis {
            let proj = q.project_right_nullspace(&consensus)?;
            let leak = q.orth_leak_frobenius_sq(&proj)?;
            let needs_cons = q.rank_ratio() > cfg.basis_rank_budget;
            (proj, leak, needs_cons)
        } else {
            (consensus, 0.0, false)
        };

        // Step 5: Leaky GT-PD-L global drift tracker update: c_{t+1} = (1 - nu) c_t + nu * bar_delta
        for (gt, &cp) in self.global_gt_tracker.iter_mut().zip(consensus_proj.iter()) {
            *gt = (1.0 - cfg.leaky_gt_nu) * *gt + cfg.leaky_gt_nu * cp;
        }

        // Step 6: Outer Nesterov momentum step
        let mut outer_step = vec![0.0f64; self.dim];
        for ((m_slot, o_slot), &cp) in self
            .outer_momentum_buf
            .iter_mut()
            .zip(outer_step.iter_mut())
            .zip(consensus_proj.iter())
        {
            let m_new = cfg.outer_momentum * *m_slot + cp;
            *m_slot = m_new;
            *o_slot = cfg.outer_lr * (cfg.outer_momentum * m_new + cp);
        }
        if let Some(q) = basis {
            outer_step = q.project_right_nullspace(&outer_step)?;
        }

        // Deterministic candidate root commitment
        let mut bytes = Vec::with_capacity(8 + self.dim * 8);
        bytes.extend_from_slice(&epoch_id.to_le_bytes());
        for &v in &outer_step {
            let norm = if v == 0.0 { 0.0f64 } else { v };
            bytes.extend_from_slice(&norm.to_le_bytes());
        }
        let candidate_weights_root = hash_domain(b"neo.v1.candidate_delta", &bytes);
        self.epoch_id = epoch_id;

        Ok(AggregationReceipt {
            epoch_id,
            admitted_count: ordered.len(),
            clip_radius_rho: rho,
            clipped_worker_ids,
            raw_consensus_delta: consensus_proj,
            outer_step_delta: outer_step,
            candidate_weights_root,
            post_merge_orth_leak_sq: post_leak,
            requires_consolidation,
        })
    }
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::{
        AdmissionError, AdmissionPolicy, EpochAdmissions, SubmissionBundle, WorkerRegistration,
        DEFAULT_Q31_SCALE,
    };
    use neo_custody::{
        CustodyProvider, DeterministicNullSpaceProofEngine, NullSpaceProofWitness, PqKeypair,
        UpdateProofEngine,
    };
    use neo_protocol::{
        commit_frame_signing_digest, compute_commit_hash, envelope_signing_digest,
        quantize_bound_q31, quantize_wiregate_q31, AssumptionTier, DeltaCodec, DeltaCommitFrame,
        EpochAnchor, EpochMode, NeoDeltaEnvelope, RejectReason, ZkNullSpacePublicInputs,
        PROTOCOL_VERSION, WIREGATE_DIM,
    };

    fn test_anchor(epoch_id: u64) -> EpochAnchor {
        EpochAnchor {
            protocol_version: PROTOCOL_VERSION,
            epoch_id,
            assumption_tier: AssumptionTier::T1LatticePq,
            mode: EpochMode::Normal,
            base_weights_root: [0x10; 32],
            protected_basis_root: [0x20; 32],
            basis_rank_k: 2,
            wiregate_procrustes_root: [0x30; 32],
            wiregate_ref_centroid: vec![1.0f32; WIREGATE_DIM],
            leak_bound_b: 1e-4,
            wire_bound_b: 1e-2,
            challenge_seed: [0x40; 32],
            min_quorum_weight: 1,
            max_epoch_window_secs: 300,
            quorum_signatures: vec![],
        }
    }

    fn build_valid_submission(
        kp: &PqKeypair,
        anchor: &EpochAnchor,
        base_epoch_id: u64,
        wiregate_vec: Vec<f32>,
        blob: &[u8],
    ) -> (DeltaCommitFrame, NeoDeltaEnvelope) {
        let engine = DeterministicNullSpaceProofEngine;
        let nonce = [0x55; 32];
        let blob_root = hash_domain(b"neo.v1.delta_blob", blob);
        let commit_hash = compute_commit_hash(&kp.signer_id(), anchor.epoch_id, &blob_root, &nonce);

        let mut frame = DeltaCommitFrame {
            epoch_id: anchor.epoch_id,
            worker_id: kp.signer_id(),
            commit_hash,
            pq_sig: kp
                .sign_for_tier(anchor.assumption_tier, b"placeholder")
                .unwrap(),
        };
        let frame_digest = commit_frame_signing_digest(&frame);
        frame.pq_sig = kp
            .sign_for_tier(anchor.assumption_tier, &frame_digest)
            .unwrap();

        let wg_q31 = quantize_wiregate_q31(&wiregate_vec, DEFAULT_Q31_SCALE).unwrap();
        let pub_in = ZkNullSpacePublicInputs {
            epoch_id: anchor.epoch_id,
            delta_blob_root: blob_root,
            protected_basis_root: anchor.protected_basis_root,
            wiregate_procrustes_root: anchor.wiregate_procrustes_root,
            wiregate_vec_q31: wg_q31,
            leak_bound_q31: quantize_bound_q31(anchor.leak_bound_b, DEFAULT_Q31_SCALE).unwrap(),
            wire_bound_q31: quantize_bound_q31(anchor.wire_bound_b, DEFAULT_Q31_SCALE).unwrap(),
        };
        let zk_proof = engine
            .generate_proof(
                &pub_in,
                &NullSpaceProofWitness {
                    measured_leak_q31: 1,
                    measured_wire_q31: 10,
                    witness_commit: [0x99; 32],
                },
            )
            .unwrap();

        let mut env = NeoDeltaEnvelope {
            epoch_id: anchor.epoch_id,
            base_epoch_id,
            worker_id: kp.signer_id(),
            commit_nonce: nonce,
            biscuit_grant: b"neo-grant-worker".to_vec(),
            local_steps_k: 64,
            dataset_commit: [0x66; 32],
            toploc_digests: vec![[0x77; 32]],
            checkpoint_tree_root: [0x88; 32],
            codec: DeltaCodec::SparseLoCoTopK,
            delta_blob_root: blob_root,
            ef_residual_commit: [0xAA; 32],
            wiregate_vec,
            zk_proof,
            full_delta: None,
            pq_sig: frame.pq_sig.clone(),
        };
        let env_digest = envelope_signing_digest(&env).unwrap();
        env.pq_sig = kp
            .sign_for_tier(anchor.assumption_tier, &env_digest)
            .unwrap();

        (frame, env)
    }

    #[test]
    fn all_seven_admission_stages_reject_fail_closed() {
        let anchor = test_anchor(10);
        let engine = DeterministicNullSpaceProofEngine;
        let kp = PqKeypair::from_seed([1u8; 32]);
        let blob = b"honest-delta-blob";
        let delta_vals = [0.01, -0.02, 0.03, 0.04];

        let mut adm = EpochAdmissions::new(anchor.clone(), AdmissionPolicy::default());
        adm.register_worker(WorkerRegistration {
            identity: kp.public_identity().clone(),
            trust_weight: 1.0,
        });

        let (frame, env) =
            build_valid_submission(&kp, &anchor, 9, vec![1.0f32; WIREGATE_DIM], blob);
        adm.record_commit(&frame).unwrap();

        // Stage 1: Stale epoch (tau = 4 > 3)
        let (_, stale_env) =
            build_valid_submission(&kp, &anchor, 6, vec![1.0f32; WIREGATE_DIM], blob);
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &stale_env,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrStaleEpoch))
        );

        // Stage 2: Uncommitted / mismatched nonce
        let mut bad_nonce = env.clone();
        bad_nonce.commit_nonce[0] ^= 0xFF;
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &bad_nonce,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrUncommittedOrLate))
        );

        // Stage 3: Invalid Biscuit grant
        let mut bad_grant = env.clone();
        bad_grant.biscuit_grant = b"evil-grant".to_vec();
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &bad_grant,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrAuthOrGrant))
        );

        // Stage 4: Blob digest tamper
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &env,
                    delta_blob_bytes: b"tampered-blob",
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrBlobDigest))
        );

        // Stage 5: Corrupted ZK proof (re-signed so Stage 3 passes)
        let mut bad_zk = env.clone();
        bad_zk.zk_proof[65] ^= 0x01;
        let d5 = envelope_signing_digest(&bad_zk).unwrap();
        bad_zk.pq_sig = kp.sign_for_tier(anchor.assumption_tier, &d5).unwrap();
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &bad_zk,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrZkInvariantFail))
        );

        // Stage 6: Adaptive null-space stealth poisoner with VALID ZK proof but anti-aligned WireGate vector
        let (_, evil_wg_env) =
            build_valid_submission(&kp, &anchor, 9, vec![-1.0f32; WIREGATE_DIM], blob);
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &evil_wg_env,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrSemanticFirewall))
        );

        // Stage 7: Missing TOPLOC rollout receipt
        let mut no_toploc = env.clone();
        no_toploc.toploc_digests.clear();
        let d7 = envelope_signing_digest(&no_toploc).unwrap();
        no_toploc.pq_sig = kp.sign_for_tier(anchor.assumption_tier, &d7).unwrap();
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &no_toploc,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Err(AdmissionError::Rejected(RejectReason::ErrRolloutIntegrity))
        );

        // Happy path passes all 7 stages
        assert_eq!(
            adm.admit(
                &engine,
                &SubmissionBundle {
                    envelope: &env,
                    delta_blob_bytes: blob,
                    delta_values: &delta_vals,
                }
            ),
            Ok((1, 1.0))
        );
    }

    #[test]
    fn clipped_gossip_is_arrival_order_invariant_and_neutralizes_30pct_byzantine() {
        // 2x4 weight matrix, rank-1 protected basis Q = [1, 0, 0, 0]^T
        let basis = ProtectedBasisMatrix {
            d_out: 2,
            d_in: 4,
            rank_k: 1,
            q_row_major: vec![1.0, 0.0, 0.0, 0.0],
        };
        let cfg = ClippedGossipConfig::default();

        // 7 honest workers around [0, 0.1, 0.2, -0.1, 0, -0.2, 0.15, 0.05] + 3 Byzantine exploding sign-flippers
        let mut cohort = Vec::new();
        for i in 0..7u8 {
            let jitter = (f64::from(i) - 3.0) * 0.005;
            cohort.push(AdmittedDelta {
                worker_id: [i + 1; 32],
                staleness_tau: u64::from(i % 2),
                trust_weight: 1.0,
                delta: vec![
                    0.0,
                    0.10 + jitter,
                    0.20 - jitter,
                    -0.10 + jitter,
                    0.0,
                    -0.20 + jitter,
                    0.15 - jitter,
                    0.05 + jitter,
                ],
            });
        }
        for i in 0..3u8 {
            cohort.push(AdmittedDelta {
                worker_id: [100 + i; 32],
                staleness_tau: 0,
                trust_weight: 1.0,
                // Massive sign-flipped + subspace-attacking delta
                delta: vec![500.0, -500.0, -500.0, 500.0, 500.0, 500.0, -500.0, -500.0],
            });
        }

        let mut agg1 = AggregatorState::new(8);
        let r1 = agg1
            .aggregate_epoch(1, &cohort, Some(&basis), &cfg)
            .unwrap();

        // Reverse arrival order -> must yield bit-exact same candidate root
        let mut reversed = cohort.clone();
        reversed.reverse();
        let mut agg2 = AggregatorState::new(8);
        let r2 = agg2
            .aggregate_epoch(1, &reversed, Some(&basis), &cfg)
            .unwrap();
        assert_eq!(r1.candidate_weights_root, r2.candidate_weights_root);
        assert_eq!(r1.outer_step_delta, r2.outer_step_delta);

        // All 3 Byzantine workers must have been clipped
        assert_eq!(r1.clipped_worker_ids.len(), 3);
        // Exact post-merge null-space invariance preserved (columns 0 and 4 are strictly 0)
        assert!(r1.post_merge_orth_leak_sq < 1e-24);
        // Consensus stays close to honest mean despite 30% 500x exploding sign-flip attackers
        let honest_ref = [0.0, 0.10, 0.20, -0.10, 0.0, -0.20, 0.15, 0.05];
        let err = l2_diff(&r1.raw_consensus_delta, &honest_ref);
        assert!(err < 0.05, "Byzantine error too large: {err}");
        // rank_k/d_in = 1/4 = 0.25 <= 0.35 -> no consolidation yet
        assert!(!r1.requires_consolidation);

        // Exceeding 0.35 basis budget (2/4 = 0.50) triggers consolidation
        let high_rank = ProtectedBasisMatrix {
            d_out: 2,
            d_in: 4,
            rank_k: 2,
            q_row_major: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        };
        let r_cons = agg1
            .aggregate_epoch(2, &cohort, Some(&high_rank), &cfg)
            .unwrap();
        assert!(r_cons.requires_consolidation);

        // Unorthogonalized merge without protected basis rejected fail-closed
        assert_eq!(
            agg1.aggregate_epoch(3, &cohort, None, &cfg),
            Err(AggregationError::UnorthogonalizedSumForbidden)
        );
    }
}
