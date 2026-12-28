#![forbid(unsafe_code)]

use neo_aggregator::{
    AdmissionPolicy, AdmittedDelta, AggregatorState, ClippedGossipConfig, EpochAdmissions,
    ProtectedBasisMatrix, SubmissionBundle, WorkerRegistration,
};
use neo_custody::{
    CustodyProvider, DeterministicNullSpaceProofEngine, HoldoutLedger, NullSpaceProofWitness,
    PqKeypair, UpdateProofEngine,
};
use neo_governor::{
    compute_marginal_attribution, evaluate_promotion, AttributionConfig, CandidateEvalInput,
    PromotionThresholds, WorkerContribution,
};
use neo_protocol::{
    commit_frame_signing_digest, compute_commit_hash, envelope_signing_digest, hash_domain,
    quantize_bound_q31, quantize_wiregate_q31, AssumptionTier, DeltaCodec, DeltaCommitFrame,
    EpochAnchor, EpochMode, NeoDeltaEnvelope, PromotionDecision, ZkNullSpacePublicInputs,
    PROTOCOL_VERSION, WIREGATE_DIM,
};

#[test]
fn full_epoch_pipeline_commit_admit_aggregate_promote_attribute() {
    let engine = DeterministicNullSpaceProofEngine;
    let anchor = EpochAnchor {
        protocol_version: PROTOCOL_VERSION,
        epoch_id: 1,
        assumption_tier: AssumptionTier::T2HashPqai, // Hash-only PQ shock tier
        mode: EpochMode::Normal,
        base_weights_root: [0x01; 32],
        protected_basis_root: [0x02; 32],
        basis_rank_k: 1,
        wiregate_procrustes_root: [0x03; 32],
        wiregate_ref_centroid: vec![1.0f32; WIREGATE_DIM],
        leak_bound_b: 1e-4,
        wire_bound_b: 1e-2,
        challenge_seed: [0x04; 32],
        min_quorum_weight: 2,
        max_epoch_window_secs: 300,
        quorum_signatures: vec![],
    };

    let policy = AdmissionPolicy::default();
    let mut admissions = EpochAdmissions::new(anchor.clone(), policy.clone());
    let basis = ProtectedBasisMatrix {
        d_out: 2,
        d_in: 4,
        rank_k: 1,
        q_row_major: vec![1.0, 0.0, 0.0, 0.0],
    };

    let mut admitted_deltas = Vec::new();
    let mut contribs = Vec::new();

    // 4 honest workers + 1 Byzantine worker with invalid WireGate semantic vector
    for w in 0..5u8 {
        let kp = PqKeypair::from_seed([w + 10; 32]);
        admissions.register_worker(WorkerRegistration {
            identity: kp.public_identity().clone(),
            trust_weight: 1.0,
        });

        let is_byzantine = w == 4;
        let wg_vec = if is_byzantine {
            vec![-1.0f32; WIREGATE_DIM]
        } else {
            vec![1.0f32 + 0.01 * f32::from(w); WIREGATE_DIM]
        };
        let delta = if is_byzantine {
            vec![10.0, -10.0, -10.0, 10.0, 10.0, -10.0, -10.0, 10.0]
        } else {
            vec![
                0.0,
                0.10 + 0.01 * f64::from(w),
                0.12,
                -0.05,
                0.0,
                0.08,
                -0.09,
                0.11,
            ]
        };

        let blob: Vec<u8> = delta.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blob_root = hash_domain(b"neo.v1.delta_blob", &blob);
        let nonce = [w + 50; 32];
        let commit_hash = compute_commit_hash(&kp.signer_id(), anchor.epoch_id, &blob_root, &nonce);

        let mut frame = DeltaCommitFrame {
            epoch_id: anchor.epoch_id,
            worker_id: kp.signer_id(),
            commit_hash,
            pq_sig: kp.sign_for_tier(anchor.assumption_tier, b"init").unwrap(),
        };
        let f_dig = commit_frame_signing_digest(&frame);
        frame.pq_sig = kp.sign_for_tier(anchor.assumption_tier, &f_dig).unwrap();
        admissions.record_commit(&frame).unwrap();

        let pub_in = ZkNullSpacePublicInputs {
            epoch_id: anchor.epoch_id,
            delta_blob_root: blob_root,
            protected_basis_root: anchor.protected_basis_root,
            wiregate_procrustes_root: anchor.wiregate_procrustes_root,
            wiregate_vec_q31: quantize_wiregate_q31(&wg_vec, policy.q31_scale).unwrap(),
            leak_bound_q31: quantize_bound_q31(anchor.leak_bound_b, policy.q31_scale).unwrap(),
            wire_bound_q31: quantize_bound_q31(anchor.wire_bound_b, policy.q31_scale).unwrap(),
        };
        let zk_proof = engine
            .generate_proof(
                &pub_in,
                &NullSpaceProofWitness {
                    measured_leak_q31: 0,
                    measured_wire_q31: 5,
                    witness_commit: [w + 1; 32],
                },
            )
            .unwrap();

        let mut env = NeoDeltaEnvelope {
            epoch_id: anchor.epoch_id,
            base_epoch_id: anchor.epoch_id,
            worker_id: kp.signer_id(),
            commit_nonce: nonce,
            biscuit_grant: b"neo-grant-t2".to_vec(),
            local_steps_k: 64,
            dataset_commit: [0x33; 32],
            toploc_digests: vec![[0x44; 32]],
            checkpoint_tree_root: [0x55; 32],
            codec: DeltaCodec::SparseLoCoTopK,
            delta_blob_root: blob_root,
            ef_residual_commit: [0x66; 32],
            wiregate_vec: wg_vec.clone(),
            zk_proof,
            full_delta: None,
            pq_sig: frame.pq_sig.clone(),
        };
        let e_dig = envelope_signing_digest(&env).unwrap();
        env.pq_sig = kp.sign_for_tier(anchor.assumption_tier, &e_dig).unwrap();

        let res = admissions.admit(
            &engine,
            &SubmissionBundle {
                envelope: &env,
                delta_blob_bytes: &blob,
                delta_values: &delta,
            },
        );
        if is_byzantine {
            assert!(res.is_err());
        } else {
            let (tau, trust) = res.unwrap();
            admitted_deltas.push(AdmittedDelta {
                worker_id: kp.signer_id(),
                staleness_tau: tau,
                trust_weight: trust,
                delta: delta.clone(),
            });
            contribs.push(WorkerContribution {
                worker_id: kp.signer_id(),
                delta,
                wiregate_vec: wg_vec,
                trust_weight: trust,
            });
        }
    }

    assert_eq!(admitted_deltas.len(), 4);

    let mut agg = AggregatorState::new(8);
    let receipt = agg
        .aggregate_epoch(
            1,
            &admitted_deltas,
            Some(&basis),
            &ClippedGossipConfig::default(),
        )
        .unwrap();
    assert!(receipt.post_merge_orth_leak_sq < 1e-24);

    let mut ledger = HoldoutLedger::new([0xEE; 32], 20.0, 2.0, 1).unwrap();
    let verdict = evaluate_promotion(
        &mut ledger,
        &PromotionThresholds::default(),
        &CandidateEvalInput {
            epoch_id: 1,
            candidate_weights_root: receipt.candidate_weights_root,
            paired_diffs: vec![0.30; 300],
            paired_pre_scores: None,
            core_pre_scores: None,
            core_fallback_diffs: vec![0.25; 300],
            mdl_description_bits: 10.0,
            matched_progress_replay_kl: 0.008,
            discriminant_safety_retention: 0.996,
            wiregate_candidate_drift: 0.96,
            tpm_nv_counter: 2,
            bits_to_bill: 1.0,
        },
    );
    assert_eq!(verdict.decision, PromotionDecision::Promote);
    assert!(ledger.verify_chain().is_ok());

    let holdout_grad = vec![0.0, -1.0, -1.0, 0.5, 0.0, -0.8, 0.9, -1.1];
    let payouts =
        compute_marginal_attribution(&holdout_grad, &contribs, &AttributionConfig::default())
            .unwrap();
    assert_eq!(payouts.iter().map(|p| p.share_bps).sum::<u32>(), 10_000);
}
