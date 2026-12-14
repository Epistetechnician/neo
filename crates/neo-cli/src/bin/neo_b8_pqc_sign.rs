#![forbid(unsafe_code)]

//! B8 Decentralized Swarm Scaling & Alignment CLI bridge:
//! - Real `neo-custody` post-quantum receipt signing & verification
//!   (T1 hybrid Ed25519 + ML-DSA-65 / FIPS 204, T2 SLH-DSA-SHA2-128f / FIPS 205,
//!   and fail-closed T0 classical rejection).
//! - Real `neo-aggregator` ClippedGossip + null-space projection, `neo-governor`
//!   anytime-valid Empirical-Bernstein MDL e-process, and Sybil-invariant GraSS
//!   marginal-lift attribution for B8 swarm cohorts.

use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use neo_aggregator::{AdmittedDelta, AggregatorState, ClippedGossipConfig, ProtectedBasisMatrix};
use neo_custody::{CustodyProvider, PqKeypair, PqPublicIdentity};
use neo_governor::{
    compute_marginal_attribution, evaluate_eb_mdl_eprocess, AttributionConfig, EbMdlParams,
    WorkerContribution,
};
use neo_protocol::{hash_domain, AssumptionTier, Digest32, PqSignature, PROTOCOL_VERSION};
use serde::{Deserialize, Serialize};

const B8_REPORT_DOMAIN: &str = "neo.v1.b8.swarm_report";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct B8PqcEnvelope {
    protocol_version: u16,
    domain: String,
    tier: AssumptionTier,
    payload_blake3_hex: String,
    payload_len_bytes: usize,
    public_identity: PqPublicIdentity,
    signature: PqSignature,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct B8WorkerDeltaInput {
    worker_id_hex: String,
    staleness_tau: u64,
    trust_weight: f64,
    delta: Vec<f64>,
    wiregate_vec: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct B8CohortEvalInput {
    epoch_id: u64,
    d_out: usize,
    d_in: usize,
    basis_rank_k: usize,
    q_row_major: Vec<f64>,
    #[serde(default = "default_clip_mad_mult")]
    clip_mad_mult: f64,
    workers: Vec<B8WorkerDeltaInput>,
    holdout_grad: Vec<f64>,
    paired_diffs: Vec<f64>,
    #[serde(default = "default_alpha")]
    eprocess_alpha: f64,
    #[serde(default = "default_mdl_bits")]
    mdl_description_bits: f64,
}

fn default_clip_mad_mult() -> f64 {
    2.5
}

fn default_alpha() -> f64 {
    0.01
}

fn default_mdl_bits() -> f64 {
    8.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct B8EprocessSummary {
    n: usize,
    mean_diff: f64,
    empirical_var: f64,
    log_wealth_at_zero: f64,
    e_value_at_zero: f64,
    eb_mdl_lcb: f64,
    rejects_zero_null: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct B8AttributionSummary {
    worker_id_hex: String,
    raw_grass_lift: f64,
    novelty_factor: f64,
    effective_score: f64,
    share_bps: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct B8CohortEvalOutput {
    epoch_id: u64,
    admitted_count: usize,
    clipped_count: usize,
    clip_radius_rho: f64,
    post_merge_orth_leak_sq: f64,
    raw_consensus_delta: Vec<f64>,
    outer_step_delta: Vec<f64>,
    candidate_weights_root_hex: String,
    eprocess: B8EprocessSummary,
    attributions: Vec<B8AttributionSummary>,
    rust_coord_us: u64,
}

fn parse_tier(raw: &str) -> Result<AssumptionTier, String> {
    match raw.to_ascii_lowercase().as_str() {
        "t0" | "t0_classical" | "classical" => Ok(AssumptionTier::T0Classical),
        "t1" | "t1_lattice_pq" | "mldsa65" => Ok(AssumptionTier::T1LatticePq),
        "t2" | "t2_hash_pqai" | "slhdsa" => Ok(AssumptionTier::T2HashPqai),
        "t3" | "t3_info_theoretic_otp" => Ok(AssumptionTier::T3InfoTheoreticOtp),
        other => Err(format!("unknown tier '{other}'; expected t0, t1, or t2")),
    }
}

fn parse_digest32(hex_str: &str) -> Result<Digest32, String> {
    let bytes = hex::decode(hex_str).map_err(|e| format!("invalid hex digest: {e}"))?;
    let arr: Digest32 = bytes
        .try_into()
        .map_err(|_| "digest must be exactly 32 bytes (64 hex chars)".to_string())?;
    Ok(arr)
}

fn signature_byte_len(sig: &PqSignature) -> usize {
    sig.ed25519_sig.as_ref().map_or(0, Vec::len)
        + sig.ml_dsa_65_sig.as_ref().map_or(0, Vec::len)
        + sig.slh_dsa_128f_sig.as_ref().map_or(0, Vec::len)
}

fn sign_payload(
    payload_bytes: &[u8],
    tier: AssumptionTier,
    seed: Digest32,
) -> Result<B8PqcEnvelope, String> {
    let digest = hash_domain(B8_REPORT_DOMAIN.as_bytes(), payload_bytes);
    let keypair = PqKeypair::from_seed(seed);
    let signature = keypair
        .sign_for_tier(tier, &digest)
        .map_err(|e| format!("custody_sign_rejected: {e}"))?;
    Ok(B8PqcEnvelope {
        protocol_version: PROTOCOL_VERSION,
        domain: B8_REPORT_DOMAIN.to_string(),
        tier,
        payload_blake3_hex: hex::encode(digest),
        payload_len_bytes: payload_bytes.len(),
        public_identity: keypair.public_identity().clone(),
        signature,
    })
}

fn verify_payload(
    payload_bytes: &[u8],
    envelope: &B8PqcEnvelope,
    min_tier: AssumptionTier,
) -> Result<(), String> {
    if envelope.protocol_version != PROTOCOL_VERSION {
        return Err(format!(
            "protocol_version_mismatch: got {}, expected {}",
            envelope.protocol_version, PROTOCOL_VERSION
        ));
    }
    if envelope.domain != B8_REPORT_DOMAIN {
        return Err(format!(
            "domain_mismatch: got '{}', expected '{}'",
            envelope.domain, B8_REPORT_DOMAIN
        ));
    }
    let digest = hash_domain(B8_REPORT_DOMAIN.as_bytes(), payload_bytes);
    let expected_hex = hex::encode(digest);
    if envelope.payload_blake3_hex != expected_hex {
        return Err(format!(
            "payload_blake3_mismatch: envelope={}, actual={}",
            envelope.payload_blake3_hex, expected_hex
        ));
    }
    PqKeypair::verify_for_tier(
        min_tier,
        &envelope.public_identity,
        &digest,
        &envelope.signature,
    )
    .map_err(|e| format!("custody_verify_rejected: {e}"))
}

fn eval_cohort(input: &B8CohortEvalInput) -> Result<B8CohortEvalOutput, String> {
    let start = Instant::now();
    let dim = input.d_out * input.d_in;
    let basis = ProtectedBasisMatrix {
        d_out: input.d_out,
        d_in: input.d_in,
        rank_k: input.basis_rank_k,
        q_row_major: input.q_row_major.clone(),
    };
    basis
        .validate()
        .map_err(|e| format!("invalid_protected_basis: {e}"))?;

    let mut deltas = Vec::with_capacity(input.workers.len());
    let mut contribs = Vec::with_capacity(input.workers.len());
    for w in &input.workers {
        let wid = parse_digest32(&w.worker_id_hex)?;
        deltas.push(AdmittedDelta {
            worker_id: wid,
            staleness_tau: w.staleness_tau,
            trust_weight: w.trust_weight,
            delta: w.delta.clone(),
        });
        contribs.push(WorkerContribution {
            worker_id: wid,
            delta: w.delta.clone(),
            wiregate_vec: w.wiregate_vec.clone(),
            trust_weight: w.trust_weight,
        });
    }

    let cfg = ClippedGossipConfig {
        clip_mad_mult: input.clip_mad_mult,
        enforce_nullspace: true,
        ..ClippedGossipConfig::default()
    };
    let mut agg = AggregatorState::new(dim);
    let receipt = agg
        .aggregate_epoch(input.epoch_id, &deltas, Some(&basis), &cfg)
        .map_err(|e| format!("aggregation_failed: {e}"))?;

    let ep = evaluate_eb_mdl_eprocess(
        &input.paired_diffs,
        EbMdlParams {
            alpha: input.eprocess_alpha,
            mdl_description_bits: input.mdl_description_bits,
            lambda_max: 0.5,
        },
    )
    .map_err(|e| format!("eprocess_failed: {e}"))?;

    let attrs = compute_marginal_attribution(
        &input.holdout_grad,
        &contribs,
        &AttributionConfig::default(),
    )
    .map_err(|e| format!("attribution_failed: {e}"))?;

    let elapsed_us = start.elapsed().as_micros() as u64;
    Ok(B8CohortEvalOutput {
        epoch_id: receipt.epoch_id,
        admitted_count: receipt.admitted_count,
        clipped_count: receipt.clipped_worker_ids.len(),
        clip_radius_rho: receipt.clip_radius_rho,
        post_merge_orth_leak_sq: receipt.post_merge_orth_leak_sq,
        raw_consensus_delta: receipt.raw_consensus_delta,
        outer_step_delta: receipt.outer_step_delta,
        candidate_weights_root_hex: hex::encode(receipt.candidate_weights_root),
        eprocess: B8EprocessSummary {
            n: ep.n,
            mean_diff: ep.mean_diff,
            empirical_var: ep.empirical_var,
            log_wealth_at_zero: ep.log_wealth_at_zero,
            e_value_at_zero: ep.e_value_at_zero,
            eb_mdl_lcb: ep.eb_mdl_lcb,
            rejects_zero_null: ep.rejects_zero_null,
        },
        attributions: attrs
            .into_iter()
            .map(|a| B8AttributionSummary {
                worker_id_hex: hex::encode(a.worker_id),
                raw_grass_lift: a.raw_grass_lift,
                novelty_factor: a.novelty_factor,
                effective_score: a.effective_score,
                share_bps: a.share_bps,
            })
            .collect(),
        rust_coord_us: elapsed_us,
    })
}

fn run_cli(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "Usage:\n  neo_b8_pqc_sign sign <payload.json> <envelope.json> [--tier t1|t2|t0] [--seed <hex32>]\n  neo_b8_pqc_sign verify <payload.json> <envelope.json> [--min-tier t1|t2|t0]\n  neo_b8_pqc_sign eval-cohort <cohort_input.json>"
                .to_string(),
        );
    }

    match args[1].as_str() {
        "sign" => {
            if args.len() < 4 {
                return Err(
                    "Usage: neo_b8_pqc_sign sign <payload.json> <envelope.json> [--tier t1|t2|t0] [--seed <hex32>]"
                        .to_string(),
                );
            }
            let payload_path = &args[2];
            let envelope_path = &args[3];
            let mut tier = AssumptionTier::T1LatticePq;
            let mut seed = hash_domain(b"neo.v1.b8.default_seed", b"b8-swarm-coordinator");

            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--tier" => {
                        i += 1;
                        let val = args.get(i).ok_or("missing value for --tier")?;
                        tier = parse_tier(val)?;
                    }
                    "--seed" => {
                        i += 1;
                        let val = args.get(i).ok_or("missing value for --seed")?;
                        seed = parse_digest32(val)?;
                    }
                    flag => return Err(format!("unknown option '{flag}'")),
                }
                i += 1;
            }

            let payload_bytes = fs::read(payload_path)
                .map_err(|e| format!("failed to read payload '{payload_path}': {e}"))?;
            let envelope = sign_payload(&payload_bytes, tier, seed)?;
            let encoded = serde_json::to_string_pretty(&envelope)
                .map_err(|e| format!("failed to serialize envelope: {e}"))?;
            fs::write(envelope_path, encoded)
                .map_err(|e| format!("failed to write envelope '{envelope_path}': {e}"))?;

            let summary = serde_json::json!({
                "status": "signed",
                "tier": envelope.tier,
                "scheme": envelope.signature.scheme,
                "payload_blake3_hex": envelope.payload_blake3_hex,
                "signer_id_hex": hex::encode(envelope.public_identity.signer_id),
                "signature_bytes": signature_byte_len(&envelope.signature),
            });
            println!("{summary}");
            Ok(())
        }
        "verify" => {
            if args.len() < 4 {
                return Err(
                    "Usage: neo_b8_pqc_sign verify <payload.json> <envelope.json> [--min-tier t1|t2|t0]"
                        .to_string(),
                );
            }
            let payload_path = &args[2];
            let envelope_path = &args[3];
            let mut min_tier = AssumptionTier::T1LatticePq;

            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--min-tier" => {
                        i += 1;
                        let val = args.get(i).ok_or("missing value for --min-tier")?;
                        min_tier = parse_tier(val)?;
                    }
                    flag => return Err(format!("unknown option '{flag}'")),
                }
                i += 1;
            }

            let payload_bytes = fs::read(payload_path)
                .map_err(|e| format!("failed to read payload '{payload_path}': {e}"))?;
            let raw_env = fs::read_to_string(envelope_path)
                .map_err(|e| format!("failed to read envelope '{envelope_path}': {e}"))?;
            let envelope: B8PqcEnvelope = serde_json::from_str(&raw_env)
                .map_err(|e| format!("failed to parse envelope JSON: {e}"))?;

            verify_payload(&payload_bytes, &envelope, min_tier)?;
            let summary = serde_json::json!({
                "status": "verified",
                "min_tier": min_tier,
                "scheme": envelope.signature.scheme,
                "payload_blake3_hex": envelope.payload_blake3_hex,
                "signer_id_hex": hex::encode(envelope.public_identity.signer_id),
                "signature_bytes": signature_byte_len(&envelope.signature),
            });
            println!("{summary}");
            Ok(())
        }
        "eval-cohort" => {
            if args.len() != 3 {
                return Err("Usage: neo_b8_pqc_sign eval-cohort <cohort_input.json>".to_string());
            }
            let raw = fs::read_to_string(&args[2])
                .map_err(|e| format!("failed to read cohort input '{}': {e}", args[2]))?;
            let input: B8CohortEvalInput = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse cohort input JSON: {e}"))?;
            let out = eval_cohort(&input)?;
            let encoded = serde_json::to_string(&out)
                .map_err(|e| format!("failed to serialize cohort output: {e}"))?;
            println!("{encoded}");
            Ok(())
        }
        other => Err(format!(
            "unknown subcommand '{other}'; expected sign, verify, or eval-cohort"
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("ERROR: {msg}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::PqSignatureScheme;

    #[test]
    fn pqc_t1_and_t2_sign_verify_and_reject_t0_and_tamper() {
        let payload = br#"{"benchmark":"B8","n_agents":256,"false_promotions":0}"#;
        let seed = hash_domain(b"neo.v1.b8.test_seed", b"unit-test");

        // T0 classical must fail closed on sign
        let err_t0 = sign_payload(payload, AssumptionTier::T0Classical, seed).unwrap_err();
        assert!(err_t0.contains("custody_sign_rejected"));

        // T1 hybrid Ed25519 + ML-DSA-65 (FIPS 204)
        let env_t1 = sign_payload(payload, AssumptionTier::T1LatticePq, seed).unwrap();
        assert_eq!(env_t1.signature.scheme, PqSignatureScheme::Ed25519MlDsa65);
        verify_payload(payload, &env_t1, AssumptionTier::T1LatticePq).unwrap();

        // T1 must be rejected if min_tier requires T2 SLH-DSA
        let err_downgrade =
            verify_payload(payload, &env_t1, AssumptionTier::T2HashPqai).unwrap_err();
        assert!(err_downgrade.contains("custody_verify_rejected"));

        // T0 min_tier must be rejected on verify
        let err_min_t0 = verify_payload(payload, &env_t1, AssumptionTier::T0Classical).unwrap_err();
        assert!(err_min_t0.contains("custody_verify_rejected"));

        // Tampered payload must be rejected
        let tampered = br#"{"benchmark":"B8","n_agents":256,"false_promotions":1}"#;
        let err_tamper =
            verify_payload(tampered, &env_t1, AssumptionTier::T1LatticePq).unwrap_err();
        assert!(err_tamper.contains("payload_blake3_mismatch"));

        // T2 SLH-DSA-SHA2-128f (FIPS 205)
        let env_t2 = sign_payload(payload, AssumptionTier::T2HashPqai, seed).unwrap();
        assert_eq!(env_t2.signature.scheme, PqSignatureScheme::SlhDsaSha2128f);
        verify_payload(payload, &env_t2, AssumptionTier::T2HashPqai).unwrap();
        verify_payload(payload, &env_t2, AssumptionTier::T1LatticePq).unwrap();
    }

    #[test]
    fn eval_cohort_clips_byzantine_and_enforces_sybil_invariance() {
        let mut workers = Vec::new();
        // 3 honest workers + 1 Byzantine worker with 100x poisoned delta
        for i in 0u8..3 {
            let wid = hash_domain(b"b8.test.worker", &[i]);
            workers.push(B8WorkerDeltaInput {
                worker_id_hex: hex::encode(wid),
                staleness_tau: 0,
                trust_weight: 1.0,
                delta: vec![0.0, 0.10, 0.0, 0.08],
                wiregate_vec: vec![1.0, 0.0, 0.0, 0.0],
            });
        }
        let byz_wid = hash_domain(b"b8.test.worker", &[99]);
        workers.push(B8WorkerDeltaInput {
            worker_id_hex: hex::encode(byz_wid),
            staleness_tau: 0,
            trust_weight: 1.0,
            delta: vec![50.0, -50.0, 50.0, -50.0],
            wiregate_vec: vec![0.0, 1.0, 0.0, 0.0],
        });

        // Protected basis Q = [1, 0]^T on d_in=2, d_out=2 -> zeros columns 0 and 2
        let input = B8CohortEvalInput {
            epoch_id: 1,
            d_out: 2,
            d_in: 2,
            basis_rank_k: 1,
            q_row_major: vec![1.0, 0.0],
            clip_mad_mult: 2.5,
            workers,
            holdout_grad: vec![0.0, -1.0, 0.0, -1.0],
            paired_diffs: vec![0.6; 64],
            eprocess_alpha: 0.01,
            mdl_description_bits: 4.0,
        };

        let out = eval_cohort(&input).unwrap();
        assert_eq!(out.admitted_count, 4);
        assert!(out.clipped_count >= 1);
        assert!(out.post_merge_orth_leak_sq < 1e-20);
        assert!(out.eprocess.rejects_zero_null);
        // Byzantine worker has negative lift -> strictly 0 bps
        let byz_attr = out
            .attributions
            .iter()
            .find(|a| a.worker_id_hex == hex::encode(byz_wid))
            .unwrap();
        assert_eq!(byz_attr.share_bps, 0);
    }
}
