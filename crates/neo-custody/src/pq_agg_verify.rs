#![forbid(unsafe_code)]

use neo_protocol::{hash_domain, Digest32};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical FIPS 204 ML-DSA-65 signature size in bytes (used for wire-size crossover policies).
pub const ML_DSA_65_SIG_BYTES: u64 = 3_309;
/// Canonical FIPS 205 SLH-DSA-SHA2-128f signature size in bytes.
pub const SLH_DSA_SHA2_128F_SIG_BYTES: u64 = 17_088;

pub const PQ_SIG_AGG_SCHEMA_V1: &str = "neo.pq_sig_agg.keccak_wots_l2.v1";

const ADAPTER_MAGIC: &[u8; 8] = b"NEOPQA01";
const ADAPTER_VERSION: u16 = 1;
/// Deterministic adapter envelope length: magic(8) + version(2) + transcript_tag(32) = 42 bytes.
pub const DETERMINISTIC_PQ_AGG_PROOF_LEN: usize = 42;

/// Ordered FRI security regime hierarchy for two-level recursive Keccak-256 WOTS+/XMSS
/// Circle-STARK signature aggregation (implemented externally in `abzu-stwo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PqSigAggSecurityRegime {
    /// 128-bit conjectured FRI security across Inner, L1, and L2 (`b>=4, q>=27, pow>=20`).
    Conjectured128 = 1,
    /// 128-bit proven Johnson-bound security at L1 and L2 (`q>=54`), with `q>=27` Inner proofs.
    L1L2ProvenJohnson128 = 2,
    /// End-to-end 128-bit proven Johnson-bound security across Inner, L1, and L2 (`b>=4, q>=54, pow>=20`).
    /// Zero proximity-gap conjectures anywhere in the three-layer recursion stack.
    FullProvenJohnson128 = 3,
}

impl PqSigAggSecurityRegime {
    fn tag_byte(self) -> u8 {
        match self {
            Self::Conjectured128 => 1,
            Self::L1L2ProvenJohnson128 => 2,
            Self::FullProvenJohnson128 => 3,
        }
    }

    fn min_query_counts(self) -> (usize, usize, usize) {
        match self {
            Self::Conjectured128 => (27, 27, 27),
            Self::L1L2ProvenJohnson128 => (27, 54, 54),
            Self::FullProvenJohnson128 => (54, 54, 54),
        }
    }
}

/// Public statement for a single aggregated Keccak-256 WOTS+/XMSS signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqSigAggStatement {
    pub pk_root: Digest32,
    pub msg_hash: Digest32,
}

/// Verification policy enforced at the `neo-custody` boundary to prevent regime downgrades,
/// unpinned verifier-key substitution, or weakened FRI parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqSigAggPolicy {
    pub min_regime: PqSigAggSecurityRegime,
    pub min_log_blowup: u32,
    pub min_pow_bits: u32,
    pub expected_l1_pp_root: Option<Digest32>,
    pub expected_l2_pp_root: Option<Digest32>,
    pub require_smaller_than_ml_dsa_65: bool,
}

impl Default for PqSigAggPolicy {
    fn default() -> Self {
        Self {
            min_regime: PqSigAggSecurityRegime::FullProvenJohnson128,
            min_log_blowup: 4,
            min_pow_bits: 20,
            expected_l1_pp_root: None,
            expected_l2_pp_root: None,
            require_smaller_than_ml_dsa_65: true,
        }
    }
}

/// Portable receipt envelope for a two-level recursive Keccak-256 WOTS+/XMSS aggregation proof.
///
/// Designed as a clean protocol boundary so external Circle-STARK verifiers (e.g., `abzu-stwo`)
/// plug behind [`PqSigAggVerifier`] without duplicating TCB prover/verifier code inside `neo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqSigAggReceipt {
    pub schema: String,
    pub regime: PqSigAggSecurityRegime,
    pub inner_k: usize,
    pub b1: usize,
    pub b2: usize,
    pub inner_log_blowup: u32,
    pub inner_n_queries: usize,
    pub inner_pow_bits: u32,
    pub l1_n_queries: usize,
    pub l2_log_blowup: u32,
    pub l2_n_queries: usize,
    pub l2_pow_bits: u32,
    pub l1_pp_root: Digest32,
    pub l2_pp_root: Digest32,
    pub statement_root: Digest32,
    pub wire_bytes: u64,
    pub proof_bytes: Vec<u8>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PqSigAggVerifyError {
    #[error("unsupported receipt schema: {0}")]
    InvalidSchema(String),
    #[error("aggregated signature batch must be non-empty")]
    EmptyBatch,
    #[error("invalid recursive shape (inner_k={inner_k}, b1={b1}, b2={b2})")]
    InvalidShape {
        inner_k: usize,
        b1: usize,
        b2: usize,
    },
    #[error("statement count mismatch: expected {expected}, got {got}")]
    StatementCountMismatch { expected: usize, got: usize },
    #[error("security regime downgrade: required at least {required:?}, got {got:?}")]
    RegimeDowngrade {
        required: PqSigAggSecurityRegime,
        got: PqSigAggSecurityRegime,
    },
    #[error("PCS parameters below claimed regime/policy: {0}")]
    WeakPcsParameters(&'static str),
    #[error("pinned L1 preprocessed root mismatch")]
    L1PreprocessedRootMismatch,
    #[error("pinned L2 preprocessed root mismatch")]
    L2PreprocessedRootMismatch,
    #[error(
        "wire size {wire_bytes} B is not smaller than raw ML-DSA-65 baseline {baseline_bytes} B"
    )]
    WireSizePolicyExceeded {
        wire_bytes: u64,
        baseline_bytes: u64,
    },
    #[error("statement commitment mismatch")]
    StatementRootMismatch,
    #[error("invalid proof envelope header or length")]
    InvalidEnvelope,
    #[error("proof transcript authentication failed")]
    TranscriptMismatch,
    #[error("external PQ aggregation verifier failed: {0}")]
    ExternalVerifierRejected(String),
}

/// Computes the canonical domain-separated BLAKE3 commitment over all `N` aggregated statements.
pub fn compute_statement_root(statements: &[PqSigAggStatement]) -> Digest32 {
    let mut buf = Vec::with_capacity(8 + statements.len() * 64);
    buf.extend_from_slice(&(statements.len() as u64).to_le_bytes());
    for s in statements {
        buf.extend_from_slice(&s.pk_root);
        buf.extend_from_slice(&s.msg_hash);
    }
    hash_domain(b"neo.v1.pq_sig_agg.statement_root", &buf)
}

/// Enforces all structural, security-regime, PCS-parameter, root-pinning, wire-size, and
/// statement-commitment invariants shared by every [`PqSigAggVerifier`] backend.
pub fn validate_receipt_policy(
    statements: &[PqSigAggStatement],
    receipt: &PqSigAggReceipt,
    policy: &PqSigAggPolicy,
) -> Result<(), PqSigAggVerifyError> {
    if receipt.schema != PQ_SIG_AGG_SCHEMA_V1 {
        return Err(PqSigAggVerifyError::InvalidSchema(receipt.schema.clone()));
    }
    if statements.is_empty() {
        return Err(PqSigAggVerifyError::EmptyBatch);
    }
    let expected_n = receipt
        .inner_k
        .checked_mul(receipt.b1)
        .and_then(|v| v.checked_mul(receipt.b2))
        .filter(|&v| v > 0)
        .ok_or(PqSigAggVerifyError::InvalidShape {
            inner_k: receipt.inner_k,
            b1: receipt.b1,
            b2: receipt.b2,
        })?;
    if statements.len() != expected_n {
        return Err(PqSigAggVerifyError::StatementCountMismatch {
            expected: expected_n,
            got: statements.len(),
        });
    }
    if receipt.regime < policy.min_regime {
        return Err(PqSigAggVerifyError::RegimeDowngrade {
            required: policy.min_regime,
            got: receipt.regime,
        });
    }
    if receipt.inner_log_blowup < policy.min_log_blowup
        || receipt.l2_log_blowup < policy.min_log_blowup
    {
        return Err(PqSigAggVerifyError::WeakPcsParameters("log_blowup_factor"));
    }
    if receipt.inner_pow_bits < policy.min_pow_bits || receipt.l2_pow_bits < policy.min_pow_bits {
        return Err(PqSigAggVerifyError::WeakPcsParameters("pow_bits"));
    }
    let (min_q_in, min_q_l1, min_q_l2) = receipt.regime.min_query_counts();
    if receipt.inner_n_queries < min_q_in {
        return Err(PqSigAggVerifyError::WeakPcsParameters("inner_n_queries"));
    }
    if receipt.l1_n_queries < min_q_l1 {
        return Err(PqSigAggVerifyError::WeakPcsParameters("l1_n_queries"));
    }
    if receipt.l2_n_queries < min_q_l2 {
        return Err(PqSigAggVerifyError::WeakPcsParameters("l2_n_queries"));
    }
    if let Some(expected_l1) = policy.expected_l1_pp_root {
        if receipt.l1_pp_root != expected_l1 {
            return Err(PqSigAggVerifyError::L1PreprocessedRootMismatch);
        }
    }
    if let Some(expected_l2) = policy.expected_l2_pp_root {
        if receipt.l2_pp_root != expected_l2 {
            return Err(PqSigAggVerifyError::L2PreprocessedRootMismatch);
        }
    }
    if policy.require_smaller_than_ml_dsa_65 {
        let baseline = ML_DSA_65_SIG_BYTES.saturating_mul(expected_n as u64);
        if receipt.wire_bytes == 0 || receipt.wire_bytes >= baseline {
            return Err(PqSigAggVerifyError::WireSizePolicyExceeded {
                wire_bytes: receipt.wire_bytes,
                baseline_bytes: baseline,
            });
        }
    }
    let computed_root = compute_statement_root(statements);
    if computed_root != receipt.statement_root {
        return Err(PqSigAggVerifyError::StatementRootMismatch);
    }
    Ok(())
}

/// Trait abstracting external two-level recursive Keccak-256 WOTS+/XMSS signature aggregation
/// verifiers (e.g., `abzu-stwo::keccak_wots_rec_air::verify_keccak_wots_l2_recursive`) behind
/// a single fail-closed custody seam.
pub trait PqSigAggVerifier {
    fn verify_aggregated_signatures(
        &self,
        statements: &[PqSigAggStatement],
        receipt: &PqSigAggReceipt,
        policy: &PqSigAggPolicy,
    ) -> Result<(), PqSigAggVerifyError>;
}

/// Phase 0 deterministic reference adapter enforcing all policy, regime, root-pinning,
/// statement-binding, and transcript-authentication checks without duplicating private
/// Circle-STARK verifier code inside `neo`.
#[derive(Debug, Clone, Default)]
pub struct DeterministicPqSigAggAdapter;

impl DeterministicPqSigAggAdapter {
    fn compute_transcript_tag(receipt: &PqSigAggReceipt) -> Digest32 {
        let mut buf = Vec::with_capacity(192);
        buf.extend_from_slice(receipt.schema.as_bytes());
        buf.push(receipt.regime.tag_byte());
        buf.extend_from_slice(&(receipt.inner_k as u64).to_le_bytes());
        buf.extend_from_slice(&(receipt.b1 as u64).to_le_bytes());
        buf.extend_from_slice(&(receipt.b2 as u64).to_le_bytes());
        buf.extend_from_slice(&receipt.inner_log_blowup.to_le_bytes());
        buf.extend_from_slice(&(receipt.inner_n_queries as u64).to_le_bytes());
        buf.extend_from_slice(&receipt.inner_pow_bits.to_le_bytes());
        buf.extend_from_slice(&(receipt.l1_n_queries as u64).to_le_bytes());
        buf.extend_from_slice(&receipt.l2_log_blowup.to_le_bytes());
        buf.extend_from_slice(&(receipt.l2_n_queries as u64).to_le_bytes());
        buf.extend_from_slice(&receipt.l2_pow_bits.to_le_bytes());
        buf.extend_from_slice(&receipt.l1_pp_root);
        buf.extend_from_slice(&receipt.l2_pp_root);
        buf.extend_from_slice(&receipt.statement_root);
        buf.extend_from_slice(&receipt.wire_bytes.to_le_bytes());
        hash_domain(b"neo.v1.pq_sig_agg.deterministic_tag", &buf)
    }

    /// Seals a deterministic reference envelope for testing and Phase 0 adapter wiring.
    pub fn seal_reference_envelope(receipt: &mut PqSigAggReceipt) {
        let tag = Self::compute_transcript_tag(receipt);
        let mut out = Vec::with_capacity(DETERMINISTIC_PQ_AGG_PROOF_LEN);
        out.extend_from_slice(ADAPTER_MAGIC);
        out.extend_from_slice(&ADAPTER_VERSION.to_le_bytes());
        out.extend_from_slice(&tag);
        receipt.proof_bytes = out;
    }
}

impl PqSigAggVerifier for DeterministicPqSigAggAdapter {
    fn verify_aggregated_signatures(
        &self,
        statements: &[PqSigAggStatement],
        receipt: &PqSigAggReceipt,
        policy: &PqSigAggPolicy,
    ) -> Result<(), PqSigAggVerifyError> {
        validate_receipt_policy(statements, receipt, policy)?;
        if receipt.proof_bytes.len() != DETERMINISTIC_PQ_AGG_PROOF_LEN {
            return Err(PqSigAggVerifyError::InvalidEnvelope);
        }
        if &receipt.proof_bytes[0..8] != ADAPTER_MAGIC {
            return Err(PqSigAggVerifyError::InvalidEnvelope);
        }
        let version = u16::from_le_bytes([receipt.proof_bytes[8], receipt.proof_bytes[9]]);
        if version != ADAPTER_VERSION {
            return Err(PqSigAggVerifyError::InvalidEnvelope);
        }
        let expected_tag = Self::compute_transcript_tag(receipt);
        if receipt.proof_bytes[10..42] != expected_tag {
            return Err(PqSigAggVerifyError::TranscriptMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
struct ExternalVerifyRequest<'a> {
    statements: &'a [PqSigAggStatement],
    receipt: &'a PqSigAggReceipt,
}

#[derive(Debug, Deserialize)]
struct ExternalVerifyResponse {
    verified: bool,
    #[serde(default)]
    error: Option<String>,
}

/// External-process [`PqSigAggVerifier`] bridge (e.g., `abzu-stwo`'s `keccak_wots_neo_bridge`).
///
/// Enforces [`validate_receipt_policy`] inside `neo` first (fail-closed on regime downgrades,
/// FRI floors, pinned L1/L2 roots, and statement commitments) before delegating cryptographic
/// Circle-STARK verification to the external binary over stdin/stdout JSON, keeping zero TCB
/// prover/verifier code duplicated inside `neo`.
#[derive(Debug, Clone)]
pub struct ExternalCommandPqSigAggVerifier {
    pub command: std::path::PathBuf,
    pub args: Vec<String>,
}

impl ExternalCommandPqSigAggVerifier {
    #[must_use]
    pub fn new(command: impl Into<std::path::PathBuf>) -> Self {
        Self {
            command: command.into(),
            args: vec!["verify".to_string()],
        }
    }
}

impl PqSigAggVerifier for ExternalCommandPqSigAggVerifier {
    fn verify_aggregated_signatures(
        &self,
        statements: &[PqSigAggStatement],
        receipt: &PqSigAggReceipt,
        policy: &PqSigAggPolicy,
    ) -> Result<(), PqSigAggVerifyError> {
        validate_receipt_policy(statements, receipt, policy)?;
        let req_json = serde_json::to_vec(&ExternalVerifyRequest {
            statements,
            receipt,
        })
        .map_err(|e| PqSigAggVerifyError::ExternalVerifierRejected(format!("encode: {e}")))?;
        let mut child = std::process::Command::new(&self.command)
            .args(&self.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| {
                PqSigAggVerifyError::ExternalVerifierRejected(format!(
                    "spawn {}: {e}",
                    self.command.display()
                ))
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin.write_all(&req_json).map_err(|e| {
                PqSigAggVerifyError::ExternalVerifierRejected(format!("stdin write: {e}"))
            })?;
        }
        let output = child.wait_with_output().map_err(|e| {
            PqSigAggVerifyError::ExternalVerifierRejected(format!("wait failed: {e}"))
        })?;
        let resp: ExternalVerifyResponse = serde_json::from_slice(&output.stdout).map_err(|e| {
            let stderr = String::from_utf8_lossy(&output.stderr);
            PqSigAggVerifyError::ExternalVerifierRejected(format!(
                "malformed response ({e}); stderr={stderr}"
            ))
        })?;
        if !output.status.success() || !resp.verified {
            return Err(PqSigAggVerifyError::ExternalVerifierRejected(
                resp.error
                    .unwrap_or_else(|| format!("verifier exited with {}", output.status)),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_full_pj_n352() -> (Vec<PqSigAggStatement>, PqSigAggReceipt, PqSigAggPolicy) {
        let n = 11 * 8 * 4;
        let statements: Vec<PqSigAggStatement> = (0..n)
            .map(|i| PqSigAggStatement {
                pk_root: [0xA1; 32],
                msg_hash: hash_domain(b"neo.test.keccak_wots.msg", &(i as u64).to_le_bytes()),
            })
            .collect();
        let l1_pp_root = [0x11; 32];
        let l2_pp_root = [0x22; 32];
        let mut receipt = PqSigAggReceipt {
            schema: PQ_SIG_AGG_SCHEMA_V1.to_string(),
            regime: PqSigAggSecurityRegime::FullProvenJohnson128,
            inner_k: 11,
            b1: 8,
            b2: 4,
            inner_log_blowup: 4,
            inner_n_queries: 54,
            inner_pow_bits: 20,
            l1_n_queries: 54,
            l2_log_blowup: 4,
            l2_n_queries: 54,
            l2_pow_bits: 20,
            l1_pp_root,
            l2_pp_root,
            statement_root: compute_statement_root(&statements),
            wire_bytes: 795_053,
            proof_bytes: Vec::new(),
        };
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut receipt);
        let policy = PqSigAggPolicy {
            min_regime: PqSigAggSecurityRegime::FullProvenJohnson128,
            min_log_blowup: 4,
            min_pow_bits: 20,
            expected_l1_pp_root: Some(l1_pp_root),
            expected_l2_pp_root: Some(l2_pp_root),
            require_smaller_than_ml_dsa_65: true,
        };
        (statements, receipt, policy)
    }

    #[test]
    fn valid_full_proven_johnson_receipt_verifies_and_all_mutations_fail_closed() {
        let adapter = DeterministicPqSigAggAdapter;
        let (statements, receipt, policy) = fixture_full_pj_n352();
        assert!(adapter
            .verify_aggregated_signatures(&statements, &receipt, &policy)
            .is_ok());

        // 1. Mutated message hash
        let mut bad_msg = statements.clone();
        bad_msg[0].msg_hash[0] ^= 1;
        assert_eq!(
            adapter.verify_aggregated_signatures(&bad_msg, &receipt, &policy),
            Err(PqSigAggVerifyError::StatementRootMismatch)
        );

        // 2. Mutated pk_root
        let mut bad_pk = statements.clone();
        bad_pk[17].pk_root[31] ^= 0x80;
        assert_eq!(
            adapter.verify_aggregated_signatures(&bad_pk, &receipt, &policy),
            Err(PqSigAggVerifyError::StatementRootMismatch)
        );

        // 3. Reordered statements
        let mut reordered = statements.clone();
        reordered.swap(0, 1);
        assert_eq!(
            adapter.verify_aggregated_signatures(&reordered, &receipt, &policy),
            Err(PqSigAggVerifyError::StatementRootMismatch)
        );

        // 4. Regime downgrade (Conjectured128 under FullProvenJohnson128 policy)
        let mut downgraded = receipt.clone();
        downgraded.regime = PqSigAggSecurityRegime::Conjectured128;
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut downgraded);
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements, &downgraded, &policy),
            Err(PqSigAggVerifyError::RegimeDowngrade {
                required: PqSigAggSecurityRegime::FullProvenJohnson128,
                got: PqSigAggSecurityRegime::Conjectured128,
            })
        );

        // 5. Spoofed FullProvenJohnson128 label with weakened inner_n_queries=27
        let mut spoofed_q = receipt.clone();
        spoofed_q.inner_n_queries = 27;
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut spoofed_q);
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements, &spoofed_q, &policy),
            Err(PqSigAggVerifyError::WeakPcsParameters("inner_n_queries"))
        );

        // 6. Weakened PoW grinding bits
        let mut weak_pow = receipt.clone();
        weak_pow.l2_pow_bits = 12;
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut weak_pow);
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements, &weak_pow, &policy),
            Err(PqSigAggVerifyError::WeakPcsParameters("pow_bits"))
        );

        // 7. Substituted L1 preprocessed root
        let mut bad_l1 = receipt.clone();
        bad_l1.l1_pp_root[0] ^= 0xFF;
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut bad_l1);
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements, &bad_l1, &policy),
            Err(PqSigAggVerifyError::L1PreprocessedRootMismatch)
        );

        // 8. Substituted L2 preprocessed root
        let mut bad_l2 = receipt.clone();
        bad_l2.l2_pp_root[0] ^= 0xFF;
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut bad_l2);
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements, &bad_l2, &policy),
            Err(PqSigAggVerifyError::L2PreprocessedRootMismatch)
        );

        // 9. Wire size exceeds ML-DSA-65 baseline
        let mut bloated = receipt.clone();
        bloated.wire_bytes = ML_DSA_65_SIG_BYTES * (statements.len() as u64);
        DeterministicPqSigAggAdapter::seal_reference_envelope(&mut bloated);
        assert!(matches!(
            adapter.verify_aggregated_signatures(&statements, &bloated, &policy),
            Err(PqSigAggVerifyError::WireSizePolicyExceeded { .. })
        ));

        // 10. Corrupted proof tag byte
        let mut bad_proof = receipt.clone();
        bad_proof.proof_bytes[41] ^= 0x01;
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements, &bad_proof, &policy),
            Err(PqSigAggVerifyError::TranscriptMismatch)
        );

        // 11. Statement count mismatch
        assert_eq!(
            adapter.verify_aggregated_signatures(&statements[..10], &receipt, &policy),
            Err(PqSigAggVerifyError::StatementCountMismatch {
                expected: statements.len(),
                got: 10,
            })
        );

        // 12. Schema mismatch
        let mut bad_schema = receipt.clone();
        bad_schema.schema = "neo.pq_sig_agg.unknown.v0".to_string();
        assert!(matches!(
            adapter.verify_aggregated_signatures(&statements, &bad_schema, &policy),
            Err(PqSigAggVerifyError::InvalidSchema(_))
        ));
    }

    #[test]
    fn external_command_verifier_enforces_local_policy_before_spawning_and_fails_closed() {
        let (statements, receipt, policy) = fixture_full_pj_n352();
        let verifier = ExternalCommandPqSigAggVerifier::new("/nonexistent/abzu-bridge-bin");

        // Local policy failure (regime downgrade) must reject BEFORE spawning the external command.
        let mut downgraded = receipt.clone();
        downgraded.regime = PqSigAggSecurityRegime::Conjectured128;
        assert_eq!(
            verifier.verify_aggregated_signatures(&statements, &downgraded, &policy),
            Err(PqSigAggVerifyError::RegimeDowngrade {
                required: PqSigAggSecurityRegime::FullProvenJohnson128,
                got: PqSigAggSecurityRegime::Conjectured128,
            })
        );

        // Missing external verifier binary must fail closed.
        assert!(matches!(
            verifier.verify_aggregated_signatures(&statements, &receipt, &policy),
            Err(PqSigAggVerifyError::ExternalVerifierRejected(_))
        ));
    }
}
