#![forbid(unsafe_code)]

//! Fail-closed external verifier seam for Apple Silicon Secure Enclave (SEP)
//! local hardware custody anchors (`abzu.kbs.apple_sep_assertion.v1`).
//!
//! Trust-model scope:
//! - Provides **local hardware-isolated key custody** (TOFU-pinned SEP P-256
//!   public key, non-extractable hardware ECDSA signing, anti-replay nonce,
//!   monotonic counter, hardware-model allowlist, KEM + payload digest binding)
//!   as a zero-rented-TEE alternative for single-operator workstations.
//! - Does **not** claim remote cloud confidential-VM attestation (such as Intel
//!   TDX DCAP v4) and keeps zero P-256/ECDSA TCB code duplicated inside `neo`:
//!   local policy checks fail closed first, then cryptographic signature
//!   verification is delegated to an external verifier binary (`abzu_sep_verify`).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const APPLE_SEP_SCHEMA_V1: &str = "abzu.kbs.apple_sep_assertion.v1";
pub const APPLE_SEP_MIN_NONCE_HEX_LEN: usize = 32;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SepAnchorVerifyError {
    #[error("unsupported Apple SEP schema: {0}")]
    InvalidSchema(String),
    #[error("Apple SEP policy must require hardware-backed custody")]
    PolicyDowngradeHardwareBacking,
    #[error("non-hardware-backed Apple SEP assertion rejected")]
    HardwareBackingRequired,
    #[error("Apple SEP hardware_model `{0}` is empty or not in policy allowlist")]
    HardwareModelNotAllowed(String),
    #[error("invalid registered P-256 uncompressed SEC1 public key hex")]
    InvalidPublicKey,
    #[error("invalid hex field `{0}`")]
    InvalidHex(&'static str),
    #[error("Apple SEP sign_counter rollback (got {got}, min {min})")]
    SignCounterRollback { got: u64, min: u64 },
    #[error("Apple SEP challenge nonce too short (min {min} hex chars, got {got})")]
    NonceTooShort { min: usize, got: usize },
    #[error("Apple SEP challenge nonce mismatch")]
    NonceMismatch,
    #[error("Apple SEP KEM digest mismatch")]
    KemDigestMismatch,
    #[error("Apple SEP payload digest does not match expected bundle digest")]
    PayloadDigestMismatch,
    #[error("Apple SEP signature_der_hex is empty or invalid hex")]
    InvalidSignatureEncoding,
    #[error("external Apple SEP verifier rejected anchor: {0}")]
    ExternalVerifierRejected(String),
}

/// Policy pinning a local Apple Silicon Secure Enclave P-256 custody key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppleSepPolicy {
    pub registered_p256_pk_uncompressed_hex: String,
    #[serde(default)]
    pub allowed_hardware_models: Vec<String>,
    pub min_sign_counter: u64,
    pub require_hardware_backed: bool,
}

/// Signed local custody assertion emitted by an Apple Silicon Secure Enclave.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppleSepAssertion {
    pub schema: String,
    pub hardware_backed: bool,
    pub hardware_model: String,
    pub key_id_hex: String,
    pub sign_counter: u64,
    pub challenge_nonce_hex: String,
    pub kem_public_digest_hex: String,
    pub payload_digest_hex: String,
    pub signature_der_hex: String,
}

/// Wire bundle matching `abzu_sep_verify` stdin JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppleSepAnchorBundle {
    pub policy: AppleSepPolicy,
    pub assertion: AppleSepAssertion,
    pub expected_nonce_hex: String,
    pub expected_kem_digest_hex: String,
    pub expected_payload_digest_hex: String,
}

/// Verified Apple Silicon Secure Enclave anchor metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedAppleSepAnchor {
    pub key_id_hex: String,
    pub hardware_model: String,
    pub sign_counter: u64,
}

fn is_valid_hex(s: &str) -> bool {
    !s.is_empty() && s.len().is_multiple_of(2) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_valid_hex32(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Validates all fail-closed policy, hardware-backing, allowlist, counter, nonce,
/// KEM, and bundle-digest bindings before any external cryptographic verifier runs.
pub fn validate_sep_anchor_policy(
    bundle: &AppleSepAnchorBundle,
    expected_payload_digest_hex: &str,
) -> Result<(), SepAnchorVerifyError> {
    if bundle.assertion.schema != APPLE_SEP_SCHEMA_V1 {
        return Err(SepAnchorVerifyError::InvalidSchema(
            bundle.assertion.schema.clone(),
        ));
    }
    if !bundle.policy.require_hardware_backed {
        return Err(SepAnchorVerifyError::PolicyDowngradeHardwareBacking);
    }
    if !bundle.assertion.hardware_backed {
        return Err(SepAnchorVerifyError::HardwareBackingRequired);
    }
    if bundle.assertion.hardware_model.trim().is_empty()
        || (!bundle.policy.allowed_hardware_models.is_empty()
            && !bundle
                .policy
                .allowed_hardware_models
                .iter()
                .any(|m| m == &bundle.assertion.hardware_model))
    {
        return Err(SepAnchorVerifyError::HardwareModelNotAllowed(
            bundle.assertion.hardware_model.clone(),
        ));
    }
    let pk = &bundle.policy.registered_p256_pk_uncompressed_hex;
    if pk.len() != 130 || !pk.bytes().all(|b| b.is_ascii_hexdigit()) || !pk.starts_with("04") {
        return Err(SepAnchorVerifyError::InvalidPublicKey);
    }
    if !is_valid_hex32(&bundle.assertion.key_id_hex) {
        return Err(SepAnchorVerifyError::InvalidHex("key_id_hex"));
    }
    let min_counter = bundle.policy.min_sign_counter.max(1);
    if bundle.assertion.sign_counter < min_counter {
        return Err(SepAnchorVerifyError::SignCounterRollback {
            got: bundle.assertion.sign_counter,
            min: min_counter,
        });
    }
    if !is_valid_hex(&bundle.expected_nonce_hex) {
        return Err(SepAnchorVerifyError::InvalidHex("expected_nonce_hex"));
    }
    if bundle.expected_nonce_hex.len() < APPLE_SEP_MIN_NONCE_HEX_LEN {
        return Err(SepAnchorVerifyError::NonceTooShort {
            min: APPLE_SEP_MIN_NONCE_HEX_LEN,
            got: bundle.expected_nonce_hex.len(),
        });
    }
    if !is_valid_hex(&bundle.assertion.challenge_nonce_hex) {
        return Err(SepAnchorVerifyError::InvalidHex("challenge_nonce_hex"));
    }
    if !bundle
        .assertion
        .challenge_nonce_hex
        .eq_ignore_ascii_case(&bundle.expected_nonce_hex)
    {
        return Err(SepAnchorVerifyError::NonceMismatch);
    }
    if !is_valid_hex32(&bundle.expected_kem_digest_hex) {
        return Err(SepAnchorVerifyError::InvalidHex("expected_kem_digest_hex"));
    }
    if !is_valid_hex32(&bundle.assertion.kem_public_digest_hex) {
        return Err(SepAnchorVerifyError::InvalidHex("kem_public_digest_hex"));
    }
    if !bundle
        .assertion
        .kem_public_digest_hex
        .eq_ignore_ascii_case(&bundle.expected_kem_digest_hex)
    {
        return Err(SepAnchorVerifyError::KemDigestMismatch);
    }
    if !is_valid_hex32(expected_payload_digest_hex) {
        return Err(SepAnchorVerifyError::InvalidHex(
            "expected_payload_digest_hex",
        ));
    }
    if !is_valid_hex32(&bundle.expected_payload_digest_hex)
        || !is_valid_hex32(&bundle.assertion.payload_digest_hex)
    {
        return Err(SepAnchorVerifyError::InvalidHex("payload_digest_hex"));
    }
    if !bundle
        .expected_payload_digest_hex
        .eq_ignore_ascii_case(expected_payload_digest_hex)
        || !bundle
            .assertion
            .payload_digest_hex
            .eq_ignore_ascii_case(expected_payload_digest_hex)
    {
        return Err(SepAnchorVerifyError::PayloadDigestMismatch);
    }
    if !is_valid_hex(&bundle.assertion.signature_der_hex) {
        return Err(SepAnchorVerifyError::InvalidSignatureEncoding);
    }
    Ok(())
}

/// Clean verification boundary for Apple Silicon SEP custody anchors.
pub trait AppleSepAnchorVerifier {
    fn verify_sep_anchor(
        &self,
        anchor: &AppleSepAnchorBundle,
        expected_payload_digest_hex: &str,
    ) -> Result<VerifiedAppleSepAnchor, SepAnchorVerifyError>;
}

#[derive(Debug, Deserialize)]
struct ExternalSepVerifyResponse {
    verified: bool,
    #[serde(default)]
    key_id_hex: Option<String>,
    #[serde(default)]
    hardware_model: Option<String>,
    #[serde(default)]
    sign_counter: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

/// External-process [`AppleSepAnchorVerifier`] bridge (e.g. `abzu-kbs`'s `abzu_sep_verify`).
///
/// Enforces [`validate_sep_anchor_policy`] inside `neo` first before piping the
/// canonical JSON bundle to the external binary over stdin/stdout, keeping zero
/// ECDSA P-256 / CryptoKit TCB code duplicated inside `neo`.
#[derive(Debug, Clone)]
pub struct ExternalCommandAppleSepVerifier {
    pub command: PathBuf,
    pub args: Vec<String>,
}

impl ExternalCommandAppleSepVerifier {
    #[must_use]
    pub fn new(command: impl Into<PathBuf>) -> Self {
        Self {
            command: command.into(),
            args: Vec::new(),
        }
    }
}

impl AppleSepAnchorVerifier for ExternalCommandAppleSepVerifier {
    fn verify_sep_anchor(
        &self,
        anchor: &AppleSepAnchorBundle,
        expected_payload_digest_hex: &str,
    ) -> Result<VerifiedAppleSepAnchor, SepAnchorVerifyError> {
        validate_sep_anchor_policy(anchor, expected_payload_digest_hex)?;

        let mut pinned = anchor.clone();
        pinned.expected_payload_digest_hex = expected_payload_digest_hex.to_ascii_lowercase();

        let req_json = serde_json::to_vec(&pinned)
            .map_err(|e| SepAnchorVerifyError::ExternalVerifierRejected(format!("encode: {e}")))?;

        let mut child = Command::new(&self.command)
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                SepAnchorVerifyError::ExternalVerifierRejected(format!(
                    "spawn {}: {e}",
                    self.command.display()
                ))
            })?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&req_json).map_err(|e| {
                SepAnchorVerifyError::ExternalVerifierRejected(format!("stdin write: {e}"))
            })?;
        }

        let output = child
            .wait_with_output()
            .map_err(|e| SepAnchorVerifyError::ExternalVerifierRejected(format!("wait: {e}")))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let resp: ExternalSepVerifyResponse = serde_json::from_str(stdout.trim()).map_err(|e| {
            SepAnchorVerifyError::ExternalVerifierRejected(format!(
                "invalid verifier JSON (status={:?}, stderr={}): {e}",
                output.status.code(),
                stderr.trim()
            ))
        })?;

        if !output.status.success() || !resp.verified {
            return Err(SepAnchorVerifyError::ExternalVerifierRejected(
                resp.error
                    .unwrap_or_else(|| format!("exit status {:?}", output.status.code())),
            ));
        }

        let key_id_hex = resp.key_id_hex.ok_or_else(|| {
            SepAnchorVerifyError::ExternalVerifierRejected("missing key_id_hex".to_string())
        })?;
        let hardware_model = resp.hardware_model.ok_or_else(|| {
            SepAnchorVerifyError::ExternalVerifierRejected("missing hardware_model".to_string())
        })?;
        let sign_counter = resp.sign_counter.ok_or_else(|| {
            SepAnchorVerifyError::ExternalVerifierRejected("missing sign_counter".to_string())
        })?;

        if !key_id_hex.eq_ignore_ascii_case(&anchor.assertion.key_id_hex)
            || hardware_model != anchor.assertion.hardware_model
            || sign_counter != anchor.assertion.sign_counter
        {
            return Err(SepAnchorVerifyError::ExternalVerifierRejected(
                "external verifier returned mismatched anchor metadata".to_string(),
            ));
        }

        Ok(VerifiedAppleSepAnchor {
            key_id_hex,
            hardware_model,
            sign_counter,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bundle() -> AppleSepAnchorBundle {
        let payload =
            "5d545725c3a6238186559f59f5eb592e71ac17c7a10965de0b4af0cee34e54a6".to_string();
        let kem = "abababababababababababababababababababababababababababababababab".to_string();
        let nonce = "00112233445566778899aabbccddeeff".to_string();
        AppleSepAnchorBundle {
            policy: AppleSepPolicy {
                registered_p256_pk_uncompressed_hex: format!("04{}", "11".repeat(64)),
                allowed_hardware_models: vec!["Mac16,6".to_string()],
                min_sign_counter: 1,
                require_hardware_backed: true,
            },
            assertion: AppleSepAssertion {
                schema: APPLE_SEP_SCHEMA_V1.to_string(),
                hardware_backed: true,
                hardware_model: "Mac16,6".to_string(),
                key_id_hex: "0d52de09ea3839bc7735718f149f44ba374ec63ce8ead71fb391d20fa88e9f0c"
                    .to_string(),
                sign_counter: 1,
                challenge_nonce_hex: nonce.clone(),
                kem_public_digest_hex: kem.clone(),
                payload_digest_hex: payload.clone(),
                signature_der_hex: "30440220deadbeef".to_string(),
            },
            expected_nonce_hex: nonce,
            expected_kem_digest_hex: kem,
            expected_payload_digest_hex: payload,
        }
    }

    #[test]
    fn validate_sep_anchor_policy_enforces_all_fail_closed_checks() {
        let good = sample_bundle();
        let digest = good.expected_payload_digest_hex.clone();
        validate_sep_anchor_policy(&good, &digest).expect("valid bundle passes policy");

        let mut bad_schema = good.clone();
        bad_schema.assertion.schema = "abzu.kbs.apple_sep_assertion.v0".to_string();
        assert!(matches!(
            validate_sep_anchor_policy(&bad_schema, &digest),
            Err(SepAnchorVerifyError::InvalidSchema(_))
        ));

        let mut policy_downgrade = good.clone();
        policy_downgrade.policy.require_hardware_backed = false;
        assert_eq!(
            validate_sep_anchor_policy(&policy_downgrade, &digest),
            Err(SepAnchorVerifyError::PolicyDowngradeHardwareBacking)
        );

        let mut hw_false = good.clone();
        hw_false.assertion.hardware_backed = false;
        assert_eq!(
            validate_sep_anchor_policy(&hw_false, &digest),
            Err(SepAnchorVerifyError::HardwareBackingRequired)
        );

        let mut wrong_model = good.clone();
        wrong_model.assertion.hardware_model = "Mac14,2".to_string();
        assert!(matches!(
            validate_sep_anchor_policy(&wrong_model, &digest),
            Err(SepAnchorVerifyError::HardwareModelNotAllowed(_))
        ));

        let mut rollback = good.clone();
        rollback.policy.min_sign_counter = 5;
        rollback.assertion.sign_counter = 4;
        assert_eq!(
            validate_sep_anchor_policy(&rollback, &digest),
            Err(SepAnchorVerifyError::SignCounterRollback { got: 4, min: 5 })
        );

        let mut short_nonce = good.clone();
        short_nonce.expected_nonce_hex = "00112233".to_string();
        short_nonce.assertion.challenge_nonce_hex = "00112233".to_string();
        assert_eq!(
            validate_sep_anchor_policy(&short_nonce, &digest),
            Err(SepAnchorVerifyError::NonceTooShort { min: 32, got: 8 })
        );

        let mut bad_payload = good.clone();
        bad_payload.assertion.payload_digest_hex = "00".repeat(32);
        assert_eq!(
            validate_sep_anchor_policy(&bad_payload, &digest),
            Err(SepAnchorVerifyError::PayloadDigestMismatch)
        );

        assert_eq!(
            validate_sep_anchor_policy(&good, &"ff".repeat(32)),
            Err(SepAnchorVerifyError::PayloadDigestMismatch)
        );

        let mut bad_pk = good.clone();
        bad_pk.policy.registered_p256_pk_uncompressed_hex = format!("02{}", "11".repeat(64));
        assert_eq!(
            validate_sep_anchor_policy(&bad_pk, &digest),
            Err(SepAnchorVerifyError::InvalidPublicKey)
        );
    }

    #[test]
    fn external_command_sep_verifier_checks_policy_before_spawning_and_fails_closed() {
        let mut bundle = sample_bundle();
        let digest = bundle.expected_payload_digest_hex.clone();
        let verifier = ExternalCommandAppleSepVerifier::new("/nonexistent/abzu_sep_verify");

        // Policy failure must happen BEFORE spawning the missing binary.
        bundle.assertion.hardware_backed = false;
        assert_eq!(
            verifier.verify_sep_anchor(&bundle, &digest),
            Err(SepAnchorVerifyError::HardwareBackingRequired)
        );

        // With valid policy, missing binary must fail closed as ExternalVerifierRejected.
        bundle.assertion.hardware_backed = true;
        assert!(matches!(
            verifier.verify_sep_anchor(&bundle, &digest),
            Err(SepAnchorVerifyError::ExternalVerifierRejected(_))
        ));
    }
}
