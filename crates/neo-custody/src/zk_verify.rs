#![forbid(unsafe_code)]

use neo_protocol::{hash_domain, Digest32, ProtocolError, ZkNullSpacePublicInputs};
use thiserror::Error;

const PROOF_MAGIC: &[u8; 8] = b"NEO-ZK01";
const PROOF_VERSION: u16 = 1;
/// Fixed proof byte length for the Phase 0 deterministic adapter envelope:
/// magic(8) + version(2) + measured_leak(8) + measured_wire(8) + witness_commit(32) + transcript_tag(32) = 90 bytes.
pub const DETERMINISTIC_PROOF_LEN: usize = 90;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ZkVerifyError {
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("proof length mismatch: expected {expected}, got {got}")]
    InvalidLength { expected: usize, got: usize },
    #[error("invalid proof magic or version")]
    InvalidHeader,
    #[error("null-space leak exceeds bound: measured {measured} > bound {bound}")]
    LeakBoundExceeded { measured: u64, bound: u64 },
    #[error("wiregate drift exceeds bound: measured {measured} > bound {bound}")]
    WireBoundExceeded { measured: u64, bound: u64 },
    #[error("proof transcript authentication failed")]
    TranscriptMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NullSpaceProofWitness {
    pub measured_leak_q31: u64,
    pub measured_wire_q31: u64,
    pub witness_commit: Digest32,
}

/// Trait abstracting `abzu-stwo::zk_nullspace` (Circle STARK + BaseFold over M31/QM31)
/// and `tessera-zk` (T2 BBCGI19 fallback) behind a single Phase 0/1 verification seam.
pub trait UpdateProofEngine {
    fn generate_proof(
        &self,
        public_inputs: &ZkNullSpacePublicInputs,
        witness: &NullSpaceProofWitness,
    ) -> Result<Vec<u8>, ZkVerifyError>;

    fn verify_proof(
        &self,
        public_inputs: &ZkNullSpacePublicInputs,
        proof_bytes: &[u8],
    ) -> Result<(), ZkVerifyError>;
}

/// Phase 0 deterministic verifier/adapter enforcing all public-input canonicalization,
/// M31 field bounds, leak/drift inequalities, and Fiat-Shamir domain binding.
/// Replaced via feature-flagged FFI adapter with real `abzu-stwo::zk_nullspace` Circle STARKs
/// in Phase 1 GPU runs while keeping identical `UpdateProofEngine` trait semantics.
#[derive(Debug, Clone, Default)]
pub struct DeterministicNullSpaceProofEngine;

impl DeterministicNullSpaceProofEngine {
    fn compute_transcript_tag(
        public_digest: &Digest32,
        measured_leak_q31: u64,
        measured_wire_q31: u64,
        witness_commit: &Digest32,
    ) -> Digest32 {
        let mut buf = Vec::with_capacity(32 + 8 + 8 + 32);
        buf.extend_from_slice(public_digest);
        buf.extend_from_slice(&measured_leak_q31.to_le_bytes());
        buf.extend_from_slice(&measured_wire_q31.to_le_bytes());
        buf.extend_from_slice(witness_commit);
        hash_domain(b"neo.v1.zk_nullspace.transcript", &buf)
    }
}

impl UpdateProofEngine for DeterministicNullSpaceProofEngine {
    fn generate_proof(
        &self,
        public_inputs: &ZkNullSpacePublicInputs,
        witness: &NullSpaceProofWitness,
    ) -> Result<Vec<u8>, ZkVerifyError> {
        let pub_digest = public_inputs.canonical_digest()?;
        if witness.measured_leak_q31 > public_inputs.leak_bound_q31 {
            return Err(ZkVerifyError::LeakBoundExceeded {
                measured: witness.measured_leak_q31,
                bound: public_inputs.leak_bound_q31,
            });
        }
        if witness.measured_wire_q31 > public_inputs.wire_bound_q31 {
            return Err(ZkVerifyError::WireBoundExceeded {
                measured: witness.measured_wire_q31,
                bound: public_inputs.wire_bound_q31,
            });
        }
        let tag = Self::compute_transcript_tag(
            &pub_digest,
            witness.measured_leak_q31,
            witness.measured_wire_q31,
            &witness.witness_commit,
        );
        let mut out = Vec::with_capacity(DETERMINISTIC_PROOF_LEN);
        out.extend_from_slice(PROOF_MAGIC);
        out.extend_from_slice(&PROOF_VERSION.to_le_bytes());
        out.extend_from_slice(&witness.measured_leak_q31.to_le_bytes());
        out.extend_from_slice(&witness.measured_wire_q31.to_le_bytes());
        out.extend_from_slice(&witness.witness_commit);
        out.extend_from_slice(&tag);
        Ok(out)
    }

    fn verify_proof(
        &self,
        public_inputs: &ZkNullSpacePublicInputs,
        proof_bytes: &[u8],
    ) -> Result<(), ZkVerifyError> {
        let pub_digest = public_inputs.canonical_digest()?;
        if proof_bytes.len() != DETERMINISTIC_PROOF_LEN {
            return Err(ZkVerifyError::InvalidLength {
                expected: DETERMINISTIC_PROOF_LEN,
                got: proof_bytes.len(),
            });
        }
        if &proof_bytes[0..8] != PROOF_MAGIC {
            return Err(ZkVerifyError::InvalidHeader);
        }
        let version = u16::from_le_bytes([proof_bytes[8], proof_bytes[9]]);
        if version != PROOF_VERSION {
            return Err(ZkVerifyError::InvalidHeader);
        }
        let measured_leak = u64::from_le_bytes(proof_bytes[10..18].try_into().unwrap());
        let measured_wire = u64::from_le_bytes(proof_bytes[18..26].try_into().unwrap());
        let mut witness_commit = [0u8; 32];
        witness_commit.copy_from_slice(&proof_bytes[26..58]);
        let mut tag = [0u8; 32];
        tag.copy_from_slice(&proof_bytes[58..90]);

        if measured_leak > public_inputs.leak_bound_q31 {
            return Err(ZkVerifyError::LeakBoundExceeded {
                measured: measured_leak,
                bound: public_inputs.leak_bound_q31,
            });
        }
        if measured_wire > public_inputs.wire_bound_q31 {
            return Err(ZkVerifyError::WireBoundExceeded {
                measured: measured_wire,
                bound: public_inputs.wire_bound_q31,
            });
        }
        let expected_tag = Self::compute_transcript_tag(
            &pub_digest,
            measured_leak,
            measured_wire,
            &witness_commit,
        );
        if expected_tag != tag {
            return Err(ZkVerifyError::TranscriptMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::{M31_PRIME, WIREGATE_DIM};

    fn valid_fixture() -> (ZkNullSpacePublicInputs, NullSpaceProofWitness) {
        let pub_in = ZkNullSpacePublicInputs {
            epoch_id: 5,
            delta_blob_root: [0x11; 32],
            protected_basis_root: [0x22; 32],
            wiregate_procrustes_root: [0x33; 32],
            wiregate_vec_q31: vec![12345u32; WIREGATE_DIM],
            leak_bound_q31: 100,
            wire_bound_q31: 500,
        };
        let witness = NullSpaceProofWitness {
            measured_leak_q31: 42,
            measured_wire_q31: 210,
            witness_commit: [0x44; 32],
        };
        (pub_in, witness)
    }

    #[test]
    fn valid_proof_verifies_and_all_14_adversarial_mutation_classes_fail_closed() {
        let engine = DeterministicNullSpaceProofEngine;
        let (pub_in, witness) = valid_fixture();
        let proof = engine.generate_proof(&pub_in, &witness).unwrap();
        assert!(engine.verify_proof(&pub_in, &proof).is_ok());

        // 1. Corrupted epoch_id (replay across epochs)
        let mut m1 = pub_in.clone();
        m1.epoch_id += 1;
        assert!(engine.verify_proof(&m1, &proof).is_err());

        // 2. Corrupted delta_blob_root
        let mut m2 = pub_in.clone();
        m2.delta_blob_root[0] ^= 0xFF;
        assert!(engine.verify_proof(&m2, &proof).is_err());

        // 3. Stale protected_basis_root
        let mut m3 = pub_in.clone();
        m3.protected_basis_root[31] ^= 0x01;
        assert!(engine.verify_proof(&m3, &proof).is_err());

        // 4. Mismatched wiregate_procrustes_root
        let mut m4 = pub_in.clone();
        m4.wiregate_procrustes_root[15] ^= 0x80;
        assert!(engine.verify_proof(&m4, &proof).is_err());

        // 5. Bit-flipped wiregate_vec_q31
        let mut m5 = pub_in.clone();
        m5.wiregate_vec_q31[7] += 1;
        assert!(engine.verify_proof(&m5, &proof).is_err());

        // 6. Non-canonical M31 element (>= 2^31 - 1)
        let mut m6 = pub_in.clone();
        m6.wiregate_vec_q31[0] = M31_PRIME;
        assert!(matches!(
            engine.verify_proof(&m6, &proof),
            Err(ZkVerifyError::Protocol(ProtocolError::NonCanonicalM31(_)))
        ));

        // 7. Tightened leak bound below measured witness leak
        let mut m7 = pub_in.clone();
        m7.leak_bound_q31 = 10;
        assert!(matches!(
            engine.verify_proof(&m7, &proof),
            Err(ZkVerifyError::LeakBoundExceeded { .. })
        ));

        // 8. Tightened wire bound below measured witness drift
        let mut m8 = pub_in.clone();
        m8.wire_bound_q31 = 100;
        assert!(matches!(
            engine.verify_proof(&m8, &proof),
            Err(ZkVerifyError::WireBoundExceeded { .. })
        ));

        // 9. Bit-flipped proof transcript byte
        let mut p9 = proof.clone();
        p9[70] ^= 0x01;
        assert!(matches!(
            engine.verify_proof(&pub_in, &p9),
            Err(ZkVerifyError::TranscriptMismatch)
        ));

        // 10. Truncated proof payload
        assert!(matches!(
            engine.verify_proof(&pub_in, &proof[..proof.len() - 1]),
            Err(ZkVerifyError::InvalidLength { .. })
        ));

        // 11. Malleated trailing byte
        let mut p11 = proof.clone();
        p11.push(0x00);
        assert!(matches!(
            engine.verify_proof(&pub_in, &p11),
            Err(ZkVerifyError::InvalidLength { .. })
        ));

        // 12. Corrupted witness commitment inside proof
        let mut p12 = proof.clone();
        p12[30] ^= 0x04;
        assert!(matches!(
            engine.verify_proof(&pub_in, &p12),
            Err(ZkVerifyError::TranscriptMismatch)
        ));

        // 13. Wrong header magic/version
        let mut p13 = proof.clone();
        p13[0] = b'X';
        assert!(matches!(
            engine.verify_proof(&pub_in, &p13),
            Err(ZkVerifyError::InvalidHeader)
        ));

        // 14. Empty proof payload
        assert!(matches!(
            engine.verify_proof(&pub_in, &[]),
            Err(ZkVerifyError::InvalidLength { .. })
        ));
    }
}
