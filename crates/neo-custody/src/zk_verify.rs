#![forbid(unsafe_code)]

use neo_protocol::{hash_domain, Digest32, ProtocolError, ZkNullSpacePublicInputs};
use serde::{Deserialize, Serialize};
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
    #[error("batch epoch proof requires at least one worker")]
    EmptyBatch,
    #[error("batch worker epoch mismatch: expected epoch {expected}, got {got}")]
    EpochMismatch { expected: u64, got: u64 },
    #[error("batch worker count mismatch: expected {expected}, got {got}")]
    BatchCountMismatch { expected: usize, got: usize },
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

/// Canonical epoch-level aggregated proof envelope collapsing `N` independent worker
/// null-space proofs into a single settlement receipt.
///
/// Designed as a clean protocol boundary so external batched Circle-FRI backends
/// (e.g., `abzu-stwo::batch_rec_air` over M31/QM31) plug behind `BatchEpochProofEngine`
/// without copying private prover code into `neo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchEpochReceipt {
    pub epoch_id: u64,
    pub worker_count: usize,
    pub worker_public_digests: Vec<Digest32>,
    /// Transcript commitment absorbing every worker's pre-FRI / public digest in
    /// canonical order prior to batch challenge derivation.
    pub batch_transcript_root: Digest32,
    pub scheme_id: String,
    pub proof_bytes: Vec<u8>,
}

/// Trait abstracting `N`-worker epoch proof aggregation (e.g., True Batched Circle-FRI
/// recursive STARKs) behind a single custody/verification seam.
pub trait BatchEpochProofEngine {
    fn prove_epoch_batch(
        &self,
        epoch_id: u64,
        workers: &[(&ZkNullSpacePublicInputs, &NullSpaceProofWitness)],
    ) -> Result<BatchEpochReceipt, ZkVerifyError>;

    fn verify_epoch_batch(
        &self,
        workers: &[&ZkNullSpacePublicInputs],
        receipt: &BatchEpochReceipt,
    ) -> Result<(), ZkVerifyError>;
}

const BATCH_PROOF_MAGIC: &[u8; 8] = b"NEOBAT01";
const BATCH_PROOF_VERSION: u16 = 1;
const BATCH_SCHEME_DETERMINISTIC: &str = "neo.batch_epoch.deterministic.v1";

/// Deterministic reference adapter for `BatchEpochProofEngine` enforcing non-empty
/// batches, uniform `epoch_id`, per-worker M31 canonicalization and leak/wire bounds,
/// and canonical pre-challenge `batch_transcript_root` binding across all `N` workers.
#[derive(Debug, Clone, Default)]
pub struct DeterministicBatchEpochProofEngine;

impl DeterministicBatchEpochProofEngine {
    fn compute_batch_transcript_root(epoch_id: u64, digests: &[Digest32]) -> Digest32 {
        let mut buf = Vec::with_capacity(8 + 8 + digests.len() * 32);
        buf.extend_from_slice(&epoch_id.to_le_bytes());
        buf.extend_from_slice(&(digests.len() as u64).to_le_bytes());
        for d in digests {
            buf.extend_from_slice(d);
        }
        hash_domain(b"neo.v1.batch_epoch.transcript_root", &buf)
    }

    fn compute_batch_tag(batch_transcript_root: &Digest32, worker_proofs: &[Vec<u8>]) -> Digest32 {
        let mut buf = Vec::with_capacity(32 + worker_proofs.len() * DETERMINISTIC_PROOF_LEN);
        buf.extend_from_slice(batch_transcript_root);
        for p in worker_proofs {
            buf.extend_from_slice(p);
        }
        hash_domain(b"neo.v1.batch_epoch.tag", &buf)
    }
}

impl BatchEpochProofEngine for DeterministicBatchEpochProofEngine {
    fn prove_epoch_batch(
        &self,
        epoch_id: u64,
        workers: &[(&ZkNullSpacePublicInputs, &NullSpaceProofWitness)],
    ) -> Result<BatchEpochReceipt, ZkVerifyError> {
        if workers.is_empty() {
            return Err(ZkVerifyError::EmptyBatch);
        }
        let inner = DeterministicNullSpaceProofEngine;
        let mut digests = Vec::with_capacity(workers.len());
        let mut worker_proofs = Vec::with_capacity(workers.len());
        for (pub_in, witness) in workers {
            if pub_in.epoch_id != epoch_id {
                return Err(ZkVerifyError::EpochMismatch {
                    expected: epoch_id,
                    got: pub_in.epoch_id,
                });
            }
            digests.push(pub_in.canonical_digest()?);
            worker_proofs.push(inner.generate_proof(pub_in, witness)?);
        }
        let batch_transcript_root = Self::compute_batch_transcript_root(epoch_id, &digests);
        let tag = Self::compute_batch_tag(&batch_transcript_root, &worker_proofs);

        let mut proof_bytes =
            Vec::with_capacity(8 + 2 + 4 + workers.len() * DETERMINISTIC_PROOF_LEN + 32);
        proof_bytes.extend_from_slice(BATCH_PROOF_MAGIC);
        proof_bytes.extend_from_slice(&BATCH_PROOF_VERSION.to_le_bytes());
        proof_bytes.extend_from_slice(&(workers.len() as u32).to_le_bytes());
        for p in &worker_proofs {
            proof_bytes.extend_from_slice(p);
        }
        proof_bytes.extend_from_slice(&tag);

        Ok(BatchEpochReceipt {
            epoch_id,
            worker_count: workers.len(),
            worker_public_digests: digests,
            batch_transcript_root,
            scheme_id: BATCH_SCHEME_DETERMINISTIC.to_string(),
            proof_bytes,
        })
    }

    fn verify_epoch_batch(
        &self,
        workers: &[&ZkNullSpacePublicInputs],
        receipt: &BatchEpochReceipt,
    ) -> Result<(), ZkVerifyError> {
        if workers.is_empty() {
            return Err(ZkVerifyError::EmptyBatch);
        }
        if receipt.worker_count != workers.len()
            || receipt.worker_public_digests.len() != workers.len()
        {
            return Err(ZkVerifyError::BatchCountMismatch {
                expected: workers.len(),
                got: receipt.worker_count,
            });
        }
        if receipt.scheme_id != BATCH_SCHEME_DETERMINISTIC {
            return Err(ZkVerifyError::InvalidHeader);
        }
        let expected_len = 8 + 2 + 4 + workers.len() * DETERMINISTIC_PROOF_LEN + 32;
        if receipt.proof_bytes.len() != expected_len {
            return Err(ZkVerifyError::InvalidLength {
                expected: expected_len,
                got: receipt.proof_bytes.len(),
            });
        }
        if &receipt.proof_bytes[0..8] != BATCH_PROOF_MAGIC {
            return Err(ZkVerifyError::InvalidHeader);
        }
        let version = u16::from_le_bytes([receipt.proof_bytes[8], receipt.proof_bytes[9]]);
        let encoded_n = u32::from_le_bytes(
            receipt.proof_bytes[10..14]
                .try_into()
                .map_err(|_| ZkVerifyError::InvalidHeader)?,
        ) as usize;
        if version != BATCH_PROOF_VERSION || encoded_n != workers.len() {
            return Err(ZkVerifyError::InvalidHeader);
        }

        let inner = DeterministicNullSpaceProofEngine;
        let mut digests = Vec::with_capacity(workers.len());
        let mut worker_proofs = Vec::with_capacity(workers.len());
        for (i, pub_in) in workers.iter().enumerate() {
            if pub_in.epoch_id != receipt.epoch_id {
                return Err(ZkVerifyError::EpochMismatch {
                    expected: receipt.epoch_id,
                    got: pub_in.epoch_id,
                });
            }
            let d = pub_in.canonical_digest()?;
            if d != receipt.worker_public_digests[i] {
                return Err(ZkVerifyError::TranscriptMismatch);
            }
            digests.push(d);

            let start = 14 + i * DETERMINISTIC_PROOF_LEN;
            let end = start + DETERMINISTIC_PROOF_LEN;
            let slice = &receipt.proof_bytes[start..end];
            inner.verify_proof(pub_in, slice)?;
            worker_proofs.push(slice.to_vec());
        }

        let expected_root = Self::compute_batch_transcript_root(receipt.epoch_id, &digests);
        if expected_root != receipt.batch_transcript_root {
            return Err(ZkVerifyError::TranscriptMismatch);
        }
        let expected_tag = Self::compute_batch_tag(&expected_root, &worker_proofs);
        let tag_start = 14 + workers.len() * DETERMINISTIC_PROOF_LEN;
        if receipt.proof_bytes[tag_start..] != expected_tag {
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

    #[test]
    fn batch_epoch_proof_engine_roundtrip_and_tamper_rejection() {
        let engine = DeterministicBatchEpochProofEngine;
        let epoch_id = 618;
        let fixtures: Vec<(ZkNullSpacePublicInputs, NullSpaceProofWitness)> = (0..8u8)
            .map(|k| {
                let (mut p, mut w) = valid_fixture();
                p.epoch_id = epoch_id;
                p.delta_blob_root[0] = k;
                w.witness_commit[0] = k.wrapping_add(1);
                (p, w)
            })
            .collect();
        let pairs: Vec<(&ZkNullSpacePublicInputs, &NullSpaceProofWitness)> =
            fixtures.iter().map(|(p, w)| (p, w)).collect();
        let pubs: Vec<&ZkNullSpacePublicInputs> = fixtures.iter().map(|(p, _)| p).collect();

        let receipt = engine.prove_epoch_batch(epoch_id, &pairs).unwrap();
        assert_eq!(receipt.worker_count, 8);
        assert!(engine.verify_epoch_batch(&pubs, &receipt).is_ok());

        // Single-worker public-input mutation rejected
        let mut bad_pub = fixtures[3].0.clone();
        bad_pub.delta_blob_root[31] ^= 0x01;
        let mut tampered_pubs = pubs.clone();
        tampered_pubs[3] = &bad_pub;
        assert!(matches!(
            engine.verify_epoch_batch(&tampered_pubs, &receipt),
            Err(ZkVerifyError::TranscriptMismatch)
        ));

        // Worker reordering rejected (transcript root binds canonical lane order)
        let mut reordered = pubs.clone();
        reordered.swap(0, 1);
        assert!(matches!(
            engine.verify_epoch_batch(&reordered, &receipt),
            Err(ZkVerifyError::TranscriptMismatch)
        ));

        // Corrupted batch_transcript_root rejected
        let mut bad_root = receipt.clone();
        bad_root.batch_transcript_root[0] ^= 0xFF;
        assert!(matches!(
            engine.verify_epoch_batch(&pubs, &bad_root),
            Err(ZkVerifyError::TranscriptMismatch)
        ));

        // Corrupted trailing batch tag rejected
        let mut bad_tag = receipt.clone();
        let last = bad_tag.proof_bytes.len() - 1;
        bad_tag.proof_bytes[last] ^= 0x01;
        assert!(matches!(
            engine.verify_epoch_batch(&pubs, &bad_tag),
            Err(ZkVerifyError::TranscriptMismatch)
        ));

        // Empty batch rejected
        assert!(matches!(
            engine.prove_epoch_batch(epoch_id, &[]),
            Err(ZkVerifyError::EmptyBatch)
        ));
    }

    #[test]
    fn epoch619_abzu_evidence_artifact_matches_canonical_blake3_transcript_root() {
        let root_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let ev_path = root_dir.join("evidence/epoch619_abzu_batched_circle_fri_evidence.json");
        let src_path =
            root_dir.join("benchmarks/b6_multihost_wan/wan_epoch619_math_8b_promote_receipt.json");
        let ev: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&ev_path).expect("read evidence"))
                .expect("parse evidence");
        let src: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&src_path).expect("read source"))
                .expect("parse source");

        let epoch_id = ev["epoch_id"].as_u64().expect("epoch_id");
        assert_eq!(epoch_id, 619);
        assert_eq!(epoch_id, src["epoch_id"].as_u64().expect("src epoch_id"));

        let src_workers = src["workers"].as_array().expect("src workers");
        let ev_workers = ev["workers"].as_array().expect("ev workers");
        assert_eq!(ev_workers.len(), src_workers.len());
        assert_eq!(ev_workers.len(), 4);

        let mut digests = Vec::with_capacity(src_workers.len());
        for (w_ev, w_src) in ev_workers.iter().zip(src_workers.iter()) {
            let h_hex = w_src["factors_sha256"].as_str().expect("factors_sha256");
            assert_eq!(w_ev["factors_sha256"].as_str(), Some(h_hex));
            let mut arr = [0u8; 32];
            for (i, chunk) in h_hex.as_bytes().chunks_exact(2).enumerate() {
                let s = std::str::from_utf8(chunk).expect("utf8 hex");
                arr[i] = u8::from_str_radix(s, 16).expect("hex byte");
            }
            digests.push(arr);
        }

        let recomputed =
            DeterministicBatchEpochProofEngine::compute_batch_transcript_root(epoch_id, &digests);
        let recomputed_hex: String = recomputed.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            recomputed_hex,
            ev["batch_transcript_root_hex"]
                .as_str()
                .expect("batch_transcript_root_hex")
        );
    }

    #[test]
    fn scaling_n16_n32_abzu_evidence_artifacts_match_canonical_blake3_transcript_roots() {
        let root_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cases = [
            (
                "evidence/epoch622_n16_abzu_batched_circle_fri_evidence.json",
                622u64,
                16usize,
            ),
            (
                "evidence/epoch623_n32_abzu_batched_circle_fri_evidence.json",
                623u64,
                32usize,
            ),
        ];
        for (rel, expected_epoch, expected_n) in cases {
            let ev: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(root_dir.join(rel)).expect("read scaling evidence"),
            )
            .expect("parse scaling evidence");
            assert_eq!(ev["epoch_id"].as_u64(), Some(expected_epoch));
            assert_eq!(ev["worker_count"].as_u64(), Some(expected_n as u64));
            assert_eq!(ev["positive_verified"].as_bool(), Some(true));
            let neg = ev["negative_checks_fail_closed"]
                .as_object()
                .expect("negative_checks_fail_closed");
            assert_eq!(neg.len(), 4);
            assert!(neg.values().all(|v| v.as_bool() == Some(true)));

            let ev_workers = ev["workers"].as_array().expect("workers");
            assert_eq!(ev_workers.len(), expected_n);
            let mut digests = Vec::with_capacity(expected_n);
            for (idx, w) in ev_workers.iter().enumerate() {
                assert_eq!(w["worker_idx"].as_u64(), Some(idx as u64));
                let h_hex = w["factors_sha256"].as_str().expect("factors_sha256");
                let mut arr = [0u8; 32];
                for (i, chunk) in h_hex.as_bytes().chunks_exact(2).enumerate() {
                    let s = std::str::from_utf8(chunk).expect("utf8 hex");
                    arr[i] = u8::from_str_radix(s, 16).expect("hex byte");
                }
                digests.push(arr);
            }
            let recomputed = DeterministicBatchEpochProofEngine::compute_batch_transcript_root(
                expected_epoch,
                &digests,
            );
            let recomputed_hex: String = recomputed.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                recomputed_hex,
                ev["batch_transcript_root_hex"]
                    .as_str()
                    .expect("batch_transcript_root_hex")
            );
        }
    }
}
