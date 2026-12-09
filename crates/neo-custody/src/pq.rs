#![forbid(unsafe_code)]

use ed25519_dalek::{
    Signature as EdSig, Signer as EdSigner, SigningKey, Verifier as EdVerifier, VerifyingKey,
};
use fips204::ml_dsa_65;
use fips204::traits::{
    KeyGen as MlKeyGen, SerDes as MlSerDes, Signer as MlSigner, Verifier as MlVerifier,
};
use fips205::slh_dsa_sha2_128f;
use fips205::traits::{
    KeyGen as SlhKeyGen, SerDes as SlhSerDes, Signer as SlhSigner, Verifier as SlhVerifier,
};
use neo_protocol::{hash_domain, AssumptionTier, Digest32, PqSignature, PqSignatureScheme};
use serde::{Deserialize, Serialize};
use thiserror::Error;

const SIG_CTX: &[u8] = b"neo.v1.pq";

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CustodyError {
    #[error("assumption tier too weak for policy: got {got:?}, min {min:?}")]
    TierTooWeak {
        got: AssumptionTier,
        min: AssumptionTier,
    },
    #[error("signature scheme {scheme:?} insufficient for tier {min:?}")]
    SchemeInsufficientForTier {
        scheme: PqSignatureScheme,
        min: AssumptionTier,
    },
    #[error("signer_id mismatch")]
    SignerIdMismatch,
    #[error("missing signature component: {0}")]
    MissingComponent(&'static str),
    #[error("invalid signature encoding: {0}")]
    InvalidEncoding(&'static str),
    #[error("cryptographic verification failed: {0}")]
    VerificationFailed(&'static str),
    #[error("signing failed: {0}")]
    SigningFailed(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqPublicIdentity {
    pub signer_id: Digest32,
    pub ed25519_pk: Vec<u8>,
    pub ml_dsa_65_pk: Vec<u8>,
    pub slh_dsa_128f_pk: Vec<u8>,
}

impl PqPublicIdentity {
    pub fn derive_signer_id(ed: &[u8], ml: &[u8], slh: &[u8]) -> Digest32 {
        let mut buf = Vec::with_capacity(ed.len() + ml.len() + slh.len());
        buf.extend_from_slice(ed);
        buf.extend_from_slice(ml);
        buf.extend_from_slice(slh);
        hash_domain(b"neo.v1.identity", &buf)
    }

    pub fn verify_self_binding(&self) -> Result<(), CustodyError> {
        let expected =
            Self::derive_signer_id(&self.ed25519_pk, &self.ml_dsa_65_pk, &self.slh_dsa_128f_pk);
        if expected != self.signer_id {
            return Err(CustodyError::SignerIdMismatch);
        }
        Ok(())
    }
}

pub struct PqKeypair {
    ed_sk: SigningKey,
    ed_pk: VerifyingKey,
    ml_pk: ml_dsa_65::PublicKey,
    ml_sk: ml_dsa_65::PrivateKey,
    slh_pk: slh_dsa_sha2_128f::PublicKey,
    slh_sk: slh_dsa_sha2_128f::PrivateKey,
    public: PqPublicIdentity,
}

impl PqKeypair {
    /// Deterministic key derivation from a 32-byte seed (for reproducible local tests & fixtures).
    pub fn from_seed(seed: Digest32) -> Self {
        let ed_seed = hash_domain(b"neo.v1.seed.ed25519", &seed);
        let ml_seed = hash_domain(b"neo.v1.seed.mldsa65", &seed);
        let slh_sk_seed_full = hash_domain(b"neo.v1.seed.slh.sk", &seed);
        let slh_prf_full = hash_domain(b"neo.v1.seed.slh.prf", &seed);
        let slh_pk_seed_full = hash_domain(b"neo.v1.seed.slh.pk", &seed);

        let ed_sk = SigningKey::from_bytes(&ed_seed);
        let ed_pk = ed_sk.verifying_key();
        let (ml_pk, ml_sk) = ml_dsa_65::KG::keygen_from_seed(&ml_seed);

        let mut sk_seed = [0u8; 16];
        let mut sk_prf = [0u8; 16];
        let mut pk_seed = [0u8; 16];
        sk_seed.copy_from_slice(&slh_sk_seed_full[..16]);
        sk_prf.copy_from_slice(&slh_prf_full[..16]);
        pk_seed.copy_from_slice(&slh_pk_seed_full[..16]);
        let (slh_pk, slh_sk) =
            slh_dsa_sha2_128f::KG::keygen_from_seed::<16>(&sk_seed, &sk_prf, &pk_seed);

        let ed_bytes = ed_pk.to_bytes().to_vec();
        let ml_bytes = ml_pk.clone().into_bytes().to_vec();
        let slh_bytes = slh_pk.clone().into_bytes().to_vec();
        let signer_id = PqPublicIdentity::derive_signer_id(&ed_bytes, &ml_bytes, &slh_bytes);

        let public = PqPublicIdentity {
            signer_id,
            ed25519_pk: ed_bytes,
            ml_dsa_65_pk: ml_bytes,
            slh_dsa_128f_pk: slh_bytes,
        };

        Self {
            ed_sk,
            ed_pk,
            ml_pk,
            ml_sk,
            slh_pk,
            slh_sk,
            public,
        }
    }

    pub fn public_identity(&self) -> &PqPublicIdentity {
        &self.public
    }

    pub fn signer_id(&self) -> Digest32 {
        self.public.signer_id
    }
}

pub trait CustodyProvider {
    fn sign_for_tier(&self, tier: AssumptionTier, msg: &[u8]) -> Result<PqSignature, CustodyError>;
    fn verify_for_tier(
        min_tier: AssumptionTier,
        identity: &PqPublicIdentity,
        msg: &[u8],
        sig: &PqSignature,
    ) -> Result<(), CustodyError>;
}

impl CustodyProvider for PqKeypair {
    fn sign_for_tier(&self, tier: AssumptionTier, msg: &[u8]) -> Result<PqSignature, CustodyError> {
        if tier == AssumptionTier::T0Classical {
            return Err(CustodyError::TierTooWeak {
                got: tier,
                min: AssumptionTier::T1LatticePq,
            });
        }
        let _ = (&self.ed_pk, &self.ml_pk, &self.slh_pk);
        match tier {
            AssumptionTier::T1LatticePq => {
                let ed_sig = self.ed_sk.sign(msg).to_bytes().to_vec();
                let ml_sig = self
                    .ml_sk
                    .try_sign(msg, SIG_CTX)
                    .map_err(|_| CustodyError::SigningFailed("ml_dsa_65"))?
                    .to_vec();
                Ok(PqSignature {
                    scheme: PqSignatureScheme::Ed25519MlDsa65,
                    signer_id: self.public.signer_id,
                    ed25519_sig: Some(ed_sig),
                    ml_dsa_65_sig: Some(ml_sig),
                    slh_dsa_128f_sig: None,
                })
            }
            AssumptionTier::T2HashPqai | AssumptionTier::T3InfoTheoreticOtp => {
                let slh_sig = self
                    .slh_sk
                    .try_sign(msg, SIG_CTX, false)
                    .map_err(|_| CustodyError::SigningFailed("slh_dsa_128f"))?
                    .to_vec();
                Ok(PqSignature {
                    scheme: PqSignatureScheme::SlhDsaSha2128f,
                    signer_id: self.public.signer_id,
                    ed25519_sig: None,
                    ml_dsa_65_sig: None,
                    slh_dsa_128f_sig: Some(slh_sig),
                })
            }
            AssumptionTier::T0Classical => unreachable!(),
        }
    }

    fn verify_for_tier(
        min_tier: AssumptionTier,
        identity: &PqPublicIdentity,
        msg: &[u8],
        sig: &PqSignature,
    ) -> Result<(), CustodyError> {
        if min_tier == AssumptionTier::T0Classical {
            return Err(CustodyError::TierTooWeak {
                got: min_tier,
                min: AssumptionTier::T1LatticePq,
            });
        }
        identity.verify_self_binding()?;
        if sig.signer_id != identity.signer_id {
            return Err(CustodyError::SignerIdMismatch);
        }

        // Enforce monotonic PQ security floor: T2/T3 require hash-only SLH-DSA (or TriSigned).
        if min_tier >= AssumptionTier::T2HashPqai
            && !matches!(
                sig.scheme,
                PqSignatureScheme::SlhDsaSha2128f | PqSignatureScheme::TriSigned
            )
        {
            return Err(CustodyError::SchemeInsufficientForTier {
                scheme: sig.scheme,
                min: min_tier,
            });
        }

        match sig.scheme {
            PqSignatureScheme::Ed25519MlDsa65 => {
                verify_ed25519(identity, msg, sig.ed25519_sig.as_deref())?;
                verify_mldsa(identity, msg, sig.ml_dsa_65_sig.as_deref())?;
            }
            PqSignatureScheme::SlhDsaSha2128f => {
                verify_slhdsa(identity, msg, sig.slh_dsa_128f_sig.as_deref())?;
            }
            PqSignatureScheme::TriSigned => {
                verify_ed25519(identity, msg, sig.ed25519_sig.as_deref())?;
                verify_mldsa(identity, msg, sig.ml_dsa_65_sig.as_deref())?;
                verify_slhdsa(identity, msg, sig.slh_dsa_128f_sig.as_deref())?;
            }
        }
        Ok(())
    }
}

fn verify_ed25519(
    identity: &PqPublicIdentity,
    msg: &[u8],
    sig_opt: Option<&[u8]>,
) -> Result<(), CustodyError> {
    let pk_arr: [u8; 32] = identity
        .ed25519_pk
        .as_slice()
        .try_into()
        .map_err(|_| CustodyError::InvalidEncoding("ed25519_pk"))?;
    let vk = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|_| CustodyError::InvalidEncoding("ed25519_pk_parse"))?;
    let sig_bytes = sig_opt.ok_or(CustodyError::MissingComponent("ed25519_sig"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| CustodyError::InvalidEncoding("ed25519_sig_len"))?;
    let sig = EdSig::from_bytes(&sig_arr);
    vk.verify(msg, &sig)
        .map_err(|_| CustodyError::VerificationFailed("ed25519"))
}

fn verify_mldsa(
    identity: &PqPublicIdentity,
    msg: &[u8],
    sig_opt: Option<&[u8]>,
) -> Result<(), CustodyError> {
    let pk_arr: [u8; ml_dsa_65::PK_LEN] = identity
        .ml_dsa_65_pk
        .as_slice()
        .try_into()
        .map_err(|_| CustodyError::InvalidEncoding("ml_dsa_65_pk"))?;
    let pk = ml_dsa_65::PublicKey::try_from_bytes(pk_arr)
        .map_err(|_| CustodyError::InvalidEncoding("ml_dsa_65_pk_parse"))?;
    let sig_bytes = sig_opt.ok_or(CustodyError::MissingComponent("ml_dsa_65_sig"))?;
    let sig_arr: [u8; ml_dsa_65::SIG_LEN] = sig_bytes
        .try_into()
        .map_err(|_| CustodyError::InvalidEncoding("ml_dsa_65_sig_len"))?;
    if !pk.verify(msg, &sig_arr, SIG_CTX) {
        return Err(CustodyError::VerificationFailed("ml_dsa_65"));
    }
    Ok(())
}

fn verify_slhdsa(
    identity: &PqPublicIdentity,
    msg: &[u8],
    sig_opt: Option<&[u8]>,
) -> Result<(), CustodyError> {
    let pk_arr: [u8; slh_dsa_sha2_128f::PK_LEN] = identity
        .slh_dsa_128f_pk
        .as_slice()
        .try_into()
        .map_err(|_| CustodyError::InvalidEncoding("slh_dsa_128f_pk"))?;
    let pk = slh_dsa_sha2_128f::PublicKey::try_from_bytes(pk_arr)
        .map_err(|_| CustodyError::InvalidEncoding("slh_dsa_128f_pk_parse"))?;
    let sig_bytes = sig_opt.ok_or(CustodyError::MissingComponent("slh_dsa_128f_sig"))?;
    let sig_arr: [u8; slh_dsa_sha2_128f::SIG_LEN] = sig_bytes
        .try_into()
        .map_err(|_| CustodyError::InvalidEncoding("slh_dsa_128f_sig_len"))?;
    if !pk.verify(msg, &sig_arr, SIG_CTX) {
        return Err(CustodyError::VerificationFailed("slh_dsa_128f"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_t1_ed25519_mldsa65_sign_verify_and_tamper_reject() {
        let kp = PqKeypair::from_seed([0x42u8; 32]);
        let msg = b"neo-epoch-1-commit";
        let sig = kp.sign_for_tier(AssumptionTier::T1LatticePq, msg).unwrap();
        assert!(PqKeypair::verify_for_tier(
            AssumptionTier::T1LatticePq,
            kp.public_identity(),
            msg,
            &sig
        )
        .is_ok());

        // Tamper message -> must fail
        assert!(PqKeypair::verify_for_tier(
            AssumptionTier::T1LatticePq,
            kp.public_identity(),
            b"neo-epoch-1-tampered",
            &sig
        )
        .is_err());

        // Tier shock escalation to T2 must reject T1 lattice-only signature fail-closed
        assert_eq!(
            PqKeypair::verify_for_tier(AssumptionTier::T2HashPqai, kp.public_identity(), msg, &sig),
            Err(CustodyError::SchemeInsufficientForTier {
                scheme: PqSignatureScheme::Ed25519MlDsa65,
                min: AssumptionTier::T2HashPqai,
            })
        );
    }

    #[test]
    fn hash_pq_t2_slh_dsa_sign_verify_and_downgrade_reject() {
        let kp = PqKeypair::from_seed([0x77u8; 32]);
        let msg = b"neo-t2-shock-checkpoint";
        let sig = kp.sign_for_tier(AssumptionTier::T2HashPqai, msg).unwrap();
        assert!(PqKeypair::verify_for_tier(
            AssumptionTier::T2HashPqai,
            kp.public_identity(),
            msg,
            &sig
        )
        .is_ok());
        // Also satisfies lower T1 floor
        assert!(PqKeypair::verify_for_tier(
            AssumptionTier::T1LatticePq,
            kp.public_identity(),
            msg,
            &sig
        )
        .is_ok());
        // Flip a byte in SLH-DSA signature -> fail closed
        let mut bad_sig = sig.clone();
        bad_sig.slh_dsa_128f_sig.as_mut().unwrap()[0] ^= 0x01;
        assert_eq!(
            PqKeypair::verify_for_tier(
                AssumptionTier::T2HashPqai,
                kp.public_identity(),
                msg,
                &bad_sig
            ),
            Err(CustodyError::VerificationFailed("slh_dsa_128f"))
        );
    }

    #[test]
    fn t0_classical_rejected_fail_closed() {
        let kp = PqKeypair::from_seed([0x99u8; 32]);
        assert!(kp.sign_for_tier(AssumptionTier::T0Classical, b"x").is_err());
    }
}
