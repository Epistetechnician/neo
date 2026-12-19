#![forbid(unsafe_code)]

pub mod holdout_ledger;
pub mod pq;
pub mod pq_agg_verify;
pub mod sep_anchor;
pub mod zk_verify;

pub use holdout_ledger::{
    HoldoutCert, HoldoutEntry, HoldoutLedger, HoldoutLedgerError, HoldoutQuery,
};
pub use pq::{CustodyError, CustodyProvider, PqKeypair, PqPublicIdentity};
pub use pq_agg_verify::{
    compute_statement_root, validate_receipt_policy, DeterministicPqSigAggAdapter,
    ExternalCommandPqSigAggVerifier, PqSigAggPolicy, PqSigAggReceipt, PqSigAggSecurityRegime,
    PqSigAggStatement, PqSigAggVerifier, PqSigAggVerifyError, DETERMINISTIC_PQ_AGG_PROOF_LEN,
    ML_DSA_65_SIG_BYTES, PQ_SIG_AGG_SCHEMA_V1, SLH_DSA_SHA2_128F_SIG_BYTES,
};
pub use sep_anchor::{
    validate_sep_anchor_policy, AppleSepAnchorBundle, AppleSepAnchorVerifier, AppleSepAssertion,
    AppleSepPolicy, ExternalCommandAppleSepVerifier, SepAnchorVerifyError, VerifiedAppleSepAnchor,
    APPLE_SEP_MIN_NONCE_HEX_LEN, APPLE_SEP_SCHEMA_V1,
};
pub use zk_verify::{
    BatchEpochProofEngine, BatchEpochReceipt, DeterministicBatchEpochProofEngine,
    DeterministicNullSpaceProofEngine, NullSpaceProofWitness, UpdateProofEngine, ZkVerifyError,
};
