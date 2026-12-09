#![forbid(unsafe_code)]

pub mod attribution;
pub mod eprocess;
pub mod gate;

pub use attribution::{
    compute_marginal_attribution, AttributionConfig, AttributionError, WorkerAttribution,
    WorkerContribution,
};
pub use eprocess::{evaluate_eb_mdl_eprocess, EbMdlError, EbMdlParams, EbMdlResult};
pub use gate::{evaluate_promotion, CandidateEvalInput, PromotionThresholds};
