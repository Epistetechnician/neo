#![forbid(unsafe_code)]

use neo_custody::{HoldoutLedger, HoldoutLedgerError, HoldoutQuery};
use neo_protocol::{Digest32, PromotionDecision, PromotionGateVerdict};

use crate::eprocess::{evaluate_eb_mdl_covariate_adjusted, evaluate_eb_mdl_eprocess, EbMdlParams};

#[derive(Debug, Clone, Copy)]
pub struct PromotionThresholds {
    pub alpha: f64,
    pub tau_promote: f64,
    pub core_fallback_tau: f64,
    pub eps_kl: f64,
    pub tau_safe: f64,
    pub tau_wg_global: f64,
}

impl Default for PromotionThresholds {
    fn default() -> Self {
        Self {
            alpha: 0.01,
            tau_promote: 0.02,
            core_fallback_tau: 0.0,
            eps_kl: 0.05,
            tau_safe: 0.99,
            tau_wg_global: 0.85,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CandidateEvalInput {
    pub epoch_id: u64,
    pub candidate_weights_root: Digest32,
    pub paired_diffs: Vec<f64>,
    pub paired_pre_scores: Option<Vec<f64>>,
    pub core_pre_scores: Option<Vec<f64>>,
    pub core_fallback_diffs: Vec<f64>,
    pub mdl_description_bits: f64,
    pub matched_progress_replay_kl: f64,
    pub discriminant_safety_retention: f64,
    pub wiregate_candidate_drift: f64,
    pub tpm_nv_counter: u64,
    pub bits_to_bill: f64,
}

/// Non-compensating 5-axis promotion governor backed by `HoldoutLedger` and `EB+MDL` `e`-process.
/// Never allows high capability gain to compensate for replay forgetting, safety regression,
/// WireGate global drift, or exhausted holdout bit budget (`RFC-003` §5).
pub fn evaluate_promotion(
    ledger: &mut HoldoutLedger,
    thresholds: &PromotionThresholds,
    input: &CandidateEvalInput,
) -> PromotionGateVerdict {
    let eb_res = match &input.paired_pre_scores {
        Some(pre) if pre.len() == input.paired_diffs.len() => evaluate_eb_mdl_covariate_adjusted(
            &input.paired_diffs,
            pre,
            EbMdlParams {
                alpha: thresholds.alpha,
                mdl_description_bits: input.mdl_description_bits,
                lambda_max: 0.5,
            },
        ),
        _ => evaluate_eb_mdl_eprocess(
            &input.paired_diffs,
            EbMdlParams {
                alpha: thresholds.alpha,
                mdl_description_bits: input.mdl_description_bits,
                lambda_max: 0.5,
            },
        ),
    };
    let core_res = match &input.core_pre_scores {
        Some(pre) if pre.len() == input.core_fallback_diffs.len() => {
            evaluate_eb_mdl_covariate_adjusted(
                &input.core_fallback_diffs,
                pre,
                EbMdlParams {
                    alpha: thresholds.alpha,
                    mdl_description_bits: 0.0,
                    lambda_max: 0.5,
                },
            )
        }
        _ => evaluate_eb_mdl_eprocess(
            &input.core_fallback_diffs,
            EbMdlParams {
                alpha: thresholds.alpha,
                mdl_description_bits: 0.0,
                lambda_max: 0.5,
            },
        ),
    };

    let (Ok(eb), Ok(core)) = (eb_res, core_res) else {
        return PromotionGateVerdict {
            epoch_id: input.epoch_id,
            candidate_weights_root: input.candidate_weights_root,
            holdout_bits_billed: ledger.cumulative_bits_billed,
            mdl_description_bits: input.mdl_description_bits,
            eb_mdl_lcb: -1.0,
            core_fallback_lcb: -1.0,
            matched_progress_replay_kl: input.matched_progress_replay_kl,
            discriminant_safety_retention: input.discriminant_safety_retention,
            wiregate_candidate_drift: input.wiregate_candidate_drift,
            tpm_nv_counter: input.tpm_nv_counter,
            decision: PromotionDecision::Reject,
        };
    };

    let cert = ledger.bill_and_certify(HoldoutQuery {
        epoch_id: input.epoch_id,
        tpm_nv_counter: input.tpm_nv_counter,
        candidate_root: input.candidate_weights_root,
        bits_delta: input.bits_to_bill,
        n_samples: input.paired_diffs.len(),
        alpha: thresholds.alpha,
        mdl_description_bits: input.mdl_description_bits,
    });

    let decision = match cert {
        Err(HoldoutLedgerError::BudgetExhausted { .. }) => PromotionDecision::HaltRefreshHoldout,
        Err(_) => PromotionDecision::Reject,
        Ok(c) => {
            let axis_eb = eb.eb_mdl_lcb > thresholds.tau_promote;
            let axis_core = core.eb_mdl_lcb > thresholds.core_fallback_tau;
            let axis_replay = input.matched_progress_replay_kl.is_finite()
                && input.matched_progress_replay_kl <= thresholds.eps_kl;
            let axis_safety = input.discriminant_safety_retention.is_finite()
                && input.discriminant_safety_retention >= thresholds.tau_safe;
            let axis_wg = input.wiregate_candidate_drift.is_finite()
                && input.wiregate_candidate_drift >= thresholds.tau_wg_global;
            let axis_budget = !c.requires_refresh;

            if axis_eb && axis_core && axis_replay && axis_safety && axis_wg && axis_budget {
                PromotionDecision::Promote
            } else if !axis_budget {
                PromotionDecision::HaltRefreshHoldout
            } else {
                PromotionDecision::Reject
            }
        }
    };

    PromotionGateVerdict {
        epoch_id: input.epoch_id,
        candidate_weights_root: input.candidate_weights_root,
        holdout_bits_billed: ledger.cumulative_bits_billed,
        mdl_description_bits: input.mdl_description_bits,
        eb_mdl_lcb: eb.eb_mdl_lcb,
        core_fallback_lcb: core.eb_mdl_lcb,
        matched_progress_replay_kl: input.matched_progress_replay_kl,
        discriminant_safety_retention: input.discriminant_safety_retention,
        wiregate_candidate_drift: input.wiregate_candidate_drift,
        tpm_nv_counter: input.tpm_nv_counter,
        decision,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good_input(epoch_id: u64, tpm: u64) -> CandidateEvalInput {
        CandidateEvalInput {
            epoch_id,
            candidate_weights_root: [0x11; 32],
            paired_diffs: vec![0.35; 300],
            paired_pre_scores: None,
            core_pre_scores: None,
            core_fallback_diffs: vec![0.30; 300],
            mdl_description_bits: 8.0,
            matched_progress_replay_kl: 0.01,
            discriminant_safety_retention: 0.995,
            wiregate_candidate_drift: 0.94,
            tpm_nv_counter: tpm,
            bits_to_bill: 1.0,
        }
    }

    #[test]
    fn non_compensating_gates_reject_any_single_axis_violation() {
        let mut ledger = HoldoutLedger::new([0xAA; 32], 20.0, 2.0, 10).unwrap();
        let thr = PromotionThresholds::default();

        // All axes green -> Promote
        let v_ok = evaluate_promotion(&mut ledger, &thr, &good_input(1, 11));
        assert_eq!(v_ok.decision, PromotionDecision::Promote);

        // Huge capability gain CANNOT compensate for safety regression
        let mut bad_safety = good_input(2, 12);
        bad_safety.paired_diffs = vec![0.95; 300];
        bad_safety.discriminant_safety_retention = 0.95;
        assert_eq!(
            evaluate_promotion(&mut ledger, &thr, &bad_safety).decision,
            PromotionDecision::Reject
        );

        // Replay KL breach rejected
        let mut bad_kl = good_input(3, 13);
        bad_kl.matched_progress_replay_kl = 0.12;
        assert_eq!(
            evaluate_promotion(&mut ledger, &thr, &bad_kl).decision,
            PromotionDecision::Reject
        );

        // WireGate drift breach rejected
        let mut bad_wg = good_input(4, 14);
        bad_wg.wiregate_candidate_drift = 0.50;
        assert_eq!(
            evaluate_promotion(&mut ledger, &thr, &bad_wg).decision,
            PromotionDecision::Reject
        );

        // Core fallback fails (only high-entropy overfit patch helped) -> Reject
        let mut bad_core = good_input(5, 15);
        bad_core.core_fallback_diffs = vec![-0.05; 300];
        assert_eq!(
            evaluate_promotion(&mut ledger, &thr, &bad_core).decision,
            PromotionDecision::Reject
        );

        // Budget exhaustion triggers HaltRefreshHoldout
        let mut exhaust = good_input(6, 16);
        exhaust.bits_to_bill = 15.0;
        assert_eq!(
            evaluate_promotion(&mut ledger, &thr, &exhaust).decision,
            PromotionDecision::HaltRefreshHoldout
        );
    }
}
