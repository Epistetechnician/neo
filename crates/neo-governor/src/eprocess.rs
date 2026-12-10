#![forbid(unsafe_code)]

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EbMdlError {
    #[error("empty paired difference stream")]
    EmptyStream,
    #[error("non-finite or out-of-range [-1, 1] paired difference")]
    InvalidObservation,
    #[error("invalid e-process parameters")]
    InvalidParams,
}

#[derive(Debug, Clone, Copy)]
pub struct EbMdlParams {
    pub alpha: f64,
    pub mdl_description_bits: f64,
    pub lambda_max: f64,
}

impl Default for EbMdlParams {
    fn default() -> Self {
        Self {
            alpha: 0.01,
            mdl_description_bits: 0.0,
            lambda_max: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EbMdlResult {
    pub n: usize,
    pub mean_diff: f64,
    pub empirical_var: f64,
    pub log_wealth_at_zero: f64,
    pub e_value_at_zero: f64,
    pub eb_mdl_lcb: f64,
    pub rejects_zero_null: bool,
}

/// Predictable Empirical-Bernstein + Prefix-Free Elias-MDL anytime-valid `e`-process
/// (Waudby-Smith & Ramdas / Howard et al. sub-exponential CGF $\psi_E(\lambda) = -\ln(1-\lambda)-\lambda$).
/// Input `paired_diffs` are bounded paired score improvements $Z_t \in [-1, 1]$.
pub fn evaluate_eb_mdl_eprocess(
    paired_diffs: &[f64],
    params: EbMdlParams,
) -> Result<EbMdlResult, EbMdlError> {
    if paired_diffs.is_empty() {
        return Err(EbMdlError::EmptyStream);
    }
    if !params.alpha.is_finite()
        || params.alpha <= 0.0
        || params.alpha >= 1.0
        || !params.mdl_description_bits.is_finite()
        || params.mdl_description_bits < 0.0
        || !params.lambda_max.is_finite()
        || params.lambda_max <= 0.0
        || params.lambda_max >= 0.9
    {
        return Err(EbMdlError::InvalidParams);
    }

    // Map Z_t in [-1, 1] linearly to X_t = (Z_t + 1)/2 in [0, 1] so X_t - mu_hat_{t-1} in [-1, 1].
    let mut xs = Vec::with_capacity(paired_diffs.len());
    for &z in paired_diffs {
        if !z.is_finite() || !(-1.0..=1.0).contains(&z) {
            return Err(EbMdlError::InvalidObservation);
        }
        xs.push(0.5 * (z + 1.0));
    }

    let n = xs.len();
    let mut lambdas = Vec::with_capacity(n);
    let mut sq_preds = Vec::with_capacity(n);

    // Strictly predictable running mean and variance (depends ONLY on t-1 history)
    let mut sum_x = 0.0f64;
    let mut sum_sq_dev = 0.0f64;
    let log_thresh =
        (1.0 / params.alpha).ln() + params.mdl_description_bits * std::f64::consts::LN_2;

    for (idx, &x_t) in xs.iter().enumerate() {
        let t = (idx + 1) as f64;
        let mu_hat_prev = if idx == 0 { 0.5 } else { sum_x / (idx as f64) };
        let var_hat_prev = (0.25 + sum_sq_dev) / t;
        let raw_lam =
            (2.0 * (1.0 / params.alpha).ln() / (var_hat_prev * t * (t + 1.0).ln().max(1.0))).sqrt();
        let lam_t = raw_lam.clamp(1e-4, params.lambda_max);

        let dev = x_t - mu_hat_prev;
        lambdas.push(lam_t);
        sq_preds.push(dev * dev);

        sum_x += x_t;
        sum_sq_dev += dev * dev;
    }

    // Log-wealth at any null mean m0 in [0, 1]:
    // log E_T(m0) = sum_t [ lam_t * (X_t - m0) - psi_E(lam_t) * (X_t - mu_hat_{t-1})^2 ] - L_MDL * ln 2
    let mut sum_lam = 0.0f64;
    let mut sum_lam_x = 0.0f64;
    let mut sum_psi_sq = 0.0f64;
    for ((&x_t, &lam_t), &sq_dev) in xs.iter().zip(lambdas.iter()).zip(sq_preds.iter()) {
        let psi_e = -(1.0 - lam_t).ln() - lam_t;
        sum_lam += lam_t;
        sum_lam_x += lam_t * x_t;
        sum_psi_sq += psi_e * sq_dev;
    }

    let mdl_penalty = params.mdl_description_bits * std::f64::consts::LN_2;
    let log_wealth_at_zero = (sum_lam_x - 0.5 * sum_lam) - sum_psi_sq - mdl_penalty;

    // Closed-form exact inversion for LCB on m0 in [0, 1]:
    // Reject m0 iff sum_lam_x - m0 * sum_lam - sum_psi_sq >= log(1/alpha) + L_MDL * ln 2
    // => m0_lcb = (sum_lam_x - sum_psi_sq - log_thresh) / sum_lam
    let m0_lcb = ((sum_lam_x - sum_psi_sq - log_thresh) / sum_lam).clamp(0.0, 1.0);
    // Map back from [0, 1] to [-1, 1]
    let eb_mdl_lcb = 2.0 * m0_lcb - 1.0;

    let mean_diff = paired_diffs.iter().sum::<f64>() / (n as f64);
    let empirical_var = paired_diffs
        .iter()
        .map(|&z| (z - mean_diff).powi(2))
        .sum::<f64>()
        / (n as f64);

    Ok(EbMdlResult {
        n,
        mean_diff,
        empirical_var,
        log_wealth_at_zero,
        e_value_at_zero: log_wealth_at_zero.clamp(-700.0, 700.0).exp(),
        eb_mdl_lcb,
        rejects_zero_null: log_wealth_at_zero >= (1.0 / params.alpha).ln(),
    })
}

/// Covariate-adjusted EB e-process for paired promotion evaluation.
///
/// Within pair t the pre-update score p_t in [0, 1] is revealed BEFORE post_t, so the
/// betting fraction may legally depend on it. Items the base model already solves
/// (p_t = 1) cannot improve — their diff is pure noise — so they receive zero bet.
/// Only the betting fractions are covariate-scaled; the wealth is measured on the
/// ORIGINAL diff stream, so the LCB remains on the true effect-size scale. Validity:
/// lambda_t is measurable w.r.t. the pre-revelation filtration, preserving the
/// anytime-valid e-process guarantee; under the no-improvement null the conditional
/// mean of z_t is <= 0 regardless of how lambda is adapted.
pub fn evaluate_eb_mdl_covariate_adjusted(
    paired_diffs: &[f64],
    pre_scores: &[f64],
    params: EbMdlParams,
) -> Result<EbMdlResult, EbMdlError> {
    if paired_diffs.is_empty() {
        return Err(EbMdlError::EmptyStream);
    }
    if paired_diffs.len() != pre_scores.len() {
        return Err(EbMdlError::InvalidObservation);
    }
    if !params.alpha.is_finite()
        || params.alpha <= 0.0
        || params.alpha >= 1.0
        || !params.mdl_description_bits.is_finite()
        || params.mdl_description_bits < 0.0
        || !params.lambda_max.is_finite()
        || params.lambda_max <= 0.0
        || params.lambda_max >= 0.9
    {
        return Err(EbMdlError::InvalidParams);
    }
    let mut xs = Vec::with_capacity(paired_diffs.len());
    for &z in paired_diffs {
        if !z.is_finite() || !(-1.0..=1.0).contains(&z) {
            return Err(EbMdlError::InvalidObservation);
        }
        xs.push(0.5 * (z + 1.0));
    }
    let mut upside = Vec::with_capacity(pre_scores.len());
    for &p in pre_scores {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(EbMdlError::InvalidObservation);
        }
        upside.push(1.0 - p);
    }

    let n = xs.len();
    let mut sum_x = 0.0f64;
    let mut sum_sq_dev = 0.0f64;
    let log_thresh =
        (1.0 / params.alpha).ln() + params.mdl_description_bits * std::f64::consts::LN_2;

    let mut lambdas = Vec::with_capacity(n);
    let mut sq_preds = Vec::with_capacity(n);
    for (idx, &x_t) in xs.iter().enumerate() {
        let t = (idx + 1) as f64;
        let mu_hat_prev = if idx == 0 { 0.5 } else { sum_x / (idx as f64) };
        let var_hat_prev = (0.25 + sum_sq_dev) / t;
        let raw_lam =
            (2.0 * (1.0 / params.alpha).ln() / (var_hat_prev * t * (t + 1.0).ln().max(1.0))).sqrt();
        // Covariate-adapted bet: scale by pre-revealed upside room.
        let lam_t = (raw_lam * upside[idx]).clamp(0.0, params.lambda_max);
        let dev = x_t - mu_hat_prev;
        lambdas.push(lam_t);
        sq_preds.push(dev * dev);
        sum_x += x_t;
        sum_sq_dev += dev * dev;
    }

    let mut sum_lam = 0.0f64;
    let mut sum_lam_x = 0.0f64;
    let mut sum_psi_sq = 0.0f64;
    for ((&x_t, &lam_t), &sq_dev) in xs.iter().zip(lambdas.iter()).zip(sq_preds.iter()) {
        let psi_e = -(1.0 - lam_t).ln() - lam_t;
        sum_lam += lam_t;
        sum_lam_x += lam_t * x_t;
        sum_psi_sq += psi_e * sq_dev;
    }

    let mdl_penalty = params.mdl_description_bits * std::f64::consts::LN_2;
    let log_wealth_at_zero = (sum_lam_x - 0.5 * sum_lam) - sum_psi_sq - mdl_penalty;
    if sum_lam <= 0.0 {
        return Err(EbMdlError::EmptyStream);
    }
    let m0_lcb = ((sum_lam_x - sum_psi_sq - log_thresh) / sum_lam).clamp(0.0, 1.0);
    let eb_mdl_lcb = 2.0 * m0_lcb - 1.0;

    let mean_diff = paired_diffs.iter().sum::<f64>() / (n as f64);
    let empirical_var = paired_diffs
        .iter()
        .map(|&z| (z - mean_diff).powi(2))
        .sum::<f64>()
        / (n as f64);

    Ok(EbMdlResult {
        n,
        mean_diff,
        empirical_var,
        log_wealth_at_zero,
        e_value_at_zero: log_wealth_at_zero.clamp(-700.0, 700.0).exp(),
        eb_mdl_lcb,
        rejects_zero_null: log_wealth_at_zero >= (1.0 / params.alpha).ln(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    #[test]
    fn anytime_valid_null_type1_error_respects_ville_under_continuous_peeking() {
        let alpha = 0.05;
        let params = EbMdlParams {
            alpha,
            mdl_description_bits: 0.0,
            lambda_max: 0.5,
        };
        let mut rng = SplitMix64(0xDEAD_BEEF_CAFE_BABEu64);
        let trials = 200;
        let mut false_positives = 0usize;

        for _ in 0..trials {
            let mut stream = Vec::with_capacity(200);
            let mut ever_rejected = false;
            for step in 1..=200 {
                // Mean-zero Rademacher/symmetric noise in [-0.5, 0.5]
                let z = if rng.next_uniform() < 0.5 { 0.5 } else { -0.5 };
                stream.push(z);
                if step % 10 == 0 {
                    let res = evaluate_eb_mdl_eprocess(&stream, params).unwrap();
                    if res.rejects_zero_null {
                        ever_rejected = true;
                        break;
                    }
                }
            }
            if ever_rejected {
                false_positives += 1;
            }
        }
        let fpr = (false_positives as f64) / (trials as f64);
        assert!(
            fpr <= alpha + 0.02,
            "Continuous-peeking null FPR {fpr} exceeded Ville bound {alpha}"
        );
    }

    #[test]
    fn positive_lift_promotes_and_mdl_penalty_strictly_tightens_lcb() {
        let diffs: Vec<f64> = (0..400)
            .map(|i| if i % 5 == 0 { 0.0 } else { 0.35 })
            .collect();
        let low_mdl = evaluate_eb_mdl_eprocess(
            &diffs,
            EbMdlParams {
                alpha: 0.01,
                mdl_description_bits: 4.0,
                lambda_max: 0.5,
            },
        )
        .unwrap();
        let high_mdl = evaluate_eb_mdl_eprocess(
            &diffs,
            EbMdlParams {
                alpha: 0.01,
                mdl_description_bits: 40.0,
                lambda_max: 0.5,
            },
        )
        .unwrap();

        assert!(low_mdl.rejects_zero_null);
        assert!(low_mdl.eb_mdl_lcb > 0.10);
        assert!(high_mdl.eb_mdl_lcb < low_mdl.eb_mdl_lcb);
    }

    #[test]
    fn covariate_adjusted_beats_unadjusted_on_heterogeneous_items() {
        // half items pre-solved (p=1, z noise around small negative), half unsolved (p=0)
        // with genuine improvement concentrated on unsolved items
        let mut diffs = Vec::new();
        let mut pres = Vec::new();
        for i in 0..400 {
            if i % 2 == 0 {
                diffs.push(if i % 4 == 0 { -0.1 } else { 0.0 }); // solved items: noise
                pres.push(1.0);
            } else {
                diffs.push(0.3); // unsolved items: genuine lift
                pres.push(0.0);
            }
        }
        let params = EbMdlParams {
            alpha: 0.01,
            mdl_description_bits: 4.0,
            lambda_max: 0.5,
        };
        let plain = evaluate_eb_mdl_eprocess(&diffs, params).unwrap();
        let adj = evaluate_eb_mdl_covariate_adjusted(&diffs, &pres, params).unwrap();
        assert!(
            adj.eb_mdl_lcb > plain.eb_mdl_lcb,
            "covariate-adjusted LCB {} should exceed unadjusted {}",
            adj.eb_mdl_lcb,
            plain.eb_mdl_lcb
        );
    }
}
