#![forbid(unsafe_code)]

use neo_protocol::Digest32;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AttributionError {
    #[error("empty worker contributions")]
    EmptyContributions,
    #[error("dimension mismatch between holdout gradient and worker delta")]
    DimensionMismatch,
}

#[derive(Debug, Clone)]
pub struct WorkerContribution {
    pub worker_id: Digest32,
    pub delta: Vec<f64>,
    pub wiregate_vec: Vec<f32>,
    pub trust_weight: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct AttributionConfig {
    pub novelty_delta_cos_threshold: f64,
    pub novelty_wg_cos_threshold: f64,
    pub total_bps: u32,
}

impl Default for AttributionConfig {
    fn default() -> Self {
        Self {
            novelty_delta_cos_threshold: 0.90,
            novelty_wg_cos_threshold: 0.95,
            total_bps: 10_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerAttribution {
    pub worker_id: Digest32,
    pub raw_grass_lift: f64,
    pub novelty_factor: f64,
    pub effective_score: f64,
    pub share_bps: u32,
}

/// Novelty-filtered `GraSS` linearized holdout marginal-lift attribution (`RFC-003` §2).
/// Guarantees:
/// - Harmful / orthogonal deltas receive strictly `0` bps.
/// - Copying a delta across `k` Sybil identities splits that delta's novelty factor by `1/k`,
///   preventing Sybil payout amplification (`sum(k clones) <= 1x single honest contribution`).
/// - Integer basis points sum strictly to `cfg.total_bps` whenever total positive lift > 0.
pub fn compute_marginal_attribution(
    holdout_grad: &[f64],
    contribs: &[WorkerContribution],
    cfg: &AttributionConfig,
) -> Result<Vec<WorkerAttribution>, AttributionError> {
    if contribs.is_empty() {
        return Err(AttributionError::EmptyContributions);
    }
    for c in contribs {
        if c.delta.len() != holdout_grad.len() {
            return Err(AttributionError::DimensionMismatch);
        }
    }

    // Canonical deterministic sort by worker_id
    let mut ordered: Vec<&WorkerContribution> = contribs.iter().collect();
    ordered.sort_by_key(|c| c.worker_id);

    let n = ordered.len();
    let mut raw_lifts = Vec::with_capacity(n);
    for c in &ordered {
        // Linearized loss decrease: -<g_hold, delta_i>
        let lift: f64 = -holdout_grad
            .iter()
            .zip(c.delta.iter())
            .map(|(&g, &d)| g * d)
            .sum::<f64>();
        raw_lifts.push(lift.max(0.0));
    }

    let mut novelty = vec![1.0f64; n];
    for i in 0..n {
        let mut duplicate_count = 0usize;
        for j in 0..n {
            if i == j {
                continue;
            }
            let d_cos = cosine_f64(&ordered[i].delta, &ordered[j].delta);
            let w_cos = cosine_f32(&ordered[i].wiregate_vec, &ordered[j].wiregate_vec);
            if d_cos > cfg.novelty_delta_cos_threshold || w_cos > cfg.novelty_wg_cos_threshold {
                duplicate_count += 1;
            }
        }
        novelty[i] = 1.0 / (1.0 + (duplicate_count as f64));
    }

    let eff_scores: Vec<f64> = ordered
        .iter()
        .enumerate()
        .map(|(i, c)| raw_lifts[i] * novelty[i] * c.trust_weight.max(0.0))
        .collect();
    let total_eff: f64 = eff_scores.iter().sum();

    let mut bps = vec![0u32; n];
    if total_eff > 0.0 {
        let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(n);
        let mut assigned = 0u32;
        for (i, &score) in eff_scores.iter().enumerate() {
            let exact = (score / total_eff) * f64::from(cfg.total_bps);
            let floor = exact.floor() as u32;
            bps[i] = floor;
            assigned += floor;
            remainders.push((i, exact - f64::from(floor)));
        }
        let mut leftover = cfg.total_bps.saturating_sub(assigned);
        remainders.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in remainders {
            if leftover == 0 {
                break;
            }
            bps[idx] += 1;
            leftover -= 1;
        }
    }

    Ok(ordered
        .into_iter()
        .enumerate()
        .map(|(i, c)| WorkerAttribution {
            worker_id: c.worker_id,
            raw_grass_lift: raw_lifts[i],
            novelty_factor: novelty[i],
            effective_score: eff_scores[i],
            share_bps: bps[i],
        })
        .collect())
}

fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let d = (na * nb).sqrt();
    if d == 0.0 {
        0.0
    } else {
        dot / d
    }
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let d = (na * nb).sqrt();
    if d == 0.0 {
        0.0
    } else {
        dot / d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sybil_cloning_cannot_amplify_payout_and_harmful_delta_gets_zero() {
        let g_hold = vec![-1.0, -1.0, -1.0, -1.0];
        let cfg = AttributionConfig::default();

        // Baseline: Honest A (dim 0..1) + Honest B (dim 2..3)
        let honest_a = WorkerContribution {
            worker_id: [1u8; 32],
            delta: vec![1.0, 0.0, 0.0, 0.0],
            wiregate_vec: vec![1.0, 0.0, 0.0, 0.0],
            trust_weight: 1.0,
        };
        let honest_b = WorkerContribution {
            worker_id: [2u8; 32],
            delta: vec![0.0, 0.0, 1.0, 0.0],
            wiregate_vec: vec![0.0, 0.0, 1.0, 0.0],
            trust_weight: 1.0,
        };
        let harmful = WorkerContribution {
            worker_id: [3u8; 32],
            delta: vec![-2.0, -2.0, 0.0, 0.0],
            wiregate_vec: vec![0.0, 1.0, 0.0, 0.0],
            trust_weight: 1.0,
        };

        let base = compute_marginal_attribution(
            &g_hold,
            &[honest_a.clone(), honest_b.clone(), harmful.clone()],
            &cfg,
        )
        .unwrap();
        assert_eq!(base.iter().map(|a| a.share_bps).sum::<u32>(), 10_000);
        assert_eq!(base[0].share_bps, 5_000);
        assert_eq!(base[1].share_bps, 5_000);
        assert_eq!(base[2].share_bps, 0);

        // Sybil attack: Worker A clones its delta across 4 Sybil IDs!
        let mut sybil_cohort = vec![honest_b, harmful];
        for k in 0..4u8 {
            let mut clone = honest_a.clone();
            clone.worker_id = [10 + k; 32];
            sybil_cohort.push(clone);
        }
        let res = compute_marginal_attribution(&g_hold, &sybil_cohort, &cfg).unwrap();
        assert_eq!(res.iter().map(|a| a.share_bps).sum::<u32>(), 10_000);

        let sybil_total: u32 = res
            .iter()
            .filter(|a| a.worker_id[0] >= 10)
            .map(|a| a.share_bps)
            .sum();
        // Combined payout of all 4 Sybil clones equals 5_000 (1x single honest worker, zero amplification!)
        assert_eq!(sybil_total, 5_000);
    }
}
