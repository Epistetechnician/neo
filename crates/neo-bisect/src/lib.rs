#![forbid(unsafe_code)]

//! Tier C `Verde`-style O(log K) Refereed Checkpoint Bisection (RFC-002 §4).
//!
//! Given a deterministic K-step worker execution trace `[s_0, s_1, ..., s_K]` committed via
//! Merkle root `checkpoint_tree_root`, an interactive binary search between Prover and Challenger
//! isolates the exact first divergent single step `k*` in `ceil(log2(K))` rounds. A neutral
//! Referee then replays ONLY step `k*` deterministically to slash the dishonest party.

use neo_protocol::{hash_domain, merkle_root, Digest32};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BisectError {
    #[error("trace must contain at least 2 states (s_0..s_K with K >= 1)")]
    TraceTooShort,
    #[error("initial state s_0 does not match anchored base state")]
    InitialStateMismatch,
    #[error("prover and challenger agree on final state; no dispute exists")]
    NoDispute,
    #[error("invalid bisection step index {index} outside [{lo}, {hi}]")]
    IndexOutOfBounds { index: usize, lo: usize, hi: usize },
    #[error("claimed state does not match committed checkpoint root")]
    CheckpointCommitMismatch,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BisectRound {
    pub round: u32,
    pub lo: usize,
    pub hi: usize,
    pub mid: usize,
    pub prover_mid_digest: Digest32,
    pub challenger_mid_digest: Digest32,
    pub agreed_at_mid: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DisputeVerdict {
    SlashProver,
    SlashChallenger,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BisectionTranscript {
    pub total_steps: usize,
    pub base_state_digest: Digest32,
    pub prover_final_digest: Digest32,
    pub challenger_final_digest: Digest32,
    pub rounds: Vec<BisectRound>,
    pub disputed_step: usize,
    pub pre_state_digest: Digest32,
    pub prover_post_digest: Digest32,
    pub challenger_post_digest: Digest32,
    pub referee_post_digest: Digest32,
    pub verdict: DisputeVerdict,
}

/// Deterministic step transition function replayed by the neutral referee on the single disputed step.
pub trait DeterministicStepOracle {
    fn step_digest(&self, step_idx: usize, pre_state: &Digest32) -> Digest32;
}

/// Computes the canonical `checkpoint_tree_root` over all `K + 1` checkpoint state digests.
pub fn commit_checkpoint_trace(trace: &[Digest32]) -> Result<Digest32, BisectError> {
    if trace.len() < 2 {
        return Err(BisectError::TraceTooShort);
    }
    Ok(merkle_root(trace))
}

/// Runs the interactive O(log K) bisection game and neutral single-step referee adjudication.
pub fn run_refereed_bisection<O: DeterministicStepOracle>(
    prover_trace: &[Digest32],
    challenger_trace: &[Digest32],
    expected_prover_root: &Digest32,
    oracle: &O,
) -> Result<BisectionTranscript, BisectError> {
    if prover_trace.len() < 2 || prover_trace.len() != challenger_trace.len() {
        return Err(BisectError::TraceTooShort);
    }
    if commit_checkpoint_trace(prover_trace)? != *expected_prover_root {
        return Err(BisectError::CheckpointCommitMismatch);
    }
    if prover_trace[0] != challenger_trace[0] {
        return Err(BisectError::InitialStateMismatch);
    }
    let k_steps = prover_trace.len() - 1;
    if prover_trace[k_steps] == challenger_trace[k_steps] {
        return Err(BisectError::NoDispute);
    }

    let mut lo = 0usize;
    let mut hi = k_steps;
    let mut rounds = Vec::new();
    let mut round_num = 0u32;

    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let p_mid = prover_trace[mid];
        let c_mid = challenger_trace[mid];
        let agreed = p_mid == c_mid;
        rounds.push(BisectRound {
            round: round_num,
            lo,
            hi,
            mid,
            prover_mid_digest: p_mid,
            challenger_mid_digest: c_mid,
            agreed_at_mid: agreed,
        });
        if agreed {
            lo = mid;
        } else {
            hi = mid;
        }
        round_num += 1;
    }

    // Invariant: prover and challenger agree at `lo` and disagree at `hi = lo + 1`.
    let pre_state = prover_trace[lo];
    let referee_post = oracle.step_digest(hi, &pre_state);
    let verdict = if referee_post == prover_trace[hi] {
        DisputeVerdict::SlashChallenger
    } else {
        DisputeVerdict::SlashProver
    };

    Ok(BisectionTranscript {
        total_steps: k_steps,
        base_state_digest: prover_trace[0],
        prover_final_digest: prover_trace[k_steps],
        challenger_final_digest: challenger_trace[k_steps],
        rounds,
        disputed_step: hi,
        pre_state_digest: pre_state,
        prover_post_digest: prover_trace[hi],
        challenger_post_digest: challenger_trace[hi],
        referee_post_digest: referee_post,
        verdict,
    })
}

/// Canonical digest of a bisection transcript for on-chain `NeoCommonsEscrow` fraud submission.
pub fn transcript_digest(t: &BisectionTranscript) -> Digest32 {
    let mut buf = Vec::with_capacity(180);
    buf.extend_from_slice(&(t.total_steps as u64).to_le_bytes());
    buf.extend_from_slice(&t.base_state_digest);
    buf.extend_from_slice(&t.prover_final_digest);
    buf.extend_from_slice(&t.challenger_final_digest);
    buf.extend_from_slice(&(t.disputed_step as u64).to_le_bytes());
    buf.extend_from_slice(&t.pre_state_digest);
    buf.extend_from_slice(&t.prover_post_digest);
    buf.extend_from_slice(&t.referee_post_digest);
    buf.push(match t.verdict {
        DisputeVerdict::SlashProver => 1,
        DisputeVerdict::SlashChallenger => 2,
    });
    hash_domain(b"neo.v1.bisect.transcript", &buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct HashChainOracle {
        seed: Digest32,
    }

    impl DeterministicStepOracle for HashChainOracle {
        fn step_digest(&self, step_idx: usize, pre_state: &Digest32) -> Digest32 {
            let mut buf = Vec::with_capacity(72);
            buf.extend_from_slice(&self.seed);
            buf.extend_from_slice(&(step_idx as u64).to_le_bytes());
            buf.extend_from_slice(pre_state);
            hash_domain(b"neo.v1.step", &buf)
        }
    }

    fn build_honest_trace(oracle: &HashChainOracle, base: Digest32, k: usize) -> Vec<Digest32> {
        let mut trace = Vec::with_capacity(k + 1);
        trace.push(base);
        for step in 1..=k {
            let next = oracle.step_digest(step, &trace[step - 1]);
            trace.push(next);
        }
        trace
    }

    #[test]
    fn isolates_dishonest_prover_in_exact_log2_k_rounds() {
        let oracle = HashChainOracle { seed: [0xAB; 32] };
        let honest = build_honest_trace(&oracle, [0x01; 32], 256);

        // Dishonest prover injects a fault at step 173 and propagates from there
        let mut bad_prover = honest.clone();
        bad_prover[173] = [0xFF; 32];
        for step in 174..=256 {
            bad_prover[step] = oracle.step_digest(step, &bad_prover[step - 1]);
        }
        let prover_root = commit_checkpoint_trace(&bad_prover).unwrap();

        let transcript =
            run_refereed_bisection(&bad_prover, &honest, &prover_root, &oracle).unwrap();
        assert_eq!(transcript.rounds.len(), 8); // log2(256) = 8 rounds
        assert_eq!(transcript.disputed_step, 173);
        assert_eq!(transcript.verdict, DisputeVerdict::SlashProver);
        assert_eq!(transcript.referee_post_digest, honest[173]);
    }

    #[test]
    fn slashes_false_challenger_when_prover_is_honest() {
        let oracle = HashChainOracle { seed: [0xCD; 32] };
        let honest = build_honest_trace(&oracle, [0x02; 32], 64);
        let prover_root = commit_checkpoint_trace(&honest).unwrap();

        // Malicious challenger fabricates a disagreement at step 19
        let mut bad_challenger = honest.clone();
        bad_challenger[19] = [0xEE; 32];
        for step in 20..=64 {
            bad_challenger[step] = oracle.step_digest(step, &bad_challenger[step - 1]);
        }

        let transcript =
            run_refereed_bisection(&honest, &bad_challenger, &prover_root, &oracle).unwrap();
        assert_eq!(transcript.rounds.len(), 6); // log2(64) = 6 rounds
        assert_eq!(transcript.disputed_step, 19);
        assert_eq!(transcript.verdict, DisputeVerdict::SlashChallenger);
        assert_eq!(transcript_digest(&transcript).len(), 32);
    }

    #[test]
    fn rejects_no_dispute_and_commit_mismatch() {
        let oracle = HashChainOracle { seed: [0x11; 32] };
        let honest = build_honest_trace(&oracle, [0x03; 32], 16);
        let root = commit_checkpoint_trace(&honest).unwrap();

        assert_eq!(
            run_refereed_bisection(&honest, &honest, &root, &oracle),
            Err(BisectError::NoDispute)
        );
        assert_eq!(
            run_refereed_bisection(&honest, &honest, &[0x99; 32], &oracle),
            Err(BisectError::CheckpointCommitMismatch)
        );
    }
}
