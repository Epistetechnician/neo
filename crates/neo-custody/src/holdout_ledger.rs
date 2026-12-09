#![forbid(unsafe_code)]

use neo_protocol::{hash_domain, Digest32};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum HoldoutLedgerError {
    #[error("TPM NV counter regression detected: last {last}, got {got}")]
    TpmRollback { last: u64, got: u64 },
    #[error("invalid query parameters: {0}")]
    InvalidParams(&'static str),
    #[error("holdout bit budget exhausted: billed {billed:.3} + {delta:.3} leaves < reserve {reserve:.3} of max {max:.3}")]
    BudgetExhausted {
        billed: f64,
        delta: f64,
        reserve: f64,
        max: f64,
    },
    #[error("ledger hash chain broken at index {0}")]
    ChainTampered(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutEntry {
    pub seq: u64,
    pub epoch_id: u64,
    pub tpm_nv_counter: u64,
    pub bits_billed_delta: f64,
    pub cumulative_bits_billed: f64,
    pub candidate_root: Digest32,
    pub prev_hash: Digest32,
    pub entry_hash: Digest32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoldoutQuery {
    pub epoch_id: u64,
    pub tpm_nv_counter: u64,
    pub candidate_root: Digest32,
    pub bits_delta: f64,
    pub n_samples: usize,
    pub alpha: f64,
    pub mdl_description_bits: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoldoutCert {
    pub info_route_eps: f64,
    pub mdl_route_eps: f64,
    pub certified_eps: f64,
    pub cumulative_bits_billed: f64,
    pub remaining_bits: f64,
    pub requires_refresh: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldoutLedger {
    pub shard_root: Digest32,
    pub max_bit_budget: f64,
    pub reserve_bits: f64,
    pub last_tpm_nv_counter: u64,
    pub cumulative_bits_billed: f64,
    pub head_hash: Digest32,
    pub entries: Vec<HoldoutEntry>,
}

impl HoldoutLedger {
    pub fn new(
        shard_root: Digest32,
        max_bit_budget: f64,
        reserve_bits: f64,
        initial_tpm_counter: u64,
    ) -> Result<Self, HoldoutLedgerError> {
        if !max_bit_budget.is_finite()
            || !reserve_bits.is_finite()
            || max_bit_budget <= 0.0
            || reserve_bits < 0.0
            || reserve_bits >= max_bit_budget
        {
            return Err(HoldoutLedgerError::InvalidParams("budget/reserve"));
        }
        let genesis = hash_domain(b"neo.v1.holdout.genesis", &shard_root);
        Ok(Self {
            shard_root,
            max_bit_budget,
            reserve_bits,
            last_tpm_nv_counter: initial_tpm_counter,
            cumulative_bits_billed: 0.0,
            head_hash: genesis,
            entries: Vec::new(),
        })
    }

    pub fn remaining_usable_bits(&self) -> f64 {
        (self.max_bit_budget - self.reserve_bits - self.cumulative_bits_billed).max(0.0)
    }

    pub fn requires_refresh(&self) -> bool {
        (self.max_bit_budget - self.cumulative_bits_billed) < self.reserve_bits
    }

    /// Bill released verdict bits to the hash-chained ledger with strict monotonic TPM NV counter,
    /// returning the dual-route generalization certificate (`RFC-002` / `03-MATHEMATICAL-FOUNDATIONS` §4.2).
    pub fn bill_and_certify(&mut self, q: HoldoutQuery) -> Result<HoldoutCert, HoldoutLedgerError> {
        if q.tpm_nv_counter <= self.last_tpm_nv_counter {
            return Err(HoldoutLedgerError::TpmRollback {
                last: self.last_tpm_nv_counter,
                got: q.tpm_nv_counter,
            });
        }
        if !q.bits_delta.is_finite()
            || q.bits_delta <= 0.0
            || q.n_samples == 0
            || !q.alpha.is_finite()
            || q.alpha <= 0.0
            || q.alpha >= 1.0
            || !q.mdl_description_bits.is_finite()
            || q.mdl_description_bits < 0.0
        {
            return Err(HoldoutLedgerError::InvalidParams("query_args"));
        }
        let next_billed = self.cumulative_bits_billed + q.bits_delta;
        if self.max_bit_budget - next_billed < self.reserve_bits {
            return Err(HoldoutLedgerError::BudgetExhausted {
                billed: self.cumulative_bits_billed,
                delta: q.bits_delta,
                reserve: self.reserve_bits,
                max: self.max_bit_budget,
            });
        }

        let seq = self.entries.len() as u64 + 1;
        let prev_hash = self.head_hash;
        let entry_hash = Self::hash_entry(
            seq,
            q.epoch_id,
            q.tpm_nv_counter,
            q.bits_delta,
            next_billed,
            &q.candidate_root,
            &prev_hash,
        );

        self.entries.push(HoldoutEntry {
            seq,
            epoch_id: q.epoch_id,
            tpm_nv_counter: q.tpm_nv_counter,
            bits_billed_delta: q.bits_delta,
            cumulative_bits_billed: next_billed,
            candidate_root: q.candidate_root,
            prev_hash,
            entry_hash,
        });
        self.last_tpm_nv_counter = q.tpm_nv_counter;
        self.cumulative_bits_billed = next_billed;
        self.head_hash = entry_hash;

        let denom = 2.0 * (q.n_samples as f64);
        let log_term = (2.0 / q.alpha).ln();
        let info_route_eps = ((next_billed * std::f64::consts::LN_2 + log_term) / denom).sqrt();
        let mdl_route_eps =
            ((q.mdl_description_bits * std::f64::consts::LN_2 + log_term) / denom).sqrt();
        let certified_eps = info_route_eps.min(mdl_route_eps);

        Ok(HoldoutCert {
            info_route_eps,
            mdl_route_eps,
            certified_eps,
            cumulative_bits_billed: next_billed,
            remaining_bits: self.max_bit_budget - next_billed,
            requires_refresh: self.requires_refresh(),
        })
    }

    /// Re-verify entire hash chain and monotonic TPM counter invariant from genesis.
    pub fn verify_chain(&self) -> Result<(), HoldoutLedgerError> {
        let mut expected_prev = hash_domain(b"neo.v1.holdout.genesis", &self.shard_root);
        let mut prev_tpm = 0u64;
        let mut running_bits = 0.0f64;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.prev_hash != expected_prev {
                return Err(HoldoutLedgerError::ChainTampered(idx));
            }
            if idx > 0 && e.tpm_nv_counter <= prev_tpm {
                return Err(HoldoutLedgerError::TpmRollback {
                    last: prev_tpm,
                    got: e.tpm_nv_counter,
                });
            }
            running_bits += e.bits_billed_delta;
            if (running_bits - e.cumulative_bits_billed).abs() > 1e-9 {
                return Err(HoldoutLedgerError::ChainTampered(idx));
            }
            let recomputed = Self::hash_entry(
                e.seq,
                e.epoch_id,
                e.tpm_nv_counter,
                e.bits_billed_delta,
                e.cumulative_bits_billed,
                &e.candidate_root,
                &e.prev_hash,
            );
            if recomputed != e.entry_hash {
                return Err(HoldoutLedgerError::ChainTampered(idx));
            }
            expected_prev = e.entry_hash;
            prev_tpm = e.tpm_nv_counter;
        }
        if expected_prev != self.head_hash {
            return Err(HoldoutLedgerError::ChainTampered(self.entries.len()));
        }
        Ok(())
    }

    fn hash_entry(
        seq: u64,
        epoch_id: u64,
        tpm_nv_counter: u64,
        bits_delta: f64,
        cumulative_bits: f64,
        candidate_root: &Digest32,
        prev_hash: &Digest32,
    ) -> Digest32 {
        let mut buf = Vec::with_capacity(8 * 5 + 64);
        buf.extend_from_slice(&seq.to_le_bytes());
        buf.extend_from_slice(&epoch_id.to_le_bytes());
        buf.extend_from_slice(&tpm_nv_counter.to_le_bytes());
        buf.extend_from_slice(&bits_delta.to_le_bytes());
        buf.extend_from_slice(&cumulative_bits.to_le_bytes());
        buf.extend_from_slice(candidate_root);
        buf.extend_from_slice(prev_hash);
        hash_domain(b"neo.v1.holdout.entry", &buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bills_bits_certifies_dual_route_and_blocks_rollback() {
        let mut ledger = HoldoutLedger::new([0xAB; 32], 10.0, 2.0, 100).unwrap();
        let c1 = ledger
            .bill_and_certify(HoldoutQuery {
                epoch_id: 1,
                tpm_nv_counter: 101,
                candidate_root: [0x01; 32],
                bits_delta: 1.0,
                n_samples: 1000,
                alpha: 0.01,
                mdl_description_bits: 20.0,
            })
            .unwrap();
        assert!(c1.certified_eps <= c1.info_route_eps);
        assert!(c1.certified_eps <= c1.mdl_route_eps);
        assert!(ledger.verify_chain().is_ok());

        // TPM rollback / replay rejected fail-closed
        assert_eq!(
            ledger.bill_and_certify(HoldoutQuery {
                epoch_id: 2,
                tpm_nv_counter: 101,
                candidate_root: [0x02; 32],
                bits_delta: 1.0,
                n_samples: 1000,
                alpha: 0.01,
                mdl_description_bits: 20.0,
            }),
            Err(HoldoutLedgerError::TpmRollback {
                last: 101,
                got: 101
            })
        );
        assert_eq!(
            ledger.bill_and_certify(HoldoutQuery {
                epoch_id: 2,
                tpm_nv_counter: 99,
                candidate_root: [0x02; 32],
                bits_delta: 1.0,
                n_samples: 1000,
                alpha: 0.01,
                mdl_description_bits: 20.0,
            }),
            Err(HoldoutLedgerError::TpmRollback { last: 101, got: 99 })
        );

        // Exhausting into reserve halts fail-closed
        assert!(matches!(
            ledger.bill_and_certify(HoldoutQuery {
                epoch_id: 2,
                tpm_nv_counter: 102,
                candidate_root: [0x02; 32],
                bits_delta: 7.5,
                n_samples: 1000,
                alpha: 0.01,
                mdl_description_bits: 20.0,
            }),
            Err(HoldoutLedgerError::BudgetExhausted { .. })
        ));
    }

    #[test]
    fn chain_tampering_detected() {
        let mut ledger = HoldoutLedger::new([0xCD; 32], 20.0, 2.0, 1).unwrap();
        ledger
            .bill_and_certify(HoldoutQuery {
                epoch_id: 1,
                tpm_nv_counter: 2,
                candidate_root: [0x11; 32],
                bits_delta: 1.0,
                n_samples: 500,
                alpha: 0.05,
                mdl_description_bits: 8.0,
            })
            .unwrap();
        ledger
            .bill_and_certify(HoldoutQuery {
                epoch_id: 2,
                tpm_nv_counter: 3,
                candidate_root: [0x22; 32],
                bits_delta: 1.0,
                n_samples: 500,
                alpha: 0.05,
                mdl_description_bits: 8.0,
            })
            .unwrap();
        assert!(ledger.verify_chain().is_ok());

        ledger.entries[0].bits_billed_delta = 0.01;
        assert_eq!(
            ledger.verify_chain(),
            Err(HoldoutLedgerError::ChainTampered(0))
        );
    }
}
