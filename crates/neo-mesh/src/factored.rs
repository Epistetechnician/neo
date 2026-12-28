#![forbid(unsafe_code)]

use base64ct::{Base64, Encoding};
use neo_custody::{CustodyProvider, PqKeypair, PqPublicIdentity};
use neo_protocol::{
    envelope_signing_digest, hash_domain, AssumptionTier, Digest32, FullDeltaDeclaration,
    NeoDeltaEnvelope,
};
use neo_stark::bound_delta::LayerShape;
use neo_stark::factored_delta::{
    commit_factored_bytes, FactoredDelta, FactoredLayerPolicy, FactoredPolicy, FullMerge,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaseModelSpec {
    pub root_hex: String,
    pub tensor_names: Vec<String>,
    pub max_final_leak_sq: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FactoredSpec {
    pub layer_shapes: Vec<LayerShape>,
    pub q_file: String,
    pub q_blake3_hex: String,
    pub scale_log2: u32,
    pub q_scale_log2: u32,
    pub max_rank: usize,
    pub max_layer_leak_sq: f64,
    pub max_layer_norm_sq: f64,
    pub compact_layer: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<BaseModelSpec>,
}

#[derive(Clone, Debug)]
pub struct FactoredMode {
    pub policy: FactoredPolicy,
    pub compact_layer: usize,
    pub compact_rows: usize,
    pub compact_cols: usize,
}

#[derive(Clone, Debug)]
pub struct ArchivedUpdate {
    pub envelope: NeoDeltaEnvelope,
    pub factors: Vec<u8>,
}

impl FactoredSpec {
    pub fn digest(&self) -> Digest32 {
        let mut buf = Vec::with_capacity(128 + self.layer_shapes.len() * 24);
        buf.extend_from_slice(&(self.layer_shapes.len() as u64).to_le_bytes());
        for s in &self.layer_shapes {
            for v in [s.d_out, s.d_in, s.basis_rank_k] {
                buf.extend_from_slice(&(v as u64).to_le_bytes());
            }
        }
        buf.extend_from_slice(&(self.q_blake3_hex.len() as u64).to_le_bytes());
        buf.extend_from_slice(self.q_blake3_hex.as_bytes());
        for v in [self.scale_log2, self.q_scale_log2] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.max_rank, self.compact_layer] {
            buf.extend_from_slice(&(v as u64).to_le_bytes());
        }
        for v in [self.max_layer_leak_sq, self.max_layer_norm_sq] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let Some(base) = &self.base_model else {
            return hash_domain(b"neo.v4.factored_policy", &buf);
        };
        buf.extend_from_slice(&(base.tensor_names.len() as u64).to_le_bytes());
        for text in std::iter::once(&base.root_hex).chain(&base.tensor_names) {
            buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
            buf.extend_from_slice(text.as_bytes());
        }
        buf.extend_from_slice(&base.max_final_leak_sq.to_bits().to_le_bytes());
        hash_domain(b"neo.v6.factored_policy", &buf)
    }

    pub fn basis_root(&self, compact_basis_bytes: &[u8]) -> Digest32 {
        let mut buf = self.digest().to_vec();
        buf.extend_from_slice(compact_basis_bytes);
        hash_domain(b"neo.v4.protected_basis", &buf)
    }

    pub fn load(&self, dir: &Path, rows: usize, cols: usize) -> Result<FactoredMode, String> {
        let raw = std::fs::read(dir.join(&self.q_file))
            .map_err(|e| format!("cannot read basis file {}: {e}", self.q_file))?;
        self.with_basis(&raw, rows, cols)
    }

    pub fn with_basis(&self, raw: &[u8], rows: usize, cols: usize) -> Result<FactoredMode, String> {
        if blake3_hex(raw) != self.q_blake3_hex {
            return Err("basis file does not match q_blake3_hex".into());
        }
        let mut rest = raw;
        let mut layers = Vec::with_capacity(self.layer_shapes.len());
        for &shape in &self.layer_shapes {
            let len = shape
                .d_in
                .checked_mul(shape.basis_rank_k)
                .and_then(|n| n.checked_mul(4))
                .filter(|&n| n <= rest.len())
                .ok_or("basis file is too short for layer_shapes")?;
            let (head, tail) = rest.split_at(len);
            rest = tail;
            layers.push(FactoredLayerPolicy {
                shape,
                q_row_major: head
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            });
        }
        if !rest.is_empty() {
            return Err("basis file is longer than layer_shapes".into());
        }
        let policy = FactoredPolicy {
            layers,
            scale_log2: self.scale_log2,
            q_scale_log2: self.q_scale_log2,
            max_rank: self.max_rank,
            max_layer_leak_sq: self.max_layer_leak_sq,
            max_layer_norm_sq: self.max_layer_norm_sq,
        };
        policy.validate().map_err(|e| e.to_string())?;
        let fits = policy.layers.get(self.compact_layer).is_some_and(|l| {
            (1..=l.shape.d_out).contains(&rows) && (1..=l.shape.d_in).contains(&cols)
        });
        if !fits {
            return Err("compact slice does not fit compact_layer".into());
        }
        Ok(FactoredMode {
            policy,
            compact_layer: self.compact_layer,
            compact_rows: rows,
            compact_cols: cols,
        })
    }
}

pub fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

pub(crate) fn encode_factors(bytes: &[u8]) -> String {
    Base64::encode_string(bytes)
}

pub(crate) fn decode_factors(text: &str) -> Result<Vec<u8>, String> {
    Base64::decode_vec(text).map_err(|_| "factored delta is not valid base64".into())
}

pub fn declare_factors(bytes: &[u8]) -> Result<FullDeltaDeclaration, String> {
    let delta = FactoredDelta::from_bytes(bytes).map_err(|e| e.to_string())?;
    Ok(FullDeltaDeclaration {
        num_layers: delta.layers.len() as u32,
        commitment: commit_factored_bytes(bytes),
    })
}

impl FactoredMode {
    pub fn compact(&self, delta: &FactoredDelta) -> Result<Vec<f64>, String> {
        delta
            .corner(self.compact_layer, self.compact_rows, self.compact_cols)
            .map_err(|e| e.to_string())
    }

    pub fn check(
        &self,
        declared: Option<&FullDeltaDeclaration>,
        bytes: &[u8],
    ) -> Result<Vec<f64>, String> {
        self.compact(&self.check_commitment(declared, bytes)?)
    }

    fn check_commitment(
        &self,
        declared: Option<&FullDeltaDeclaration>,
        bytes: &[u8],
    ) -> Result<FactoredDelta, String> {
        let declared = declared.ok_or("missing mandatory full-delta declaration")?;
        if commit_factored_bytes(bytes) != declared.commitment {
            return Err("factored delta does not match its commitment".into());
        }
        let delta = FactoredDelta::from_bytes(bytes).map_err(|e| e.to_string())?;
        if declared.num_layers as usize != delta.layers.len() {
            return Err("declared layer count differs from the factored delta".into());
        }
        self.policy.verify(&delta).map_err(|e| e.to_string())?;
        Ok(delta)
    }

    pub fn merge(&self, updates: &[ArchivedUpdate]) -> Result<FullMerge, String> {
        let deltas = updates
            .iter()
            .map(|u| FactoredDelta::from_bytes(&u.factors).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&FactoredDelta> = deltas.iter().collect();
        self.policy.merge(&refs).map_err(|e| e.to_string())
    }

    pub fn verify_archive(
        &self,
        epoch_id: u64,
        tier: AssumptionTier,
        registered: &[PqPublicIdentity],
        updates: &[ArchivedUpdate],
    ) -> Result<FullMerge, String> {
        let mut seen = Vec::with_capacity(updates.len());
        for u in updates {
            let env = &u.envelope;
            let who = &env.worker_id;
            if env.epoch_id != epoch_id {
                return Err("archived update belongs to another epoch".into());
            }
            if seen.contains(who) {
                return Err("archive contains a worker twice".into());
            }
            seen.push(*who);
            let identity = registered
                .iter()
                .find(|id| &id.signer_id == who)
                .ok_or("archived update is from an unregistered worker")?;
            let digest = envelope_signing_digest(env).map_err(|e| e.to_string())?;
            PqKeypair::verify_for_tier(tier, identity, &digest, &env.pq_sig)
                .map_err(|_| "archived envelope signature is invalid")?;
            let delta = self.check_commitment(env.full_delta.as_ref(), &u.factors)?;
            let blob: Vec<u8> = self
                .compact(&delta)?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            if hash_domain(b"neo.v1.delta_blob", &blob) != env.delta_blob_root {
                return Err("compact values do not match the committed full delta".into());
            }
        }
        self.merge(updates)
    }
}
