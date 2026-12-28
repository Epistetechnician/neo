//! Multi-host mesh epoch coordinator: binds a TCP listener, accepts PQ-authenticated
//! worker submissions over the network, runs 7-stage admission + FRI STARK verification
//! + ClippedGossip aggregation, and writes a JSON aggregation receipt.

use neo_aggregator::admission::{AdmissionPolicy, WorkerRegistration};
use neo_aggregator::consensus::ProtectedBasisMatrix;
use neo_custody::pq::{PqKeypair, PqPublicIdentity};
use neo_mesh::factored::FactoredSpec;
use neo_mesh::{FullDeltaMode, MeshEpochCoordinator};
use neo_protocol::{hash_domain, AssumptionTier, EpochAnchor, EpochMode, PROTOCOL_VERSION};
use neo_stark::bound_delta::{BoundDeltaPolicy, BoundLayerPolicy, LayerShape};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct MultiLayerSpec {
    q_per_layer_i32: Vec<Vec<i32>>,
    #[serde(default)]
    layer_shapes: Option<Vec<LayerShape>>,
    max_layer_leak_sq: u32,
    max_row_leak_sq: u64,
}

#[derive(Deserialize)]
struct MeshSpec {
    epoch_id: u64,
    d_out: usize,
    d_in: usize,
    basis_rank_k: usize,
    q_row_major: Vec<f64>,
    wiregate_ref_centroid: Vec<f32>,
    leak_bound_b: f64,
    wire_bound_b: f64,
    #[serde(default)]
    worker_seeds: Vec<u8>,
    #[serde(default)]
    worker_pubkeys: Vec<PqPublicIdentity>,
    #[serde(default)]
    multi_layer_freivalds: Option<MultiLayerSpec>,
    #[serde(default)]
    factored_delta: Option<FactoredSpec>,
}

fn full_delta_mode(spec: &MeshSpec, legacy: bool, dir: &Path) -> Result<FullDeltaMode, String> {
    if let Some(factored) = &spec.factored_delta {
        if legacy || spec.multi_layer_freivalds.is_some() {
            return Err("factored_delta conflicts with the other full-delta settings".into());
        }
        return factored
            .load(dir, spec.d_out, spec.d_in)
            .map(FullDeltaMode::RequireFactored);
    }
    let ml = match (&spec.multi_layer_freivalds, legacy) {
        (Some(ml), false) => ml,
        (None, true) => return Ok(FullDeltaMode::LegacyCompactOnly),
        (Some(_), true) => {
            return Err("--legacy-compact-only conflicts with multi_layer_freivalds".into())
        }
        (None, false) => {
            return Err(
                "spec has no factored_delta or multi_layer_freivalds policy; pass --legacy-compact-only to run without full-delta proofs"
                    .into(),
            )
        }
    };
    let shapes = ml.layer_shapes.clone().unwrap_or_else(|| {
        vec![
            LayerShape {
                d_out: spec.d_out,
                d_in: spec.d_in,
                basis_rank_k: spec.basis_rank_k,
            };
            ml.q_per_layer_i32.len()
        ]
    });
    if shapes.is_empty() || shapes.len() != ml.q_per_layer_i32.len() {
        return Err("layer_shapes and q_per_layer_i32 must cover the same layers".into());
    }
    let layers = shapes
        .into_iter()
        .zip(&ml.q_per_layer_i32)
        .map(|(shape, q)| BoundLayerPolicy {
            shape,
            q_row_major: q.clone(),
        })
        .collect();
    Ok(FullDeltaMode::RequireBound(BoundDeltaPolicy {
        layers,
        max_layer_leak_sq: u64::from(ml.max_layer_leak_sq),
        max_row_leak_sq: ml.max_row_leak_sq,
    }))
}

fn hex32(d: &[u8; 32]) -> String {
    hex::encode(d)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut spec_path = PathBuf::from("mesh_spec.json");
    let mut bind = "0.0.0.0:9401".to_string();
    let mut out = PathBuf::from("mesh_receipt.json");
    let mut expected_peers: Option<usize> = None;
    let mut legacy_compact_only = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--spec" => {
                spec_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--bind" => {
                bind = args[i + 1].clone();
                i += 2;
            }
            "--out" => {
                out = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--legacy-compact-only" => {
                legacy_compact_only = true;
                i += 1;
            }
            "--expected-peers" => {
                expected_peers = Some(args[i + 1].parse()?);
                i += 2;
            }
            other => return Err(format!("unknown arg {other}").into()),
        }
    }

    let spec: MeshSpec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?)?;
    let spec_dir = spec_path.parent().unwrap_or(Path::new(""));
    let mode = full_delta_mode(&spec, legacy_compact_only, spec_dir)?;
    let updates_dir = out.with_extension("updates");
    if spec.factored_delta.is_some() && updates_dir.exists() {
        return Err(format!("{} already exists", updates_dir.display()).into());
    }
    let tier = AssumptionTier::T1LatticePq;
    let q_bytes: Vec<u8> = spec
        .q_row_major
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let anchor = EpochAnchor {
        protocol_version: PROTOCOL_VERSION,
        epoch_id: spec.epoch_id,
        assumption_tier: tier,
        mode: EpochMode::Normal,
        base_weights_root: hash_domain(b"neo.mesh.base", &spec.epoch_id.to_le_bytes()),
        protected_basis_root: match &spec.factored_delta {
            Some(f) => f.basis_root(&q_bytes),
            None => hash_domain(b"neo.mesh.basis", &q_bytes),
        },
        basis_rank_k: spec.basis_rank_k as u32,
        wiregate_procrustes_root: hash_domain(b"neo.mesh.proc", &spec.epoch_id.to_le_bytes()),
        wiregate_ref_centroid: spec.wiregate_ref_centroid.clone(),
        leak_bound_b: spec.leak_bound_b,
        wire_bound_b: spec.wire_bound_b,
        challenge_seed: hash_domain(b"neo.mesh.chal", &spec.epoch_id.to_le_bytes()),
        min_quorum_weight: 1,
        max_epoch_window_secs: 600,
        quorum_signatures: vec![],
    };

    let mut regs: Vec<WorkerRegistration> = spec
        .worker_pubkeys
        .iter()
        .cloned()
        .map(|identity| WorkerRegistration {
            identity,
            trust_weight: 1.0,
        })
        .collect();
    regs.extend(spec.worker_seeds.iter().map(|s| {
        let kp = PqKeypair::from_seed([*s; 32]);
        WorkerRegistration {
            identity: kp.public_identity().clone(),
            trust_weight: 1.0,
        }
    }));

    let dim = spec.d_out * spec.d_in;
    let basis = ProtectedBasisMatrix {
        d_out: spec.d_out,
        d_in: spec.d_in,
        rank_k: spec.basis_rank_k,
        q_row_major: spec.q_row_major.clone(),
    };

    let peers = expected_peers.unwrap_or(regs.len());
    let ml_layers = match &mode {
        FullDeltaMode::RequireBound(policy) => policy.layers.len(),
        FullDeltaMode::RequireFactored(_) | FullDeltaMode::LegacyCompactOnly => 0,
    };
    let coord =
        MeshEpochCoordinator::bind(&bind, anchor.clone(), AdmissionPolicy::default(), regs)?
            .with_full_delta_mode(mode);
    let local = coord.local_addr()?;
    eprintln!(
        "coordinator listening on {local} epoch={} expecting {peers} peers (multi_layer_freivalds_layers={ml_layers})",
        spec.epoch_id
    );

    let outcome = coord.serve_epoch(peers, dim, Some(&basis))?;
    let (receipt, admitted, rejected) = (outcome.receipt, outcome.admitted, outcome.rejected);
    let full_deltas: Vec<_> = outcome
        .full_deltas
        .iter()
        .map(|(worker, full)| {
            serde_json::json!({
                "worker_id": hex32(worker),
                "num_layers": full.num_layers,
                "commitment": hex32(&full.commitment),
            })
        })
        .collect();

    let mut archive_dir = None;
    if let Some(merge) = &outcome.full_merge {
        let dir = &updates_dir;
        std::fs::create_dir(dir)
            .map_err(|e| format!("cannot create archive {}: {e}", dir.display()))?;
        for u in &outcome.archive {
            let stem = hex32(&u.envelope.worker_id);
            std::fs::write(dir.join(format!("{stem}.factors")), &u.factors)?;
            std::fs::write(
                dir.join(format!("{stem}.envelope.json")),
                serde_json::to_vec(&u.envelope)?,
            )?;
        }
        eprintln!(
            "archived {} updates in {} (merged sum {})",
            outcome.archive.len(),
            dir.display(),
            hex32(&merge.sum_digest)
        );
        archive_dir = dir.file_name().map(|n| n.to_string_lossy().into_owned());
    }
    let full_merge = outcome.full_merge.as_ref().map(|m| {
        serde_json::json!({
            "policy_digest": spec.factored_delta.as_ref().map(|f| hex32(&f.digest())),
            "sum_digest": hex32(&m.sum_digest),
            "divisor": m.divisor,
            "max_layer_leak_sq": m.layer_leak_sq.iter().copied().fold(0.0, f64::max),
            "archive_dir": archive_dir,
        })
    });

    let out_json = serde_json::json!({
        "epoch_id": receipt.epoch_id,
        "admitted_count": receipt.admitted_count,
        "admitted_tcp_count": admitted,
        "rejected_tcp_count": rejected,
        "multi_layer_freivalds_layers": ml_layers,
        "delta_soundness": outcome.delta_soundness,
        "admitted_full_deltas": full_deltas,
        "full_merge": full_merge,
        "clip_radius_rho": receipt.clip_radius_rho,
        "clipped_worker_ids": receipt.clipped_worker_ids.iter().map(hex32).collect::<Vec<_>>(),
        "candidate_weights_root": hex32(&receipt.candidate_weights_root),
        "post_merge_orth_leak_sq": receipt.post_merge_orth_leak_sq,
        "requires_consolidation": receipt.requires_consolidation,
        "consensus_delta_norm": receipt.raw_consensus_delta.iter().map(|v| v * v).sum::<f64>().sqrt(),
        "outer_step_delta_norm": receipt.outer_step_delta.iter().map(|v| v * v).sum::<f64>().sqrt(),
        "raw_consensus_delta": receipt.raw_consensus_delta,
        "coordinator_bind": bind,
        "assumption_tier": format!("{tier:?}"),
    });
    std::fs::write(&out, serde_json::to_string_pretty(&out_json)?)?;
    println!(
        "MESH_EPOCH_COMPLETE epoch={} admitted={} rejected={} leak={:.3e}",
        receipt.epoch_id, admitted, rejected, receipt.post_merge_orth_leak_sq
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(ml: &str) -> MeshSpec {
        let raw = format!(
            r#"{{"epoch_id":1,"d_out":4,"d_in":2,"basis_rank_k":1,"q_row_major":[1,0],
            "wiregate_ref_centroid":[],"leak_bound_b":0,"wire_bound_b":0{ml}}}"#
        );
        serde_json::from_str(&raw).unwrap()
    }

    #[test]
    fn full_delta_policy_is_required_unless_legacy_is_requested() {
        assert!(full_delta_mode(&spec(""), false, Path::new("")).is_err());
        assert!(matches!(
            full_delta_mode(&spec(""), true, Path::new("")),
            Ok(FullDeltaMode::LegacyCompactOnly)
        ));
        let ml = r#","multi_layer_freivalds":{"q_per_layer_i32":[[1,0],[1,0]],
            "max_layer_leak_sq":0,"max_wire_sq":1,"max_row_leak_sq":0}"#;
        assert!(full_delta_mode(&spec(ml), true, Path::new("")).is_err());
        let Ok(FullDeltaMode::RequireBound(p)) = full_delta_mode(&spec(ml), false, Path::new(""))
        else {
            panic!("expected bound policy");
        };
        assert_eq!(p.layers.len(), 2);
        assert_eq!(p.layers[1].shape.d_out, 4);
    }
}
