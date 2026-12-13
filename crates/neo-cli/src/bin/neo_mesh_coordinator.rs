//! Multi-host mesh epoch coordinator: binds a TCP listener, accepts PQ-authenticated
//! worker submissions over the network, runs 7-stage admission + FRI STARK verification
//! + ClippedGossip aggregation, and writes a JSON aggregation receipt.

use neo_aggregator::admission::{AdmissionPolicy, WorkerRegistration};
use neo_aggregator::consensus::ProtectedBasisMatrix;
use neo_custody::pq::{PqKeypair, PqPublicIdentity};
use neo_mesh::{MeshEpochCoordinator, MultiLayerFreivaldsConfig};
use neo_protocol::{hash_domain, AssumptionTier, EpochAnchor, EpochMode, PROTOCOL_VERSION};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct MultiLayerSpec {
    q_per_layer_i32: Vec<Vec<i32>>,
    max_layer_leak_sq: u32,
    max_wire_sq: u32,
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
            "--expected-peers" => {
                expected_peers = Some(args[i + 1].parse()?);
                i += 2;
            }
            other => return Err(format!("unknown arg {other}").into()),
        }
    }

    let spec: MeshSpec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?)?;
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
        protected_basis_root: hash_domain(b"neo.mesh.basis", &q_bytes),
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
    let ml_layers = spec
        .multi_layer_freivalds
        .as_ref()
        .map(|m| m.q_per_layer_i32.len())
        .unwrap_or(0);
    let mut coord =
        MeshEpochCoordinator::bind(&bind, anchor.clone(), AdmissionPolicy::default(), regs)?;
    if let Some(ml) = spec.multi_layer_freivalds {
        coord = coord.with_multi_layer_freivalds(MultiLayerFreivaldsConfig {
            q_per_layer: ml.q_per_layer_i32,
            max_layer_leak_sq: ml.max_layer_leak_sq,
            max_wire_sq: ml.max_wire_sq,
            max_row_leak_sq: ml.max_row_leak_sq,
        });
    }
    let local = coord.local_addr()?;
    eprintln!(
        "coordinator listening on {local} epoch={} expecting {peers} peers (multi_layer_freivalds_layers={ml_layers})",
        spec.epoch_id
    );

    let (receipt, admitted, rejected) = coord.serve_epoch(peers, dim, Some(&basis))?;

    let out_json = serde_json::json!({
        "epoch_id": receipt.epoch_id,
        "admitted_count": receipt.admitted_count,
        "admitted_tcp_count": admitted,
        "rejected_tcp_count": rejected,
        "multi_layer_freivalds_layers": ml_layers,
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
