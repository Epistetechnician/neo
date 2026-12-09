//! Multi-host mesh epoch worker client: reads a trained-delta submission JSON and
//! transmits it to a remote coordinator over real TCP with PQ-authenticated
//! commit-reveal + 102-bit FRI STARK proof. `--rogue` mode sends a forged handshake
//! signature to probe fail-closed rejection.

use neo_custody::pq::{CustodyProvider, PqKeypair};
use neo_mesh::{
    read_frame, submit_worker_over_tcp, submit_worker_over_tls, write_frame, MeshFrame,
};
use neo_protocol::{hash_domain, AssumptionTier, EpochAnchor, EpochMode, PROTOCOL_VERSION};
use serde::Deserialize;
use std::net::TcpStream;
use std::path::PathBuf;

#[derive(Deserialize)]
struct MeshSpec {
    epoch_id: u64,
    basis_rank_k: usize,
    q_row_major: Vec<f64>,
    wiregate_ref_centroid: Vec<f32>,
    leak_bound_b: f64,
    wire_bound_b: f64,
}

#[derive(Deserialize)]
struct Submission {
    worker_seed: u8,
    nonce_byte: u8,
    coordinator_addr: String,
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut spec_path = PathBuf::from("mesh_spec.json");
    let mut sub_path = PathBuf::from("submission.json");
    let mut rogue = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--spec" => {
                spec_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--submission" => {
                sub_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--rogue" => {
                rogue = true;
                i += 1;
            }
            other => return Err(format!("unknown arg {other}").into()),
        }
    }

    let spec: MeshSpec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?)?;
    let sub: Submission = serde_json::from_str(&std::fs::read_to_string(&sub_path)?)?;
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

    use std::net::ToSocketAddrs;
    let host = sub.coordinator_addr.split(':').next().unwrap_or("");
    let host_is_dns = host.parse::<std::net::IpAddr>().is_err();
    let server_name = host.to_string();
    let addr = sub
        .coordinator_addr
        .to_socket_addrs()?
        .next()
        .ok_or("no address resolved for coordinator")?;

    if rogue {
        let mut stream = TcpStream::connect(addr)?;
        let kp = PqKeypair::from_seed([sub.worker_seed; 32]);
        let bad_sig = kp.sign_for_tier(tier, b"wrong-digest")?;
        write_frame(
            &mut stream,
            &MeshFrame::PeerHello {
                epoch_id: anchor.epoch_id,
                assumption_tier: tier,
                identity: kp.public_identity().clone(),
                nonce: [sub.nonce_byte; 32],
                sig: bad_sig,
            },
        )?;
        let reply = read_frame(&mut stream)?;
        let rejected = matches!(
            reply,
            MeshFrame::Ack {
                accepted: false,
                ..
            }
        );
        println!(
            "{}",
            serde_json::json!({"rogue": true, "rejected": rejected})
        );
        return Ok(());
    }

    let kp = PqKeypair::from_seed([sub.worker_seed; 32]);
    let q31_scale = neo_aggregator::admission::AdmissionPolicy::default().q31_scale;
    let (accepted, reason) = if host_is_dns {
        submit_worker_over_tls(
            addr,
            &server_name,
            &anchor,
            q31_scale,
            &kp,
            [sub.nonce_byte; 32],
            sub.delta_values,
            sub.wiregate_vec,
            sub.measured_leak_sq,
            sub.measured_wire_drift,
        )?
    } else {
        submit_worker_over_tcp(
            addr,
            &anchor,
            q31_scale,
            &kp,
            [sub.nonce_byte; 32],
            sub.delta_values,
            sub.wiregate_vec,
            sub.measured_leak_sq,
            sub.measured_wire_drift,
        )?
    };
    println!(
        "{}",
        serde_json::json!({
            "worker_seed": sub.worker_seed,
            "accepted": accepted,
            "reason": reason,
        })
    );
    Ok(())
}
