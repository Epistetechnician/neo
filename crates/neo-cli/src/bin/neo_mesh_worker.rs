//! Multi-host mesh epoch worker client: reads a trained-delta submission JSON and
//! transmits it to a remote coordinator over real TCP with PQ-authenticated
//! commit-reveal + 102-bit FRI STARK proof. `--rogue` mode sends a forged handshake
//! signature to probe fail-closed rejection.

use neo_custody::pq::{CustodyProvider, PqKeypair};
use neo_mesh::factored::FactoredSpec;
use neo_mesh::{
    read_frame, submit_worker_with_multi_layer_over_tcp, submit_worker_with_multi_layer_over_tls,
    write_frame, FullDeltaWitness, LayerDeltaOwned, MeshFrame, MultiLayerWitness,
};
use neo_protocol::{hash_domain, AssumptionTier, EpochAnchor, EpochMode, PROTOCOL_VERSION};
use neo_stark::factored_delta::FactoredDelta;
use serde::{Deserialize, Serialize};
use std::io::Read;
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
    #[serde(default)]
    d_out: usize,
    #[serde(default)]
    d_in: usize,
    #[serde(default)]
    factored_delta: Option<FactoredSpec>,
}

#[derive(Serialize, Deserialize)]
struct OperatorKeyfile {
    secret_seed_hex: String,
}

#[derive(Deserialize)]
struct Submission {
    #[serde(default)]
    worker_seed: Option<u8>,
    nonce_byte: u8,
    coordinator_addr: String,
    #[serde(default)]
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
    #[serde(default)]
    multi_layer_deltas: Option<Vec<LayerDeltaOwned>>,
    #[serde(default)]
    factored_delta_file: Option<PathBuf>,
}

fn read_os_seed32() -> Result<[u8; 32], Box<dyn std::error::Error>> {
    let mut seed = [0u8; 32];
    let mut f = std::fs::File::open("/dev/urandom")?;
    f.read_exact(&mut seed)?;
    Ok(seed)
}

fn load_keypair(
    keyfile: Option<&PathBuf>,
    worker_seed: Option<u8>,
) -> Result<PqKeypair, Box<dyn std::error::Error>> {
    if let Some(path) = keyfile {
        let kf: OperatorKeyfile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let raw = hex::decode(kf.secret_seed_hex.trim())?;
        let seed: [u8; 32] = raw
            .try_into()
            .map_err(|_| "secret_seed_hex must decode to exactly 32 bytes")?;
        return Ok(PqKeypair::from_seed(seed));
    }
    let s = worker_seed.ok_or("either --keyfile or submission.worker_seed is required")?;
    Ok(PqKeypair::from_seed([s; 32]))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut spec_path = PathBuf::from("mesh_spec.json");
    let mut sub_path = PathBuf::from("submission.json");
    let mut keyfile_path: Option<PathBuf> = None;
    let mut keygen_secret_out: Option<PathBuf> = None;
    let mut keygen_pub_out: Option<PathBuf> = None;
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
            "--keyfile" => {
                keyfile_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--keygen" => {
                keygen_secret_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pubkey-out" => {
                keygen_pub_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rogue" => {
                rogue = true;
                i += 1;
            }
            other => return Err(format!("unknown arg {other}").into()),
        }
    }

    if let Some(secret_out) = keygen_secret_out {
        let pub_out = keygen_pub_out
            .ok_or("--keygen requires --pubkey-out <path> for the public identity")?;
        let seed = read_os_seed32()?;
        let kp = PqKeypair::from_seed(seed);
        let kf = OperatorKeyfile {
            secret_seed_hex: hex::encode(seed),
        };
        std::fs::write(&secret_out, serde_json::to_string_pretty(&kf)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&secret_out, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::write(
            &pub_out,
            serde_json::to_string_pretty(kp.public_identity())?,
        )?;
        println!(
            "{}",
            serde_json::json!({
                "keygen": true,
                "signer_id": hex::encode(kp.signer_id()),
                "secret_keyfile": secret_out,
                "pubkey_file": pub_out,
            })
        );
        return Ok(());
    }

    let spec: MeshSpec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?)?;
    let mut sub: Submission = serde_json::from_str(&std::fs::read_to_string(&sub_path)?)?;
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
        let kp = load_keypair(keyfile_path.as_ref(), sub.worker_seed)?;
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

    let factors = match (&spec.factored_delta, &sub.factored_delta_file) {
        (Some(policy), Some(path)) => {
            if !sub.delta_values.is_empty() || sub.multi_layer_deltas.is_some() {
                return Err(
                    "factored_delta_file replaces delta_values and multi_layer_deltas".into(),
                );
            }
            let bytes = std::fs::read(path)?;
            sub.delta_values = FactoredDelta::from_bytes(&bytes)?.corner(
                policy.compact_layer,
                spec.d_out,
                spec.d_in,
            )?;
            Some(bytes)
        }
        (None, None) => None,
        (Some(_), None) => return Err("spec requires factored_delta_file".into()),
        (None, Some(_)) => return Err("spec has no factored_delta policy".into()),
    };
    let kp = load_keypair(keyfile_path.as_ref(), sub.worker_seed)?;
    let q31_scale = neo_aggregator::admission::AdmissionPolicy::default().q31_scale;
    let ml_witness = sub
        .multi_layer_deltas
        .map(|layers| MultiLayerWitness { layers });
    let ml_layers = ml_witness.as_ref().map(|w| w.layers.len()).unwrap_or(0);
    let witness = match (&factors, &ml_witness) {
        (Some(bytes), _) => Some(FullDeltaWitness::Factored(bytes)),
        (None, Some(ml)) => Some(FullDeltaWitness::Bound(ml)),
        (None, None) => None,
    };
    let (accepted, reason) = if host_is_dns {
        submit_worker_with_multi_layer_over_tls(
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
            witness,
        )?
    } else {
        submit_worker_with_multi_layer_over_tcp(
            addr,
            &anchor,
            q31_scale,
            &kp,
            [sub.nonce_byte; 32],
            sub.delta_values,
            sub.wiregate_vec,
            sub.measured_leak_sq,
            sub.measured_wire_drift,
            witness,
        )?
    };
    println!(
        "{}",
        serde_json::json!({
            "worker_seed": sub.worker_seed,
            "signer_id": hex::encode(kp.signer_id()),
            "accepted": accepted,
            "reason": reason,
            "multi_layer_freivalds_layers": ml_layers,
        })
    );
    Ok(())
}
