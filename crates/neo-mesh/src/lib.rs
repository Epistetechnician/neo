#![forbid(unsafe_code)]
//! `neo-mesh`: Authenticated post-quantum P2P transport over TCP for multi-process / multi-host
//! Neo consensus-training epochs.
//!
//! Wire protocol (length-prefixed frames, max 16 MiB, fail-closed):
//! 1. `PeerHello`: peer presents `PqPublicIdentity`, `AssumptionTier` (`>= T1`), epoch ID, and a
//!    PQ signature over `blake3("neo.mesh.hello.v1" || epoch_id || tier || nonce || signer_id)`.
//! 2. `Commit`: peer transmits a PQ-signed `DeltaCommitFrame`.
//! 3. `Reveal`: peer transmits `NeoDeltaEnvelope` (carrying a genuine 102-bit `NeoStarkProof` +
//!    PQ signature) and raw delta vector; coordinator runs the full 7-stage admission pipeline
//!    (`EpochAdmissions::admit` with `StarkUpdateProofEngine`) and replies with `Ack`.

use neo_aggregator::{
    AdmissionPolicy, AdmittedDelta, AggregationReceipt, AggregatorState, ClippedGossipConfig,
    EpochAdmissions, ProtectedBasisMatrix, SubmissionBundle, WorkerRegistration,
};
use neo_custody::{
    CustodyProvider, NullSpaceProofWitness, PqKeypair, PqPublicIdentity, UpdateProofEngine,
};
use neo_protocol::{
    commit_frame_signing_digest, compute_commit_hash, envelope_signing_digest, hash_domain,
    quantize_bound_q31, quantize_wiregate_q31, AssumptionTier, DeltaCodec, DeltaCommitFrame,
    Digest32, EpochAnchor, NeoDeltaEnvelope, PqSignature, ZkNullSpacePublicInputs,
};
use neo_stark::freivalds::{
    prove_multi_layer_nullspace_stark, verify_multi_layer_nullspace_stark, LayerDeltaRef,
    MultiLayerFreivaldsProof,
};
use neo_stark::StarkUpdateProofEngine;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(60);

/// Coordinator-side policy for mandatory live multi-layer (e.g. 36-layer Qwen3-8B)
/// Freivalds + 102-bit FRI STARK verification on every admitted `Reveal` frame.
#[derive(Clone, Debug)]
pub struct MultiLayerFreivaldsConfig {
    /// Quantized protected basis `Q_l` (`d_in * basis_rank_k`, row-major `i32`) for each layer.
    pub q_per_layer: Vec<Vec<i32>>,
    pub max_layer_leak_sq: u32,
    pub max_wire_sq: u32,
    pub max_row_leak_sq: u64,
}

/// Owned per-layer quantized delta + basis slice used by a mesh worker to generate a live
/// `MultiLayerFreivaldsProof` covering all adapted layers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerDeltaOwned {
    pub d_out: usize,
    pub d_in: usize,
    pub basis_rank_k: usize,
    pub delta_row_major: Vec<i32>,
    pub q_row_major: Vec<i32>,
}

/// Worker-side witness inputs for live multi-layer Freivalds proving.
#[derive(Clone, Debug)]
pub struct MultiLayerWitness {
    pub layers: Vec<LayerDeltaOwned>,
    pub wire_vals: Vec<i32>,
    pub max_layer_leak_sq: u32,
    pub max_wire_sq: u32,
    pub max_row_leak_sq: u64,
}

/// Domain-separated public binding digest tying a `MultiLayerFreivaldsProof` to a specific
/// `(epoch_id, worker_id, delta_blob_root, protected_basis_root)` tuple so proofs cannot be
/// replayed across epochs, workers, or payloads.
pub fn multi_layer_mesh_public_digest(
    epoch_id: u64,
    worker_id: &Digest32,
    delta_blob_root: &Digest32,
    protected_basis_root: &Digest32,
) -> Digest32 {
    let mut buf = Vec::with_capacity(8 + 32 * 3);
    buf.extend_from_slice(&epoch_id.to_le_bytes());
    buf.extend_from_slice(worker_id);
    buf.extend_from_slice(delta_blob_root);
    buf.extend_from_slice(protected_basis_root);
    hash_domain(b"neo.mesh.multi_layer_freivalds.v1", &buf)
}

#[derive(Debug, Error)]
pub enum MeshError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Codec(String),
    #[error("frame size {0} exceeds cap {MAX_FRAME_BYTES}")]
    FrameTooLarge(usize),
    #[error("authentication failed: {0}")]
    AuthFailed(String),
    #[error("protocol error: {0}")]
    Protocol(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MeshFrame {
    PeerHello {
        epoch_id: u64,
        assumption_tier: AssumptionTier,
        identity: PqPublicIdentity,
        nonce: Digest32,
        sig: PqSignature,
    },
    Commit(DeltaCommitFrame),
    Reveal {
        envelope: NeoDeltaEnvelope,
        delta_values: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        multi_layer_proof: Option<Box<MultiLayerFreivaldsProof>>,
    },
    Ack {
        accepted: bool,
        reason: Option<String>,
    },
}

pub fn hello_signing_digest(
    epoch_id: u64,
    tier: AssumptionTier,
    nonce: &Digest32,
    signer_id: &Digest32,
) -> Digest32 {
    let mut buf = Vec::with_capacity(8 + 1 + 32 + 32);
    buf.extend_from_slice(&epoch_id.to_le_bytes());
    buf.push(tier as u8);
    buf.extend_from_slice(nonce);
    buf.extend_from_slice(signer_id);
    hash_domain(b"neo.mesh.hello.v1", &buf)
}

pub fn write_frame<W: Write>(stream: &mut W, frame: &MeshFrame) -> Result<(), MeshError> {
    let bytes = serde_json::to_vec(frame).map_err(|e| MeshError::Codec(e.to_string()))?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(MeshError::FrameTooLarge(bytes.len()));
    }
    let len = (bytes.len() as u32).to_le_bytes();
    stream.write_all(&len)?;
    stream.write_all(&bytes)?;
    stream.flush()?;
    Ok(())
}

pub fn read_frame<R: Read>(stream: &mut R) -> Result<MeshFrame, MeshError> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(MeshError::FrameTooLarge(len));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    serde_json::from_slice(&payload).map_err(|e| MeshError::Codec(e.to_string()))
}

struct SharedCoordinatorState {
    admissions: EpochAdmissions,
    admitted: Vec<AdmittedDelta>,
    rejected: Vec<(Digest32, String)>,
}

/// Multi-peer TCP coordinator accepting PQ-authenticated worker connections, enforcing the
/// 7-stage admission pipeline with 102-bit FRI STARK verification (and optional live
/// multi-layer Freivalds STARK verification across all adapted layers), and aggregating the epoch.
pub struct MeshEpochCoordinator {
    listener: TcpListener,
    anchor: EpochAnchor,
    state: Arc<Mutex<SharedCoordinatorState>>,
    multi_layer_cfg: Option<Arc<MultiLayerFreivaldsConfig>>,
}

impl MeshEpochCoordinator {
    pub fn bind(
        bind_addr: &str,
        anchor: EpochAnchor,
        policy: AdmissionPolicy,
        registered_workers: Vec<WorkerRegistration>,
    ) -> Result<Self, MeshError> {
        let listener = TcpListener::bind(bind_addr)?;
        let mut admissions = EpochAdmissions::new(anchor.clone(), policy);
        for reg in registered_workers {
            admissions.register_worker(reg);
        }
        Ok(Self {
            listener,
            anchor,
            state: Arc::new(Mutex::new(SharedCoordinatorState {
                admissions,
                admitted: Vec::new(),
                rejected: Vec::new(),
            })),
            multi_layer_cfg: None,
        })
    }

    /// Require every worker `Reveal` frame to carry a valid `MultiLayerFreivaldsProof`
    /// covering all configured layers (e.g., all 36 `mlp.down_proj` layers of Qwen3-8B).
    pub fn with_multi_layer_freivalds(mut self, cfg: MultiLayerFreivaldsConfig) -> Self {
        self.multi_layer_cfg = Some(Arc::new(cfg));
        self
    }

    pub fn local_addr(&self) -> Result<SocketAddr, MeshError> {
        Ok(self.listener.local_addr()?)
    }

    /// Accept `expected_peers` concurrent TCP connections, authenticate and admit/reject each,
    /// then aggregate admitted deltas with `ClippedGossip` + `GT-PD-L` + post-merge QR projection.
    pub fn serve_epoch(
        self,
        expected_peers: usize,
        dim: usize,
        basis: Option<&ProtectedBasisMatrix>,
    ) -> Result<(AggregationReceipt, usize, usize), MeshError> {
        let mut handles = Vec::with_capacity(expected_peers);
        for _ in 0..expected_peers {
            let (stream, _peer) = self.listener.accept()?;
            let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
            let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
            let state = Arc::clone(&self.state);
            let anchor = self.anchor.clone();
            let ml_cfg = self.multi_layer_cfg.clone();
            handles.push(std::thread::spawn(move || {
                handle_peer(stream, &anchor, &state, ml_cfg.as_deref())
            }));
        }
        for h in handles {
            let _ = h.join();
        }
        let guard = self
            .state
            .lock()
            .map_err(|_| MeshError::Protocol("state lock poisoned".into()))?;
        let admitted_count = guard.admitted.len();
        let rejected_count = guard.rejected.len();
        let mut agg = AggregatorState::new(dim);
        let receipt = agg
            .aggregate_epoch(
                self.anchor.epoch_id,
                &guard.admitted,
                basis,
                &ClippedGossipConfig::default(),
            )
            .map_err(|e| MeshError::Protocol(e.to_string()))?;
        Ok((receipt, admitted_count, rejected_count))
    }
}

fn handle_peer(
    mut stream: TcpStream,
    anchor: &EpochAnchor,
    state: &Arc<Mutex<SharedCoordinatorState>>,
    multi_layer_cfg: Option<&MultiLayerFreivaldsConfig>,
) -> Result<(), MeshError> {
    // 1. Authenticated PQ Handshake
    let hello = read_frame(&mut stream)?;
    let peer_id = match hello {
        MeshFrame::PeerHello {
            epoch_id,
            assumption_tier,
            identity,
            nonce,
            sig,
        } => {
            if epoch_id != anchor.epoch_id || assumption_tier < anchor.assumption_tier {
                let _ = write_frame(
                    &mut stream,
                    &MeshFrame::Ack {
                        accepted: false,
                        reason: Some("epoch or assumption tier mismatch".into()),
                    },
                );
                return Err(MeshError::AuthFailed("epoch/tier mismatch".into()));
            }
            let digest =
                hello_signing_digest(epoch_id, assumption_tier, &nonce, &identity.signer_id);
            if PqKeypair::verify_for_tier(assumption_tier, &identity, &digest, &sig).is_err() {
                let _ = write_frame(
                    &mut stream,
                    &MeshFrame::Ack {
                        accepted: false,
                        reason: Some("invalid PQ handshake signature".into()),
                    },
                );
                return Err(MeshError::AuthFailed("invalid PQ handshake".into()));
            }
            identity.signer_id
        }
        _ => {
            let _ = write_frame(
                &mut stream,
                &MeshFrame::Ack {
                    accepted: false,
                    reason: Some("expected PeerHello".into()),
                },
            );
            return Err(MeshError::Protocol("expected PeerHello".into()));
        }
    };
    write_frame(
        &mut stream,
        &MeshFrame::Ack {
            accepted: true,
            reason: None,
        },
    )?;

    // 2. Commit frame
    let commit_frame = match read_frame(&mut stream)? {
        MeshFrame::Commit(f) => f,
        _ => return Err(MeshError::Protocol("expected Commit".into())),
    };
    if commit_frame.worker_id != peer_id {
        let _ = write_frame(
            &mut stream,
            &MeshFrame::Ack {
                accepted: false,
                reason: Some("commit worker_id does not match authenticated peer".into()),
            },
        );
        return Err(MeshError::AuthFailed("spoofed worker_id".into()));
    }
    {
        let mut guard = state
            .lock()
            .map_err(|_| MeshError::Protocol("lock poisoned".into()))?;
        if let Err(e) = guard.admissions.record_commit(&commit_frame) {
            guard.rejected.push((peer_id, e.to_string()));
            let _ = write_frame(
                &mut stream,
                &MeshFrame::Ack {
                    accepted: false,
                    reason: Some(e.to_string()),
                },
            );
            return Ok(());
        }
    }
    write_frame(
        &mut stream,
        &MeshFrame::Ack {
            accepted: true,
            reason: None,
        },
    )?;

    // 3. Reveal frame + full 7-stage admission with 102-bit FRI STARK verification
    //    (+ optional mandatory live multi-layer Freivalds STARK verification across all L layers).
    let (envelope, delta_values, multi_layer_proof) = match read_frame(&mut stream)? {
        MeshFrame::Reveal {
            envelope,
            delta_values,
            multi_layer_proof,
        } => (envelope, delta_values, multi_layer_proof),
        _ => return Err(MeshError::Protocol("expected Reveal".into())),
    };
    if let Some(cfg) = multi_layer_cfg {
        let ml_err: Option<String> = match multi_layer_proof.as_ref() {
            None => Some("missing mandatory MultiLayerFreivaldsProof".into()),
            Some(proof) => {
                let ml_digest = multi_layer_mesh_public_digest(
                    anchor.epoch_id,
                    &peer_id,
                    &envelope.delta_blob_root,
                    &anchor.protected_basis_root,
                );
                let q_refs: Vec<&[i32]> = cfg.q_per_layer.iter().map(|q| q.as_slice()).collect();
                verify_multi_layer_nullspace_stark(
                    proof,
                    &ml_digest,
                    &q_refs,
                    cfg.max_layer_leak_sq,
                    cfg.max_wire_sq,
                    cfg.max_row_leak_sq,
                )
                .err()
                .map(|e| format!("multi-layer Freivalds STARK rejected: {e}"))
            }
        };
        if let Some(reason) = ml_err {
            let mut guard = state
                .lock()
                .map_err(|_| MeshError::Protocol("lock poisoned".into()))?;
            guard.rejected.push((peer_id, reason.clone()));
            return write_frame(
                &mut stream,
                &MeshFrame::Ack {
                    accepted: false,
                    reason: Some(reason),
                },
            );
        }
    }
    let blob: Vec<u8> = delta_values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let engine = StarkUpdateProofEngine;
    let res = {
        let mut guard = state
            .lock()
            .map_err(|_| MeshError::Protocol("lock poisoned".into()))?;
        let admit = guard.admissions.admit(
            &engine,
            &SubmissionBundle {
                envelope: &envelope,
                delta_blob_bytes: &blob,
                delta_values: &delta_values,
            },
        );
        match admit {
            Ok((tau, trust)) => {
                guard.admitted.push(AdmittedDelta {
                    worker_id: peer_id,
                    staleness_tau: tau,
                    trust_weight: trust,
                    delta: delta_values,
                });
                Ok(())
            }
            Err(e) => {
                let msg = e.to_string();
                guard.rejected.push((peer_id, msg.clone()));
                Err(msg)
            }
        }
    };
    match res {
        Ok(()) => write_frame(
            &mut stream,
            &MeshFrame::Ack {
                accepted: true,
                reason: None,
            },
        ),
        Err(reason) => write_frame(
            &mut stream,
            &MeshFrame::Ack {
                accepted: false,
                reason: Some(reason),
            },
        ),
    }
}

/// Worker P2P client submitting a commit-reveal delta + 102-bit FRI STARK proof over live TCP.
#[allow(clippy::too_many_arguments)]
pub fn submit_worker_over_tcp(
    addr: SocketAddr,
    anchor: &EpochAnchor,
    q31_scale: f64,
    kp: &PqKeypair,
    nonce: Digest32,
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
) -> Result<(bool, Option<String>), MeshError> {
    submit_worker_with_multi_layer_over_tcp(
        addr,
        anchor,
        q31_scale,
        kp,
        nonce,
        delta_values,
        wiregate_vec,
        measured_leak_sq,
        measured_wire_drift,
        None,
    )
}

/// Worker P2P client submitting a commit-reveal delta + 102-bit FRI STARK + optional live
/// multi-layer (e.g. 36-layer) `MultiLayerFreivaldsProof` over live TCP.
#[allow(clippy::too_many_arguments)]
pub fn submit_worker_with_multi_layer_over_tcp(
    addr: SocketAddr,
    anchor: &EpochAnchor,
    q31_scale: f64,
    kp: &PqKeypair,
    nonce: Digest32,
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
    multi_layer: Option<&MultiLayerWitness>,
) -> Result<(bool, Option<String>), MeshError> {
    let mut stream = TcpStream::connect_timeout(&addr, IO_TIMEOUT)?;
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    submit_on_stream(
        &mut stream,
        anchor,
        q31_scale,
        kp,
        nonce,
        delta_values,
        wiregate_vec,
        measured_leak_sq,
        measured_wire_drift,
        multi_layer,
    )
}

/// TLS-wrapped worker submission for WAN ingress paths that terminate TLS
/// (e.g. `tailscale funnel`): the client speaks TLS to the public ingress,
/// which forwards plaintext to the coordinator. The PQ-authenticated
/// commit-reveal handshake inside the stream is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn submit_worker_over_tls(
    addr: SocketAddr,
    server_name: &str,
    anchor: &EpochAnchor,
    q31_scale: f64,
    kp: &PqKeypair,
    nonce: Digest32,
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
) -> Result<(bool, Option<String>), MeshError> {
    submit_worker_with_multi_layer_over_tls(
        addr,
        server_name,
        anchor,
        q31_scale,
        kp,
        nonce,
        delta_values,
        wiregate_vec,
        measured_leak_sq,
        measured_wire_drift,
        None,
    )
}

/// TLS-wrapped worker submission carrying an optional live multi-layer `MultiLayerFreivaldsProof`.
#[allow(clippy::too_many_arguments)]
pub fn submit_worker_with_multi_layer_over_tls(
    addr: SocketAddr,
    server_name: &str,
    anchor: &EpochAnchor,
    q31_scale: f64,
    kp: &PqKeypair,
    nonce: Digest32,
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
    multi_layer: Option<&MultiLayerWitness>,
) -> Result<(bool, Option<String>), MeshError> {
    use rustls::pki_types::ServerName;
    use std::sync::Arc;

    // ring backend is acceptable here: transport TLS is defense-in-depth only —
    // the mesh handshake inside is already PQ-signed (SLH-DSA/ML-DSA).
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let root_store =
        rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let config = rustls::ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();
    let name = ServerName::try_from(server_name.to_string())
        .map_err(|e| MeshError::Protocol(format!("bad tls server name: {e}")))?;
    let conn = rustls::ClientConnection::new(Arc::new(config), name)
        .map_err(|e| MeshError::Protocol(format!("tls client init: {e}")))?;
    let tcp = TcpStream::connect_timeout(&addr, IO_TIMEOUT)?;
    let _ = tcp.set_read_timeout(Some(IO_TIMEOUT));
    let _ = tcp.set_write_timeout(Some(IO_TIMEOUT));
    let mut stream = rustls::StreamOwned::new(conn, tcp);
    submit_on_stream(
        &mut stream,
        anchor,
        q31_scale,
        kp,
        nonce,
        delta_values,
        wiregate_vec,
        measured_leak_sq,
        measured_wire_drift,
        multi_layer,
    )
}

#[allow(clippy::too_many_arguments)]
fn submit_on_stream<S: std::io::Read + std::io::Write>(
    mut stream: &mut S,
    anchor: &EpochAnchor,
    q31_scale: f64,
    kp: &PqKeypair,
    nonce: Digest32,
    delta_values: Vec<f64>,
    wiregate_vec: Vec<f32>,
    measured_leak_sq: f64,
    measured_wire_drift: f64,
    multi_layer: Option<&MultiLayerWitness>,
) -> Result<(bool, Option<String>), MeshError> {
    let tier = anchor.assumption_tier;
    let h_dig = hello_signing_digest(anchor.epoch_id, tier, &nonce, &kp.signer_id());
    let h_sig = kp
        .sign_for_tier(tier, &h_dig)
        .map_err(|e| MeshError::AuthFailed(e.to_string()))?;
    write_frame(
        &mut stream,
        &MeshFrame::PeerHello {
            epoch_id: anchor.epoch_id,
            assumption_tier: tier,
            identity: kp.public_identity().clone(),
            nonce,
            sig: h_sig,
        },
    )?;
    match read_frame(&mut stream)? {
        MeshFrame::Ack { accepted: true, .. } => {}
        MeshFrame::Ack {
            accepted: false,
            reason,
        } => return Ok((false, reason)),
        _ => return Err(MeshError::Protocol("unexpected handshake reply".into())),
    }

    let blob: Vec<u8> = delta_values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let blob_root = hash_domain(b"neo.v1.delta_blob", &blob);
    let commit_hash = compute_commit_hash(&kp.signer_id(), anchor.epoch_id, &blob_root, &nonce);
    let mut frame = DeltaCommitFrame {
        epoch_id: anchor.epoch_id,
        worker_id: kp.signer_id(),
        commit_hash,
        pq_sig: kp
            .sign_for_tier(tier, b"init")
            .map_err(|e| MeshError::AuthFailed(e.to_string()))?,
    };
    let f_dig = commit_frame_signing_digest(&frame);
    frame.pq_sig = kp
        .sign_for_tier(tier, &f_dig)
        .map_err(|e| MeshError::AuthFailed(e.to_string()))?;
    write_frame(&mut stream, &MeshFrame::Commit(frame))?;
    match read_frame(&mut stream)? {
        MeshFrame::Ack { accepted: true, .. } => {}
        MeshFrame::Ack {
            accepted: false,
            reason,
        } => return Ok((false, reason)),
        _ => return Err(MeshError::Protocol("unexpected commit reply".into())),
    }

    let pub_in = ZkNullSpacePublicInputs {
        epoch_id: anchor.epoch_id,
        delta_blob_root: blob_root,
        protected_basis_root: anchor.protected_basis_root,
        wiregate_procrustes_root: anchor.wiregate_procrustes_root,
        wiregate_vec_q31: quantize_wiregate_q31(&wiregate_vec, q31_scale)
            .map_err(|e| MeshError::Protocol(e.to_string()))?,
        leak_bound_q31: quantize_bound_q31(anchor.leak_bound_b, q31_scale)
            .map_err(|e| MeshError::Protocol(e.to_string()))?,
        wire_bound_q31: quantize_bound_q31(anchor.wire_bound_b, q31_scale)
            .map_err(|e| MeshError::Protocol(e.to_string()))?,
    };
    let leak_q31 =
        quantize_bound_q31(measured_leak_sq.max(0.0), q31_scale).unwrap_or(u64::from(u32::MAX / 4));
    let wire_q31 = quantize_bound_q31(measured_wire_drift.max(0.0), q31_scale)
        .unwrap_or(u64::from(u32::MAX / 4));
    let engine = StarkUpdateProofEngine;
    let zk_proof = engine
        .generate_proof(
            &pub_in,
            &NullSpaceProofWitness {
                measured_leak_q31: leak_q31,
                measured_wire_q31: wire_q31,
                witness_commit: hash_domain(b"neo.v1.witness", &blob_root),
            },
        )
        .unwrap_or_else(|_| vec![0xDE, 0xAD, 0xBE, 0xEF]);

    let mut env = NeoDeltaEnvelope {
        epoch_id: anchor.epoch_id,
        base_epoch_id: anchor.epoch_id,
        worker_id: kp.signer_id(),
        commit_nonce: nonce,
        biscuit_grant: format!("neo-grant-epoch-{}", anchor.epoch_id).into_bytes(),
        local_steps_k: 4,
        dataset_commit: hash_domain(b"neo.v1.dataset", &nonce),
        toploc_digests: vec![hash_domain(b"neo.v1.toploc", &blob_root)],
        checkpoint_tree_root: hash_domain(b"neo.v1.ckpt", &blob_root),
        codec: DeltaCodec::SparseLoCoTopK,
        delta_blob_root: blob_root,
        ef_residual_commit: hash_domain(b"neo.v1.ef", &nonce),
        wiregate_vec,
        zk_proof,
        pq_sig: kp
            .sign_for_tier(tier, b"init")
            .map_err(|e| MeshError::AuthFailed(e.to_string()))?,
    };
    let e_dig = envelope_signing_digest(&env).map_err(|e| MeshError::Protocol(e.to_string()))?;
    env.pq_sig = kp
        .sign_for_tier(tier, &e_dig)
        .map_err(|e| MeshError::AuthFailed(e.to_string()))?;

    let multi_layer_proof = if let Some(ml) = multi_layer {
        let ml_digest = multi_layer_mesh_public_digest(
            anchor.epoch_id,
            &kp.signer_id(),
            &blob_root,
            &anchor.protected_basis_root,
        );
        let refs: Vec<LayerDeltaRef<'_>> = ml
            .layers
            .iter()
            .map(|l| LayerDeltaRef {
                d_out: l.d_out,
                d_in: l.d_in,
                basis_rank_k: l.basis_rank_k,
                delta_row_major: &l.delta_row_major,
                q_row_major: &l.q_row_major,
            })
            .collect();
        match prove_multi_layer_nullspace_stark(
            ml_digest,
            &refs,
            &ml.wire_vals,
            ml.max_layer_leak_sq,
            ml.max_wire_sq,
            ml.max_row_leak_sq,
        ) {
            Ok(p) => Some(Box::new(p)),
            Err(e) => {
                return Err(MeshError::Protocol(format!(
                    "multi-layer prove failed: {e}"
                )))
            }
        }
    } else {
        None
    };

    write_frame(
        &mut stream,
        &MeshFrame::Reveal {
            envelope: env,
            delta_values,
            multi_layer_proof,
        },
    )?;
    match read_frame(&mut stream)? {
        MeshFrame::Ack { accepted, reason } => Ok((accepted, reason)),
        _ => Err(MeshError::Protocol("unexpected reveal reply".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::{EpochMode, PROTOCOL_VERSION, WIREGATE_DIM};

    #[test]
    fn live_tcp_p2p_epoch_admits_honest_rejects_byzantine_and_forged_handshake() {
        let d_out = 4usize;
        let d_in = 8usize;
        let dim = d_out * d_in;
        let mut q = vec![0.0f64; d_in * 2];
        q[0] = 1.0;
        q[3] = 1.0; // orthonormal e0, e1

        let anchor = EpochAnchor {
            protocol_version: PROTOCOL_VERSION,
            epoch_id: 99,
            assumption_tier: AssumptionTier::T1LatticePq,
            mode: EpochMode::Normal,
            base_weights_root: hash_domain(b"neo.mesh.test.base", b"99"),
            protected_basis_root: hash_domain(b"neo.mesh.test.q", b"q"),
            basis_rank_k: 2,
            wiregate_procrustes_root: hash_domain(b"neo.mesh.test.proc", b"p"),
            wiregate_ref_centroid: vec![1.0f32; WIREGATE_DIM],
            leak_bound_b: 1e-4,
            wire_bound_b: 0.5,
            challenge_seed: hash_domain(b"neo.mesh.test.chal", b"99"),
            min_quorum_weight: 1,
            max_epoch_window_secs: 60,
            quorum_signatures: vec![],
        };

        let kps: Vec<PqKeypair> = (0u8..5)
            .map(|i| PqKeypair::from_seed([i + 41; 32]))
            .collect();
        let regs: Vec<WorkerRegistration> = kps
            .iter()
            .map(|kp| WorkerRegistration {
                identity: kp.public_identity().clone(),
                trust_weight: 1.0,
            })
            .collect();

        let policy = AdmissionPolicy::default();
        let q31_scale = policy.q31_scale;
        let coord =
            MeshEpochCoordinator::bind("127.0.0.1:0", anchor.clone(), policy, regs).unwrap();
        let addr = coord.local_addr().unwrap();

        let basis = ProtectedBasisMatrix {
            d_out,
            d_in,
            rank_k: 2,
            q_row_major: q,
        };
        let server_thread = std::thread::spawn(move || coord.serve_epoch(6, dim, Some(&basis)));

        // Launch 4 honest + 1 Byzantine worker concurrently over real TCP sockets
        let mut worker_threads = Vec::new();
        for (idx, kp) in kps.into_iter().enumerate() {
            let anchor_c = anchor.clone();
            worker_threads.push(std::thread::spawn(move || {
                let mut delta = vec![0.0f64; dim];
                for r in 0..d_out {
                    delta[r * d_in + 2 + (idx % 4)] = 0.05; // strictly orthogonal to e0, e1
                }
                let (wg, leak, wire) = if idx < 4 {
                    (vec![1.01f32; WIREGATE_DIM], 1e-10, 0.05)
                } else {
                    (vec![-5.0f32; WIREGATE_DIM], 0.9, 50.0) // Byzantine!
                };
                submit_worker_over_tcp(
                    addr,
                    &anchor_c,
                    q31_scale,
                    &kp,
                    [idx as u8 + 10; 32],
                    delta,
                    wg,
                    leak,
                    wire,
                )
                .unwrap()
            }));
        }

        // 6th peer sends a forged PQ handshake signature and must be rejected immediately
        let mut rogue = TcpStream::connect(addr).unwrap();
        let rogue_kp = PqKeypair::from_seed([0xEE; 32]);
        let bad_sig = rogue_kp
            .sign_for_tier(AssumptionTier::T1LatticePq, b"wrong-digest")
            .unwrap();
        write_frame(
            &mut rogue,
            &MeshFrame::PeerHello {
                epoch_id: anchor.epoch_id,
                assumption_tier: AssumptionTier::T1LatticePq,
                identity: rogue_kp.public_identity().clone(),
                nonce: [0x99; 32],
                sig: bad_sig,
            },
        )
        .unwrap();
        match read_frame(&mut rogue).unwrap() {
            MeshFrame::Ack {
                accepted: false, ..
            } => {}
            other => panic!("expected forged handshake rejection, got {other:?}"),
        }

        let results: Vec<(bool, Option<String>)> = worker_threads
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        for (i, (ok, reason)) in results.iter().enumerate() {
            if i < 4 {
                assert!(
                    *ok,
                    "honest worker {i} should be admitted over TCP: {reason:?}"
                );
            } else {
                assert!(!*ok, "Byzantine worker {i} must be rejected over TCP");
            }
        }

        let (receipt, admitted_cnt, rejected_cnt) = server_thread.join().unwrap().unwrap();
        assert_eq!(admitted_cnt, 4);
        assert_eq!(rejected_cnt, 1);
        assert_eq!(receipt.admitted_count, 4);
        assert!(receipt.post_merge_orth_leak_sq < 1e-24);
    }

    #[test]
    fn operator_held_pq_pubkey_registration_admits_owner_and_rejects_impersonator() {
        let d_out = 4usize;
        let d_in = 8usize;
        let dim = d_out * d_in;
        let mut q = vec![0.0f64; d_in * 2];
        q[0] = 1.0;
        q[3] = 1.0;

        let anchor = EpochAnchor {
            protocol_version: PROTOCOL_VERSION,
            epoch_id: 618,
            assumption_tier: AssumptionTier::T1LatticePq,
            mode: EpochMode::Normal,
            base_weights_root: hash_domain(b"neo.mesh.test.base", b"618"),
            protected_basis_root: hash_domain(b"neo.mesh.test.q", b"q"),
            basis_rank_k: 2,
            wiregate_procrustes_root: hash_domain(b"neo.mesh.test.proc", b"p"),
            wiregate_ref_centroid: vec![1.0f32; WIREGATE_DIM],
            leak_bound_b: 1e-4,
            wire_bound_b: 0.5,
            challenge_seed: hash_domain(b"neo.mesh.test.chal", b"618"),
            min_quorum_weight: 1,
            max_epoch_window_secs: 60,
            quorum_signatures: vec![],
        };

        // Operator generates a high-entropy 32-byte secret key locally; coordinator ONLY receives
        // the JSON-serialized PqPublicIdentity (zero shared seed bytes).
        let owner_secret = [
            0x91, 0x3A, 0xF4, 0x08, 0x7C, 0x22, 0xD9, 0x5E, 0x11, 0xB8, 0x44, 0x6F, 0xE0, 0x29,
            0xA5, 0xC3, 0x57, 0x82, 0x1D, 0x4E, 0xF1, 0x09, 0x6B, 0xD2, 0x33, 0x78, 0xCA, 0x15,
            0x8E, 0x40, 0xB2, 0x67,
        ];
        let owner_kp = PqKeypair::from_seed(owner_secret);
        let pub_json = serde_json::to_string(owner_kp.public_identity()).unwrap();
        let registered_pub: PqPublicIdentity = serde_json::from_str(&pub_json).unwrap();

        let policy = AdmissionPolicy::default();
        let q31_scale = policy.q31_scale;
        let coord = MeshEpochCoordinator::bind(
            "127.0.0.1:0",
            anchor.clone(),
            policy,
            vec![WorkerRegistration {
                identity: registered_pub,
                trust_weight: 1.0,
            }],
        )
        .unwrap();
        let addr = coord.local_addr().unwrap();

        let basis = ProtectedBasisMatrix {
            d_out,
            d_in,
            rank_k: 2,
            q_row_major: q,
        };
        let server = std::thread::spawn(move || coord.serve_epoch(2, dim, Some(&basis)));

        let mut delta = vec![0.0f64; dim];
        for r in 0..d_out {
            delta[r * d_in + 2] = 0.04;
        }

        // 1. Unregistered impersonator with a different keypair is rejected fail-closed.
        let impostor_kp = PqKeypair::from_seed([0xBB; 32]);
        let (imp_ok, _imp_reason) = submit_worker_over_tcp(
            addr,
            &anchor,
            q31_scale,
            &impostor_kp,
            [0x12; 32],
            delta.clone(),
            vec![1.01f32; WIREGATE_DIM],
            1e-10,
            0.05,
        )
        .unwrap();
        assert!(!imp_ok, "unregistered keypair must be rejected");

        // 2. Real owner holding the private PQ key is admitted.
        let (own_ok, own_reason) = submit_worker_over_tcp(
            addr,
            &anchor,
            q31_scale,
            &owner_kp,
            [0x34; 32],
            delta,
            vec![1.01f32; WIREGATE_DIM],
            1e-10,
            0.05,
        )
        .unwrap();
        assert!(own_ok, "owner keypair must be admitted: {own_reason:?}");

        let (receipt, admitted_cnt, rejected_cnt) = server.join().unwrap().unwrap();
        assert_eq!(admitted_cnt, 1);
        assert_eq!(rejected_cnt, 1);
        assert_eq!(receipt.admitted_count, 1);
        assert!(receipt.post_merge_orth_leak_sq < 1e-24);
    }

    #[test]
    fn live_tcp_36_layer_freivalds_admits_honest_and_rejects_downgrade_and_poison() {
        let num_layers = 36usize;
        let d_out = 4usize;
        let d_in = 8usize;
        let rank_k = 2usize;
        let dim = d_out * d_in;

        let mut q_f64 = vec![0.0f64; d_in * rank_k];
        q_f64[0] = 1.0;
        q_f64[3] = 1.0; // orthonormal e0, e1

        // Integer basis Q_l for all 36 layers: columns e0, e1.
        let mut q_i32 = vec![0i32; d_in * rank_k];
        q_i32[0] = 1;
        q_i32[3] = 1;
        let q_per_layer = vec![q_i32.clone(); num_layers];

        let anchor = EpochAnchor {
            protocol_version: PROTOCOL_VERSION,
            epoch_id: 622,
            assumption_tier: AssumptionTier::T1LatticePq,
            mode: EpochMode::Normal,
            base_weights_root: hash_domain(b"neo.mesh.test.base", b"622"),
            protected_basis_root: hash_domain(b"neo.mesh.test.q", b"q36"),
            basis_rank_k: rank_k as u32,
            wiregate_procrustes_root: hash_domain(b"neo.mesh.test.proc", b"p36"),
            wiregate_ref_centroid: vec![1.0f32; WIREGATE_DIM],
            leak_bound_b: 1e-4,
            wire_bound_b: 0.5,
            challenge_seed: hash_domain(b"neo.mesh.test.chal", b"622"),
            min_quorum_weight: 1,
            max_epoch_window_secs: 60,
            quorum_signatures: vec![],
        };

        let kps: Vec<PqKeypair> = (0u8..3)
            .map(|i| PqKeypair::from_seed([i + 71; 32]))
            .collect();
        let regs: Vec<WorkerRegistration> = kps
            .iter()
            .map(|kp| WorkerRegistration {
                identity: kp.public_identity().clone(),
                trust_weight: 1.0,
            })
            .collect();

        let policy = AdmissionPolicy::default();
        let q31_scale = policy.q31_scale;
        let coord = MeshEpochCoordinator::bind("127.0.0.1:0", anchor.clone(), policy, regs)
            .unwrap()
            .with_multi_layer_freivalds(MultiLayerFreivaldsConfig {
                q_per_layer: q_per_layer.clone(),
                max_layer_leak_sq: 0,
                max_wire_sq: 100,
                max_row_leak_sq: 0,
            });
        let addr = coord.local_addr().unwrap();

        let basis = ProtectedBasisMatrix {
            d_out,
            d_in,
            rank_k,
            q_row_major: q_f64,
        };
        let server = std::thread::spawn(move || coord.serve_epoch(3, dim, Some(&basis)));

        let mut delta = vec![0.0f64; dim];
        for r in 0..d_out {
            delta[r * d_in + 2] = 0.05;
        }

        // Honest 36-layer orthogonal quantized deltas (only non-zero in columns 2..d_in).
        let honest_layers: Vec<LayerDeltaOwned> = (0..num_layers)
            .map(|l| {
                let mut d = vec![0i32; d_out * d_in];
                for r in 0..d_out {
                    d[r * d_in + 2 + ((r + l) % (d_in - 2))] = 3;
                }
                LayerDeltaOwned {
                    d_out,
                    d_in,
                    basis_rank_k: rank_k,
                    delta_row_major: d,
                    q_row_major: q_i32.clone(),
                }
            })
            .collect();

        // 1. Honest worker submitting full 36-layer MultiLayerFreivaldsProof is admitted.
        let ml_witness = MultiLayerWitness {
            layers: honest_layers.clone(),
            wire_vals: vec![1i32; 8],
            max_layer_leak_sq: 0,
            max_wire_sq: 100,
            max_row_leak_sq: 0,
        };
        let (ok0, reason0) = submit_worker_with_multi_layer_over_tcp(
            addr,
            &anchor,
            q31_scale,
            &kps[0],
            [0x51; 32],
            delta.clone(),
            vec![1.01f32; WIREGATE_DIM],
            1e-10,
            0.05,
            Some(&ml_witness),
        )
        .unwrap();
        assert!(ok0, "honest 36-layer worker must be admitted: {reason0:?}");

        // 2. Downgrade attacker omitting MultiLayerFreivaldsProof is rejected fail-closed.
        let (ok1, reason1) = submit_worker_over_tcp(
            addr,
            &anchor,
            q31_scale,
            &kps[1],
            [0x52; 32],
            delta.clone(),
            vec![1.01f32; WIREGATE_DIM],
            1e-10,
            0.05,
        )
        .unwrap();
        assert!(!ok1, "missing MultiLayerFreivaldsProof must be rejected");
        assert!(
            reason1
                .as_deref()
                .unwrap_or("")
                .contains("missing mandatory MultiLayerFreivaldsProof"),
            "unexpected downgrade reason: {reason1:?}"
        );

        // 3. Single-layer poison attacker: submits a tampered 36-layer proof (layer 17 corrupted)
        //    over raw TCP while passing PQ handshake + Commit + last-layer sketch.
        let kp2 = &kps[2];
        let nonce2 = [0x53; 32];
        let mut stream = TcpStream::connect(addr).unwrap();
        let tier = anchor.assumption_tier;
        let h_dig = hello_signing_digest(anchor.epoch_id, tier, &nonce2, &kp2.signer_id());
        let h_sig = kp2.sign_for_tier(tier, &h_dig).unwrap();
        write_frame(
            &mut stream,
            &MeshFrame::PeerHello {
                epoch_id: anchor.epoch_id,
                assumption_tier: tier,
                identity: kp2.public_identity().clone(),
                nonce: nonce2,
                sig: h_sig,
            },
        )
        .unwrap();
        assert!(matches!(
            read_frame(&mut stream).unwrap(),
            MeshFrame::Ack { accepted: true, .. }
        ));
        let blob: Vec<u8> = delta.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blob_root = hash_domain(b"neo.v1.delta_blob", &blob);
        let commit_hash =
            compute_commit_hash(&kp2.signer_id(), anchor.epoch_id, &blob_root, &nonce2);
        let mut cframe = DeltaCommitFrame {
            epoch_id: anchor.epoch_id,
            worker_id: kp2.signer_id(),
            commit_hash,
            pq_sig: kp2.sign_for_tier(tier, b"init").unwrap(),
        };
        let f_dig = commit_frame_signing_digest(&cframe);
        cframe.pq_sig = kp2.sign_for_tier(tier, &f_dig).unwrap();
        write_frame(&mut stream, &MeshFrame::Commit(cframe)).unwrap();
        assert!(matches!(
            read_frame(&mut stream).unwrap(),
            MeshFrame::Ack { accepted: true, .. }
        ));

        let wg = vec![1.01f32; WIREGATE_DIM];
        let pub_in = ZkNullSpacePublicInputs {
            epoch_id: anchor.epoch_id,
            delta_blob_root: blob_root,
            protected_basis_root: anchor.protected_basis_root,
            wiregate_procrustes_root: anchor.wiregate_procrustes_root,
            wiregate_vec_q31: quantize_wiregate_q31(&wg, q31_scale).unwrap(),
            leak_bound_q31: quantize_bound_q31(anchor.leak_bound_b, q31_scale).unwrap(),
            wire_bound_q31: quantize_bound_q31(anchor.wire_bound_b, q31_scale).unwrap(),
        };
        let engine = StarkUpdateProofEngine;
        let zk_proof = engine
            .generate_proof(
                &pub_in,
                &NullSpaceProofWitness {
                    measured_leak_q31: 0,
                    measured_wire_q31: 0,
                    witness_commit: hash_domain(b"neo.v1.witness", &blob_root),
                },
            )
            .unwrap();
        let mut env = NeoDeltaEnvelope {
            epoch_id: anchor.epoch_id,
            base_epoch_id: anchor.epoch_id,
            worker_id: kp2.signer_id(),
            commit_nonce: nonce2,
            biscuit_grant: format!("neo-grant-epoch-{}", anchor.epoch_id).into_bytes(),
            local_steps_k: 4,
            dataset_commit: hash_domain(b"neo.v1.dataset", &nonce2),
            toploc_digests: vec![hash_domain(b"neo.v1.toploc", &blob_root)],
            checkpoint_tree_root: hash_domain(b"neo.v1.ckpt", &blob_root),
            codec: DeltaCodec::SparseLoCoTopK,
            delta_blob_root: blob_root,
            ef_residual_commit: hash_domain(b"neo.v1.ef", &nonce2),
            wiregate_vec: wg,
            zk_proof,
            pq_sig: kp2.sign_for_tier(tier, b"init").unwrap(),
        };
        let e_dig = envelope_signing_digest(&env).unwrap();
        env.pq_sig = kp2.sign_for_tier(tier, &e_dig).unwrap();

        let ml_digest = multi_layer_mesh_public_digest(
            anchor.epoch_id,
            &kp2.signer_id(),
            &blob_root,
            &anchor.protected_basis_root,
        );
        let refs: Vec<LayerDeltaRef<'_>> = honest_layers
            .iter()
            .map(|l| LayerDeltaRef {
                d_out: l.d_out,
                d_in: l.d_in,
                basis_rank_k: l.basis_rank_k,
                delta_row_major: &l.delta_row_major,
                q_row_major: &l.q_row_major,
            })
            .collect();
        let mut tampered_proof =
            prove_multi_layer_nullspace_stark(ml_digest, &refs, &[1i32; 8], 0, 100, 0).unwrap();
        // Corrupt a single entry in layer 17's spot-audited row to simulate hidden-layer poisoning.
        tampered_proof.layer_proofs[17].1.spot_audits[0].row_vals[0] = 77;
        write_frame(
            &mut stream,
            &MeshFrame::Reveal {
                envelope: env,
                delta_values: delta,
                multi_layer_proof: Some(Box::new(tampered_proof)),
            },
        )
        .unwrap();
        match read_frame(&mut stream).unwrap() {
            MeshFrame::Ack {
                accepted: false,
                reason,
            } => assert!(
                reason
                    .as_deref()
                    .unwrap_or("")
                    .contains("multi-layer Freivalds STARK rejected"),
                "unexpected poison reason: {reason:?}"
            ),
            other => panic!("expected layer-17 poison rejection, got {other:?}"),
        }

        let (receipt, admitted_cnt, rejected_cnt) = server.join().unwrap().unwrap();
        assert_eq!(admitted_cnt, 1);
        assert_eq!(rejected_cnt, 2);
        assert_eq!(receipt.admitted_count, 1);
        assert!(receipt.post_merge_orth_leak_sq < 1e-24);
    }
}
