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

pub mod factored;

use factored::{ArchivedUpdate, FactoredMode};
use neo_aggregator::{
    AdmissionPolicy, AdmittedDelta, AggregationReceipt, AggregatorState, ClippedGossipConfig,
    EpochAdmissions, ProtectedBasisMatrix, SubmissionBundle, WorkerRegistration,
};
use neo_custody::{
    CustodyProvider, NullSpaceProofWitness, PqKeypair, PqPublicIdentity, UpdateProofEngine,
};
use neo_protocol::{
    commit_frame_signing_digest, compute_commit_hash, delta_commit_root, envelope_signing_digest,
    hash_domain, quantize_bound_q31, quantize_wiregate_q31, AssumptionTier, DeltaCodec,
    DeltaCommitFrame, Digest32, EpochAnchor, FullDeltaDeclaration, NeoDeltaEnvelope, PqSignature,
    ZkNullSpacePublicInputs,
};
use neo_stark::bound_delta::{
    prove_bound_delta, verify_bound_delta, BoundDeltaPolicy, BoundMultiLayerProof,
};
use neo_stark::factored_delta::FullMerge;
use neo_stark::freivalds::LayerDeltaRef;
use neo_stark::StarkUpdateProofEngine;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Debug)]
pub enum FullDeltaMode {
    RequireBound(BoundDeltaPolicy),
    RequireFactored(FactoredMode),
    LegacyCompactOnly,
}

impl FullDeltaMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::RequireBound(_) => "bound-full-delta-v3",
            Self::RequireFactored(_) => "exact-factored-v4",
            Self::LegacyCompactOnly => "legacy-compact-only",
        }
    }
}

#[derive(Debug)]
pub struct EpochOutcome {
    pub receipt: AggregationReceipt,
    pub admitted: usize,
    pub rejected: usize,
    pub delta_soundness: &'static str,
    pub full_deltas: Vec<(Digest32, FullDeltaDeclaration)>,
    pub full_merge: Option<FullMerge>,
    pub archive: Vec<ArchivedUpdate>,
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
}

#[derive(Clone, Copy, Debug)]
pub enum FullDeltaWitness<'a> {
    Bound(&'a MultiLayerWitness),
    Factored(&'a [u8]),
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
        envelope: Box<NeoDeltaEnvelope>,
        delta_values: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        full_delta_proof: Option<Box<BoundMultiLayerProof>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        factored_delta: Option<String>,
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
    full_deltas: Vec<(Digest32, FullDeltaDeclaration)>,
    archive: Vec<ArchivedUpdate>,
}

/// Multi-peer TCP coordinator accepting PQ-authenticated worker connections, enforcing the
/// 7-stage admission pipeline with 102-bit FRI STARK verification (and optional live
/// multi-layer Freivalds STARK verification across all adapted layers), and aggregating the epoch.
pub struct MeshEpochCoordinator {
    listener: TcpListener,
    anchor: EpochAnchor,
    state: Arc<Mutex<SharedCoordinatorState>>,
    full_delta_mode: Option<Arc<FullDeltaMode>>,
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
                full_deltas: Vec::new(),
                archive: Vec::new(),
            })),
            full_delta_mode: None,
        })
    }

    pub fn with_full_delta_mode(mut self, mode: FullDeltaMode) -> Self {
        self.full_delta_mode = Some(Arc::new(mode));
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
    ) -> Result<EpochOutcome, MeshError> {
        let mode = self.full_delta_mode.clone().ok_or_else(|| {
            MeshError::Protocol(
                "full-delta mode not set: require bound proofs or opt in to legacy compact-only"
                    .into(),
            )
        })?;
        let mut handles = Vec::with_capacity(expected_peers);
        for _ in 0..expected_peers {
            let (stream, _peer) = self.listener.accept()?;
            let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
            let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
            let state = Arc::clone(&self.state);
            let anchor = self.anchor.clone();
            let peer_mode = Arc::clone(&mode);
            handles.push(std::thread::spawn(move || {
                handle_peer(stream, &anchor, &state, &peer_mode)
            }));
        }
        for h in handles {
            let _ = h.join();
        }
        let mut guard = self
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
        let mut archive = std::mem::take(&mut guard.archive);
        archive.sort_by_key(|u| u.envelope.worker_id);
        let full_merge = match mode.as_ref() {
            FullDeltaMode::RequireFactored(f) => {
                if archive.len() != admitted_count {
                    return Err(MeshError::Protocol(
                        "an admitted worker has no archived full delta".into(),
                    ));
                }
                Some(f.merge(&archive).map_err(MeshError::Protocol)?)
            }
            _ => None,
        };
        Ok(EpochOutcome {
            receipt,
            admitted: admitted_count,
            rejected: rejected_count,
            delta_soundness: mode.label(),
            full_deltas: guard.full_deltas.clone(),
            full_merge,
            archive,
        })
    }
}

fn check_full_delta(
    mode: &FullDeltaMode,
    anchor: &EpochAnchor,
    worker_id: &Digest32,
    envelope: &NeoDeltaEnvelope,
    proof: Option<&BoundMultiLayerProof>,
    factors: Option<&[u8]>,
    sent: Vec<f64>,
) -> Result<Vec<f64>, String> {
    let policy = match mode {
        FullDeltaMode::RequireFactored(f) => {
            if proof.is_some() {
                return Err("factored epoch does not take a bound proof".into());
            }
            let bytes = factors.ok_or("missing mandatory factored delta")?;
            if !sent.is_empty() {
                return Err("factored epoch derives the compact values itself".into());
            }
            return f.check(envelope.full_delta.as_ref(), bytes);
        }
        _ if factors.is_some() => {
            return Err("this epoch does not accept factored deltas".into());
        }
        FullDeltaMode::LegacyCompactOnly => {
            return if envelope.full_delta.is_none() && proof.is_none() {
                Ok(sent)
            } else {
                Err("legacy compact-only epoch cannot admit a full-delta declaration".into())
            };
        }
        FullDeltaMode::RequireBound(policy) => policy,
    };
    let declared = envelope
        .full_delta
        .as_ref()
        .ok_or("missing mandatory full-delta declaration")?;
    let proof = proof.ok_or("missing mandatory full-delta proof")?;
    if declared.num_layers as usize != policy.layers.len() {
        return Err(format!(
            "declared {} layers, policy requires {}",
            declared.num_layers,
            policy.layers.len()
        ));
    }
    let context = multi_layer_mesh_public_digest(
        anchor.epoch_id,
        worker_id,
        &envelope.delta_blob_root,
        &anchor.protected_basis_root,
    );
    verify_bound_delta(proof, &context, &declared.commitment, policy)
        .map(|()| sent)
        .map_err(|e| format!("full-delta proof rejected: {e}"))
}

fn handle_peer(
    mut stream: TcpStream,
    anchor: &EpochAnchor,
    state: &Arc<Mutex<SharedCoordinatorState>>,
    full_delta_mode: &FullDeltaMode,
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
    let (envelope, delta_values, full_delta_proof, factored_delta) = match read_frame(&mut stream)?
    {
        MeshFrame::Reveal {
            envelope,
            delta_values,
            full_delta_proof,
            factored_delta,
        } => (envelope, delta_values, full_delta_proof, factored_delta),
        _ => return Err(MeshError::Protocol("expected Reveal".into())),
    };
    let checked = factored_delta
        .as_deref()
        .map(factored::decode_factors)
        .transpose()
        .and_then(|factors| {
            check_full_delta(
                full_delta_mode,
                anchor,
                &peer_id,
                &envelope,
                full_delta_proof.as_deref(),
                factors.as_deref(),
                delta_values,
            )
            .map(|compact| (factors, compact))
        });
    let (factors, delta_values) = match checked {
        Ok(checked) => checked,
        Err(reason) => {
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
    };
    let blob: Vec<u8> = delta_values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let engine = StarkUpdateProofEngine;
    let res = {
        let mut guard = state
            .lock()
            .map_err(|_| MeshError::Protocol("lock poisoned".into()))?;
        let repeated = guard.admitted.iter().any(|a| a.worker_id == peer_id);
        let admit = if repeated {
            Err("worker was already admitted in this epoch".to_string())
        } else if envelope.worker_id != peer_id {
            Err("envelope worker_id does not match authenticated peer".to_string())
        } else {
            guard
                .admissions
                .admit(
                    &engine,
                    &SubmissionBundle {
                        envelope: &envelope,
                        delta_blob_bytes: &blob,
                        delta_values: &delta_values,
                    },
                )
                .map_err(|e| e.to_string())
        };
        match admit {
            Ok((tau, trust)) => {
                if let Some(full) = envelope.full_delta {
                    guard.full_deltas.push((peer_id, full));
                }
                if let Some(factors) = factors {
                    guard.archive.push(ArchivedUpdate {
                        envelope: *envelope,
                        factors,
                    });
                }
                guard.admitted.push(AdmittedDelta {
                    worker_id: peer_id,
                    staleness_tau: tau,
                    trust_weight: trust,
                    delta: delta_values,
                });
                Ok(())
            }
            Err(msg) => {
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
    full_delta: Option<FullDeltaWitness<'_>>,
) -> Result<(bool, Option<String>), MeshError> {
    let prepared = prepare_full_delta(anchor, kp, &delta_values, full_delta)?;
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
        prepared,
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
    full_delta: Option<FullDeltaWitness<'_>>,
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
    let prepared = prepare_full_delta(anchor, kp, &delta_values, full_delta)?;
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
        prepared,
    )
}

#[derive(Default)]
struct PreparedFullDelta {
    declaration: Option<FullDeltaDeclaration>,
    proof: Option<Box<BoundMultiLayerProof>>,
    factors: Option<String>,
}

fn prepare_full_delta(
    anchor: &EpochAnchor,
    kp: &PqKeypair,
    delta_values: &[f64],
    witness: Option<FullDeltaWitness<'_>>,
) -> Result<PreparedFullDelta, MeshError> {
    let ml = match witness {
        None => return Ok(PreparedFullDelta::default()),
        Some(FullDeltaWitness::Factored(bytes)) => {
            return Ok(PreparedFullDelta {
                declaration: Some(factored::declare_factors(bytes).map_err(MeshError::Protocol)?),
                proof: None,
                factors: Some(factored::encode_factors(bytes)),
            });
        }
        Some(FullDeltaWitness::Bound(ml)) => ml,
    };
    let blob: Vec<u8> = delta_values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let context = multi_layer_mesh_public_digest(
        anchor.epoch_id,
        &kp.signer_id(),
        &hash_domain(b"neo.v1.delta_blob", &blob),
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
    let (commitment, proof) = prove_bound_delta(&context, &refs)
        .map_err(|e| MeshError::Protocol(format!("full-delta prove failed: {e}")))?;
    let declaration = FullDeltaDeclaration {
        num_layers: refs.len() as u32,
        commitment,
    };
    Ok(PreparedFullDelta {
        declaration: Some(declaration),
        proof: Some(Box::new(proof)),
        factors: None,
    })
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
    prepared: PreparedFullDelta,
) -> Result<(bool, Option<String>), MeshError> {
    let PreparedFullDelta {
        declaration: full_delta,
        proof: full_delta_proof,
        factors: factored_delta,
    } = prepared;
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
    let commit_hash = compute_commit_hash(
        &kp.signer_id(),
        anchor.epoch_id,
        &delta_commit_root(&blob_root, full_delta.as_ref()),
        &nonce,
    );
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
        full_delta,
        pq_sig: kp
            .sign_for_tier(tier, b"init")
            .map_err(|e| MeshError::AuthFailed(e.to_string()))?,
    };
    let e_dig = envelope_signing_digest(&env).map_err(|e| MeshError::Protocol(e.to_string()))?;
    env.pq_sig = kp
        .sign_for_tier(tier, &e_dig)
        .map_err(|e| MeshError::AuthFailed(e.to_string()))?;

    write_frame(
        &mut stream,
        &MeshFrame::Reveal {
            envelope: Box::new(env),
            delta_values: if factored_delta.is_some() {
                Vec::new()
            } else {
                delta_values
            },
            full_delta_proof,
            factored_delta,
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
    use neo_stark::bound_delta::{commit_full_delta, BoundLayerPolicy, DeltaMatrixRef, LayerShape};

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
        let coord = MeshEpochCoordinator::bind("127.0.0.1:0", anchor.clone(), policy, regs)
            .unwrap()
            .with_full_delta_mode(FullDeltaMode::LegacyCompactOnly);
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

        let EpochOutcome {
            receipt,
            admitted: admitted_cnt,
            rejected: rejected_cnt,
            ..
        } = server_thread.join().unwrap().unwrap();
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
        .unwrap()
        .with_full_delta_mode(FullDeltaMode::LegacyCompactOnly);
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

        let EpochOutcome {
            receipt,
            admitted: admitted_cnt,
            rejected: rejected_cnt,
            ..
        } = server.join().unwrap().unwrap();
        assert_eq!(admitted_cnt, 1);
        assert_eq!(rejected_cnt, 1);
        assert_eq!(receipt.admitted_count, 1);
        assert!(receipt.post_merge_orth_leak_sq < 1e-24);
    }

    struct Epoch36 {
        anchor: EpochAnchor,
        policy: BoundDeltaPolicy,
        layers: Vec<LayerDeltaOwned>,
        basis: ProtectedBasisMatrix,
        delta: Vec<f64>,
    }

    fn epoch36() -> Epoch36 {
        let (d_out, d_in, rank_k) = (4usize, 8usize, 2usize);
        let mut q = vec![0i32; d_in * rank_k];
        q[0] = 1;
        q[3] = 1;
        let layers = (0..36)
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
                    q_row_major: q.clone(),
                }
            })
            .collect();
        let mut delta = vec![0.0f64; d_out * d_in];
        for r in 0..d_out {
            delta[r * d_in + 2] = 0.05;
        }
        Epoch36 {
            anchor: EpochAnchor {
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
            },
            policy: BoundDeltaPolicy {
                layers: vec![
                    BoundLayerPolicy {
                        shape: LayerShape {
                            d_out,
                            d_in,
                            basis_rank_k: rank_k,
                        },
                        q_row_major: q.clone(),
                    };
                    36
                ],
                max_layer_leak_sq: 0,
                max_row_leak_sq: 0,
            },
            layers,
            basis: ProtectedBasisMatrix {
                d_out,
                d_in,
                rank_k,
                q_row_major: q.iter().map(|&v| f64::from(v)).collect(),
            },
            delta,
        }
    }

    fn run_epoch36(
        mode: FullDeltaMode,
        submissions: Vec<Option<Vec<LayerDeltaOwned>>>,
    ) -> (Vec<(bool, String)>, EpochOutcome) {
        let e = epoch36();
        let kps: Vec<PqKeypair> = (0..submissions.len())
            .map(|i| PqKeypair::from_seed([i as u8 + 71; 32]))
            .collect();
        let regs = kps
            .iter()
            .map(|kp| WorkerRegistration {
                identity: kp.public_identity().clone(),
                trust_weight: 1.0,
            })
            .collect();
        let policy = AdmissionPolicy::default();
        let scale = policy.q31_scale;
        let coord = MeshEpochCoordinator::bind("127.0.0.1:0", e.anchor.clone(), policy, regs)
            .unwrap()
            .with_full_delta_mode(mode);
        let addr = coord.local_addr().unwrap();
        let (peers, dim, basis) = (kps.len(), e.delta.len(), e.basis);
        let server = std::thread::spawn(move || coord.serve_epoch(peers, dim, Some(&basis)));
        let replies = kps
            .iter()
            .zip(submissions)
            .enumerate()
            .map(|(i, (kp, layers))| {
                let witness = layers.map(|layers| MultiLayerWitness { layers });
                let (ok, reason) = submit_worker_with_multi_layer_over_tcp(
                    addr,
                    &e.anchor,
                    scale,
                    kp,
                    [i as u8 + 1; 32],
                    e.delta.clone(),
                    vec![1.01f32; WIREGATE_DIM],
                    1e-10,
                    0.05,
                    witness.as_ref().map(FullDeltaWitness::Bound),
                )
                .unwrap();
                (ok, reason.unwrap_or_default())
            })
            .collect();
        (replies, server.join().unwrap().unwrap())
    }

    #[test]
    fn live_tcp_36_layers_admits_honest_and_rejects_missing_partial_and_dishonest() {
        let e = epoch36();
        let mut poisoned = e.layers.clone();
        poisoned[17].delta_row_major[8] = 50;
        let (replies, out) = run_epoch36(
            FullDeltaMode::RequireBound(e.policy),
            vec![
                Some(e.layers.clone()),
                None,
                Some(e.layers[..35].to_vec()),
                Some(poisoned),
            ],
        );
        assert!(replies[0].0, "{}", replies[0].1);
        assert!(!replies[1].0 && replies[1].1.contains("missing mandatory full-delta"));
        assert!(!replies[2].0 && replies[2].1.contains("declared 35 layers"));
        assert!(!replies[3].0 && replies[3].1.contains("layer 17"));
        assert_eq!((out.admitted, out.rejected), (1, 3));
        assert_eq!(out.delta_soundness, "bound-full-delta-v3");
        let held: Vec<DeltaMatrixRef<'_>> = e
            .layers
            .iter()
            .map(|l| DeltaMatrixRef {
                d_out: l.d_out,
                d_in: l.d_in,
                delta_row_major: &l.delta_row_major,
            })
            .collect();
        assert_eq!(out.full_deltas.len(), 1);
        assert_eq!(
            out.full_deltas[0].1.commitment,
            commit_full_delta(&held).unwrap()
        );
    }

    #[test]
    fn legacy_mode_is_explicit_and_labelled() {
        let e = epoch36();
        let (replies, out) =
            run_epoch36(FullDeltaMode::LegacyCompactOnly, vec![None, Some(e.layers)]);
        assert!(replies[0].0, "{}", replies[0].1);
        assert!(!replies[1].0);
        assert_eq!(out.delta_soundness, "legacy-compact-only");
        assert!(out.full_deltas.is_empty());

        let e = epoch36();
        let unset =
            MeshEpochCoordinator::bind("127.0.0.1:0", e.anchor, AdmissionPolicy::default(), vec![])
                .unwrap();
        assert!(unset.serve_epoch(0, e.delta.len(), None).is_err());
    }

    #[test]
    fn proof_replayed_under_another_envelope_is_rejected() {
        let e = epoch36();
        let kp = PqKeypair::from_seed([71; 32]);
        let refs: Vec<LayerDeltaRef<'_>> = e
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
        let blob_root = [3u8; 32];
        let ctx = multi_layer_mesh_public_digest(
            e.anchor.epoch_id,
            &kp.signer_id(),
            &blob_root,
            &e.anchor.protected_basis_root,
        );
        let (commitment, proof) = prove_bound_delta(&ctx, &refs).unwrap();
        let env = NeoDeltaEnvelope {
            epoch_id: e.anchor.epoch_id,
            base_epoch_id: e.anchor.epoch_id,
            worker_id: kp.signer_id(),
            commit_nonce: [0; 32],
            biscuit_grant: vec![],
            local_steps_k: 1,
            dataset_commit: [0; 32],
            toploc_digests: vec![],
            checkpoint_tree_root: [0; 32],
            codec: DeltaCodec::SparseLoCoTopK,
            delta_blob_root: blob_root,
            ef_residual_commit: [0; 32],
            wiregate_vec: vec![],
            zk_proof: vec![],
            full_delta: Some(FullDeltaDeclaration {
                num_layers: 36,
                commitment,
            }),
            pq_sig: kp.sign_for_tier(AssumptionTier::T1LatticePq, b"x").unwrap(),
        };
        let mode = FullDeltaMode::RequireBound(e.policy.clone());
        let check = |worker: &Digest32, env: &NeoDeltaEnvelope| {
            check_full_delta(&mode, &e.anchor, worker, env, Some(&proof), None, vec![])
        };
        check(&kp.signer_id(), &env).unwrap();
        assert!(check(&[5; 32], &env).is_err());
        let mut other_blob = env.clone();
        other_blob.delta_blob_root[0] ^= 1;
        assert!(check(&kp.signer_id(), &other_blob).is_err());
        let mut other_delta = env;
        other_delta.full_delta = Some(FullDeltaDeclaration {
            num_layers: 36,
            commitment: [4; 32],
        });
        assert!(check(&kp.signer_id(), &other_delta)
            .unwrap_err()
            .contains("different delta commitment"));
    }

    use crate::factored::{blake3_hex, FactoredSpec};
    use neo_stark::factored_delta::{commit_factored_bytes, FactoredDelta, FactoredLayer};

    const F_ROWS: usize = 4;
    const F_COLS: usize = 8;

    fn factored_mode() -> FactoredMode {
        let mut q = [0i32; F_COLS * 2];
        q[0] = 16;
        q[3] = 16;
        let raw: Vec<u8> = q.repeat(36).iter().flat_map(|v| v.to_le_bytes()).collect();
        let spec = FactoredSpec {
            layer_shapes: vec![
                LayerShape {
                    d_out: F_ROWS,
                    d_in: F_COLS,
                    basis_rank_k: 2,
                };
                36
            ],
            q_file: "q.bin".into(),
            q_blake3_hex: blake3_hex(&raw),
            scale_log2: 10,
            q_scale_log2: 4,
            max_rank: 2,
            max_layer_leak_sq: 0.0,
            max_layer_norm_sq: 0.05,
            compact_layer: 35,
            base_model: None,
        };
        let mut other = raw.clone();
        other[0] ^= 1;
        assert!(spec.with_basis(&other, F_ROWS, F_COLS).is_err());
        assert!(spec.with_basis(&raw, F_ROWS + 1, F_COLS).is_err());
        spec.with_basis(&raw, F_ROWS, F_COLS).unwrap()
    }

    fn factored_update(seed: i16) -> FactoredDelta {
        FactoredDelta {
            scale_log2: 10,
            layers: (0..36i16)
                .map(|l| FactoredLayer {
                    d_out: F_ROWS,
                    d_in: F_COLS,
                    rank: 2,
                    b_row_major: (0..8).map(|i| (i + l + seed) % 5 - 2).collect(),
                    a_row_major: (0..16)
                        .map(|i| if i % 8 < 2 { 0 } else { (i + seed) % 7 - 3 })
                        .collect(),
                })
                .collect(),
        }
    }

    struct Factored {
        kp: u8,
        compact: Vec<f64>,
        bytes: Option<Vec<u8>>,
    }

    fn honest(kp: u8, seed: i16) -> Factored {
        let d = factored_update(seed);
        Factored {
            kp,
            compact: d.corner(35, F_ROWS, F_COLS).unwrap(),
            bytes: Some(d.to_bytes().unwrap()),
        }
    }

    fn factored_identities() -> Vec<PqPublicIdentity> {
        (90..96u8)
            .map(|s| PqKeypair::from_seed([s; 32]).public_identity().clone())
            .collect()
    }

    fn run_factored(subs: &[Factored]) -> (Vec<(bool, String)>, EpochOutcome) {
        let e = epoch36();
        let policy = AdmissionPolicy::default();
        let scale = policy.q31_scale;
        let regs = factored_identities()
            .into_iter()
            .map(|identity| WorkerRegistration {
                identity,
                trust_weight: 1.0,
            })
            .collect();
        let coord = MeshEpochCoordinator::bind("127.0.0.1:0", e.anchor.clone(), policy, regs)
            .unwrap()
            .with_full_delta_mode(FullDeltaMode::RequireFactored(factored_mode()));
        let addr = coord.local_addr().unwrap();
        let peers = subs.len();
        let server =
            std::thread::spawn(move || coord.serve_epoch(peers, F_ROWS * F_COLS, Some(&e.basis)));
        let replies = subs
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let (ok, reason) = submit_worker_with_multi_layer_over_tcp(
                    addr,
                    &e.anchor,
                    scale,
                    &PqKeypair::from_seed([f.kp; 32]),
                    [i as u8 + 1; 32],
                    f.compact.clone(),
                    vec![1.01f32; WIREGATE_DIM],
                    1e-10,
                    0.05,
                    f.bytes.as_deref().map(FullDeltaWitness::Factored),
                )
                .unwrap();
                (ok, reason.unwrap_or_default())
            })
            .collect();
        (replies, server.join().unwrap().unwrap())
    }

    #[test]
    fn factored_epoch_rejects_every_update_that_does_not_match_its_commitment_or_policy() {
        let swapped = Factored {
            compact: honest(91, 3).compact,
            ..honest(91, 1)
        };
        let mut nudged = honest(92, 1);
        nudged.compact[2] += 1.0 / 1024.0;
        let missing = Factored {
            bytes: None,
            ..honest(93, 1)
        };
        let mut leaky = factored_update(1);
        leaky.layers[17].a_row_major[0] = 1;
        let leaky = Factored {
            bytes: Some(leaky.to_bytes().unwrap()),
            ..honest(94, 1)
        };
        let mut large = factored_update(1);
        large.layers[3].b_row_major.fill(500);
        let large = Factored {
            bytes: Some(large.to_bytes().unwrap()),
            ..honest(95, 1)
        };
        let (r, out) = run_factored(&[
            honest(90, 1),
            swapped,
            nudged,
            missing,
            leaky,
            large,
            honest(90, 2),
        ]);
        assert!(r[0].0, "{}", r[0].1);
        for (i, want) in [
            (1, "ErrBlobDigest"),
            (2, "ErrBlobDigest"),
            (3, "missing mandatory factored delta"),
            (4, "layer 17 leak"),
            (5, "layer 3 norm"),
            (6, "already admitted"),
        ] {
            assert!(!r[i].0 && r[i].1.contains(want), "{i}: {}", r[i].1);
        }
        assert_eq!((out.admitted, out.rejected), (1, 6));
        assert_eq!(out.full_merge.unwrap().divisor, 1);
    }

    #[test]
    fn archived_merge_is_recomputed_and_every_change_is_caught() {
        let (r, out) = run_factored(&[honest(91, 2), honest(90, 1), honest(92, 4)]);
        assert!(r.iter().all(|x| x.0), "{r:?}");
        assert_eq!(out.delta_soundness, "exact-factored-v4");
        let mode = factored_mode();
        let ids = factored_identities();
        let tier = AssumptionTier::T1LatticePq;
        let check = |a: &[ArchivedUpdate]| mode.verify_archive(622, tier, &ids, a);
        let merge = out.full_merge.clone().unwrap();
        assert_eq!(check(&out.archive).unwrap(), merge);
        assert_eq!(merge.divisor, 3);
        assert_ne!(
            check(&out.archive[..2]).unwrap().sum_digest,
            merge.sum_digest
        );

        let mut twice = out.archive.clone();
        twice[1] = twice[0].clone();
        assert!(check(&twice).unwrap_err().contains("twice"));

        let mut edited = out.archive.clone();
        *edited[0].factors.last_mut().unwrap() ^= 1;
        assert!(check(&edited).unwrap_err().contains("commitment"));

        let other = factored_update(5).to_bytes().unwrap();
        let mut forged = out.archive.clone();
        forged[0].envelope.full_delta = Some(FullDeltaDeclaration {
            num_layers: 36,
            commitment: commit_factored_bytes(&other),
        });
        forged[0].factors = other;
        assert!(check(&forged).unwrap_err().contains("signature"));
        assert!(mode.verify_archive(623, tier, &ids, &out.archive).is_err());
        assert!(mode
            .verify_archive(622, tier, &ids[..1], &out.archive)
            .unwrap_err()
            .contains("unregistered"));
    }
}
