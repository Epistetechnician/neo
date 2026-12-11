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
use neo_stark::StarkUpdateProofEngine;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(60);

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
/// 7-stage admission pipeline with 102-bit FRI STARK verification, and aggregating the epoch.
pub struct MeshEpochCoordinator {
    listener: TcpListener,
    anchor: EpochAnchor,
    state: Arc<Mutex<SharedCoordinatorState>>,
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
        })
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
            handles.push(std::thread::spawn(move || {
                handle_peer(stream, &anchor, &state)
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
    let (envelope, delta_values) = match read_frame(&mut stream)? {
        MeshFrame::Reveal {
            envelope,
            delta_values,
        } => (envelope, delta_values),
        _ => return Err(MeshError::Protocol("expected Reveal".into())),
    };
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

    write_frame(
        &mut stream,
        &MeshFrame::Reveal {
            envelope: env,
            delta_values,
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
}
