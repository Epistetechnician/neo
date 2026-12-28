#![forbid(unsafe_code)]

use neo_protocol::{
    compute_commit_hash, envelope_signing_digest, hash_domain, merkle_root, quantize_wiregate_q31,
    DeltaCodec, NeoDeltaEnvelope, PqSignature, PqSignatureScheme, WIREGATE_DIM,
};
use serde_json::json;

fn main() {
    let empty_b3 = hex::encode(blake3::hash(b"").as_bytes());
    let short_b3 = hex::encode(blake3::hash(b"neo-protocol-v1").as_bytes());
    let big_input: Vec<u8> = (0..5000usize).map(|i| (i % 251) as u8).collect();
    let big_b3 = hex::encode(blake3::hash(&big_input).as_bytes());
    let dom_b3 = hex::encode(hash_domain(b"neo.v1.test", b"hello-neo"));

    let worker_id = [0x11u8; 32];
    let delta_blob_root = [0x22u8; 32];
    let commit_nonce = [0x33u8; 32];
    let commit = hex::encode(compute_commit_hash(
        &worker_id,
        42,
        &delta_blob_root,
        &commit_nonce,
    ));

    let leaves = vec![[0x01u8; 32], [0x02u8; 32], [0x03u8; 32]];
    let mroot = hex::encode(merkle_root(&leaves));

    let wg_vec: Vec<f32> = (0..WIREGATE_DIM)
        .map(|i| ((i as f32) - 32.0) / 64.0)
        .collect();
    let wg_q31 = quantize_wiregate_q31(&wg_vec, 1_000_000.0).expect("quantize");

    let env = NeoDeltaEnvelope {
        epoch_id: 42,
        base_epoch_id: 40,
        worker_id,
        commit_nonce,
        biscuit_grant: b"neo-grant-epoch-42".to_vec(),
        local_steps_k: 128,
        dataset_commit: [0x44u8; 32],
        toploc_digests: vec![[0x55u8; 32], [0x66u8; 32]],
        checkpoint_tree_root: [0x77u8; 32],
        codec: DeltaCodec::SparseLoCoTopK,
        delta_blob_root,
        ef_residual_commit: [0x88u8; 32],
        wiregate_vec: wg_vec,
        zk_proof: vec![0x99u8; 48],
        full_delta: None,
        pq_sig: PqSignature {
            scheme: PqSignatureScheme::Ed25519MlDsa65,
            signer_id: worker_id,
            ed25519_sig: None,
            ml_dsa_65_sig: None,
            slh_dsa_128f_sig: None,
        },
    };
    let env_digest = hex::encode(envelope_signing_digest(&env).expect("envelope digest"));

    let out = json!({
        "blake3_empty": empty_b3,
        "blake3_short": short_b3,
        "blake3_5000": big_b3,
        "domain_test": dom_b3,
        "commit_hash_epoch42": commit,
        "merkle_root_3leaves": mroot,
        "wiregate_q31": wg_q31,
        "envelope_signing_digest": env_digest,
    });
    println!("{}", serde_json::to_string_pretty(&out).expect("json"));
}
