#![forbid(unsafe_code)]

use neo_stark::bound_delta::{
    prove_bound_delta, soundness_error_log2, verify_bound_delta, BoundDeltaPolicy,
    BoundLayerPolicy, LayerShape,
};
use neo_stark::freivalds::LayerDeltaRef;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse())
        .collect::<Result<_, _>>()?;
    let [layers, d_out, d_in, k] = args[..] else {
        return Err("usage: bound_delta_cost <layers> <d_out> <d_in> <rank_k>".into());
    };
    if k == 0 || k >= d_in {
        return Err("rank_k must be in 1..d_in".into());
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let deltas: Vec<Vec<i32>> = (0..layers)
        .map(|_| {
            (0..d_out * d_in)
                .map(|i| {
                    if i % d_in < k {
                        0
                    } else {
                        (next() % 4097) as i32 - 2048
                    }
                })
                .collect()
        })
        .collect();
    let mut q = vec![0i32; d_in * k];
    for j in 0..k {
        q[j * k + j] = 64;
    }
    let refs: Vec<LayerDeltaRef<'_>> = deltas
        .iter()
        .map(|d| LayerDeltaRef {
            d_out,
            d_in,
            basis_rank_k: k,
            delta_row_major: d,
            q_row_major: &q,
        })
        .collect();
    let policy = BoundDeltaPolicy {
        layers: vec![
            BoundLayerPolicy {
                shape: LayerShape {
                    d_out,
                    d_in,
                    basis_rank_k: k,
                },
                q_row_major: q.clone(),
            };
            layers
        ],
        max_layer_leak_sq: 0,
        max_row_leak_sq: 0,
    };
    let context = [1u8; 32];
    let t = Instant::now();
    let (commitment, proof) = prove_bound_delta(&context, &refs)?;
    let prove_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    verify_bound_delta(&proof, &context, &commitment, &policy)?;
    let verify_s = t.elapsed().as_secs_f64();
    println!(
        "layers={layers} d_out={d_out} d_in={d_in} k={k} delta_i32_bytes={} prove_s={prove_s:.3} verify_s={verify_s:.3} proof_bincode_bytes={} proof_json_bytes={} log2_soundness_error={:.2}",
        layers * d_out * d_in * 4,
        bincode::serialized_size(&proof)?,
        serde_json::to_vec(&proof)?.len(),
        soundness_error_log2(d_in)?
    );
    Ok(())
}
