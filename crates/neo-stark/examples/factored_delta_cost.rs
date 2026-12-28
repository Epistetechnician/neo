#![forbid(unsafe_code)]

use neo_stark::bound_delta::LayerShape;
use neo_stark::factored_delta::{
    commit_factored_bytes, FactoredDelta, FactoredLayer, FactoredLayerPolicy, FactoredPolicy,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse())
        .collect::<Result<_, _>>()?;
    let [layers, d_out, d_in, rank, k, workers] = args[..] else {
        return Err(
            "usage: factored_delta_cost <layers> <d_out> <d_in> <rank> <basis_k> <workers>".into(),
        );
    };
    if k == 0 || k >= d_in {
        return Err("basis_k must be in 1..d_in".into());
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 2049) as i16 - 1024
    };
    let deltas: Vec<FactoredDelta> = (0..workers)
        .map(|_| FactoredDelta {
            scale_log2: 36,
            layers: (0..layers)
                .map(|_| FactoredLayer {
                    d_out,
                    d_in,
                    rank,
                    b_row_major: (0..d_out * rank).map(|_| next()).collect(),
                    a_row_major: (0..rank * d_in)
                        .map(|i| if i % d_in < k { 0 } else { next() })
                        .collect(),
                })
                .collect(),
        })
        .collect();
    let mut q = vec![0i32; d_in * k];
    for j in 0..k {
        q[j * k + j] = 1 << 20;
    }
    let policy = FactoredPolicy {
        layers: vec![
            FactoredLayerPolicy {
                shape: LayerShape {
                    d_out,
                    d_in,
                    basis_rank_k: k,
                },
                q_row_major: q,
            };
            layers
        ],
        scale_log2: 36,
        q_scale_log2: 20,
        max_rank: rank,
        max_layer_leak_sq: 0.0,
        max_layer_norm_sq: 1.0,
    };
    let bytes = deltas[0].to_bytes()?;
    let t = Instant::now();
    let commitment = commit_factored_bytes(&bytes);
    let parsed = FactoredDelta::from_bytes(&bytes)?;
    policy.verify(&parsed)?;
    let verify_s = t.elapsed().as_secs_f64();
    let refs: Vec<&FactoredDelta> = deltas.iter().collect();
    let t = Instant::now();
    let merge = policy.merge(&refs)?;
    println!(
        "layers={layers} d_out={d_out} d_in={d_in} rank={rank} k={k} workers={workers} artifact_bytes={} verify_one_s={verify_s:.3} merge_all_s={:.3} commitment={:02x?} sum={:02x?}",
        bytes.len(),
        t.elapsed().as_secs_f64(),
        &commitment[..4],
        &merge.sum_digest[..4]
    );
    Ok(())
}
