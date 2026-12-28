# 11. Full-Delta Admission

**Claim ceiling:** `LocalDevelopmentUnreviewed`. The construction follows published results; this implementation, its parameter choice and the argument below have had no external review and are not machine-checked.

## 1. What a coordinator now requires

`neo_mesh_coordinator` refuses to start unless its spec has a `multi_layer_freivalds` policy or the operator passes `--legacy-compact-only`. With a policy, every `Reveal` must carry:

1. `envelope.full_delta = { num_layers, commitment }`, covered by the worker's PQ signature and by the phase-1 commit hash;
2. a `BoundMultiLayerProof` (`crates/neo-stark/src/bound_delta.rs`) for exactly the layers, order and shapes in the policy, bound to that commitment and to `(epoch_id, worker_id, delta_blob_root, protected_basis_root)`.

A missing declaration, missing proof, wrong layer count, wrong shape, wrong order or different commitment is rejected. The receipt records `delta_soundness` and each admitted worker's commitment.

`neo_node` bundles carry the same proof for their single matrix. `neo_verify` requires it whenever the signed envelope declares it.

### Legacy receipts

Earlier envelopes have no `full_delta` field. Their signing digest and commit hash are unchanged, so they still verify, under an explicit label:

| Label | Where | Meaning |
| :--- | :--- | :--- |
| `bound-full-delta-v3` | mesh receipt | full-delta proof required for every admitted worker |
| `bound-delta-v3` | `neo_verify` | every admitted record carries a bound proof |
| `legacy-compact-only` | mesh receipt | nothing about the full delta was checked |
| `legacy-v2-sampled-rows` | `neo_verify` | v2 proof: only the sampled rows (at most 16 per matrix) are bound to the commitment |

`neo_verify` prints a warning for the legacy label. `--require-bound-delta` turns it into a rejection.

## 2. Construction

For each layer, with `W` the quantized `d_out x d_in` delta, `Q` the `d_in x k` basis and `p = 2^64 - 2^32 + 1`:

1. **Commit.** Each row of `W` is Reed-Solomon encoded to `n = 4 * next_pow2(d_in)` points. The columns of the encoded matrix are Merkle leaves. The delta commitment hashes, in order, every layer's index, shape and column root. It does not depend on `Q`.
2. **Residual.** The prover sends `E = W * Q` in full.
3. **Combine.** Only after all layers' roots, bases and residuals are hashed, Fiat-Shamir draws `M = 3` uniform vectors `s` in `F_p^d_out` per layer. The prover sends `u = s^T W`.
4. **Open.** Only after `u` is hashed, `t = 189` column indices are drawn and opened.

The verifier checks `||E||^2` and every row norm against the budget exactly, `u * Q = s^T E`, the Merkle openings, and that the encoding of `u` agrees with `s^T` times each opened column. It rejects non-canonical field elements and any policy for which `d_in * 2^31 * max|Q|` could wrap the field.

This is the interleaved Reed-Solomon proximity test of [Ligero](https://eprint.iacr.org/2022/1608), using the unique-decoding proximity bound of [BCIKS20](https://eprint.iacr.org/2020/654).

## 3. Soundness error

Let `rho = d_in / n <= 1/4` and `delta = (1 - rho) / 2`. For a false statement, one of these must happen:

- the committed matrix is more than `delta` from the code, or some `u` is not the true combination, and all `t` openings miss it: at most `((1 + rho) / 2)^t`;
- all `M` random combinations fail to expose a far matrix or a non-zero `W * Q - E`: at most `((n + 1) / p)^M`.

`soundness_error_log2` computes the sum:

| `d_in` | `rho` | log2 error |
| ---: | ---: | ---: |
| 4096 (any power of two) | 0.25 | -128.2 |
| 12288 (`Qwen3-8B` `mlp.down_proj`) | 0.1875 | -141.8 |

These are per proof attempt. In the classical random-oracle model an attacker making `2^q` hash queries gains about `q` bits, so this is not a `2^-128` claim against an attacker who can grind. BLAKE3 collision resistance caps the binding at 128 bits classically. No quantum bound is claimed.

`formal/lean/Neo/FreivaldsSoundness.lean` contains only a pairing lemma for exact Rademacher projections; it does not cover this protocol, the commitment, or Fiat-Shamir.

## 4. Measured cost

Synthetic matrices, one thread, release build, Apple M4 Max with 36 GiB RAM, other jobs running (load average about 10). Peak memory includes the input matrices. Reproduce with `cargo run --release -p neo-stark --example bound_delta_cost -- <layers> <d_out> <d_in> <k>`.

| Layers x shape, `k` | Prove | Verify | Proof (binary) | Proof (JSON) | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 36 x (128x384), 8 | 0.45 s | 0.026 s | 10.1 MB | 27.6 MB | 30 MB |
| 36 x (256x768), 8 | 1.87 s | 0.043 s | 17.9 MB | 47.1 MB | 70 MB |
| 36 x (512x1536), 8 | 7.99 s | 0.075 s | 33.3 MB | 85.2 MB | 199 MB |
| 1 x (4096x12288), 288 | 18.9 s | 0.053 s | 16.0 MB | not measured | 478 MB |

**Extrapolation, not measured.** Multiplying the last row by 36 gives, for all 36 full-size layers at `k = 288`: about 11 minutes to prove on one thread, 2 s to verify, and a 577 MB binary proof. Holding all 36 `i32` deltas in memory needs about 7.2 GB on its own.

**The mesh cannot carry that proof today.** Frames are JSON with a 64 MiB cap. The 36 x (512x1536) proof already exceeds it. The 36 x (16x64) slices used so far take 8.9 MB. Full-size admission needs a binary or out-of-band proof transport first.

## 5. What is still not proved

- **Compact values versus full delta.** The coordinator aggregates the compact `delta_values`. Nothing proves those were derived from the committed full delta.
- **Fetched bytes.** The proof is about the committed, quantized matrix. Whoever merges a full delta must quantize the bytes they fetched, recompute `commit_full_delta`, and compare it with the admitted commitment. The archived 8B merge scripts check SHA-256 only and do not do this.
- **Declared measurements.** The FRI STARK inside `zk_proof` shows that the worker's declared leak and drift values are within budget. It does not show how they were measured. The v2 `wire_vals` input had the same limit and is no longer sent in full-delta proofs.
- **Past epochs.** Epochs 622-624 checked 36 per-layer `16x64` slices with the v2 proof, not full `4096x12288` layers. No real-weight epoch has run with the v3 proof.
