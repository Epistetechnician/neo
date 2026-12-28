# 11. Full-Delta Admission

**Claim ceiling:** `LocalDevelopmentUnreviewed`. The construction follows published results; this implementation, its parameter choice and the argument below have had no external review and are not machine-checked.

## 1. What a coordinator now requires

`neo_mesh_coordinator` refuses to start unless its spec has a `factored_delta` policy ([12](12-EXACT-FACTORED-MERGE.md)), a `multi_layer_freivalds` policy, or the operator passes `--legacy-compact-only`. With a `multi_layer_freivalds` policy, every `Reveal` must carry:

1. `envelope.full_delta = { num_layers, commitment }`, covered by the worker's PQ signature and by the phase-1 commit hash;
2. a `BoundMultiLayerProof` (`crates/neo-stark/src/bound_delta.rs`) for exactly the layers, order and shapes in the policy, bound to that commitment and to `(epoch_id, worker_id, delta_blob_root, protected_basis_root)`.

A missing declaration, missing proof, wrong layer count, wrong shape, wrong order or different commitment is rejected. The receipt records `delta_soundness` and each admitted worker's commitment.

`neo_node` bundles carry the same proof for their single matrix. `neo_verify` requires it whenever the signed envelope declares it.

### Legacy receipts

Earlier envelopes have no `full_delta` field. Their signing digest and commit hash are unchanged, so they still verify, under an explicit label:

| Label | Where | Meaning |
| :--- | :--- | :--- |
| `exact-factored-v4` | mesh receipt | every admitted worker's factors were checked and merged exactly |
| `bound-full-delta-v3` | mesh receipt | full-delta proof required for every admitted worker |
| `bound-delta-v3` | `neo_verify` | every admitted record carries a bound proof |
| `legacy-compact-only` | mesh receipt | nothing about the full delta was checked |
| `legacy-v2-sampled-rows` | `neo_verify` | v2 proof: only the sampled rows (at most 16 per matrix) are bound to the commitment |

`neo_verify` prints a warning for the legacy label. `--require-bound-delta` turns it into a rejection.

## 2. Construction

For each layer, with `W` the quantized `d_out x d_in` delta, `Q` the `d_in x k` basis and `p = 2^64 - 2^32 + 1`:

1. **Commit.** Each row of `W` is Reed-Solomon encoded to `n = 4 * next_pow2(d_in)` points. The columns of the encoded matrix are Merkle leaves. The delta commitment hashes, in order, every layer's index, shape and column root. It does not depend on `Q`.
2. **Residual.** The prover sends `E = W * Q` in full.
3. **Range.** Only after all layers' roots, bases and residuals are hashed, Fiat-Shamir draws `R = 136` random 0/1 subsets of the `d_in` columns per layer. The prover sends `Z = W * C`, each row's sum over each subset.
4. **Combine.** Only after `Z` is hashed, `M = 3` uniform vectors `s` in `F_p^d_out` are drawn. The prover sends `u = s^T W`.
5. **Open.** Only after `u` is hashed, `t = 189` column indices are drawn and opened.

The verifier checks `||E||^2` and every row norm against the budget exactly, every `|Z|` against `B = d_in * 2^31`, `u * Q = s^T E`, `u * C = s^T Z`, the Merkle openings, and that the encoding of `u` agrees with `s^T` times each opened column. It rejects non-canonical field elements and any policy with `2 * B * max_j ||Q_j||_1 >= p / 2`.

**Why the range step is there.** The commitment fixes a matrix over `F_p`, and field equality alone says nothing about integers. If an entry's centered value exceeds `2B`, two subsets differing only in that column cannot both sum to at most `B`, so each random subset exposes it with probability at least 1/2. Otherwise `|W| <= 2B`, no product can wrap, and `W * Q = E` holds over the integers. An honest `i32` matrix always passes. The step does not show that entries are `i32`, only that they are at most `2B` in size, which is what the leak budget needs.

This is the interleaved Reed-Solomon proximity test of [Ligero](https://eprint.iacr.org/2022/1608), using the unique-decoding proximity bound of [BCIKS20](https://eprint.iacr.org/2020/654).

## 3. Soundness error

Let `rho = d_in / n <= 1/4` and `delta = (1 - rho) / 2`. For a false statement, one of these must happen:

- the committed matrix is more than `delta` from the code, or some `u` is not the true combination, and all `t` openings miss it: at most `((1 + rho) / 2)^t`;
- all `M` random combinations fail to expose a far matrix, a non-zero `W * Q - E` or a non-zero `W * C - Z`: at most `((n + 1) / p)^M`;
- an entry larger than `2B` escapes all `R` subsets: at most `2^-R`.

`soundness_error_log2` computes the sum:

| `d_in` | `rho` | log2 error |
| ---: | ---: | ---: |
| 4096 (any power of two) | 0.25 | -128.1 |
| 12288 (`Qwen3-8B` `mlp.down_proj`) | 0.1875 | -136.0 |

These are per proof attempt. In the classical random-oracle model an attacker making `2^q` hash queries gains about `q` bits, so this is not a `2^-128` claim against an attacker who can grind. BLAKE3 collision resistance caps the binding at 128 bits classically. No quantum bound is claimed.

`formal/lean/Neo/FreivaldsSoundness.lean` contains only a pairing lemma for exact Rademacher projections; it does not cover this protocol, the commitment, or Fiat-Shamir.

## 4. Measured cost

Synthetic matrices, one thread, release build, Apple M4 Max with 36 GiB RAM, other jobs running (load average about 5). Peak memory includes the input matrices and serializing the proof to JSON. Reproduce with `cargo run --release -p neo-stark --example bound_delta_cost -- <layers> <d_out> <d_in> <k>`.

| Layers x shape, `k` | Prove | Verify | Proof (binary) | Proof (JSON) | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 36 x (128x384), 8 | 0.49 s | 0.051 s | 15.1 MB | 31.4 MB | 70 MB |
| 36 x (256x768), 8 | 2.02 s | 0.087 s | 27.9 MB | 54.8 MB | 132 MB |
| 36 x (512x1536), 8 | 8.38 s | 0.164 s | 53.4 MB | 100.9 MB | 314 MB |
| 1 x (4096x12288), 288 | 19.9 s | 0.072 s | 20.5 MB | 23.0 MB | 504 MB |

**Extrapolation, not measured.** Multiplying the last row by 36 gives, for all 36 full-size layers at `k = 288`: about 12 minutes to prove on one thread, 2.6 s to verify, and a 737 MB binary proof. Holding all 36 `i32` deltas in memory needs about 7.2 GB on its own.

**The mesh cannot carry that proof today.** Frames are JSON with a 64 MiB cap. The 36 x (512x1536) proof already exceeds it. The 36 x (16x64) slices used so far take 9.4 MB. Full-size admission needs a binary or out-of-band proof transport first.

## 5. What is still not proved

- **Compact values versus full delta.** The coordinator aggregates the compact `delta_values`. Nothing proves those were derived from the committed full delta. Low-rank updates can use the [exact factored merge](12-EXACT-FACTORED-MERGE.md), which closes this gap.
- **Fetched bytes.** The proof is about the committed, quantized matrix. Its integer leak bound does not depend on this step, but its link to real delta bytes does. Whoever merges a full delta must quantize the bytes they fetched, recompute `commit_full_delta`, and compare it with the admitted commitment. The archived 8B merge scripts check SHA-256 only and do not do this. They stop if it does not match.
- **Declared measurements.** The FRI STARK inside `zk_proof` shows that the worker's declared leak and drift values are within budget. It does not show how they were measured. The v2 `wire_vals` input had the same limit and is no longer sent in full-delta proofs.
- **Past epochs.** Epochs 622-624 checked 36 per-layer `16x64` slices with the v2 proof, not full `4096x12288` layers. No real-weight epoch has run with the v3 proof.
