# 12. Exact Factored Merge

**Claim ceiling:** `LocalDevelopmentUnreviewed`. No external review, no machine-checked proof, and no training epoch has run in this mode. The updates measured below are synthetic. Section 3 adds them to real base weights.

## 1. What it adds

[Full-delta admission](11-FULL-DELTA-ADMISSION.md) proves a leak bound for a committed update, but nothing tied that update to the values that were merged. For low-rank updates there is a simpler way: send the factors and recompute.

A worker's update for each layer is `W = B * A * 2^-scale`, with `B` and `A` stored as `i16`. Projecting out the protected basis changes only `A`, and norm clipping changes only `B`, so a clipped, projected LoRA update still has this form. The commitment is a BLAKE3 hash of the encoded factors.

With a `factored_delta` policy in the spec, the coordinator:

1. checks the factors against the commitment covered by the worker's PQ signature and phase-1 commit hash;
2. checks shape, rank, scale, `||W||^2` and `||W * Q||^2` for every layer;
3. derives the compact values from the committed factors. Workers no longer send them;
4. admits each worker at most once;
5. sums all admitted updates in exact integers and records a digest of the sum, the divisor and the leak of the average.

Products and sums are exact integers. The leak and norm totals are rounded once, to `f64`, before comparison with the budget. There is no sampling and no soundness error beyond BLAKE3 collision resistance and the signatures.

The policy, including the hash of the basis file, is part of `protected_basis_root`, so a worker and a coordinator with different policies cannot complete an epoch.

## 2. Checking a merge without the coordinator

The coordinator writes each admitted worker's signed envelope and factors to `<receipt>.updates/`. Anyone with the spec, basis file, receipt and that folder can run:

```bash
neo_full_merge mesh_spec.json mesh_receipt.json mesh_receipt.updates
```

It checks every signature, commitment and budget, recomputes the sum, and fails if anything differs. `neo_worker.factored_delta.VerifiedMerge` does the numeric part in Python and yields the averaged layers only after the sum matches the receipt.

## 3. Checking the published weights

The policy can also name a base model: a fingerprint of its weights and one tensor name per layer.

```json
"base_model": { "root_hex": "...", "tensor_names": ["model.layers.0.mlp.down_proj.weight", "..."] }
```

`neo_full_merge --model-root <dir>` prints the fingerprint of a folder of `safetensors` files. It covers every tensor's name, type, shape and bytes, and does not depend on how tensors are split into files. It is part of the policy digest, so every worker signs for the same base.

```bash
neo_full_merge spec.json receipt.json receipt.updates --base base_dir --write new_dir
neo_full_merge spec.json receipt.json receipt.updates --base base_dir --final published_dir --final-root <hex>
```

The first writes the merged model. The second recomputes it and fails if any published tensor differs. Named tensors must equal base plus average; every other tensor must equal the base. Each weight is computed as `f64(base) + sum * 2^-scale / N`, rounded to `f32`, then to `bfloat16`, with ties to even at each step. These are fixed IEEE operations with no accumulation, so the order of work does not matter.

**Rounding undoes most of the leak bound.** The checker also reports leak and norm for the weights as rounded. On `Qwen3-4B` base weights with four synthetic updates (36 layers of `2560x9728`, rank 32, basis rank 288), rounding changed about a third of the weights in each layer:

| Largest over 36 layers | Average before rounding | Published `bfloat16` weights |
| :--- | ---: | ---: |
| Leak `\|\|W * Q\|\|^2` | 1.7e-10 | 3.6e-4 |
| Norm `\|\|W\|\|^2` | 0.031 | 0.030 |

So about 1.2% of the published change lies in the protected directions, against 3% for a random change of the same size. The leak budget applies before rounding; the rounded figure is reported and not limited. The archived 8B receipts also measure leak before rounding. Their benchmark scores were measured on rounded weights.

The 4B check read 8.0 GB of weights and used up to 1.9 GB of memory. It took 8 to 21 s with the files cached, and up to 4 minutes when they had to come from a busy disk. PyTorch gave the same `bfloat16` values on the three layers compared. Flipping one bit of one published weight made the check fail.

## 4. Measured cost of the merge

Four workers, 36 layers of `4096x12288`, update rank 32, protected basis rank 288 (the shapes of `Qwen3-8B` `mlp.down_proj`). Synthetic weights, loopback TCP, release build, up to 8 threads, Apple M4 Max with other jobs running.

| Step | Result |
| :--- | ---: |
| Factors per worker | 37.7 MB |
| Submit and admit one worker | 0.4 to 0.6 s |
| Coordinator merge | 6.7 s |
| `neo_full_merge`, all four workers | 8.0 s, 1.34 GB peak memory |
| `VerifiedMerge` in Python | 18.2 s |
| Largest layer leak of the average | 1.7e-10 |

For comparison, the general proof at this size is extrapolated, not measured, at about 12 minutes on one thread and 737 MB per worker.

Frames are JSON with base64 factors under the 64 MiB cap, which fits rank 42 at these shapes.

## 5. Limits

- **Low-rank updates only.** Full-rank updates still need the general proof, whose compact values remain unbound.
- **Nothing is hidden.** Everyone with the archive can read each worker's update. The general proof is not zero-knowledge either.
- **The full merge is a plain average.** Clipped gossip applies only to the compact values. A bad but in-budget update is limited by the norm budget, not removed.
- **Omission.** The receipt shows who was merged. It does not show who was refused or ignored.
- **Final weights.** Only `safetensors` weights are checked, and updated tensors must be `bfloat16`. Config, tokenizer and code files are not. The check does not show that the base model is a good one, only that it is the one named in the policy.
- **Basis.** The leak is relative to the basis in the policy. Nothing here shows how that basis was chosen.
- **Archived epochs.** The Modal scripts for past epochs do not use this path. They now stop on a delta hash mismatch, where they used to record it and merge anyway. No promoted epoch had a mismatch.
