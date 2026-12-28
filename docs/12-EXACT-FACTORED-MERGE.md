# 12. Exact Factored Merge

**Claim ceiling:** `LocalDevelopmentUnreviewed`. No external review, no machine-checked proof, and no real-weight epoch has run in this mode. The measurements below use synthetic weights.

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

## 3. Measured cost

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

## 4. Limits

- **Low-rank updates only.** Full-rank updates still need the general proof, whose compact values remain unbound.
- **Nothing is hidden.** Everyone with the archive can read each worker's update. The general proof is not zero-knowledge either.
- **The full merge is a plain average.** Clipped gossip applies only to the compact values. A bad but in-budget update is limited by the norm budget, not removed.
- **Omission.** The receipt shows who was merged. It does not show who was refused or ignored.
- **Final weights.** The digest covers the integer sum. Adding it to the base weights and rounding to `bfloat16` is not covered.
- **Basis.** The leak is relative to the basis in the policy. Nothing here shows how that basis was chosen.
- **Archived epochs.** The Modal scripts for past epochs do not use this path. They now stop on a delta hash mismatch, where they used to record it and merge anyway. No promoted epoch had a mismatch.
