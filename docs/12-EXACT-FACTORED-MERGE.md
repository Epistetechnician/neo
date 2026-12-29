# 12. Exact Factored Merge

**Claim ceiling:** `LocalDevelopmentUnreviewed`. No external review and no machine-checked proof. One small training epoch has run in this mode (section 5). The updates measured in sections 3 and 4 are synthetic. Section 3 adds them to real base weights.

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

The policy can also name a base model: a fingerprint of its weights, one tensor name per layer, and a leak limit for the published weights.

```json
"base_model": { "root_hex": "...", "tensor_names": ["model.layers.0.mlp.down_proj.weight", "..."],
                "max_final_leak_sq": 1e-5 }
```

`neo_full_merge --model-root <dir>` prints the fingerprint of a folder of `safetensors` files. It covers every tensor's name, type, shape and bytes, and does not depend on how tensors are split into files. It is part of the policy digest, so every worker signs for the same base.

```bash
neo_full_merge spec.json receipt.json receipt.updates --base base_dir --write new_dir
neo_full_merge spec.json receipt.json receipt.updates --base base_dir --final published_dir --final-root <hex>
```

The first writes the merged model. The second recomputes it and fails if any published tensor differs. Named tensors must equal base plus average, rounded as below; every other tensor must equal the base.

### Rounding

Rounding each weight to the nearest `bfloat16` value puts part of the change back into the protected directions. The published weights are therefore rounded so that these errors cancel. For each row, with target `t = f64(base) + sum * 2^-scale / N`:

1. Round every weight to nearest: `f64` to `f32` to `bfloat16`, ties to even. Track `g`, the sum of `error_j * Q_j`.
2. Order weights by the exponent of that value, largest first, then by index.
3. Visit weights in that order with strength `m` = 10 and 100 over the whole row, then 1e3, 1e4, 1e5 and 1e6 over the last quarter. For weight `j`, let `h = g . Q_j - error_j * |Q_j|^2` and re-round `t_j - m * h / (1 + m * |Q_j|^2)`, moving at most 8 steps from the target. Update `g`.

A low strength first fixes most of the leak where it costs little. The high strengths then use the finest weights to remove what is left. Dot products use eight running sums, added in order, so the result is fixed by IEEE arithmetic and the checker reproduces it bit for bit. A publisher cannot choose a different rounding. A second implementation in `python/tests/test_factored_merge.py` gives the same bits.

`neo_full_merge` measures the leak of the rounded change, `published - base`, and fails if any layer is over `max_final_leak_sq`.

### Measured

`Qwen3-4B` base weights, 36 layers of `2560x9728`, four synthetic rank-32 updates. The protected basis of each layer is the top 288 directions of its own `down_proj` inputs on 4,096 tokens. The two rounding rows are ranges over the eight layers compared (0, 5, 10, 15, 20, 25, 30, 35).

| | Leak per layer | Total change per layer |
| :--- | ---: | ---: |
| Average before rounding | 1.7e-10 | 0.031 |
| Nearest rounding | 2.3e-4 to 3.3e-4 | 0.026 to 0.029 |
| Cancelling rounding | 2.4e-8 to 2.2e-7 | 0.029 to 0.034 |
| Cancelling rounding, worst of all 36 | 3.6e-6 | 0.042 |

On 1,024 tokens not used for the basis, the output change that passes through the protected directions fell 6 to 76 times compared with nearest rounding. The total output change stayed about the same, because these synthetic updates act mostly outside the protected directions. No benchmark was run on that model. Section 5 has one for a trained update.

Writing the 4B model took 117 s and checking it 144 s, with 2.0 GB peak memory and up to 8 threads on a busy M4 Max. The 8B shapes have about twice as many weights.

The archived 8B receipts measure leak before nearest rounding, so their leak figures do not describe the published weights. Their benchmark scores were measured on rounded weights.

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

## 5. A trained epoch

`benchmarks/b6_multihost_wan/exact_epoch.py` trains with the recipe of the 8B GSM8K epochs, saves each worker's factors in this format, runs the mesh, writes the final weights with `neo_full_merge`, and scores that folder only after `neo_full_merge --final` accepts it. `modal_8b_exact_epoch.py` runs the same steps for `Qwen3-8B-Base` on Modal. It has not been run.

One run on `Qwen3-1.7B-Base` (28 layers of `2048x6144`), on one Apple M4 Max: four workers with 160 GSM8K training problems each, update rank 32, protected rank 256, one seed. All 1,319 GSM8K test problems, greedy, up to 192 new tokens.

| | Base | Published weights | Same merge, nearest rounding |
| :--- | ---: | ---: | ---: |
| GSM8K accuracy, last answer in the text | 13.3% | 68.4% | 68.3% |
| Leak per layer, median / worst | | 2.1e-7 / 2.2e-6 | 7.4e-4 / 1.2e-3 |
| KL from base on the protected prompts | | 0.0019 | 0.0016 |
| KL from base on 24 worked GSM8K training problems | | 0.0544 | 0.0541 |

- **The rounding cost no measurable accuracy.** Published minus nearest is +0.08 points, with a 95% interval of ±0.71.
- **It gave no measurable behavioural benefit here either.** The leak fell more than 500 times, but KL on the protected prompts did not fall. An update outside the protected directions of one layer still changes the inputs of later layers, and that effect is larger than the rounding leak.
- **The jump in accuracy is not better maths.** The score needs an answer marked `####` within 192 tokens. In a separate sample of 256 problems, the base model did not reach one in 86% of cases.

The first 320 problems were run again with 512 tokens, also counting any final number:

| 320 problems | Base | Published weights | Difference, 95% interval |
| :--- | ---: | ---: | ---: |
| Marked answer within 192 tokens | 14.1% | 69.4% | +55.3 ± 5.7 points |
| Any final number within 512 tokens | 78.1% | 72.8% | -5.3 ± 5.4 points |

The update taught the model to answer briefly in the required format, and may have made it slightly worse at the problems. `exact_epoch.py` now reports both scores. The archived 8B GSM8K epochs used the same 192-token limit and marked answers. Epoch 618 has since been scored the second way: the base model gets 87.5% and epoch 618 56.1%. Its gain had the same cause. See [`epoch618_recheck`](../benchmarks/b6_multihost_wan/epoch618_recheck/README.md). The other epochs have not been rechecked.

Scores are in `benchmarks/b6_multihost_wan/epoch627_qwen3_1p7b/`.

Merging, signing and writing the final weights took 41 s. The largest layer leak before rounding was 1.5e-8. It comes from storing the factors as `i16`.

## 6. Limits

- **Low-rank updates only.** Full-rank updates still need the general proof, whose compact values remain unbound.
- **Nothing is hidden.** Everyone with the archive can read each worker's update. The general proof is not zero-knowledge either.
- **The full merge is a plain average.** Clipped gossip applies only to the compact values. A bad but in-budget update is limited by the norm budget, not removed.
- **Omission.** The receipt shows who was merged. It does not show who was refused or ignored.
- **Leak after rounding.** It is small, not zero, and depends on the weights and the basis. Loading the published weights in another format rounds them again and is not covered.
- **Final weights.** Only `safetensors` weights are checked, and updated tensors must be `bfloat16`. Config, tokenizer and code files are not. The check does not show that the base model is a good one, only that it is the one named in the policy.
- **Basis.** The leak is relative to the basis in the policy. Nothing here shows how that basis was chosen.
- **Worker keys.** Both scripts here use development keys held by one operator, and sign after training. The signatures do not show that separate parties trained the updates.
- **Archived epochs.** The Modal scripts for past epochs do not use this path. They now stop on a delta hash mismatch, where they used to record it and merge anyway. In epoch 618, worker 3's rebuilt update did not match its original hash. It was accepted because its LoRA-B file matched. The receipt records both hashes.
