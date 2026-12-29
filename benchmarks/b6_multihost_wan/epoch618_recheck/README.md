# Epoch 618 recheck

**The GSM8K gain on the epoch 618 receipt is not better maths.** It comes from a 192-token answer limit. A padding bug in the scorer also shifted both recorded scores. With 512 tokens, epoch 618 scores far below the base model. The receipt is unchanged. Its hashes, signatures and settlement are not affected, but its `Promote` decision rested on these scores.

`Qwen3-8B-Base` against epoch 618 on all 1,319 GSM8K test problems. One sampled answer each, temperature 0.8, top-p 0.95. Intervals are 95%, paired by problem.

| Test | Base | Epoch 618, rebuilt | Saved average (`W_618` in later runs) |
| :--- | ---: | ---: | ---: |
| Marked answer within 192 tokens | 35.4% | 48.1% (+12.7 ± 3.3) | 42.9% (+7.5 ± 3.2) |
| Any final number, 512 tokens, cut before made-up problems | 87.5% | 56.1% (-31.4 ± 2.9) | 49.9% (-37.6 ± 3.1) |
| Any final number, 512 tokens, whole text | 87.2% | 44.9% (-42.3 ± 3.0) | 47.5% (-39.7 ± 3.1) |

## What went wrong

- **The limit cut the base model off.** 59% of its answers had no marked answer within 192 tokens, against 3% for epoch 618. Epoch 618 gives an answer with no working 53% of the time, against 1% for the base model.
- **Prompts were padded on the wrong side.** `modal_8b_governor.py` and `modal_8b_wan_worker.py` never set `padding_side="left"`, so every prompt but the longest in a batch had filler between the question and the answer. The original software versions with that bug give nearly the receipt's scores. Correct padding lowers both models' scores and still shows a small gain (+4.1 points), so the bug explains the recorded levels, not the gain itself.

Replay of the original scorer, first 160 problems, two answers each. The receipt has 49.1% and 54.7% on 1,000 problems.

| Software | Padding | Base | Epoch 618, rebuilt |
| :--- | :--- | ---: | ---: |
| torch 2.5.1, transformers 4.57.6 | right, as in the original | 49.4% | 57.2% |
| torch 2.5.1, transformers 4.57.6 | left, correct | 38.4% | 42.5% |
| Colab default versions | right | 10.3% | 16.2% |
| Colab default versions | left, correct | 37.5% | 42.2% |

## Limits

- **Worker 3 is approximate.** Workers 0 to 2 match the receipt. Worker 3's saved `deltas_w3.npy` matches neither hash on the receipt and is about four hours older than the other files. The original merge rebuilt worker 3 from `lora_b_w3.pt`, which does match. That rebuild is unstable: repeating it in `fp16` instead of `bf16` changed the update by a median of 53%.
- **The saved average is a different model from the one scored.** In the one layer compared, `delta_618_mean.npy` equals the mean of the four saved files, including the older worker 3 file. It does not use the approximate rebuild, and it drops as well.
- **The base model was quantized to 8 bits** to fit a T4, identically in all three columns. The updates were kept in 32 bits.
- **One operator, one run.** `LocalDevelopmentUnreviewed`.
- **Not rechecked:** other GSM8K epochs, MATH results, and results that start from `W_618`.

## Files

`report.py` recomputes both tables from the saved answers and needs no GPU:

```bash
python3 benchmarks/b6_multihost_wan/epoch618_recheck/report.py
```

`compress.py`, `adapters.py`, `sample.py` and `replay.py` are the scripts that ran on a Colab T4, reformatted since. Their paths are for that machine. `replay_old.jsonl.gz` has the replay on the original versions, `replay.jsonl.gz` the one on Colab's.
