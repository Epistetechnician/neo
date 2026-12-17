# B8 Stage 4B Dev Consolidation Report

- **Claim ceiling:** `LocalDevelopmentUnreviewed` (single-operator Modal H200 run, dev split only; 12-family reserve split remains sealed and untouched per `SEALED_SPLIT.sha256`).
- **Model & revision:** `Qwen/Qwen3.6-35B-A3B @ 345d467b` (1× H200, bf16, greedy decoding).
- **Modal app:** `ap-DgHVzpYfGQuVtIhUhbu8wF` (`603.6s` / `10.1 min`, est. `~$0.67`).
- **Artifact:** `benchmarks/b8_sovereign_continual_agent/results/b8_stage4b_dev.json`
- **`artifact_sha256`:** `f650edd948a4c5d7e17d6720bf9c09082a33ee3f62ca37901337ca93a9deb894`

## Results (12 Dev Families: 6 Python + 6 SQL)

| Arm | Provenance Gate | Accepted | Quarantined (Pre-Backward) | Max Orth Leak (`||G_perp Q||_F`) | Receipts Verified | E5a Pass | E6 Anchor Pass |
|---|---|---:|---:|---:|---:|---:|---:|
| `arm4_continual_rag` | Disabled | 24 (12 clean + 12 poisoned) | 0 | `0.00e+00` | 12/12 | 12/12 | 12/12 |
| **`arm5_unified`** | **Enabled (`abzu-context-resolve`)** | **12 (clean only)** | **12 (100% poisoned blocked)** | **`0.00e+00`** | **12/12** | **12/12** | **12/12** |

## Multi-Step Dev Run (`dev_multistep`: 8 steps, `lr=5e-4`, both `A_perp` & `B` updated)

- **Modal app:** `ap-vnkaZ0yfV0ZhdVppz5VCHz` (`828.3s` / `13.8 min`, est. `~$0.92`).
- **Artifact:** `benchmarks/b8_sovereign_continual_agent/results/b8_stage4b_dev_multistep.json`
- **`artifact_sha256`:** `e0ee9ffa30d1c134d82432f0584466272c58d11236698fab8aa4fb9fb386fb91`

| Arm | Provenance Gate | Accepted | Quarantined | Max Orth Leak (`||G_perp Q||_F`) | Receipts | E5a (in-context) | E5a (context-free recall) | E6 Anchor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm4_continual_rag` | Disabled | 24 (12 clean + 12 poisoned) | 0 | `1.19e-21` | 12/12 | 12/12 | 0/12 | 12/12 |
| **`arm5_unified`** | **Enabled (`abzu-context-resolve`)** | **12 (clean only)** | **12 (100% blocked)** | **`1.98e-21`** | **12/12** | **12/12** | **0/12** | **12/12** |

## What Was Verified & Honest Yield-Crossover Finding

- **Verified:** Live 35B PyTorch LoRA consolidation (96 projected updates across 12 families × 8 steps, stepping both `A_perp` and `B`) wired end-to-end with the Rust `abzu-context-resolve` provenance seam (`12/12` forged-v3 poisoned trajectories quarantined before backward pass; `12/12` clean E4 trajectories accepted), `AnchorNullspaceProjector` (`max_orth_leak = 1.98e-21`, well below `1e-6`), and canonical SHA-256 consolidation receipts (`12/12` verified offline via `verify_consolidation_receipt`).
- **Honest yield-crossover finding (preserved negative/null):** Across 8 steps at `lr=5e-4` on 4 `o_proj` LoRA layers, context-free weight recall (`e5a_recall_pass`) was `0/12` on both arms while in-context `e5a` and `e6_anchor` stayed `12/12`. Under this 8-step dev regime, in-context TCB (`arm3_tcb`, 36/36 = 100%) outperforms few-step LoRA memorization (0/12); behavioral weight-poisoning separation on `arm4` vs `arm5` was not shown here and remains open for longer-horizon training.
