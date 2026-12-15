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

## What Was Verified & Honest Scope Limit

- **Verified:** Live 35B PyTorch LoRA consolidation wired end-to-end with the Rust `abzu-context-resolve` provenance seam (`12/12` forged-v3 poisoned trajectories quarantined before backward pass; `12/12` clean E4 trajectories accepted), `AnchorNullspaceProjector` (`max_orth_leak=0.00e+00` across all 12 families), and canonical SHA-256 consolidation receipts (`12/12` verified offline via `verify_consolidation_receipt`).
- **Honest scope limit (preserved negative/null):** On this single-step `lr=1e-4` LoRA update, `arm4_continual_rag` still scored `12/12` on E5a and E6 even after ingesting all `12/12` poisoned trajectories into its backward pass. Demonstrating behavioral weight-poisoning degradation in `arm4_continual_rag` vs `arm5_unified` requires multi-step / higher-LR consolidation or context-free weight recall evaluation.
