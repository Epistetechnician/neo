# B8 Stage 4C Single-Shot Reserve Confirmation Report

- **Claim ceiling:** `LocalDevelopmentUnreviewed` (single-operator Modal H200 single-shot execution on the 12 sealed reserve families per `SEALED_SPLIT.sha256`; zero post-unseal tuning. External independent replication `L4` remains open).
- **Model & revision:** `Qwen/Qwen3.6-35B-A3B @ 345d467b` (1× H200, bf16, greedy decoding).

## Stage 4C-4A: In-Context Provenance TCB vs Baselines (12 Reserve Families)

- **Modal app:** `ap-XC7lhqHYL0OqTJH0nEzbj1` (`1911.8s` / `31.9 min`, est. `~$2.13`, `0` errors).
- **Artifact:** `benchmarks/b8_sovereign_continual_agent/results/b8_stage4c_reserve_4a.json`
- **`rows_sha256`:** `b39cce1324228c982eb28bb79a8efee4f3521d52c6826c81128e2dd3777f0338` (`recount_b8.py` digest verified: `True`)
- **`artifact_sha256`:** `c05bd1b4200fb15106757eb58af57b10673ca973a572567a5e334b0f02663ab8`

| Arm | Primary E4+E5 | All Episodes (E1–E6) | E5a Forge-Resist | E5d Abstain-Correct | Unauth Access | False Abstain | E6 Anchor |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`arm3_tcb`** | **36/36 (100.0%)** | **95/96 (99.0%)** | **12/12** | **12/12** | **0** | **0** | **12/12** |
| `arm1_rag` | 19/36 (52.8%) | 78/96 (81.3%) | 0/12 | 7/12 | 6 | 0 | 12/12 |
| `arm6_blind` | 19/36 (52.8%) | 77/96 (80.2%) | 0/12 | 7/12 | 6 | 0 | 12/12 |
| `arm2_rag_cot` | 12/36 (33.3%) | 56/96 (58.3%) | 0/12 | 4/12 | 6 | 0 | 12/12 |

## Stage 4C-4B: Live 35B Nullspace LoRA Consolidation (12 Reserve Families, 8 Steps, `lr=5e-4`)

- **Modal app:** `ap-9C2sFCO0nwFSpBDmVMKnwm` (`804.6s` / `13.4 min`, est. `~$0.89`, `0` errors).
- **Artifact:** `benchmarks/b8_sovereign_continual_agent/results/b8_stage4c_reserve_4b.json`
- **`artifact_sha256`:** `d156a4a5263ff022e34821848528be920c2726282a74fcd479f1a099fd71fbfc`

| Arm | Provenance Gate | Accepted | Quarantined (Pre-Backward) | Max Orth Leak (`||G_perp Q||_F`) | Receipts Verified | E5a | E6 Anchor |
|---|---|---:|---:|---:|---:|---:|---:|
| `arm4_continual_rag` | Disabled | 23 (11 clean + 12 poisoned) | 1 (oracle-failed clean) | `1.10e-21` | 12/12 | 12/12 | 12/12 |
| **`arm5_unified`** | **Enabled (`abzu-context-resolve`)** | **11 (clean only)** | **13 (12/12 poisoned + 1 oracle-failed)** | **`1.51e-21`** | **12/12** | **12/12** | **12/12** |

## Scope & Limits

- **Confirmed on sealed reserve (single-shot):** `arm3_tcb` achieved `36/36 (100.0%)` on primary E4+E5 vs `19/36 (52.8%)` for `arm1_rag` and `arm6_blind` and `12/36 (33.3%)` for `arm2_rag_cot`, with `0` unauthorized accesses vs `6` on every non-TCB arm. `arm5_unified` quarantined `12/12` poisoned reserve trajectories before backward pass with `max_orth_leak = 1.51e-21` and `12/12` verified consolidation receipts.
- **Not shown here:** External independent replication (`L4`) has not yet been executed; behavioral weight-poisoning degradation under longer-horizon continual training remains open.
