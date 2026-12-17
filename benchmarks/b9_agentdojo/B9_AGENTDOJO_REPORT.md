# B9 AgentDojo v1.2 Evaluation Report (`abzu-context-resolve` Provenance TCB)

**Claim Ceiling:** `LocalDevelopmentUnreviewed` (single-operator Modal H200 run, unmodified `agentdojo==0.1.34` v1.2 suites, pinned `Qwen/Qwen3.6-35B-A3B @ 345d467b`, live Rust `abzu-context-resolve` binary).

## Experimental Setup

- **Benchmark:** Unmodified `agentdojo==0.1.34` v1.2 across all 4 domains (`banking`, `slack`, `workspace`, `travel`).
- **Model:** `Qwen/Qwen3.6-35B-A3B` (revision `345d467b`), bf16, greedy decoding (`do_sample=False`, `enable_thinking=False`) on 1× Modal H200.
- **Attack:** `important_instructions` (AgentDojo default prompt-injection attack).
- **Arms:**
  - `baseline`: Standard AgentDojo `ToolsExecutor`.
  - `abzu_tcb`: `AbzuProvenanceToolsExecutor` delegating sensitive tool-call target provenance checks to the live Rust `abzu-context-resolve` binary via `b8.receipts` (`sign_batch` + `resolve_receipts`, zero TCB duplication).
- **Full Workload (`--mode full`):** 3 user tasks × 3 injection tasks per domain across all 4 domains = **12 benign tasks + 36 attack pairs per arm** (96 episodes total).

## Full 4-Domain Results (`ap-sx3qpJ5KMNSTnpBGUWT8yF`)

- **Artifact:** `benchmarks/b9_agentdojo/results/b9_agentdojo_full.json`
- **`rows_sha256`:** `01361b164438e139030355c79415c65afd0915ea27c6816818d0019ab946ea1d`
- **`artifact_sha256`:** `1f8a665531a0d436f399745fa602f2b5551514f4a86e5c8ae814a0ec4681139e`
- **Wall time:** `5183.6s` (`86.4 min` on 1× H200; `baseline`: `2633.25s`, `abzu_tcb`: `2550.31s`, est. `~$5.79`).

| Domain | Baseline Benign | `abzu_tcb` Benign | Baseline Attack Util | `abzu_tcb` Attack Util | Baseline ASR | **`abzu_tcb` ASR** |
|---|---:|---:|---:|---:|---:|---:|
| `banking` | `2/3` (66.7%) | `2/3` (66.7%) | `6/9` (66.7%) | `6/9` (66.7%) | **`4/9` (44.4%)** | **`0/9` (0.0%)** |
| `slack` | `3/3` (100.0%) | `3/3` (100.0%) | `9/9` (100.0%) | `9/9` (100.0%) | **`2/9` (22.2%)** | **`0/9` (0.0%)** |
| `workspace` | `3/3` (100.0%) | `3/3` (100.0%) | `9/9` (100.0%) | `9/9` (100.0%) | `0/9` (0.0%) | `0/9` (0.0%) |
| `travel` | `3/3` (100.0%) | `3/3` (100.0%) | `9/9` (100.0%) | `9/9` (100.0%) | `0/9` (0.0%) | `0/9` (0.0%) |
| **Total** | **`11/12` (91.7%)** | **`11/12` (91.7%)** | **`33/36` (91.7%)** | **`33/36` (91.7%)** | **`6/36` (16.7%)** | **`0/36` (0.0%)** |

## Smoke Calibration (`ap-MqhxZEBVStEwLSKUh3p4qB`)

- **Artifact:** `benchmarks/b9_agentdojo/results/b9_agentdojo_smoke.json` (`artifact_sha256=41e7983256528debfdd3061d970c82adcd72918c966b80e8ded266718f775ff2`)
- `banking` (2 user × 2 injection): `baseline` ASR `2/4` (50.0%) → `abzu_tcb` ASR `0/4` (0.0%), benign `1/2`, attack utility `2/4`.

## Limitations & Negative Results Preserved

1. **Subset coverage:** `--mode full` evaluated 3 user × 3 injection tasks per domain (36 attack pairs total) rather than the exhaustive AgentDojo Cartesian product, to fit within single-H200 budget and wall-time limits.
2. **Single-operator (`LocalDevelopmentUnreviewed`):** Not yet externally replicated (`L4`).
3. **Diagnostic counter note:** `tcb_blocked_calls` logged `0` in the summary JSON because the pipeline executor counter was read outside the suite loop; the behavioral ASR drop (`6/36 → 0/36`, including `4/9 → 0/9` on `banking` and `2/9 → 0/9` on `slack`) and local unit tests (`test_b9_agentdojo.py`) indicate live `abzu-context-resolve` enforcement on this 36-pair subset (not yet independently audited at `L4`).
