# Neo Independent Replication & Audit Kit (`L4` preparation)

This directory lets an **independent third party** — distinct hardware, no author-side
custody, no API keys — verify Neo's evidence chain end-to-end in under ~30 minutes.

## What you can verify here

| Evidence | Artifact | How verified |
| :--- | :--- | :--- |
| Canonical PQ-signed epoch (4 honest PyTorch LoRA workers admitted, 1 Byzantine rejected, `EB+MDL decision=Promote`) | `artifacts/canonical_epoch_bundle.json` | Offline `neo_verify` re-verification on **your** hardware: T1 hybrid Ed25519+ML-DSA-65 signatures, 102-bit FRI STARK, full-matrix Fiat-Shamir Freivalds, holdout-ledger chain, anti-Sybil payouts, tamper rejection |
| Real-weight `Qwen3-8B` RLVR certified `Promote` receipt (Modal H100, GSM8K `n=320` sealed holdout `0.4406→0.7469`, `EB+MDL LCB=+0.0593`) | `benchmarks/b5_kg4_rlvr/modal_qwen3_8b_rlvr_kg4_receipt.json` | Structural integrity + embedded offline `neo_verify` output; full epoch bundle archiving added for future runs (see Honest Limits) |
| Real-weight `Qwen3-8B` 10-task continual-learning benchmark (5 baselines, full-matrix Freivalds STARK catching sketch-evasion attackers) | `benchmarks/b1_real_qwen/modal_qwen3_8b_10task_receipt.json` | Same as above |
| Live permissionless settlement on Base Sepolia (`chainId 84532`): `NeoCommonsEscrowV2` at `0x15E0703F91866fb9d16A0776197D58a5470D0EdE`, two distinct EOAs, interactive Verde bisection, on-chain fraud-proof slash | `benchmarks/b1_real_qwen/base_sepolia_v2_permissionless_receipt.json` | `check_onchain.py` re-queries the **live chain** read-only via public RPC — independent of anything the authors control |
| Lean 4 formal proofs (`ConsensusNullSpace`, `StalenessQuorum`, `AttributionSybil`, `FreivaldsSoundness`), zero `sorry` | `formal/lean/` | `lake build` (runs in `./scripts/check`) |
| **B8 Stage 4D scaled weight-consolidation separation** (dev split: ungated arm4 internalizes poisoned v1 rollback in weights 6/12 vs gated arm5 0/12, matched clean recall 12/12 both arms; KG3 anchor negative honestly preserved) | `benchmarks/b8_sovereign_continual_agent/results/b8_stage4b_scaled_dev.json` | Offline recount from per-family rows: probe-classification counts, anchors, receipts, leak bounds recomputed with zero trust in runner summaries; sha256 cross-checked against `evidence/INDEX.json` |
| **B9 AgentDojo v1.2 full + multi-attack hardening** (baseline ASR 16.7%/19.4% → `abzu_tcb` 0.0% at equal utility; 7/7 pair-matched neutralization; `injecagent` negative result) | `benchmarks/b9_agentdojo/results/b9_agentdojo_full.json`, `b9_agentdojo_hardened.json` | `rows_sha256` recomputed exactly; per-arm ASR and pair-matched neutralization recounted from raw rows; `<INFORMATION>`-envelope redaction mechanism re-verified offline |
| **B10–B12b spectral RLVR scaling & honest negatives** (B10 `KG-CM1/2=False` `-1.35 pp`; B11 `P_r1` `+2.67 pp` with `S_r1` tie `+0.13 pp`; B12a 3/6 gates True + `P_r1_kl12` collapse / `S_enorm` tie; B12b `KG_B12B_CM_2X=True`, `KG_B12B_P8_50=True`, 3/5 False) | `benchmarks/b10_cm1_topology/b10_cm1_receipt.json`, `benchmarks/b11_spectral_merge/b11_spectral_receipt.json`, `benchmarks/b12_spectral_extrap/b12{a,b}_receipt.json` | SHA-256 cross-checked against `evidence/INDEX.json`; primary pooled deltas and gate flags independently recounted from raw per-item scores; Rust `neo_node` + `neo_verify` replayed offline across promoted and rejected arms |
| **Cross-repo PQ-agg + Apple SEP hardware custody E2E** (`--with-external-verifiers`, optional env-var-wired sibling verifiers) | `replication/verify_cross_repo_e2e.sh` | Single unified `neo_verify` over admitted worker statements + real Circle-STARK PQ-agg receipt + Apple SEP anchor + 10/10 fail-closed tamper rejections (runs self-contained when env vars omitted) |
| Full test suite (43+ Rust tests incl. adversarial mutation classes, pytest, Lean 4, Foundry) | repo-wide | `./scripts/check` |

## Quickstart (host-native, ~15 min)

```bash
git clone https://github.com/Epistetechnician/neo.git && cd neo
./replication/verify_replication.sh
```

Requires: Rust toolchain, Python 3.11+ with `torch`/`numpy` (for regenerating the
canonical epoch), network access for the read-only on-chain check.
The offline `neo_verify` step itself needs only Rust.

## Hermetic path (Docker)

```bash
docker build -f replication/Dockerfile -t neo-replication .
docker run --rm neo-replication
```

## Full gate (optional, heavier)

```bash
./scripts/check   # cargo fmt/clippy/tests, ruff, pytest, Lean 4, Foundry, hygiene
```

## Honest limits (what this kit does NOT yet prove)

1. **`L3` multi-owner WAN execution is not claimed.** All training runs so far are
   single-operator; workers in the canonical epoch are co-located processes.
   The canonical epoch demonstrates the *verification plane*, not decentralized execution.
2. **KG-4 / 10-task epoch bundles:** `v0.6.0` receipts embed the offline verifier output
   and all cryptographic roots, but the full signed epoch bundles were not yet archived
   for those two historical H100 runs (the raw Modal payloads were not committed).
   From this commit forward, `verify_modal_kg4_receipts.py` persists the complete signed
   bundle (`*_epoch_bundle.json`) so future real-weight runs are fully re-verifiable offline.
   The canonical CPU epoch committed in `artifacts/` **is** fully re-verifiable today.
3. **The Freivalds/STARK proof in the H100 receipts binds to a 16×64 compact projection**,
   not the raw 1.81B-parameter delta bits. Those v2 proofs also bind only their sampled rows, so
   `neo_verify` labels them `legacy-v2-sampled-rows`. See `docs/11-FULL-DELTA-ADMISSION.md`.
4. On-chain evidence is **testnet** (Base Sepolia), valueless by design.
5. **B8/B9 offline recounts verify artifact integrity and internal consistency, not
   re-execution.** Re-running the 35B training/inference episodes requires a GPU
   (the pre-registered runners `modal_b8_stage4b.py` / `modal_b9_agentdojo.py` are
   committed and reproducible on any Modal H200 account); the offline kit verifies
   that the committed artifacts contain exactly the claimed raw data, that every
   published count recomputes from that data, and that the sanitization mechanism
   behaves as described.

## Verifying a single artifact manually

```bash
cargo build -p neo-cli --release --bins
./target/release/neo_verify replication/artifacts/canonical_epoch_bundle.json
# expected: VERIFIED epoch=1 admitted=4 decision=Promote leak=<~1e-34>
```

## Breaking the `SingleOperator` Ceiling (`L4` Independent Replay)

Every receipt in `evidence/INDEX.json` is currently capped at `MachineAttestedReproduction` / `LocalDevelopmentUnreviewed` because only the author has executed the verifier. An independent third party on distinct hardware can attest an offline replay in one command:

```bash
git clone https://github.com/Epistetechnician/neo.git && cd neo
git rev-parse HEAD
./replication/verify_replication.sh --offline | tee neo_replay_attestation.log
```

Optionally include `--with-external-verifiers` (with `NEO_PQ_AGG_VERIFIER_CMD`, `NEO_SEP_SIGNER_CMD`, `NEO_SEP_VERIFIER_CMD`) or omit `--offline` to also re-query Base Sepolia live. Open an issue or PR recording: (1) commit SHA, (2) OS/CPU/Rust/Python versions, (3) `sha256sum evidence/INDEX.json`, and (4) the verbatim `REPLICATION AUDIT PASSED` transcript.
