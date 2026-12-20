# Neo Repository Agent Rules

## Scope & Evidence Ceiling

- **Split claim ceiling (spec vs. executed benchmarks):**
  - Unexecuted design documents under `docs/` remain **`L0: DesignSpec`**.
  - Executed experiments under `benchmarks/` (`ep601–624`, `B7`, `B7b`, `B8`, `B9`, `B10`, `B11`, `B12a`, `B12b`, `PCCL E1a/E1b`; see `docs/spend-ledger.md`) are **`LocalDevelopmentUnreviewed` / single-operator Modal-receipt evidence** (`replication/verify_replication.sh --offline` verified). Independent third-party replay is still required before claiming external reproduction or production readiness.
- Preserve strict separation between:
  1. **Published external literature** (`ExternalPublished`),
  2. **Verified metrics from sibling repositories** (always state the sibling repo's exact claim ceiling, e.g. `LocalDevelopmentUnreviewed` or `MachineAttestedReproduction`), and
  3. **Neo's own unexecuted design targets and hypotheses** (`DesignSpec`).

## Public / Private Portfolio Hygiene

- `neo` synthesizes architecture, published numbers, and interface seams across both public and private sibling repositories.
- **Never** copy secrets, credentials, private keys, internal endpoint URLs, raw customer/session transcripts, or wholesale proprietary source code from private repositories (`abzu`, `tessera`, `veriloop`, `playbox-private`, `formasec`, `latent-firewall`, `swarm-compiler`, `a2a-frontier-bench`, `patelshaan-lab`, `halo-private`, etc.) into `neo`.
- Always mark sibling repository visibility (`[Public]` vs `[Private]`) in `docs/04-PORTFOLIO-SYNTHESIS.md` and interact with sibling capabilities through **clean protocol traits and adapter boundaries**, never hardcoded private machine paths in runtime code.

## Zero TCB Duplication Rule

- Do not re-implement hash-chained receipt ledgers, Biscuit grant evaluators, PQ signature wrappers, or OS sandbox wrappers inside `neo`.
- When implementation begins (Phase 0/1), extract or depend on a single shared custody/verification interface (`tessera-tcb` / `veriloop-receipts` / `abzu-eprocess` / `abzu-stwo`).

## Methodological & Verification Guardrails

- Retain and cite negative results and falsified baselines alongside positive results (e.g., rank-16 delta summation catastrophe in `rsi-loops/cl7b`, matched-progress control failure in `aligned-holistic-continual-learning`, Jacobian nRMSE gap in `theseus-lab`, E8-7B real-code null in `hsi-lab`).
- Every future experimental suite in `neo` must pre-register its primary metric, matched-progress control, adaptive adversary, and falsification kill-gate before running on held-out weights.
- Maintain a single spend ledger (`docs/spend-ledger.md` once compute begins) for all remote GPU/cloud executions.
