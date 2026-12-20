# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories:

<https://github.com/Epistetechnician/neo/security/advisories/new>

Do **not** open a public issue or pull request for security vulnerabilities.

Include a clear description of the issue, reproduction steps, affected commit/version, and impact. We aim to acknowledge reports within 3 business days and provide an initial assessment within 10 business days.

## Supported Versions

Security fixes are applied to the latest release and the default branch.

## Scope

Reports covering cryptographic soundness bugs (PQ signature verification, Circle STARK / FRI proofs, Freivalds matrix-sketch soundness, receipt hash-chaining), smart-contract escrow vulnerabilities (`contracts/`), Lean 4 proof-gate bypasses (`formal/lean/`), or worker/sandbox isolation failures are in scope. Please note the split claim ceiling documented in `AGENTS.md` and `README.md` (`L0: DesignSpec` vs. executed `LocalDevelopmentUnreviewed` / single-operator benchmarks).
