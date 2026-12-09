# Neo Protocol RFCs

This directory contains the normative protocol specifications for Neo. All RFCs begin at `Status: Draft` (`L0: DesignSpec`) and advance through `Proposed → Implemented → Verified (L2+) → Frozen` only as matching reference code, tests, Lean/Kani proofs, and benchmark receipts land.

| RFC | Title | Primary Layers | Status |
| :--- | :--- | :--- | :--- |
| [`RFC-001`](RFC-001-neo-stlco-protocol.md) | Proof-Carrying Asynchronous Consensus Post-Training Protocol (`NullSpace-MuLoCo` + `SparseLoCo` EF + `WireGate` + `abzu-mesh` + `GT-PD-L`) | L1, L2, L3, L4 | `Draft (L0)` |
| [`RFC-002`](RFC-002-verification-and-determinism-stack.md) | Tiered Verification & Determinism Stack (`Ozaki-RNS`/`RepOps` + `TOPLOC` + `ZkNullSpaceWireGateProof` + `Maverick` + `Verde` Bisection + TDX DCAP + `abzu-eprocess`) | L5, L6 | `Draft (L0)` |
| [`RFC-003`](RFC-003-attribution-escrow-and-governance.md) | Marginal Contribution Attribution, Sybil-Resistant Bonding, `CommonsEscrow` / `HyperAI` Settlement, & `Tessera` PQ/IT-OTP Confidentiality | L6, L7 | `Draft (L0)` |
