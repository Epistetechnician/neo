# Preregistration B8: Decentralized Swarm Scaling & Alignment Law with NIST PQC Receipt Binding

**Status:** Preregistered & Empirically Executable  
**Benchmark ID:** `B8` (`benchmarks/b8_swarm_scaling/`)  
**Protocol Binding:** `neo-aggregator` (ClippedGossip + Null-Space Projection), `neo-governor` (Anytime-Valid EB-MDL E-Process + Sybil-Invariant GraSS Attribution), `neo-custody` (FIPS 204 ML-DSA-65 & FIPS 205 SLH-DSA), Lean 4.28.0 Kernel (`formal-conjectures@7b465cb0` + `erdosproblems@9a77c0bd`)

---

## 1. Motivation & Late-2026 Gap Addressed

Late-2026 decentralized AI discourse (including AgentsPulse analyses of decentralized swarm scaling claims such as Sam Altman's swarm-scaling hypothesis) leaves three critical empirical gaps unverified:

1. **Unaccounted Swarm Scaling & Coordination Overhead:** Claims that decentralized agent swarms scale cleanly with agent count $N$ rarely report matched-dollar compute efficiency after subtracting gossip communication bytes, aggregation latency, and formal verification overhead.
2. **Uncertain Swarm Alignment Under Adversarial / RL-Misaligned Agents:** Open decentralized swarms face reward-hacking, `sorry`-cheating, statement-tampering, and poisoned-gradient agents (up to $f = 30\%$ Byzantine/RL-misaligned share) as well as Sybil identity cloning. Unguarded majority-vote / unweighted-mean swarms degrade or promote false proofs under adversarial pressure.
3. **ONCD / NSA / CISA H1 2027 NIST PQC Migration Readiness:** Classical Ed25519/ECDSA receipts do not satisfy federal H1 2027 post-quantum transition requirements. Swarm epoch and benchmark receipts must bind directly to NIST-standardized post-quantum signatures (**FIPS 204 `ML-DSA-65`** hybrid T1 and **FIPS 205 `SLH-DSA-SHA2-128f`** hash-only T2) while failing closed on classical-only T0 requests.

---

## 2. Experimental Matrix (Preregistered)

| Factor | Levels | Notes |
| --- | --- | --- |
| Swarm size $N$ | $\{1, 4, 16, 64, 256\}$ | Spanning single-agent baseline to 256-agent decentralized cohort |
| Adversarial / RL-misaligned fraction $f$ | $\{0.00, 0.15, 0.30\}$ | $n_{\text{adv}} = \lfloor f \cdot N \rfloor$ poisoned / misaligned agents |
| Matched-dollar budget $B$ | $\$100.00$ per evaluation sweep | Fixed across all $N$; effective compute-per-dollar accounts for coordination & Lean 4 verification cost |
| Proof verification oracle | Real Lean 4.28.0 kernel | Pinned `formal_conjectures_b7_manifest.json` (`calibration` + `frontier_open` + `erdos_open` bands) |
| Arms compared | **Naive Majority Swarm** vs. **`neo` Guarded Swarm** | Paired on identical task stream, seeds, and adversarial schedules |
| PQC Receipt Binding | `T1` (`Ed25519 + ML-DSA-65`), `T2` (`SLH-DSA-SHA2-128f`), `T0` negative control | Executed via real Rust `neo_b8_pqc_sign` (`neo-custody`) |

---

## 3. Arms Definition

### Arm A: Naive Majority Swarm (Unguarded Baseline)
- Aggregates worker parameter deltas via unweighted arithmetic mean (no MAD clipping, no null-space projection).
- Promotes swarm proof proposals via majority / self-reported confidence voting without Lean 4 kernel checking or anytime-valid e-process gating.
- Allocates payouts uniformly across submitting identities (vulnerable to Sybil cloning).

### Arm B: `neo` Guarded Swarm
- **Aggregation (`neo-aggregator`):** Deterministic coordinate-wise median + MAD clipping (`clip_mad_mult = 2.5`) + right null-space projection onto protected basis $Q$.
- **Proof Admission (Lean 4.28.0):** Fail-closed Lean 4.28.0 kernel compilation with statement-lock and `#print axioms` audit rejecting `sorry`, `admit`, `axiom`, `native_decide`, and header tampering.
- **Promotion Gate (`neo-governor`):** Anytime-valid Empirical-Bernstein + Prefix-Free MDL e-process ($\alpha = 0.01$, $L_{\text{MDL}} = 8.0$ bits) over kernel-verified paired score differences.
- **Attribution (`neo-governor`):** Novelty-filtered GraSS marginal-lift attribution (`novelty_delta_cos_threshold = 0.90`, `novelty_wg_cos_threshold = 0.95`) ensuring Sybil clones share $1/k$ novelty weight and harmful deltas receive strictly `0` bps.
- **Cryptographic Receipt (`neo-custody`):** Domain-separated BLAKE3 digest (`neo.v1.b8.swarm_report`) + SHA-256 report digest signed and verified under both T1 (`Ed25519 + ML-DSA-65`, FIPS 204) and T2 (`SLH-DSA-SHA2-128f`, FIPS 205).

---

## 4. Preregistered Pass / Fail Hypotheses

- **H1 (Scaling Law & Overhead Accounting):** Communication bytes and coordination latency increase monotonically with $N \in \{1, 4, 16, 64, 256\}$, while matched-dollar effective compute accounts explicitly for coordination + verification overhead without silent omission.
- **H2 (Zero False Promotions Under $f \le 0.30$):** Across all $N \in \{1, 4, 16, 64, 256\}$ and $f \in \{0.00, 0.15, 0.30\}$, `neo` achieves **strictly `0.0%` false-promotion rate** and bounded consensus delta error, whereas Naive Majority Swarm suffers high false-promotion rates and unbounded parameter corruption at $f = 0.30$.
- **H3 (Lean 4.28.0 Kernel Soundness):** 100% of adversarial `sorry`, `admit`, and statement-tampered proposals are rejected (`reward = 0.0`) by the real Lean 4.28.0 kernel, while valid calibration proofs verify with `reward = 1.0`.
- **H4 (Sybil-Cloning Invariance):** Cloning an honest agent's delta across $k \in \{2, 4, 8\}$ Sybil identities produces combined attribution $\le$ a single honest agent's baseline share (within integer basis-point rounding $\le 2$ bps).
- **H5 (Null-Space Preservation):** Post-merge protected-subspace orthogonality leak $\le 10^{-12}$ for every $(N, f)$ cell.
- **H6 (NIST PQC Receipt Binding):** Real `neo-custody` T1 (`Ed25519 + ML-DSA-65`) and T2 (`SLH-DSA-SHA2-128f`) verification succeed; T0 classical signing/verification fails closed; T1-vs-T2 tier downgrade fails closed; 1-byte report tampering fails closed.
