# 10 · ECDLP Cryptanalysis Event — Response & Upgrade Plan

> **Evidence Ceiling:** `L0: DesignSpec`. This document is a design-response memo, not an executed engineering artifact. External claims are classified as `ExternalPublished` with explicit epistemic caveats; nothing here asserts implemented Neo or Abzu changes.

---

## 1. The External Event (December 2026)

Kaiyi Zhang's preprint **"Elliptic Curve Discrete Logarithms in L[1/2] Time"** ([`kzoacn/math`](https://github.com/kzoacn/math)) claims a deterministic classical worst-case algorithm solving ECDLP on arbitrary nonsingular elliptic curves over explicitly represented finite fields in:

$$L_q[1/2, \sqrt{12}] = \exp\!\left((\sqrt{12}+o(1))\sqrt{\ln q\,\ln\ln q}\right)$$

**Epistemic status — precise, not hype:**

| Claim | Status |
| :--- | :--- |
| Existence of *some* constant $c > 0$ with deterministic $L[1/2,c]$ ECDLP solver | End-to-end Lean 4 artifact (`ec-dlog-lean-v1`); reportedly replayed under multiple independent kernels by third parties with no project-specific axioms |
| Explicit constant $c = \sqrt{12}$ | Paper proof only; conditional Lean material does **not** establish `SearchAt(sqrt12)` |
| Human mathematical validation | **Absent.** The authors state no part has been both checked and understood by a human |
| Practical exploitability | **None today.** At 256-bit scale the rough leading term ($\sim 2^{151}$ Turing-machine steps) exceeds Pollard-rho ($\sim 2^{128}$ group operations), and units are not directly comparable. The paper itself states the bounds do not predict a practical crossover |

**What this is not:** a break of Bitcoin/TLS/Ed25519/secp256k1 today; evidence against lattice or hash-based cryptography; a quantum result. It is a *classical* algorithmic advance whose technique (elliptic nets, theta degeneration, lattice Gaussian sums) is orthogonal to Module-LWE and symmetric assumptions.

---

## 2. Why This Validates Neo's Core Thesis

This event is the strongest public demonstration to date of the phenomenon Neo is architected around:

1. **Machine-generated consequential science.** A potentially historic cryptanalytic result — not a benchmark toy — produced with heavy machine assistance, arriving faster than human epistemic review can process.
2. **The three-way verification gap.** Kernel correctness (Lean compiles), specification faithfulness (does the encoded theorem mean "ECDLP is solved"?), and human understanding (does anyone know *why* it works?) are three separate properties, and this artifact holds only the first. The headline constant itself is unformalized — paper text outrunning the formal artifact is exactly the failure mode Neo's evidence ceilings exist to catch.
3. **Rapidly evolving epistemic state.** Within days: reproduction reports, constant-improvement speculation, scope clarifications. Static trust decisions are obsolete on arrival; provenance and continuous re-evaluation are the only stable posture.

---

## 3. Neo Design Upgrades

### 3.1 Evidence Model — adopt this as the canonical case study

The preprint becomes the reference example in `06-THREAT-MODEL-AND-VERIFICATION.md` and the evidence-ceiling taxonomy for a new intermediate state: **kernel-verified but not human-understood, headline claim exceeding formal artifact**. Any future Neo-certified result must separate:

- `KernelChecked` — proof assistant accepts the term;
- `SpecFaithful` — independent audit that the formal statement captures the natural-language claim;
- `HumanUnderstood` — at least one qualified human can reconstruct the argument.

Neo should never collapse these into a single "verified" bit.

### 3.2 Cryptographic posture — ECDLP-free trust chain from day one

- Neo's own trust chain (receipts, custody, admission, quorum) must contain **zero ECDLP dependencies** at or above `LatticePq`. This is inherited, not reinvented: consume `tessera-tcb` / `abzu-pqai` `AssumptionTier` interfaces per the zero-TCB-duplication rule.
- Neo already specifies this in §2 of the threat model (adversary A8); this event upgrades it from forward-looking caution to **demonstrated live constraint**.

### 3.3 Semantic audit infrastructure as a first-class roadmap feature

The gap this preprint exposed — machine-checked artifacts whose natural-language claims outrun their formal content — is precisely Neo's market. Roadmap additions:

- **Independent kernel replay** as a standard certification step (multiple Lean kernel implementations, pinned toolchain hashes).
- **Spec-drift detection**: automated diffing of paper-level theorem statements against formalized statements, flagging strength mismatches (e.g. explicit constants present in prose but absent in the kernel artifact).
- **Promise-input auditing**: the artifact represents primality/irreducibility/nonsingularity as typed valid inputs rather than checked bitstring properties — semantically legitimate, but exactly the kind of framing decision an audit layer must surface explicitly.

### 3.4 AI-driven cryptanalysis as a permanent design constraint

If machine-assisted research can produce ECDLP-level results in 2026, then the PQAI lattice-collapse scenario (adversary A8 / Abzu RFC-005 T2) is no longer speculative. Design consequences:

- **Cryptographic agility is permanent infrastructure**, not a one-time migration: any primitive Neo depends on must be replaceable under a monotonic shock floor without redesigning the protocol.
- **Assumption diversity is a hard requirement**: hash-based (`SLH-DSA`, Circle STARK, conservative-hash ZK) fallback lanes must be continuously tested, not bit-rotted contingency plans.

### 3.5 Positioning

Cite this event in narrative materials with accurate caveats: *"potentially historic theoretical cryptanalysis, partially machine-verified, not yet human-validated, not presently practical."* Do not overclaim in either direction — neither "ECC is broken" nor "verification is solved."

---

## 4. Abzu Coordination (Private sibling)

Abzu ([Private]) is the implementation carrier of the cryptographic-agility layer Neo specifies. The parallel engineering response — priority-ordered hardening of Ed25519-only residual surfaces, shock-drill harnesses, escalation-threshold policy, and crypto-census CI — is tracked in Abzu's own response document (`abzu/docs/ECDLP_SHOCK_RESPONSE_PLAN.md`). Neo consumes the upgraded interfaces; it does not duplicate the implementation.

---

## 5. Monitoring & Escalation Triggers

Track as a high-priority external research event. Pre-registered escalation ladder:

| Trigger | Response |
| :--- | :--- |
| Human-validated proof by independent cryptographers | Upgrade event classification; re-run sibling-repo shock drills with elevated priority |
| Independent implementation + improved constants / curve-specific speedups | Treat as live migration driver; activate `LatticePq`-minimum enforcement audits everywhere |
| Demonstrated key recovery at any deployed curve size | Declare `SHOCK-ECDLP`; hash-only fallback lanes become primary |
| Lattice-family cryptanalytic analogue (ML-DSA / ML-KEM structural break) | Declare `SHOCK-ECDLP-LWE`; `HashPqai` floor becomes mandatory — this is the scenario Neo's architecture must already survive on paper |

**Non-actions:** no emergency key rotation, no abandonment of lattice PQ (this event provides no evidence against it), no practical-security downgrade of current 256-bit ECC deployments.
