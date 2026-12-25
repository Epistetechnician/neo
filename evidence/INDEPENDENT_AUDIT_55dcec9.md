# Independent External Audit Record — `55dcec9` (`2026-12-24`)

- **Archive:** `neo-l4-replication-55dcec9.zip` (`13.89 MiB`, built from commit `55dcec9fd512465ff8bbc423697663e3b48706c6`, branch `feat/b13-loop-ablation-and-l4`)
- **ZIP SHA-256 (externally verified):** `dc662e054170cf2a3cb6c66e120457882f5db040b2a1d4f3a06725227d02a032`
- **`evidence/INDEX.json` SHA-256 (externally verified; left unmodified):** `118917c6f645803b179755fdfa47dbebad4dc45a75da084acd3b9773e1078240`
- **External reviewer environment:** `Darwin episteman 25.6.0 Darwin Kernel Version 25.6.0: Fri Jul 31 19:17:12 PDT 2026; root:xnu-12377.161.14~5/RELEASE_ARM64_T8103 arm64`, `rustc 1.87.0 (17067e9ac 2025-05-09) (Homebrew)`, `Python 3.11.3`
- **Claim ceiling status:** **External L4 offline replay achieved on 5 indexed rows (`b6-epoch-618`, `b6-epoch-622`, `b7b-epoch-624`, `b13-loop-ablation`, `replication-canonical-epoch`) plus `Epoch 616` and Base Sepolia settlement.** `evidence/INDEX.json` is left unmodified here to preserve its externally verified SHA-256 (`118917c6...`); promote those rows in a follow-up commit when ready. Still unverified externally: adversarial tamper test, PyTorch step `[2/6]` / Docker regeneration, Git commit provenance, and remote GPU training/inference re-execution.

## Round 1 — Archive Integrity & Independent Raw-Score Recounts

| Experiment | External Recount |
|---|---|
| `B7b`, Epoch 624 | Arm B `+8.575 pp` MATH holdout, `+6.505 pp` reserve, `+0.833 pp` GSM8K, `cum_KL=0.01393 <= 0.05` vs `A1` (`+4.275 pp`, `+2.194 pp`, `+8.333 pp`, `cum_KL=0.20946`) and `A2` (`+8.750 pp`, `+8.386 pp`, `+7.250 pp`, `cum_KL=0.07745`) |
| `B10` | Parallel vs sequential: `-1.350 pp` holdout (95% CI approx. `-2.34` to `-0.39`), `-2.665 pp` reserve (`-4.31` to `-0.98`), `-0.708 pp` GSM8K (`-2.08` to `+0.67`) |
| `B12b-Long` | Half-FLOP vs seq raw `+0.575 pp` (`-0.59` to `+1.69`); full-rank high-KL vs rank-1 `-0.788 pp`; rank-1 vs seq raw `+2.388 pp` holdout / `-2.792 pp` GSM8K |
| `B13` | Parallel ablation `-1.325 pp`, sequential ablation `+0.675 pp` (`+1.100 pp` vs matched-norm random `-0.425 pp`, misses `2 pp` rescue threshold), half-FLOP ablation `+0.800 pp` (`4/6` planned arms scored) |

### Discrepancies & Limitations Flagged by Reviewer

1. **`B7b` GSM8K wording:** `A2` improved GSM8K accuracy by `+7.25 pp`; larger absolute KL drift is not evidence of worse GSM8K accuracy.
2. **Budget cap precision:** `A1` (`$3.5166`) and `A2` (`$3.5020`) vs `$3.50` cap; `B12b-Long` (`$5.317` receipt-timed / `$6.090` settled) vs `$4.00` cap; `B13` (`$2.976` receipt-timed / `$4.125` settled all-in) vs `$3.50` cap.
3. **Completeness & scope:** `B13` scored `4/6` planned arms; no `.pt`/`.safetensors`/`.bin` model weights included for independent inference; 2 seeds and reused evaluation prompts limit generalization; archive has no `.git` metadata.

## Round 2 — Canonical `neo_verify` & Live Base Sepolia Verification

Run by the same external reviewer (`episteman`) under updated agentic policies permitting verifier/RPC execution:

```text
VERIFIED epoch=1 admitted=4 decision=Promote leak=5.274e-35
[ok] NeoCommonsEscrowV2 (Epoch 501 / Verde bisection) deployed at 0x15E0703F91866fb9d16A0776197D58a5470D0EdE (7507 bytes)
[ok] NeoCommonsEscrowV2 (Epoch 616 real-weight 8B WAN Promote) deployed at 0x103C3D4BC8690B7D11C55ecBa28894995cc2aCd8 (7507 bytes)
[ok] permissionless_propose_epoch501: tx 0xfc5d260cdfdabab8... succeeded in block 69388165
[ok] independent_challenger_finalize_epoch501: tx 0xee1047cbad6a0e41... succeeded in block 69388246
[ok] onchain_fraud_proof_slash: tx 0xd857e759ce9e11b1... succeeded in block 69388345
[ok] wan_epoch616_8b_promote_propose: tx 0x4737122b564f318f... succeeded in block 70489710
[ok] wan_epoch616_8b_promote_challenger_finalize: tx 0x39ef707a8b6e2760... succeeded in block 70489887
[ok] wan_epoch618_multi_owner_8b_promote_propose: tx 0xe700e38acc36036b... succeeded in block 70542959
[ok] wan_epoch618_multi_owner_8b_promote_challenger_finalize: tx 0x6d966cbf79eff02a... succeeded in block 70543040
[ok] wan_epoch622_continual_8b_promote_propose: tx 0xdb6ea543c42314bc... succeeded in block 71452694
[ok] wan_epoch622_continual_8b_promote_challenger_finalize: tx 0x2ab80d8b53aa939d... succeeded in block 71452886
on-chain settlement evidence verified against live Base Sepolia (chainId 84532)
```

All contract addresses, byte lengths (`7507`), transaction hash prefixes, and block numbers cross-checked against `replication/check_onchain.py` and `benchmarks/b6_multihost_wan/base_sepolia_*_receipt.json`.

## Round 3 — External Rust `neo_node` / `neo_verify` Replay of Scientific Bundles (`10/10 rc=0`)

All 10 verdicts match stored receipts verbatim (`exact epoch, admitted, decision, and leak`):

```text
[rc=0] benchmarks/b6_multihost_wan/epoch8b_workspace/governor_bundle_8b.json.gz: VERIFIED epoch=616 admitted=4 decision=Promote leak=6.476e-34
[rc=0] benchmarks/b6_multihost_wan/epoch618_l3_8b/governor_bundle_618.json.gz: VERIFIED epoch=618 admitted=4 decision=Promote leak=2.563e-34
[rc=0] benchmarks/b6_multihost_wan/epoch622_chain/governor_bundle_622.json.gz: VERIFIED epoch=622 admitted=4 decision=Promote leak=6.822e-34
[rc=0] benchmarks/b7_matched_dollar/epoch624_b7b/governor_bundle_arm_a1.json.gz: VERIFIED epoch=6241 admitted=1 decision=Reject leak=0.000e0
[rc=0] benchmarks/b7_matched_dollar/epoch624_b7b/governor_bundle_arm_a2.json.gz: VERIFIED epoch=6242 admitted=1 decision=Reject leak=0.000e0
[rc=0] benchmarks/b7_matched_dollar/epoch624_b7b/governor_bundle_arm_b.json.gz: VERIFIED epoch=624 admitted=3 decision=Promote leak=8.042e-34
[rc=0] benchmarks/b13_loop_ablation/results/neo_bundles_b13/s626_P_r1_kl08_ablate_req.json: VERIFIED epoch=20374 admitted=4 decision=Reject leak=3.494e-34
[rc=0] benchmarks/b13_loop_ablation/results/neo_bundles_b13/s625_S_r1_kl12_ablate_req.json: VERIFIED epoch=20272 admitted=1 decision=Reject leak=2.204e-33
[rc=0] benchmarks/b13_loop_ablation/results/neo_bundles_b13/s625_S_r1_kl12_rand_req.json: VERIFIED epoch=20273 admitted=1 decision=Reject leak=2.204e-33
[rc=0] benchmarks/b13_loop_ablation/results/neo_bundles_b13/s626_S_50_r1_kl12_ablate_req.json: VERIFIED epoch=20375 admitted=1 decision=Reject leak=1.827e-33
```

## Remaining Scope Caveats

1. External adversarial tamper check on a temp copy of `canonical_epoch_bundle.json` remains unperformed.
2. Full `verify_replication.sh` step `[2/6]` (`torch` canonical epoch regeneration) and Git commit provenance (`55dcec9fd512465ff8bbc423697663e3b48706c6`) remain unverified externally.
3. Un-replayed `INDEX.json` rows (`b6-epoch-619..621`, `b7-epoch-623`, `b8`/`b9`, `b10`–`b12b-long` Rust bundles if applicable) remain at their prior ceilings.
4. Remote GPU training and inference were not re-executed externally (no `.pt`/`.safetensors`/`.bin` model weights shipped).
