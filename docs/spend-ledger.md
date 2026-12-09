# Neo Compute Spend Ledger

> **Policy:** Every dollar of remote GPU / TEE / cloud compute spent on Neo experiments MUST be logged here before or immediately after the run, referencing the exact benchmark suite (`B1`–`B6`), commit SHA, and artifact receipt path.

| Date (UTC) | Phase | Suite / Run ID | Provider & Hardware | Duration | Cost (USD) | Cumulative (USD) | Commit SHA | Notes |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-12-08 | Phase 0 | Foundation scaffold & local unit tests | Local CPU / Mac | — | `$0.00` | `$0.00` | `05937df` | Scoping corpus, Cargo/Python TCB scaffold, local smoke tests |
| 2026-12-08 | Phase 1 | Real-weight Qwen3-1.7B-Base 1-layer MPS + Anvil + Base Sepolia epoch 101 | Local Apple MPS + Base Sepolia faucet | ~25s | `$0.00` | `$0.00` | `3a53562` | Single-layer `KG-1`/`KG-2` MPS run + live Base Sepolia `NeoCommonsEscrow` deploy & epoch 101 settlement |
| 2026-12-08 | Phase 2 | All-28-layer, 5-epoch Qwen3-1.7B-Base continual learning + cumulative QR + adaptive Byzantine (`ap-BIee9f1EMDvnX7EC4AdM6F`) + Base Sepolia epochs 205/206 | Modal (`chromocadaceus`) NVIDIA A10G CUDA + Local Apple Silicon Rust verifier + Base Sepolia | 117.0s final run (~9m total incl. calibration) | `~$0.17` (Modal credits; `$0.00` testnet ETH) | `~$0.17` | `HEAD` | 352.3M adapted params (`k=32->64`), strictly disjoint train/eval, 171.7x lower base KL & 33.9x lower prior-task KL vs unconstrained, live Base Sepolia epoch 205 settlement + epoch 206 Verde O(log K) bisection & proposer slash (`benchmarks/b1_real_qwen/modal_qwen3_28layer_5epoch_receipt.json`, `benchmarks/b1_real_qwen/base_sepolia_modal_and_dispute_receipt.json`) |
