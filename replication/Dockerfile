# Hermetic independent replication of Neo's offline verification chain.
# Build:  docker build -f replication/Dockerfile -t neo-replication .
# Run:    docker run --rm neo-replication
# Note: on-chain step requires network access (public Base Sepolia RPC); use
#       `--network host` or omit step 5 offline.
FROM rust:1.83-bookworm AS builder
WORKDIR /neo
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build -p neo-cli --release --bins

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-numpy ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /neo
COPY --from=builder /neo/target/release/neo_node /usr/local/bin/neo_node
COPY --from=builder /neo/target/release/neo_verify /usr/local/bin/neo_verify
COPY replication ./replication
COPY benchmarks/b1_real_qwen/modal_qwen3_8b_10task_receipt.json ./benchmarks/b1_real_qwen/
COPY benchmarks/b5_kg4_rlvr/modal_qwen3_8b_rlvr_kg4_receipt.json ./benchmarks/b5_kg4_rlvr/
# Audit: verify the canonical signed epoch bundle offline, check committed
# real-weight receipts, then confirm on-chain settlement evidence.
CMD neo_verify replication/artifacts/canonical_epoch_bundle.json \
    && python3 replication/check_onchain.py
