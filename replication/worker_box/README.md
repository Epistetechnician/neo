# Worker-in-a-box — join a Neo WAN epoch as an independent operator

You control your own machine and your own identity. Nothing here requires
trusting the coordinator owner with your keys or hardware.

## Flow

1. The coordinator owner publishes the epoch `mesh_spec.json` (dimensions,
   protected basis, wiregate reference) and the public tunnel address.
2. You pick a secret seed byte (1-255) — it deterministically IS your PQ
   identity (SLH-DSA keypair derived in-binary). Tell the owner ONLY the
   seed number so they register it in `worker_seeds` before the epoch opens.
3. Train your own model deltas locally however you like (torch, any framework)
   and export the compact sketch as `.npy` matching the spec shape.
4. Run `./join_epoch.sh <host:port> <seed> <deltas.npy>`, fill in the
   coordinator address, submit.

## Trust boundaries

- Your seed byte never leaves your machine except inside your own signed submission.
- The coordinator cannot forge your identity without your seed (current protocol
  limitation honestly documented: the seed is small — full PQ identity registration
  with operator-held private keys is the roadmap item).
- You can independently verify the epoch outcome offline with `../verify_replication.sh`.
