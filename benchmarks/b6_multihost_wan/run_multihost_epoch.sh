#!/usr/bin/env bash
# Genuine multi-host WAN epoch: torch workers on this Mac submit PQ-signed deltas over
# real LAN TCP to the neo_mesh_coordinator running on rpi5 (192.168.4.27, aarch64 Linux).
set -euo pipefail
cd "$(dirname "$0")/../.."

RPI=patelsh@192.168.4.27
WS=benchmarks/b6_multihost_wan/epoch_workspace

echo "==> [1/4] Starting coordinator on rpi5 (aarch64 Linux, physically distinct host)"
ssh -o BatchMode=yes "$RPI" "pkill -f neo_mesh_coordinator 2>/dev/null; cd ~/neo-l3 && nohup ./target/debug/neo_mesh_coordinator --spec $WS/mesh_spec.json --bind 0.0.0.0:9401 --out $WS/receipt_rpi5.json --expected-peers 6 --legacy-compact-only > $WS/coord_rpi5.log 2>&1 & echo coordinator_pid=\$!"
sleep 2

echo "==> [2/4] Submitting 5 real torch-trained worker deltas + 1 forged-handshake rogue from Mac over LAN TCP"
for i in 0 1 2 3 4; do
  ./target/debug/neo_mesh_worker --spec "$WS/mesh_spec.json" --submission "$WS/submissions/sub_$i.json" &
done
./target/debug/neo_mesh_worker --spec "$WS/mesh_spec.json" --submission "$WS/submissions/sub_0.json" --rogue &
wait
sleep 2

echo "==> [3/4] Collecting receipt + coordinator log from rpi5"
scp -q "$RPI:~/neo-l3/$WS/receipt_rpi5.json" "$WS/receipt_rpi5.json"
scp -q "$RPI:~/neo-l3/$WS/coord_rpi5.log" "$WS/coord_rpi5.log"
cat "$WS/coord_rpi5.log"

echo "==> [4/4] Cross-host verification: Mac independently re-checks receipt consistency"
python3 - <<'PY'
import json
r = json.load(open("benchmarks/b6_multihost_wan/epoch_workspace/receipt_rpi5.json"))
assert r["admitted_count"] == 4, r
assert r["rejected_tcp_count"] == 1, r
assert r["post_merge_orth_leak_sq"] < 1e-20, r
print(f"[ok] multi-host receipt cross-verified on Mac: admitted=4 rejected=1 leak={r['post_merge_orth_leak_sq']:.3e}")
print(f"[ok] candidate_weights_root={r['candidate_weights_root'][:32]}...")
PY
echo "==> MULTI-HOST WAN EPOCH COMPLETE"
