#!/usr/bin/env bash
# Full real-weight 8B WAN epoch orchestration: coordinator -> 2 H100 workers -> governor -> neo_node
set -uo pipefail
cd "$(dirname "$0")/../.."
WS=benchmarks/b6_multihost_wan/epoch8b_workspace

# 1. coordinator with 8b spec, 2 expected peers
echo "[orch] launching coordinator..."
nohup modal run benchmarks/b6_multihost_wan/modal_coordinator.py \
  --spec-path benchmarks/b6_multihost_wan/epoch8b_workspace/mesh_spec_8b.json \
  --expected-peers 2 \
  --out-path benchmarks/b6_multihost_wan/epoch8b_workspace/coordinator_result_8b.json \
  > /tmp/mc8b.log 2>&1 &
echo $! > /tmp/mc8b.pid

# 2. wait for tunnel
for i in $(seq 1 90); do
  T=$(strings /tmp/mc8b.log 2>/dev/null | grep -ao 'https://[a-z0-9]*\.r[0-9]*\.modal\.host' | head -1)
  [ -n "$T" ] && break
  sleep 5
done
if [ -z "${T:-}" ]; then echo "[orch] ERROR: no tunnel after 7.5min"; exit 1; fi
H=$(echo "$T" | sed 's|https://||')
echo "$H" > $WS/tunnel_host.txt
echo "[orch] tunnel: $H"

# 3. launch both workers in parallel
echo "[orch] launching workers..."
modal run benchmarks/b6_multihost_wan/modal_8b_wan_worker.py --worker-idx 0 > /tmp/w8b_0.log 2>&1 &
W0=$!
modal run benchmarks/b6_multihost_wan/modal_8b_wan_worker.py --worker-idx 1 > /tmp/w8b_1.log 2>&1 &
W1=$!
echo "[orch] workers launched ($W0 $W1); training ~20min"
wait $W0 $W1
echo "[orch] workers finished"
cat $WS/worker0_result.json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print('w0:',d.get('accepted'),d.get('verified_rate'))" 2>/dev/null
cat $WS/worker1_result.json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print('w1:',d.get('accepted'),d.get('verified_rate'))" 2>/dev/null

# 4. wait for coordinator epoch close
for i in $(seq 1 30); do
  [ -f $WS/coordinator_result_8b.json ] && break
  sleep 10
done
if [ ! -f $WS/coordinator_result_8b.json ]; then echo "[orch] ERROR: epoch never closed"; exit 1; fi
echo "[orch] epoch closed"

# 5. governor genuine evaluation
echo "[orch] running governor eval..."
modal run benchmarks/b6_multihost_wan/modal_8b_governor.py > /tmp/gov8b.log 2>&1
echo "[orch] governor done"
ls -la $WS/governor_8b_result.json
