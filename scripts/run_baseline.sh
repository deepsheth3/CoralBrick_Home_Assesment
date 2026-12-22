#!/bin/bash
# One baseline run: fresh server (empty prefix cache) -> Workload A -> shutdown -> confirm GPU memory freed.
# Usage: run_baseline.sh <vllm|sglang> <concurrency> [tag extra-serve-flags...]   (run inside tmux)
# tag (e.g. swa0.1) is added to the run folder name; extra serve flags are passed to serve_<engine>.sh.
set -uo pipefail
ENGINE=$1; C=$2; T=/workspace/takehome; TAG=${3:+-$3}; EXTRA="${*:4}"
case $ENGINE in vllm) PORT=8000 ;; sglang) PORT=30000 ;; *) echo "engine?"; exit 1 ;; esac
RUN=$T/results/$(date -u +%Y%m%d-%H%M)-$ENGINE$TAG-workloadA-c$C
mkdir -p "$RUN"
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] || { echo "GPU busy, abort"; exit 1; }
tmux new-session -d -s "srv_$ENGINE" "env OMNI_KV_LM5=${OMNI_KV_LM5:-} OMNI_KV_LM5_V2=${OMNI_KV_LM5_V2:-} OMNI_KV_LM5_V2_LEVELS=${OMNI_KV_LM5_V2_LEVELS:-} OMNI_KV_K6V4=${OMNI_KV_K6V4:-} $T/scripts/serve_$ENGINE.sh $RUN $PORT $EXTRA"
for i in $(seq 1 120); do sleep 5; curl -sf "localhost:$PORT/health" >/dev/null && break; done
curl -sf "localhost:$PORT/health" >/dev/null || { echo "server not healthy"; tmux kill-session -t "srv_$ENGINE"; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN/gpu_util.csv" &
SMI=$!
curl -s "localhost:$PORT/metrics" > "$RUN/metrics_before.txt"
date -u +%s > "$RUN/bench_start_epoch.txt"
"$T/scripts/run_workload_a.sh" "$PORT" "$C" "$RUN"; RC=$?
date -u +%s > "$RUN/bench_end_epoch.txt"
curl -s "localhost:$PORT/metrics" > "$RUN/metrics_after.txt"
kill $SMI
tmux send-keys -t "srv_$ENGINE" C-c
for i in $(seq 1 60); do sleep 2; tmux has-session -t "srv_$ENGINE" 2>/dev/null || break; done
sleep 3; echo "aiperf_exit=$RC gpu_mem_after_MiB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee "$RUN/run_status.txt"
