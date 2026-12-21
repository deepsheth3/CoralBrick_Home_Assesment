#!/bin/bash
# DRAFT, NOT YET RUN. Workload A: "AgentX-style" coding-agent session replay (NOT official AgentX).
# Plain Weka replay with the AgentX MVP rules passed explicitly, because --scenario inferencex-agentx-mvp
# enforces benchmark_duration >= 900 s and we run 300 s per concurrency point.
# Usage: run_workload_a.sh <port> <concurrency> <out_dir> [served_model_name]
# Pending decision: MAX_CTX (0/393 traces fit at 32768, see results/_setup/context_filter_stats.txt).
set -euo pipefail
PORT=$1; C=$2; OUT=$3; MODEL=${4:-/workspace/models/gpt-oss-120b}
MAX_CTX=${MAX_CTX:-32768}
mkdir -p "$OUT"
cmd=(/workspace/envs/bench/bin/aiperf profile
  --url "localhost:${PORT}"
  --model "$MODEL" --tokenizer /workspace/models/gpt-oss-120b
  --endpoint-type chat --streaming
  --public-dataset semianalysis_cc_traces_weka_062126
  --max-context-length "$MAX_CTX"
  --concurrency "$C"
  --benchmark-duration 300
  --extra-inputs ignore_eos:true
  --cache-bust first_turn_prefix
  --system-idle-gap-cap-seconds 10
  --trajectory-start-min-ratio 0.0 --trajectory-start-max-ratio 1.0
  --use-server-token-count
  --random-seed 20260707
  --server-metrics
  --ui simple
  --output-artifact-dir "$OUT")
printf "%q " "${cmd[@]}" > "$OUT/bench_command.sh"; echo >> "$OUT/bench_command.sh"
"${cmd[@]}" 2>&1 | tee "$OUT/aiperf_stdout.log"
