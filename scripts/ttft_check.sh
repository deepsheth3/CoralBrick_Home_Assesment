#!/bin/bash
# One Workload A request through AIPerf with raw SSE export, to see what AIPerf's TTFT counts.
# Usage: ttft_check.sh <port> <out_dir>   (uses turn 7 of session b77701ed: 2,826 output tokens)
set -euo pipefail
PORT=$1; OUT=$2; mkdir -p "$OUT/input"
sed -n 8p /workspace/data/workload_a/sessions/b77701ed-d148-4512-960f-44a869c1c728.jsonl > "$OUT/input/b77701ed-turn7.jsonl"
# EXTRA: optional extra aiperf flags, e.g. EXTRA=--use-server-token-count
cmd=(/workspace/envs/bench/bin/aiperf profile --url "localhost:${PORT}"
  --model /workspace/models/gpt-oss-120b --tokenizer /workspace/models/gpt-oss-120b
  --endpoint-type chat --streaming
  --custom-dataset-type raw-payload --input-file "$OUT/input"
  --concurrency 1 --request-count 1 --export-level raw --ui simple
  --output-artifact-dir "$OUT/aiperf" ${EXTRA:-})
printf "%q " "${cmd[@]}" > "$OUT/bench_command.sh"; echo >> "$OUT/bench_command.sh"
cd /tmp && "${cmd[@]}" > "$OUT/aiperf_stdout.log" 2>&1
echo "aiperf exit=$?"
find "$OUT/aiperf" -name "*.jsonl" -o -name "*.json" | head -20
