#!/bin/bash
# Workload A: Open-SWE session replay, closed loop, no think time (configs/workload_a_README.md).
# One run = warmup, then a fixed 20-minute measurement window. Sessions are taken in the seeded order of
# configs/workload_a_order.tsv (numbered symlinks; raw-payload loads files in name order; sequential sampling).
# Warmup and measurement share the sampler, so measured sessions follow the warmup sessions and never hit a
# cache that warmup filled for them.
# Usage: run_workload_a.sh <port> <concurrency> <out_dir>
set -euo pipefail
PORT=$1; C=$2; OUT=$3
WARMUP=$(( 2 * C > 8 ? 2 * C : 8 ))   # warmup requests: max(8, 2 x concurrency); in-flight warmup requests drain first
mkdir -p "$OUT"
cmd=(/workspace/envs/bench/bin/aiperf profile
  --url "localhost:${PORT}"
  --model /workspace/models/gpt-oss-120b --tokenizer /workspace/models/gpt-oss-120b
  --endpoint-type chat --streaming
  --custom-dataset-type raw-payload --input-file /workspace/data/workload_a/ordered
  --dataset-sampling-strategy sequential
  --concurrency "$C"
  --warmup-request-count "$WARMUP"
  --benchmark-duration 1200 --benchmark-grace-period 180
  --use-server-token-count
  --goodput "time_to_first_token:2000 inter_token_latency:25"
  --random-seed 20261221
  --export-level records
  --ui simple
  --output-artifact-dir "$OUT/aiperf")
printf "%q " "${cmd[@]}" > "$OUT/bench_command.sh"; echo >> "$OUT/bench_command.sh"
cd /tmp && "${cmd[@]}" 2>&1 | tee "$OUT/aiperf_stdout.log"
