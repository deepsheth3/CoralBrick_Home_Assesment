#!/bin/bash
# Stock vLLM: defaults + only what is needed to load. Usage: serve_vllm.sh <run_dir> [port]
set -o pipefail
RUN=$1; PORT=${2:-8000}; mkdir -p "$RUN"
cmd=(/workspace/envs/vllm/bin/vllm serve /workspace/models/gpt-oss-120b
  --gpu-memory-utilization 0.95 --max-model-len 131072 --port "$PORT")
printf "%q " "${cmd[@]}" > "$RUN/server_command.sh"; echo >> "$RUN/server_command.sh"
/workspace/envs/vllm/bin/vllm --version > "$RUN/engine_version.txt" 2>&1
date -u +%s.%N > "$RUN/launch_epoch.txt"
"${cmd[@]}" 2>&1 | tee "$RUN/server.log"
