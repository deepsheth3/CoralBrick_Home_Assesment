#!/bin/bash
# Stock vLLM: defaults + only what is needed to load. Usage: serve_vllm.sh <run_dir> [port] [extra serve flags...]
set -o pipefail
RUN=$1; PORT=${2:-8000}; shift 2 || true; mkdir -p "$RUN"   # further args = extra serve flags (iterations)
cmd=(/workspace/envs/vllm/bin/vllm serve /workspace/models/gpt-oss-120b
  --max-model-len 131072 --port "$PORT" "$@")
printf "%q " "${cmd[@]}" > "$RUN/server_command.sh"; echo >> "$RUN/server_command.sh"
/workspace/envs/vllm/bin/vllm --version > "$RUN/engine_version.txt" 2>&1
date -u +%s.%N > "$RUN/launch_epoch.txt"
"${cmd[@]}" 2>&1 | tee "$RUN/server.log"
