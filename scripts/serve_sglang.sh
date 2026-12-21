#!/bin/bash
# Stock SGLang: defaults + only what is needed to load, plus --enable-metrics (needed for /metrics;
# observability only). --mem-fraction-static 0.95: the default 0.83 fails to load (needs > 0.843).
# --reasoning-parser/--tool-call-parser gpt-oss: correctness (parsed reasoning + tool calls, as vLLM does by default). Usage: serve_sglang.sh <run_dir> [port] [extra serve flags...]
set -o pipefail
RUN=$1; PORT=${2:-30000}; shift 2 || true; mkdir -p "$RUN"   # any further args are extra serve flags (iterations)
cmd=(/workspace/envs/sglang/bin/sglang serve --model-path /workspace/models/gpt-oss-120b
  --context-length 131072 --port "$PORT" --enable-metrics --mem-fraction-static 0.95 --reasoning-parser gpt-oss --tool-call-parser gpt-oss "$@")
printf "%q " "${cmd[@]}" > "$RUN/server_command.sh"; echo >> "$RUN/server_command.sh"
/workspace/envs/sglang/bin/python -c "import sglang,torch;print(\"sglang\",sglang.__version__,\"torch\",torch.__version__,torch.version.cuda)" > "$RUN/engine_version.txt" 2>&1
date -u +%s.%N > "$RUN/launch_epoch.txt"
"${cmd[@]}" 2>&1 | tee "$RUN/server.log"
