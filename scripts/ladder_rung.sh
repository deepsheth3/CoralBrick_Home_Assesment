#!/bin/bash
# One KV-ladder rung: fresh vLLM server with one --kv-cache-dtype change, 12-minute start limit (user, 2026-12-21), capacity + per-layer
# KV dtype from the startup log, then tests, then shutdown + GPU-free check.
# Usage: ladder_rung.sh <label> <tests: recall|recall2|pair+recall> [extra serve flags...]
#   recall2 = recall test twice (BF16 noise). pair = accuracy_pair.sh (HumanEval+ + long-context).
set -uo pipefail
LABEL=$1; TESTS=$2; shift 2; T=/workspace/takehome; M=/workspace/models/gpt-oss-120b; BP=/workspace/envs/bench/bin/python
RUN=$T/results/$(date -u +%Y%m%d-%H%M)-vllm-kvladder-$LABEL; mkdir -p "$RUN/accuracy"
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] || { echo "GPU busy"; exit 1; }
tmux new-session -d -s vllm "$T/scripts/serve_vllm.sh $RUN 8000 $*"
START=$(date +%s); OK=0
while [ $(( $(date +%s) - START )) -lt 720 ]; do
  sleep 5; curl -sf localhost:8000/health >/dev/null && { OK=1; break; }
  tmux has-session -t vllm 2>/dev/null || break
done
STARTUP_S=$(( $(date +%s) - START ))
{ echo "label=$LABEL flags=$* startup_s=$STARTUP_S healthy=$OK"
  grep -E "GPU KV cache size|Extended KV cache|Available KV cache memory|attention \||kv.cache.dtype|Using .* data type to store kv|not supported|fall ?back|Error|error" "$RUN/server.log" | grep -vE "jit_monitor|Loading safetensors" | cut -c1-260
} > "$RUN/ladder_start.txt"
cat "$RUN/ladder_start.txt"
stop() { tmux send-keys -t vllm C-c 2>/dev/null; for i in $(seq 1 30); do sleep 2; tmux has-session -t vllm 2>/dev/null || break; done
         tmux kill-session -t vllm 2>/dev/null; sleep 3; echo "gpu_mem_after_MiB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a "$RUN/ladder_start.txt"; }
if [ "$OK" != 1 ]; then echo "RUNG FAILED: not healthy within 720 s (or server exited)" | tee -a "$RUN/ladder_start.txt"; tail -20 "$RUN/server.log"; stop; exit 2; fi
cd /tmp
case $TESTS in *pair*) "$T/scripts/accuracy_pair.sh" 8000 "$RUN/accuracy" "$LABEL" > "$RUN/accuracy_pair.log" 2>&1; tail -1 "$RUN/accuracy_pair.log" ;; esac
$BP -I $T/scripts/longctx_recall.py run 8000 $M /workspace/data/recall_prompts.jsonl "$RUN/accuracy/recall_$LABEL.jsonl" > "$RUN/accuracy/recall_$LABEL.log" 2>&1
$BP -I $T/scripts/longctx_recall.py score "$RUN/accuracy/recall_$LABEL.jsonl" | tee "$RUN/accuracy/recall_$LABEL.json"
# v2: same needles, unambiguous question wording (supplementary to the user-specified v1)
$BP -I $T/scripts/longctx_recall.py run 8000 $M /workspace/data/recall_prompts_v2.jsonl "$RUN/accuracy/recall_${LABEL}_v2.jsonl" > "$RUN/accuracy/recall_${LABEL}_v2.log" 2>&1
$BP -I $T/scripts/longctx_recall.py score "$RUN/accuracy/recall_${LABEL}_v2.jsonl" | tee "$RUN/accuracy/recall_${LABEL}_v2.json"
if [ "$TESTS" = recall2 ]; then
  $BP -I $T/scripts/longctx_recall.py run 8000 $M /workspace/data/recall_prompts.jsonl "$RUN/accuracy/recall_${LABEL}_run2.jsonl" > "$RUN/accuracy/recall_${LABEL}_run2.log" 2>&1
  $BP -I $T/scripts/longctx_recall.py score "$RUN/accuracy/recall_${LABEL}_run2.jsonl" | tee "$RUN/accuracy/recall_${LABEL}_run2.json"
fi
stop
echo "RUNG DONE $RUN"
