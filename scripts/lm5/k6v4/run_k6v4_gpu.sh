#!/bin/bash
# B4 on the box (no model): install the K6V4 build (sha256-checked), then gpu_k6v4.py -> results/lm5_v2/gpu_k6v4.log
set -uo pipefail
T=/workspace/takehome; I=/workspace/envs/vllm/lib/python3.12/site-packages/vllm/v1/attention/ops/int4_per_token_head.py
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] || { echo "GPU busy, abort"; exit 1; }
{ echo "start $(date -u +%H:%M:%S) UTC"
  $T/scripts/lm5/k6v4/k6v4_install.sh install
  /workspace/envs/vllm/bin/python $T/scripts/lm5/k6v4/gpu_k6v4.py $I /workspace/lm5v2/int4_per_token_head.py \
    $T/scripts/lm5/test_lm5.py /workspace/omni/capture.pt $T/results/omni_sweep/codebooks_lm5_rht.pt \
    $T/results/lm5_v2/codebooks_k6v4_rht.pt 2>&1 | grep -v "registered at"
  echo "gpu_k6v4 exit ${PIPESTATUS[0]}; end $(date -u +%H:%M:%S) UTC"; } > $T/results/lm5_v2/gpu_k6v4.log 2>&1
tail -40 $T/results/lm5_v2/gpu_k6v4.log
