#!/bin/bash
# Session 3 on the box (no model load; GPU must be free: after the chain and any FP8 baseline):
#   scripts/lm5/v2/run_v2_s3.sh -> results/lm5_v2/gpu_v2_s3.log
set -uo pipefail
T=/workspace/takehome; I=/workspace/envs/vllm/lib/python3.12/site-packages/vllm/v1/attention/ops/int4_per_token_head.py
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] || { echo "GPU busy, abort"; exit 1; }
cd $T/scripts/lm5/v2 && { echo "start $(date -u +%H:%M:%S) UTC; installed int4 $(sha256sum $I | cut -c1-16)"
  /workspace/envs/vllm/bin/python gpu_v2_s3.py $I $T/scripts/lm5/test_lm5.py /workspace/omni/capture.pt \
    $T/results/omni_sweep/codebooks_lm5_rht.pt 2>&1 | grep -v "registered at"
  echo "end $(date -u +%H:%M:%S) UTC"; } > $T/results/lm5_v2/gpu_v2_s3.log 2>&1
tail -30 $T/results/lm5_v2/gpu_v2_s3.log
