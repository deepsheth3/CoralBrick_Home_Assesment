#!/bin/bash
# Step D: the whole GPU session for the v2 read path (no model load). Run on the box from /workspace/takehome:
#   scripts/lm5/v2/run_v2_gpu.sh   -> results/lm5_v2/gpu_v2.log
# 1) M1 exact checks on the installed (measured) build: codes exact, stock int4 bitwise unchanged (test_lm5.py)
# 2) gpu_v2.py: accuracy of every v2 variant on real layers, micro-benchmark old vs new, knob sweep
set -uo pipefail
T=/workspace/takehome; P=/workspace/envs/vllm/bin/python; OUT=$T/results/lm5_v2/gpu_v2.log
I=/workspace/envs/vllm/lib/python3.12/site-packages/vllm/v1/attention/ops/int4_per_token_head.py
C=/workspace/omni/capture.pt; CB=$T/results/omni_sweep/codebooks_lm5_rht.pt
mkdir -p $T/results/lm5_v2
{ echo "start $(date -u +%H:%M:%S) UTC; GPU: $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
  echo "installed int4 sha256: $(sha256sum $I | cut -c1-16)"
  echo "## 0. M1 exact checks (installed build vs patches/int4_per_token_head.py.orig)"
  $P $T/scripts/lm5/test_lm5.py $I $T/patches/int4_per_token_head.py.orig $C $CB cuda 2>&1 | grep -v "registered at"
  cd $T/scripts/lm5/v2 && $P gpu_v2.py $I $T/scripts/lm5/test_lm5.py $C $CB 2>&1 | grep -v "registered at"
  echo "end $(date -u +%H:%M:%S) UTC"; } > $OUT 2>&1
tail -5 $OUT
