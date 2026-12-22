#!/bin/bash
# Waits for Track A (tmux trackA), then B4 (install K6V4 build + no-model session); B5 chain only if B4 passed its gates.
set -uo pipefail
T=/workspace/takehome
while tmux has-session -t trackA 2>/dev/null; do sleep 20; done
echo "trackA ended $(date -u +%H:%M)"
$T/scripts/lm5/k6v4/run_k6v4_gpu.sh > /dev/null 2>&1
grep -q "gpu_k6v4 exit 0" $T/results/lm5_v2/gpu_k6v4.log || { echo "B4 STOP (see results/lm5_v2/gpu_k6v4.log) $(date -u +%H:%M)"; exit 0; }
echo "B4 passed $(date -u +%H:%M)"
$T/scripts/lm5/k6v4/chain_k6v4.sh
