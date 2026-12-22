#!/bin/bash
# Track A on box 3: c=24 Workload A, 20 min each, fresh server each: A1 v2 (5-bit, bf16 levels), then A2 FP8.
set -uo pipefail
T=/workspace/takehome; cd $T
summ() { R=$(ls -d results/*$1-workloadA-c24 | tail -1); /workspace/envs/bench/bin/python scripts/summarize_run.py $R configs/workload_a_order.tsv > /dev/null 2>&1
         /workspace/envs/bench/bin/python scripts/lm5/metrics_share.py $R > $R/time_share.txt 2>&1; echo "$1 done $(date -u +%H:%M) $R"; }
OMNI_KV_LM5=$T/results/omni_sweep/codebooks_lm5_rht.pt OMNI_KV_LM5_V2=1 OMNI_KV_LM5_V2_LEVELS=bf16 \
  ./scripts/run_baseline.sh vllm 24 lm5v2-bf16 --kv-cache-dtype int4_per_token_head > /tmp/a1.log 2>&1; summ lm5v2-bf16
./scripts/run_baseline.sh vllm 24 fp8kv-box3 --kv-cache-dtype fp8 > /tmp/a2.log 2>&1; summ fp8kv-box3
