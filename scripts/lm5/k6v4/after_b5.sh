#!/bin/bash
# Queued after B5 (user): install the 3D-threshold build, verify at 24 x 40K, then ONE c=24 Workload A run on the codec B5 supports.
set -uo pipefail
T=/workspace/takehome; cd $T
while tmux has-session -t b5 2>/dev/null; do sleep 20; done
echo "B5 ended $(date -u +%H:%M)"; cat /workspace/b5.log
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] || { echo "GPU busy, abort"; exit 1; }
scripts/lm5/k6v4/lm5_3d_install.sh
I=/workspace/envs/vllm/lib/python3.12/site-packages/vllm/v1/attention/ops/int4_per_token_head.py
/workspace/envs/vllm/bin/python scripts/lm5/k6v4/c24_3d_verify.py $I scripts/lm5/test_lm5.py /workspace/omni/capture.pt \
  results/omni_sweep/codebooks_lm5_rht.pt results/lm5_v2/codebooks_k6v4_rht.pt 2>&1 | grep -v "registered at" | tee results/lm5_v2/c24_3d_verify.log
# codec choice (user rule): K6V4 if its accuracy is not a fail and at least as good as 5-bit v2 (HumanEval+ base 143, recall 27)
RA=$(ls -d results/*k6v4-recall | tail -1); RB=$(ls -d results/*k6v4-humaneval | tail -1)
REC=$(python3 -c "import json,glob; print(json.load(open(glob.glob('$RA/accuracy/recall_*_v2.json')[0]))['overall'].split('/')[0])" 2>/dev/null || echo 0)
BASE=$(python3 -c "import json,glob; print(json.load(open(glob.glob('$RB/accuracy/accuracy_summary_*.json')[0]))['humaneval_base'])" 2>/dev/null || echo 0)
if [ "$BASE" -gt 140 ] && [ "$REC" -gt 22 ] && [ "$BASE" -ge 143 ] && [ "$REC" -ge 27 ]; then
  echo "codec: K6V4 (recall $REC, base $BASE)"; export OMNI_KV_LM5=$T/results/lm5_v2/codebooks_k6v4_rht.pt OMNI_KV_K6V4=1; TAG=k6v4-3d
else
  echo "codec: 5-bit v2 (K6V4 recall $REC, base $BASE)"; export OMNI_KV_LM5=$T/results/omni_sweep/codebooks_lm5_rht.pt OMNI_KV_LM5_V2=1 OMNI_KV_LM5_V2_LEVELS=bf16; TAG=lm5v2-3d
fi
./scripts/run_baseline.sh vllm 24 $TAG --kv-cache-dtype int4_per_token_head > /tmp/c24_3d.log 2>&1
R=$(ls -d results/*$TAG-workloadA-c24 | tail -1)
/workspace/envs/bench/bin/python scripts/summarize_run.py $R configs/workload_a_order.tsv > /dev/null 2>&1
/workspace/envs/bench/bin/python scripts/lm5/metrics_share.py $R > $R/time_share.txt 2>&1
echo "$R: 3D threshold line: $(grep -c 'OMNI_KV_LM5 3D decode threshold' $R/server.log); $(grep -o 'GPU KV cache size: [0-9,]* tokens' $R/server.log | head -1); errors $(grep -ciE 'error|traceback' $R/server.log)"
echo "c24 done $(date -u +%H:%M) $R"
