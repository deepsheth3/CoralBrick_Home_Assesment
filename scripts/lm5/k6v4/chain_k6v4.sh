#!/bin/bash
# B5 on the box: gated chain on K6V4 (installed by run_k6v4_gpu.sh): probe -> recall v2 -> HumanEval+ -> c=16 (20 min).
set -uo pipefail
T=/workspace/takehome; cd $T
export OMNI_KV_LM5=$T/results/lm5_v2/codebooks_k6v4_rht.pt OMNI_KV_K6V4=1
chk() { echo "$1: K6V4 tables lines $(grep -c 'OMNI_KV_K6V4 tables loaded' $1/server.log), read lines $(grep -c 'OMNI_KV_K6V4 read path first run' $1/server.log), errors $(grep -ciE 'error|traceback' $1/server.log), $(grep -o 'GPU KV cache size: [0-9,]* tokens' $1/server.log | head -1)"; }
LC_TURNS=$T/configs/accuracy_longctx_probe3.tsv ./scripts/ladder_rung.sh k6v4-probe3 lc --kv-cache-dtype int4_per_token_head > /tmp/b5a.log 2>&1
R5=$(ls -d results/*k6v4-probe3 | tail -1); chk $R5
TOK=$(python3 -c "
import json
for r in map(json.loads, open('$R5/accuracy/longctx_k6v4-probe3.jsonl')):
    if r['session'].startswith('1d10ca91'): print(r['decode_tok_s'])")
echo "probe done $(date -u +%H:%M) decode_92K=$TOK"
python3 -c "import sys; sys.exit(0 if float('$TOK' or 0) >= 70 else 1)" || { echo "GATE: decode at 92K $TOK < 70 tok/s: stop"; exit 0; }
./scripts/ladder_rung.sh k6v4-recall recall --kv-cache-dtype int4_per_token_head > /tmp/b5b.log 2>&1
RA=$(ls -d results/*k6v4-recall | tail -1); chk $RA; echo "recall done $(date -u +%H:%M)"
SKIP_LC=1 ./scripts/ladder_rung.sh k6v4-humaneval pair --kv-cache-dtype int4_per_token_head > /tmp/b5c.log 2>&1
RB=$(ls -d results/*k6v4-humaneval | tail -1); chk $RB; echo "humaneval done $(date -u +%H:%M)"
REC=$(python3 -c "import json,glob; print(json.load(open(glob.glob('$RA/accuracy/recall_*_v2.json')[0]))['overall'].split('/')[0])")
BASE=$(python3 -c "import json,glob; print(json.load(open(glob.glob('$RB/accuracy/accuracy_summary_*.json')[0]))['humaneval_base'])")
echo "accuracy: recall $REC/40 humaneval_base $BASE"
python3 -c "import sys; sys.exit(1 if int('$BASE') <= 140 or int('$REC') <= 22 else 0)" || { echo "GATE: accuracy FAIL: stop"; exit 0; }
./scripts/run_baseline.sh vllm 16 k6v4 --kv-cache-dtype int4_per_token_head > /tmp/b5d.log 2>&1
R7=$(ls -d results/*k6v4-workloadA-c16 | tail -1); chk $R7
/workspace/envs/bench/bin/python scripts/summarize_run.py $R7 configs/workload_a_order.tsv > /dev/null 2>&1
/workspace/envs/bench/bin/python scripts/lm5/metrics_share.py $R7 > $R7/time_share.txt 2>&1
echo "c16 done $(date -u +%H:%M) $R7"
