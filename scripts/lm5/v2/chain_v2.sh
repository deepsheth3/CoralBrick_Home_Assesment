#!/bin/bash
# Steps 5-7 on box 3, back to back, with the user's gates. v2 read path, bf16 levels.
set -uo pipefail
T=/workspace/takehome; cd $T
export OMNI_KV_LM5=$T/results/omni_sweep/codebooks_lm5_rht.pt OMNI_KV_LM5_V2=1 OMNI_KV_LM5_V2_LEVELS=bf16
while tmux has-session -t rebuild 2>/dev/null; do sleep 10; done
grep -q "recall_prompts_v2.jsonl: OK" /workspace/rebuild_box3.log && grep -q "sha256 match 306/306, mismatch 0, missing 0" /workspace/rebuild_box3.log \
  && grep -q "order vs configs/workload_a_order.tsv: identical" /workspace/rebuild_box3.log \
  || { echo "STOP: rebuild verification not clean (see /workspace/rebuild_box3.log)"; exit 1; }
# step 5: probe
LC_TURNS=$T/configs/accuracy_longctx_probe3.tsv ./scripts/ladder_rung.sh lm5v2-bf16-probe3 lc --kv-cache-dtype int4_per_token_head > /tmp/l5.log 2>&1
R5=$(ls -d results/*lm5v2-bf16-probe3 | tail -1)
TOK=$(python3 -c "
import json
for r in map(json.loads, open('$R5/accuracy/longctx_lm5v2-bf16-probe3.jsonl')):
    if r['session'].startswith('1d10ca91'): print(r['decode_tok_s'])")
echo "step5 done $(date -u +%H:%M) $R5 decode_92K=$TOK"
python3 -c "import sys; sys.exit(0 if float('$TOK' or 0) >= 70 else 1)" || { echo "GATE: decode at 92K $TOK < 70 tok/s: stop"; exit 0; }
# step 6: recall v2, then HumanEval+ (fresh server each)
./scripts/ladder_rung.sh lm5v2-bf16-recall recall --kv-cache-dtype int4_per_token_head > /tmp/l6a.log 2>&1
R6A=$(ls -d results/*lm5v2-bf16-recall | tail -1); echo "recall done $(date -u +%H:%M) $R6A"
SKIP_LC=1 ./scripts/ladder_rung.sh lm5v2-bf16-humaneval pair --kv-cache-dtype int4_per_token_head > /tmp/l6b.log 2>&1
R6B=$(ls -d results/*lm5v2-bf16-humaneval | tail -1); echo "humaneval done $(date -u +%H:%M) $R6B"
REC=$(python3 -c "import json,glob; print(json.load(open(glob.glob('$R6A/accuracy/recall_*_v2.json')[0]))['overall'].split('/')[0])")
BASE=$(python3 -c "import json,glob; print(json.load(open(glob.glob('$R6B/accuracy/accuracy_summary_*.json')[0]))['humaneval_base'])")
echo "accuracy: recall $REC/40 humaneval_base $BASE"
python3 -c "import sys; sys.exit(1 if int('$BASE') <= 140 or int('$REC') <= 22 else 0)" || { echo "GATE: accuracy FAIL: stop"; exit 0; }
# step 7: c=16 Workload A, 20 min
./scripts/run_baseline.sh vllm 16 lm5v2-bf16 --kv-cache-dtype int4_per_token_head > /tmp/l7.log 2>&1
R7=$(ls -d results/*lm5v2-bf16-workloadA-c16 | tail -1)
/workspace/envs/bench/bin/python scripts/summarize_run.py $R7 configs/workload_a_order.tsv > /dev/null 2>&1
/workspace/envs/bench/bin/python scripts/lm5/metrics_share.py $R7 > $R7/time_share.txt 2>&1
echo "step7 done $(date -u +%H:%M) $R7"
