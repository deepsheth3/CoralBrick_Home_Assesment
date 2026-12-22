#!/bin/bash
# Steps 2 and 2b of the speed plan, back to back after step 1 (tmux lm5run) ends.
cd /workspace/takehome
while tmux has-session -t lm5run 2>/dev/null; do sleep 10; done
export OMNI_KV_LM5=/workspace/takehome/results/omni_sweep/codebooks_lm5_rht.pt LC_TURNS=/workspace/takehome/configs/accuracy_longctx_probe3.tsv
./scripts/ladder_rung.sh lm5-packed-probe3 lc --kv-cache-dtype int4_per_token_head > /tmp/ladder_lm5-packed-probe3.log 2>&1
echo "step2 done $(date -u +%H:%M)"
./scripts/ladder_rung.sh lm5-packed-swa-probe3 lc --kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers sliding_window > /tmp/ladder_lm5-packed-swa-probe3.log 2>&1
echo "step2b done $(date -u +%H:%M)"
