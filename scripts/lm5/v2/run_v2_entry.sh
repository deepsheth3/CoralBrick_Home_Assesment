#!/bin/bash
# Step 4 on the box: install the v2 build, M1 exact checks, then test_v2_entry.py for both level formats.
#   scripts/lm5/v2/run_v2_entry.sh -> results/lm5_v2/v2_entry.log
set -uo pipefail
T=/workspace/takehome; PY=/workspace/envs/vllm/bin/python; OUT=$T/results/lm5_v2/v2_entry.log
V=/workspace/envs/vllm/lib/python3.12/site-packages/vllm; I=$V/v1/attention/ops/int4_per_token_head.py
C=/workspace/omni/capture.pt; CB=$T/results/omni_sweep/codebooks_lm5_rht.pt
{ echo "start $(date -u +%H:%M:%S) UTC"
  $T/scripts/lm5/v2/lm5v2_install.sh install
  echo "## M1 exact checks, installed v2 build (2-tuple lm5 = measured path) vs patches/int4_per_token_head.py.orig"
  OMNI_KV_LM5_V2=1 $PY $T/scripts/lm5/test_lm5.py $I $T/patches/int4_per_token_head.py.orig $C $CB cuda 2>&1 | grep -v "registered at"
  for lv in fp32 bf16; do
    echo "## entry-point test, OMNI_KV_LM5_V2_LEVELS=$lv"
    OMNI_KV_LM5_V2=1 OMNI_KV_LM5_V2_LEVELS=$lv $PY $T/scripts/lm5/v2/test_v2_entry.py $I /workspace/lm5/int4_per_token_head.py \
      $T/scripts/lm5/test_lm5.py $C $CB 2>&1 | grep -v "registered at"
  done
  echo "end $(date -u +%H:%M:%S) UTC"; } > $OUT 2>&1
tail -12 $OUT
