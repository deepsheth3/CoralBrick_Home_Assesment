#!/bin/bash
# Three simulated runs back to back (HumanEval+ + recall v2 each), then restore the original vLLM file and verify its sha256.
T=/workspace/takehome; C=$T/results/omni_sweep; cd $T
for spec in "omni-lm5-scale-r2:cfg_lm5_scale.json" "omni-lm5:cfg_lm5.json" "omni-lm6-scale:cfg_lm6_scale.json"; do
  label=${spec%%:*}; cfg=${spec##*:}
  SKIP_LC=1 OMNI_KV_MODE=omni OMNI_KV_CONFIG=$C/$cfg ./scripts/ladder_rung.sh $label pair+recall > /tmp/ladder_$label.log 2>&1
  echo "$label done $(date -u +%H:%M)"
done
SP=/workspace/envs/vllm/lib/python3.12/site-packages; F=$SP/vllm/v1/attention/backends/flash_attn.py
cp $T/patches/flash_attn.py.orig $F
cd $T/patches && sed "s|flash_attn.py|$F|" flash_attn.py.orig.sha256 | sha256sum -c && echo "ORIGINAL RESTORED $(date -u +%H:%M)"
