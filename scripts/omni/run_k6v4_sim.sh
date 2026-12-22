#!/bin/bash
# Optional run: simulated K6+V4+scale (run G's path), recall v2 then HumanEval+ on fresh BF16 servers, then restore flash_attn.py.
set -uo pipefail
T=/workspace/takehome; SP=/workspace/envs/vllm/lib/python3.12/site-packages; F=$SP/vllm/v1/attention/backends/flash_attn.py
cd $T
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] || { echo "GPU busy, abort"; exit 1; }
sha256sum -c <(sed "s|flash_attn.py|$F|" patches/flash_attn.py.orig.sha256) || { echo "STOP: installed flash_attn.py is not the original"; exit 1; }
cp scripts/omni/omni_kv.py $SP/omni_kv.py
mkdir -p /tmp/fa_patch && /workspace/envs/vllm/bin/python scripts/omni/patch_flash_attn.py $F /tmp/fa_patch
diff -q /tmp/fa_patch/flash_attn.py.diff patches/flash_attn.py.diff && echo "hook diff identical to patches/flash_attn.py.diff" || { echo "STOP: hook diff differs"; cp patches/flash_attn.py.orig $F; exit 1; }
export OMNI_KV_MODE=omni OMNI_KV_CONFIG=$T/results/omni_sweep/cfg_k6v4_scale.json OMNI_KV_DIR=/workspace/omni
./scripts/ladder_rung.sh omni-k6v4-scale-recall recall > /tmp/k6v4_recall.log 2>&1; echo "recall done $(date -u +%H:%M)"
SKIP_LC=1 ./scripts/ladder_rung.sh omni-k6v4-scale-humaneval pair > /tmp/k6v4_he.log 2>&1; echo "humaneval done $(date -u +%H:%M)"
cp patches/flash_attn.py.orig $F
sha256sum -c <(sed "s|flash_attn.py|$F|" patches/flash_attn.py.orig.sha256) && echo "ORIGINAL RESTORED $(date -u +%H:%M)"
