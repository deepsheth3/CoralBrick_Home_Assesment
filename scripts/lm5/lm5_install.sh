#!/bin/bash
# install: copy the 4 patched files (/workspace/lm5) into vLLM; restore: copy the saved originals back and verify sha256.
# Usage: lm5_install.sh install|restore
set -euo pipefail
V=/workspace/envs/vllm/lib/python3.12/site-packages/vllm; P=/workspace/takehome/patches
declare -A F=([int4_per_token_head]=v1/attention/ops [triton_attn]=v1/attention/backends
              [triton_reshape_and_cache_flash]=v1/attention/ops [triton_unified_attention]=v1/attention/ops)
for b in "${!F[@]}"; do
  dst=$V/${F[$b]}/$b.py
  if [ "$1" = install ]; then
    cp /workspace/lm5/$b.py "$dst"; cmp /workspace/lm5/$b.py "$dst" && echo "installed $b"
  else
    cp $P/$b.py.orig "$dst"; sed "s|$b.py.orig|$dst|" $P/$b.py.orig.sha256 | sha256sum -c
  fi
done
