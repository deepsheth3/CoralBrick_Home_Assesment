#!/bin/bash
# install: build the LM5 v2 files from patches/ (originals sha256-checked + *.lm5v2.diff, plus lm5_decode_v2.py) into vLLM and
#          check the results against the recorded sha256. The two other measured-build files (triton_reshape_and_cache_flash,
#          triton_unified_attention: lm5 pass-through) stay as installed by scripts/lm5/lm5_install.sh.
# restore: put the measured build back (from /workspace/lm5 via lm5_install.sh) and remove lm5_decode_v2.py.
set -euo pipefail
T=/workspace/takehome; P=$T/patches; V=/workspace/envs/vllm/lib/python3.12/site-packages/vllm; W=/workspace/lm5v2
if [ "$1" = install ]; then
  mkdir -p $W
  for b in int4_per_token_head triton_attn; do
    sha256sum -c <(sed "s|$b.py.orig|$P/$b.py.orig|" $P/$b.py.orig.sha256)
    cp $P/$b.py.orig $W/$b.py; patch -s $W/$b.py < $P/$b.py.lm5v2.diff
    [ "$(sha256sum $W/$b.py | cut -c1-64)" = "$(cut -c1-64 $P/$b.py.lm5v2.sha256)" ] && echo "$b v2 build sha256 OK"
  done
  (cd $P && sha256sum -c lm5_decode_v2.py.sha256)
  cp $W/int4_per_token_head.py $V/v1/attention/ops/int4_per_token_head.py
  cp $W/triton_attn.py $V/v1/attention/backends/triton_attn.py
  cp $P/lm5_decode_v2.py $V/v1/attention/ops/lm5_decode_v2.py
  echo "installed LM5 v2 build (active only with OMNI_KV_LM5_V2=1)"
else
  $T/scripts/lm5/lm5_install.sh install
  rm -f $V/v1/attention/ops/lm5_decode_v2.py
  echo "measured LM5 build restored"
fi
