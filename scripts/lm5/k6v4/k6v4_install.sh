#!/bin/bash
# install: build the K6V4 files from patches/ (originals sha256-checked + *.k6v4.diff, plus lm5_k6v4.py and lm5_decode_v2.py)
#          and check them against the recorded sha256. Inert unless OMNI_KV_K6V4=1 (with OMNI_KV_LM5 = the K6V4 codebook file).
#          The k6v4 build contains the v2 build (OMNI_KV_LM5_V2) and the measured 5-bit path unchanged.
# restore: put the v2 build back (scripts/lm5/v2/lm5v2_install.sh install) and remove lm5_k6v4.py.
set -euo pipefail
T=/workspace/takehome; P=$T/patches; V=/workspace/envs/vllm/lib/python3.12/site-packages/vllm; W=/workspace/k6v4
if [ "$1" = install ]; then
  mkdir -p $W
  for b in int4_per_token_head triton_attn; do
    sha256sum -c <(sed "s|$b.py.orig|$P/$b.py.orig|" $P/$b.py.orig.sha256)
    cp $P/$b.py.orig $W/$b.py; patch -s $W/$b.py < $P/$b.py.k6v4.diff
    [ "$(sha256sum $W/$b.py | cut -c1-64)" = "$(cut -c1-64 $P/$b.py.k6v4.sha256)" ] && echo "$b k6v4 build sha256 OK"
  done
  (cd $P && sha256sum -c lm5_k6v4.py.sha256 && sha256sum -c lm5_decode_v2.py.sha256)
  cp $W/int4_per_token_head.py $V/v1/attention/ops/int4_per_token_head.py
  cp $W/triton_attn.py $V/v1/attention/backends/triton_attn.py
  cp $P/lm5_k6v4.py $V/v1/attention/ops/lm5_k6v4.py
  cp $P/lm5_decode_v2.py $V/v1/attention/ops/lm5_decode_v2.py
  echo "installed K6V4 build (active only with OMNI_KV_K6V4=1)"
else
  $T/scripts/lm5/v2/lm5v2_install.sh install
  rm -f $V/v1/attention/ops/lm5_k6v4.py
  echo "v2 build restored"
fi
