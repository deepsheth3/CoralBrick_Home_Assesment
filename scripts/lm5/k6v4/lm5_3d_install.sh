#!/bin/bash
# Install the K6V4 build (k6v4_install.sh), then triton_attn.py with the 3D decode threshold (patches/*.k6v4_3d.*), sha256-checked.
set -euo pipefail
T=/workspace/takehome; P=$T/patches; V=/workspace/envs/vllm/lib/python3.12/site-packages/vllm; W=/workspace/k6v4_3d
$T/scripts/lm5/k6v4/k6v4_install.sh install
mkdir -p $W; cp $P/triton_attn.py.orig $W/triton_attn.py; patch -s $W/triton_attn.py < $P/triton_attn.py.k6v4_3d.diff
[ "$(sha256sum $W/triton_attn.py | cut -c1-64)" = "$(cut -c1-64 $P/triton_attn.py.k6v4_3d.sha256)" ] && echo "triton_attn 3D build sha256 OK"
cp $W/triton_attn.py $V/v1/attention/backends/triton_attn.py
echo "installed K6V4 + 3D-threshold build (threshold change active only with OMNI_KV_LM5 + OMNI_KV_LM5_V2=1 or OMNI_KV_K6V4=1)"
