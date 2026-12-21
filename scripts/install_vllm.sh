#!/bin/bash
# Per vLLM gpt-oss recipe: uv pip install vllm --torch-backend=auto
set -o pipefail
cd /workspace/envs && uv pip install --python /workspace/envs/vllm/bin/python vllm --torch-backend=auto 2>&1 | tee /workspace/takehome/results/_setup/install_vllm.log
echo "EXIT=$?" | tee -a /workspace/takehome/results/_setup/install_vllm.log
