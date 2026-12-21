#!/bin/bash
# Per SGLang install docs: the CI-tested stack (torch cu134 from the PyTorch index).
set -o pipefail
uv pip install --python /workspace/envs/sglang/bin/python --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu134 sglang 2>&1 | tee /workspace/takehome/results/_setup/install_sglang.log
echo "EXIT=$?" | tee -a /workspace/takehome/results/_setup/install_sglang.log
