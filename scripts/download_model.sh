#!/bin/bash
# Downloads HF-format weights only (skips duplicate metal/ and original/ copies, ~130 GB).
set -o pipefail
/workspace/envs/bench/bin/hf download openai/gpt-oss-120b --local-dir /workspace/models/gpt-oss-120b \
  --exclude "metal/*" --exclude "original/*" 2>&1 | tee /workspace/takehome/results/_setup/model_download.log
echo "DL_EXIT=$?" | tee -a /workspace/takehome/results/_setup/model_download.log
