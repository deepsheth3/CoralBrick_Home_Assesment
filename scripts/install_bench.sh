#!/bin/bash
set -o pipefail
uv pip install --python /workspace/envs/bench/bin/python aiperf datasets transformers pandas 2>&1 | tee /workspace/takehome/results/_setup/install_bench.log
echo "EXIT=$?" | tee -a /workspace/takehome/results/_setup/install_bench.log
