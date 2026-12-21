# Environment: box 2 (93.91.156.94, from 2026-12-21)

| Item | Box 2 | Box 1 (80.188.223.202, retired) |
|---|---|---|
| GPU | 1x NVIDIA H100 80GB HBM3 (SXM), 81,559 MiB, VBIOS 96.00.84.00.03 | 1x NVIDIA H100 80GB HBM3 (SXM), 81,559 MiB |
| Driver | **620.70.10** | 595.91.07 |
| CUDA (driver max) | **13.5** | 13.2 |
| CPU | Intel Xeon Platinum 8568Y+, 192 threads | Intel Xeon Gold 6448Y, 128 threads |
| RAM | 1,007 GB | 503 GB |
| Disk | 256 GB overlay, not a persistent volume | 256 GB overlay, not a persistent volume |
| OS / kernel | Ubuntu 24.04.5 container, host kernel 6.8.0-149 | Ubuntu 24.04.5 container, host kernel 6.8.0-138 |

Software (same pins as box 1; see results/_setup/env_freeze_20261221/):
- envs/vllm: vllm 0.35.0, torch 2.14.0+cu132 (`uv pip install vllm==0.35.0 torch==2.14.0 --torch-backend=cu132`).
  pip freeze vs box 1: one difference, anthropic 2.24.0 vs 2.23.0 (not used by vLLM serving).
- envs/bench: synced to box 1's freeze exactly (`uv pip sync` from pip_freeze_bench.txt): 0 differences. aiperf 0.15.0.
- envs/evalplus (new, box 2 only): evalplus 0.3.1 for HumanEval+, kept separate because installing it into envs/bench
  changed protobuf (7.37.1 -> 5.29.6), fastapi and pyarrow.
- SGLang is not installed on box 2 (today's plan is vLLM only).
- Model: openai/gpt-oss-120b revision b5c939de (pinned), 26 HF-format files, sizes verified.
