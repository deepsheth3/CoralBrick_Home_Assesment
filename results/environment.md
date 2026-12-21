# Environment

Captured 2026-12-21 (box clock, UTC). Versions from `uv pip list` in each venv and `nvidia-smi`.

## Hardware / system
| Item | Value |
|---|---|
| GPU | 1x NVIDIA H100 80GB HBM3 (SXM), 81,559 MiB, compute capability 9.0 |
| Driver | 595.91.07 (max CUDA 13.2) |
| Local CUDA toolkit | nvcc 13.2.86 (partial install, no NCCL) |
| CPU / RAM | Xeon Gold 6448Y, 128 threads / 503 GB |
| Disk | 256 GB overlay (not a persistent volume) |
| Python | 3.12.3 (system), one venv per tool under /workspace/envs |

## Model
openai/gpt-oss-120b, HF revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a, HF-format files only
(metal/ and original/ excluded), 26 files, 65,276,859,410 bytes.

## envs/vllm
Installed with `uv pip install vllm --torch-backend=auto` (vLLM gpt-oss recipe).
| Package | Version |
|---|---|
| vllm | 0.35.0 |
| torch | 2.14.0+cu132 (CUDA 13.2) |
| nvidia-cuda-runtime | 13.2.75 |
| flashinfer-python | 0.7.6.post1 (no flashinfer-cubin / jit-cache: kernels JIT-compile on first start) |
| triton | 3.8.0 |
| transformers | 5.25.1 |
| nccl | nvidia-nccl-cu13 2.30.7 |

## envs/sglang
Installed with `uv pip install --prerelease=allow --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu134 sglang`
(the stack SGLang's install docs say CI tests).
| Package | Version |
|---|---|
| sglang | 1.0.1 |
| sglang-kernel | 0.4.12 |
| torch | 2.15.0+cu134 (CUDA 13.4, newer than the driver's max 13.2: watch for PTX / toolchain errors) |
| nvidia-cuda-runtime | 13.4.49 |
| flashinfer-python | 0.7.7 |
| triton | 3.9.0 |
| transformers | 5.19.0 |
| openai-harmony | 0.0.4 |

## envs/bench
| Package | Version |
|---|---|
| aiperf | 0.15.0 |
| datasets | 5.2.0 |
| transformers | 5.24.1 |
| pandas | 2.3.3 |
| huggingface-hub | 1.33.0 (aiperf pinned it down from 2.8.0, the version first installed for the hf CLI) |
