# Run log

Instance: Vast.ai, 1x NVIDIA H100 80GB HBM3 (SXM), Xeon Gold 6448Y (128 threads), 503 GB RAM, 256 GB overlay disk.
Instance first boot (container fs created): 2026-12-21 01:54 (box clock, UTC). /workspace is NOT a persistent volume.

## GPU time tracker
Billing clock = instance wall-clock (GPU is rented whether idle or not). Elapsed is measured from 01:54.
| checkpoint | box time | elapsed wall-clock |
|---|---|---|

## Entries

### 2026-12-21 01:58 — Phase 0 machine check
- nvidia-smi: H100 80GB HBM3, 81559 MiB, driver 595.91.07, CUDA (driver max) 13.2; local toolkit nvcc 13.2 (partial: no NCCL).
- df: 256 GB free on / (/workspace is on the same overlay; not a volume -> lost on destroy).
- RAM 503 GB total / 433 GB available; nproc 128; Python 3.12.3.
- HF download probe: 88 MB/s single stream.
- Surprise: hf repo is 196 GB total (root 65.3 GB + metal/ 65.2 + original/ 65.3). Downloading with --exclude metal/* original/*.
- Surprise: HF warns this IP is near its anonymous-download quota.
