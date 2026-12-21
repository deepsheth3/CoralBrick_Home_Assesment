# Run log

Instance: Vast.ai, 1x NVIDIA H100 80GB HBM3 (SXM), Xeon Gold 6448Y (128 threads), 503 GB RAM, 256 GB overlay disk.
Instance first boot (container fs created): 2026-12-21 01:54 (box clock, UTC). /workspace is NOT a persistent volume.

## GPU time tracker
Billing clock = instance wall-clock (GPU is rented whether idle or not). Elapsed is measured from 01:54.
| checkpoint | box time | elapsed wall-clock |
|---|---|---|
| end Phase 1 (paused at context decision) | 02:12 | 0 h 18 min |

## Entries

### 2026-12-21 01:58 — Phase 0 machine check
- nvidia-smi: H100 80GB HBM3, 81559 MiB, driver 595.91.07, CUDA (driver max) 13.2; local toolkit nvcc 13.2 (partial: no NCCL).
- df: 256 GB free on / (/workspace is on the same overlay; not a volume -> lost on destroy).
- RAM 503 GB total / 433 GB available; nproc 128; Python 3.12.3.
- HF download probe: 88 MB/s single stream.
- Surprise: hf repo is 196 GB total (root 65.3 GB + metal/ 65.2 + original/ 65.3). Downloading with --exclude metal/* original/*.
- Surprise: HF warns this IP is near its anonymous-download quota.

### 2026-12-21 02:02-02:12: Phase 1 downloads and installs
- Model: openai/gpt-oss-120b rev b5c939de, 26 files, 65,276,859,410 bytes, all sizes match HF manifest (results/_setup/model_verify.txt). ~9.5 min.
- First download attempt failed: `--exclude` takes one pattern per flag. Fixed in scripts/download_model.sh.
- Installs OK (EXIT=0): vllm (uv, --torch-backend=auto), sglang (uv, CI-tested torch cu134 index), bench (aiperf 0.15.0, datasets, transformers, pandas).
- Corpus: semianalysisai/cc-traces-weka-062126 rev 23f152f6 -> /workspace/data (1.85 GB, 393 traces, 98,827 requests).

### 2026-12-21 02:12: Decision: AgentX --scenario preset replaced by plain Weka replay
- Why: `--scenario inferencex-agentx-mvp` enforces min_benchmark_duration_seconds=900 (aiperf 0.15.0 source,
  aiperf/common/scenario/inferencex_agentx_mvp.py). Our plan is 300 s per concurrency point.
- Replacement: plain Weka replay with the scenario rules passed as explicit flags (scripts/run_workload_a.sh).
  Results are labelled "AgentX-style", not AgentX. Corpus pinned: semianalysis_cc_traces_weka_062126.

### 2026-12-21 02:12: Context-filter check (STOP condition hit)
- scripts/context_filter_stats.py (same rule as aiperf --max-context-length: drop trace if peak recorded in+out > limit).
- Per-request in+out: median 143,030 / p90 551,506 / max 996,579. Per-trace peak: median 226,315 / p90 696,834 / min 44,048.
- 32,768: 0/393 traces kept (0 requests). 65,536: 7 traces (172 req). 131,072: 82 traces (20.9%, 3,132 req = 3.2%).
- Surprise: no trace fits the planned 32K context at all. Paused for a decision from the user.
