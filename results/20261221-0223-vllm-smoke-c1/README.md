# vLLM smoke test (Phase 2)

Run dir: results/20261221-0223-vllm-smoke-c1/ (server_command.sh, server.log, smoke_chat.json, metrics_after_smoke.txt)

Server command (stock + only what is needed to load):
`vllm serve /workspace/models/gpt-oss-120b --gpu-memory-utilization 0.95 --max-model-len 131072 --port 8000`

| Item | Value (from server.log) |
|---|---|
| vLLM | 0.35.0, V1 engine |
| Prefix caching (APC) | ON by default (`enable_prefix_caching=True`) |
| Chunked prefill | ON, max_num_batched_tokens=8192 |
| Weights in GPU memory | 61.43 GiB (load 22.2 s) |
| Peak activation / CUDA graph memory | 2.74 GiB / 1.19 GiB |
| KV cache | 8.68 GiB = 3,952 blocks = **224,532 tokens** |
| Max concurrency at 131,072 tokens/request | **1.71x** (vLLM's own figure) |
| CUDA graphs | FULL_AND_PIECEWISE; 83 piecewise sizes [1,2,3,4,5,6,8,...,1024], 64 full; max capture size 1024 (vLLM override); capture took 71 s |
| MoE kernel | OAITritonMxfp4ExpertsMonolithic (MXFP4 weights) |
| Startup (launch -> "Application startup complete") | 249 s (02:23:11 -> 02:27:20); first launch, includes FlashInfer JIT build |

Smoke request: `/v1/chat/completions` with request field `"reasoning_effort": "low"`, max_tokens 512.
Result: 1.35 s, 84 prompt / 187 completion tokens (3 reasoning tokens, "Provide code."), finish=stop,
correct iterative Fibonacci function. Coherent.

Metrics endpoint: `GET /metrics` (Prometheus).
| Need | Metric |
|---|---|
| Prefix-cache hit rate | `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` (token counts; take deltas over a run) |
| KV-cache usage | `vllm:kv_cache_usage_perc` (gauge, 1.0 = 100%) |
| Preemptions | `vllm:num_preemptions_total` (counter), `vllm:request_num_preemptions` (histogram) |
| Queueing | `vllm:num_requests_running`, `vllm:num_requests_waiting` |

Shutdown: Ctrl-C in tmux; afterwards nvidia-smi shows 0 MiB used, no compute processes.

Startup surprises:
- Transient CUDA allocator "OOM" warnings at 02:24:06 during weight loading (allocator retries); loading completed normally.
- FlashInfer precompiled kernels missing (flashinfer-cubin not installed), so they JIT-compile on first start. Later starts should be faster (cache).
- vLLM warns that gpu_memory_utilization=0.95 keeps 1.2 GiB out of the KV cache; leaving it unset would give a slightly larger KV cache. Kept 0.95 as specified.
