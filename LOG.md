# Run log

Instance: Vast.ai, 1x NVIDIA H100 80GB HBM3 (SXM), Xeon Gold 6448Y (128 threads), 503 GB RAM, 256 GB overlay disk.
Instance first boot (container fs created): 2026-12-21 01:54 (box clock, UTC). /workspace is NOT a persistent volume.

## GPU time tracker
Billing clock = instance wall-clock (GPU is rented whether idle or not). Elapsed is measured from 01:54.
| checkpoint | box time | elapsed wall-clock |
|---|---|---|
| end Phase 1 (paused at context decision) | 02:12 | 0 h 18 min |
| vLLM smoke + corpus stats done, paused for corpus decision | 02:34 | 0 h 40 min |
| Workload A built, vLLM cache check, SGLang smoke done; paused before baselines | 02:56 | 1 h 02 min |
| SGLang parsers + checks, vLLM checks done; paused before baselines | 03:13 | 1 h 19 min |
| runner + estimate prepared; waiting for go-ahead | 03:21 | 1 h 27 min |
| six baseline runs done (03:45-06:06), report written | 06:10 | 4 h 16 min |
| iteration 1 c=8 (invalid, stall), c=32 aborted; stopped | 06:45 | 4 h 51 min |
| iteration 1b (ratio 0.2) c=8 + c=32 done; stopped | 07:52 | 5 h 58 min |
| instance retired (backup + env freeze done) | 07:57 | 6 h 03 min |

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

### 2026-12-21 02:23-02:28: Phase 2 smoke test, vLLM only (results/20261221-0223-vllm-smoke-c1/)
- `vllm serve /workspace/models/gpt-oss-120b --gpu-memory-utilization 0.95 --max-model-len 131072 --port 8000` (vLLM 0.35.0).
- Prefix caching ON by default. Weights 61.43 GiB. KV cache 8.68 GiB = 224,532 tokens (1.71x a full 131K request).
- CUDA graphs FULL_AND_PIECEWISE, sizes 1..1024 (83 piecewise / 64 full). Startup 249 s (first launch, FlashInfer JIT).
- Chat request with reasoning_effort=low: 1.35 s, 187 output tokens, coherent code. Metrics: /metrics (see README in run dir).
- Shut down; nvidia-smi 0 MiB, no processes.
- Surprises: transient allocator OOM warnings during weight load (harmless); flashinfer-cubin missing (kernels JIT-compile on first start).

### 2026-12-21 02:25-02:34: Corpus statistics, CPU only (results/_setup/corpus_stats/)
- scripts/corpus_stats.py: a session is dropped if any request has in+out > limit. Weka/TraceLab use recorded (Claude/Codex) counts;
  TraceLab sessions are built with the aiperf TraceLab converter (default subagent join). Open-SWE uses the gpt-oss tokenizer
  (approximate: per-message text + 4 tokens, not the rendered chat template), 504 sessions over 26 openhands/sweagent subsets.
- Weka no-subagents 051826 (98 sessions): 32K 0 | 65K 2 | 131K 23 (23.5%, 5.3% of requests).
- TraceLab v0.0.1 (3,460 sessions): 32K 799 (23.1%, 1.2% req) | 65K 1,560 (45.1%, 5.1%) | 131K 2,437 (70.4%, 14.7%).
- Open-SWE sample (504 sessions): 32K 200 (39.7%, 19.2% req) | 65K 405 (80.4%, 64.2%) | 131K 501 (99.4%, 98.3%).
- Surprise: the first Open-SWE attempt died on an HF "connection reset" (anonymous); a per-subset retry fixed it.

### 2026-12-21 02:38: Decision: Workload A = Open-SWE-Traces session replay, max context 131072 (user approved)
- "AgentX-style" label dropped. The 82 Weka traces that fit 131K are kept as an optional long-context check for later.

### 2026-12-21 02:40: Change: vLLM baseline drops --gpu-memory-utilization 0.95 (uses the default)
- Reason: the server warned "gpu_memory_utilization=0.95 caps this instance at 75.22 GiB, keeping 1.2 GiB of free device
  memory out of the KV cache ... Leave gpu_memory_utilization unset" (results/20261221-0223-vllm-smoke-c1/server.log).
- Effect (vLLM 0.35.0 default = 1.0): KV cache 8.68 GiB / 224,532 tokens -> 9.91 GiB / 256,348 tokens (+14%), 1.96x a full 131K request.
- scripts/serve_vllm.sh now: `vllm serve /workspace/models/gpt-oss-120b --max-model-len 131072 --port 8000`.

### 2026-12-21 02:43-02:52: Built Workload A (scripts/build_workload_a.py)
- 310 sessions sampled (seed 20261221, streaming shuffle buffer 64): 11 per openhands subset (14), 13 per sweagent subset (12).
  4 dropped (last turn rendered prompt + max_tokens > 131072) -> 306 kept (152 openhands, 154 sweagent), 17,531 requests.
- Kept sessions: turns median 49 / p90 105 / max 196; peak context median 41,340 / p90 87,512 / max 123,087 tokens.
- Trajectory ids + subset + kept flag: configs/workload_a_sessions.tsv. Payloads: /workspace/data/workload_a/sessions (2.3 GB, not in git).
- Format: aiperf raw_payload directory mode (one .jsonl per session, one full chat body per turn, sent verbatim;
  MESSAGE_ARRAY_WITH_RESPONSES discards live replies) = recorded history, recorded output length (max_tokens + ignore_eos).
  Tool calls kept as assistant.tool_calls; tool results as role:tool with tool_call_id restored by call order (source has none).
  Source-model reasoning is not re-sent in history; it counts in that turn's output length.
- Label: "Open-SWE session replay, closed loop, no think time".
- Surprises: some assistant messages carry parallel tool calls (first draft asserted one per message); transformers 5
  apply_chat_template(tokenize=True) returns a BatchEncoding, so the first draft counted dict keys as tokens. Both fixed.

### 2026-12-21 02:44-02:47: Prefix-cache validation, vLLM, 1 session, not a benchmark (results/20261221-0240-vllm-prefixcheck-c1/)
- Session b77701ed (45 turns, 4.5K -> 36K prompt). Per-turn hit rate from /metrics deltas tracks the ideal (prev prompt / this prompt)
  within 0.3 pts on every turn; turns 1-44 overall 96.9% (1,030,656 / 1,063,581 tokens). Rendered prompt is stable across turns.
- Output lengths exact (completion_tokens == max_tokens every turn). Single-session decode ~5.3 ms/token (turn 24: 6,399 tokens in 33.9 s).

### 2026-12-21 02:53: Change: Workload A bodies get "reasoning_effort": "low" (user request)
- Reason: without it the rendered prompt says "Reasoning: medium". Patched all 17,531 bodies (scripts/patch_reasoning.py);
  builder updated so a rebuild matches. Offline render: "Reasoning: low".
- Server-side check on SGLang /v1/tokenize + /v1/detokenize: with field -> "Reasoning: low", without -> "Reasoning: medium"
  (results/20261221-0250-sglang-smoke-c1/render_check.json). vLLM server-side check still to do at its next start.
- Note: the vLLM prefix-cache validation above ran before this patch (Reasoning: medium). The system-prompt line differs only
  in one word, so the per-turn cache behavior should be unchanged.

### 2026-12-21 02:48-02:56: Phase 2 smoke test, SGLang (results/20261221-0250-sglang-smoke-c1/)
- First attempt with default memory FAILED (results/20261221-0248-sglang-smoke-c1-FAILED-default-mem/): "Loaded weights leave no GPU
  memory for the KV cache under --mem-fraction-static=0.83. Raise --mem-fraction-static above 0.843".
  Change: --mem-fraction-static 0.95 (needed to load; the brief's original value). Also --enable-metrics (needed for /metrics).
- `sglang serve --model-path /workspace/models/gpt-oss-120b --context-length 131072 --port 30000 --enable-metrics --mem-fraction-static 0.95`
- No CUDA / PTX / "unsupported toolchain" errors with torch 2.15.0+cu134 on driver 595.91.07 (max CUDA 13.2).
- RadixAttention ON by default. Weights 66.11 GB. KV: full-attention pool 136,703 tokens (4.70 GB) + SWA pool 109,362 tokens (3.76 GB),
  8.45 GB total; max_total_num_tokens 136,703 (vLLM default: 256,348). Attention fa3, MoE runner marlin.
- CUDA graphs: prefill "breakable" graphs num_tokens 4..8192 (151.8 s capture), decode full graphs bs 1..256 (11.7 s).
- Startup 245 s (02:50:38 -> "fired up" 02:54:43).
- Chat request, reasoning_effort=low: 0.49 s, 99 output tokens, coherent code. But stock SGLang (no --reasoning-parser) returns the
  harmony analysis channel inside content ("<|channel|>analysis<|message|>Provide code.<|end|>..."), reasoning_tokens=0.
  Token counts unaffected; matters for quality checks later.
- Metrics: sglang:cache_hit_rate (gauge), sglang:realtime_tokens_total{mode=prefill_cache|prefill_compute}, sglang:token_usage,
  sglang:swa_token_usage, sglang:num_retracted_reqs (SGLang's preemption), sglang:num_running_reqs / num_queue_reqs.
- Surprise: same Workload A turn renders to 4,477 tokens on SGLang vs 4,548 on vLLM (different harmony rendering paths).
- Shut down; nvidia-smi 0 MiB, no processes.

### 2026-12-21 02:58: Decisions (user): SGLang keeps --mem-fraction-static 0.95; adds --reasoning-parser gpt-oss --tool-call-parser gpt-oss
- Reason: without the parsers, tool calls come back as raw text, which isn't a usable agent API, and vLLM parses gpt-oss output
  by default. Correctness, not tuning. No memory tuning in the baseline.
- scripts/serve_sglang.sh: `sglang serve --model-path /workspace/models/gpt-oss-120b --context-length 131072 --port 30000
  --enable-metrics --mem-fraction-static 0.95 --reasoning-parser gpt-oss --tool-call-parser gpt-oss`

### 2026-12-21 02:59-03:07: SGLang checks (results/20261221-0259-sglang-checks-c1/)
- Startup with parsers: no CUDA/PTX/toolchain errors; ready in 69 s (02:59:10 launch -> 03:00:19; compile caches warm).
- Prefix-cache check, session b77701ed (scripts/prefix_cache_check.py, now engine-aware; SGLang hit = realtime_tokens_total
  {mode=prefill_cache} / (prefill_cache + prefill_compute) deltas): per-turn hit rate == ideal on all 45 turns (page size 1,
  so no partial-block loss). usage.prompt_tokens_details is not populated by stock SGLang.
- Surprise: SGLang renders the same requests ~10% longer than vLLM (turn 44: 40,185 vs 36,233 tokens). Cause (turn 2 diff,
  render_turn2_*.txt): SGLang uses the HF chat template, which JSON-encodes tool results (`message.content|tojson`: quotes,
  newlines as literal \n); vLLM renders gpt-oss with openai-harmony, which inserts tool output as raw text.
  Same workload => SGLang prefills ~10% more prompt tokens. Stock behavior of each engine; not changed.
- AIPerf TTFT check (one Workload A request, turn 7 of b77701ed, 2,826 output tokens; scripts/ttft_check.sh, inspect_sse.py):
  TTFT = first chunk with reasoning_content (110.3 ms); the empty role chunk (103.6 ms) is skipped; first tool_calls chunk
  1,529.9 ms = "time_to_first_output_token". So TTFT counts reasoning tokens.
- Surprise: without --use-server-token-count AIPerf counted 983 output tokens vs server usage 2,826 (ignore_eos generation past
  the model's natural end emits harmony control tokens that the parsers strip; SGLang also packs several tokens per chunk:
  572 chunks). Its ITL was 12.74 ms (wrong). With --use-server-token-count: OSL 2,826, ITL 4.52 ms.
  => All benchmark runs must use --use-server-token-count.
- SGLang "Reasoning: low" confirmed server-side earlier (render_check.json in 20261221-0250-sglang-smoke-c1).

### 2026-12-21 03:08-03:13: vLLM checks (results/20261221-0308-vllm-checks-c1/)
- Server-side render via /tokenize (token counts equal chat prompt_tokens, 4,548 and 11,971, so the same renderer as chat):
  with reasoning_effort -> "Reasoning: low"; without -> "Reasoning: medium".
- AIPerf TTFT check: TTFT = first reasoning_content chunk (2,153.8 ms, cold 15,847-token prefill on a fresh server); empty role
  chunk skipped. Without server counts OSL 633 vs usage 2,826 (same undercount). With --use-server-token-count (prefix now cached):
  TTFT 68.8 ms, OSL 2,826, ITL 4.85 ms.
- Note: usage.completion_tokens_details.reasoning_tokens differs by engine on similar outputs (vLLM 2,166 vs SGLang 232 of 2,826);
  the engines count "reasoning" differently. Not used for any metric.

### KV capacity (not directly comparable in tokens)
| Engine | KV memory | Tokens reported | What the token figure means |
|---|---|---|---|
| vLLM 0.35.0 (default mem util 1.0) | 9.91 GiB | 256,348 | One shared block pool; tokens of full-length context it can hold. Sliding-window layers only keep the last 128 tokens per request. |
| SGLang 1.0.1 (mem fraction 0.95) | 8.45 GiB total: full-attention pool 4.70 GiB + sliding-window pool 3.76 GiB | 136,703 full + 109,362 SWA | Two separate pools. 136,703 is the full-attention context capacity; the SWA pool is sized separately. |

### 2026-12-21 03:14: Finding: SGLang renders tool output with the HF template's tojson
- The gpt-oss HF chat template (used by SGLang) renders tool results as `... to=assistant<|channel|>commentary<|message|>" +
  message.content|tojson + "<|end|>"` (verified in the model's template file), i.e. JSON-escaped. vLLM renders with
  openai-harmony, which inserts tool output as raw text. Result: ~10% more prompt tokens on SGLang for the same requests
  (session b77701ed turn 44: 40,185 vs 36,233). Unchanged in the baseline (stock behavior); candidate experiment later.

### 2026-12-21 03:15-03:20: Runner + run definition prepared (not run)
- scripts/run_workload_a.sh rewritten for Workload A (the old Weka/AgentX draft is gone): raw-payload directory mode,
  sequential sampling, --use-server-token-count, warmup = max(8, 2 x concurrency) requests, 1,200 s window, 180 s grace,
  --goodput "time_to_first_token:2000 inter_token_latency:25", --export-level records. Flags checked against --help and
  validated by a dry run against a closed port (warmup + profiling phases initialised, no config errors).
- AIPerf semantics verified in source: --concurrency limits concurrent sessions (each session's turns are sequential);
  warmup and profiling share one dataset sampler, so measured sessions follow the warmup sessions.
- scripts/run_baseline.sh: fresh server per run (empty prefix cache), nvidia-smi 1 s GPU log, /metrics before/after,
  shutdown + GPU-free check.
- Proposed (pending user approval): seeded shuffled session order (seed 20261221, configs/workload_a_order.tsv,
  numbered symlinks in /workspace/data/workload_a/ordered) instead of manifest order, because the manifest is grouped by
  subset and a 20-min window at c=1 covers only ~8 sessions (all from the first subset in manifest order).

### 2026-12-21 03:16: Runtime estimate for a full 306-session replay (results/_setup/runtime_estimate.txt)
- Totals: 17,531 turns, 14.5M prefill tokens (perfect caching, HF-template count), 8.29M output tokens (decode dominates).
- Fit on the 45-turn checks: vLLM 5.25 ms/output token, SGLang 4.63 ms/output token (vLLM prefill coefficient skewed by its
  cold first turn). c=1: vLLM ~12.5-14.3 h, SGLang ~11.5 h.
- c=8 / c=32 are modeled, not measured (assumption: decode step time at batch 8-10 is 1.5-2.5x batch 1; KV caps resident
  sessions at ~10 on vLLM and ~5 on SGLang for ~26-29K-token average contexts): vLLM ~2.5-4 h each, SGLang ~3.5-5 h each.
- Conclusion: full replays (~35-40 h for 6 runs) are not feasible; fixed 20-min windows instead.

### 2026-12-21 03:45: Change (user approved): seeded shuffled session order for all baseline runs
- configs/workload_a_order.tsv (seed 20261221), applied via numbered symlinks in /workspace/data/workload_a/ordered
  (raw-payload loads files in name order; --dataset-sampling-strategy sequential).
- Reason: configs/workload_a_sessions.tsv (manifest) is grouped by subset, so a 20-minute window at c=1 (~8 sessions)
  would cover only the first subset (openhands/deepseek_v4_flash_0731/scale-swe). Same order on both engines.
- Baseline plan: run_baseline.sh vLLM c=1, c=8, c=32, then SGLang c=1, c=8, c=32; no flag changes between runs.

### 2026-12-21 03:45-04:09: Baseline run 1: vLLM c=1 (results/20261221-0345-vllm-workloadA-c1/)
- `scripts/run_baseline.sh vllm 1` (stock vLLM, Workload A, 20-min window). aiperf exit 0, GPU freed after (0 MiB).
- 205 requests, 0 errors, 0 output-length mismatches vs server usage. Sessions: warmup = 8 turns of position 0; measured
  positions 2-6; 4 fully completed (2, 3, 4, 5), position 6 70/117 turns. Position 1 was sampled at the warmup->profiling
  boundary and never sent (deterministic; same on both engines).
- Goodput 0.170 req/s (204/205 requests met TTFT<=2000 ms and ITL<=25 ms). TTFT p50/p90/p99 161/1,419/1,587 ms.
  ITL p50/p90/p99 4.74/5.39/5.60 ms. Output 178 tok/s. Both p90 SLOs met.
- Prefix-cache hit 96.6%, peak KV usage 24.2%, preemptions 0, waiting queue peak 0, mean GPU util 90%.
- Sanity check vs single-session checks: ITL 4.74 ms vs 4.85-5.25 ms (consistent); cache hit 96.6% vs 96.9%.
- Surprise: 205 requests vs ~410-500 estimated: these 5 sessions average 1,046 output tokens/request vs the dataset mean
  473 (session mix at c=1, not a speed difference). Also: my first summary assumed session_num = session position (wrong,
  it is a per-phase request counter); fixed to use conversation_id "session_%06d" = order position.

### 2026-12-21 04:10-04:32: Baseline run 2: vLLM c=8 (results/20261221-0410-vllm-workloadA-c8/)
- `scripts/run_baseline.sh vllm 8`. aiperf exit 0, GPU freed after. No OOM / CUDA errors in server.log.
- 756 requests, 2 errors (0.26%, under the 1% stop threshold), 0 output-length mismatches. 15 sessions measured,
  7 fully completed.
- Goodput 0.363 req/s (443/756 requests met both SLOs). TTFT p50/p90/p99 261/9,017/16,103 ms. ITL p50/p90/p99
  12.4/38.2/73.4 ms. Output 246 tok/s. p90 SLOs NOT met (both TTFT and ITL).
- Prefix-cache hit 44.1% (vs 96.6% at c=1), peak KV usage 99.4%, preemptions 7, waiting queue peak 3, mean GPU util 88%.
- Errors: both "InvalidInferenceResultError: no parsed content responses" on 200 OK responses (session 11 turn 3,
  max_tokens 72; session 21 turn 9, max_tokens 73). Likely: forced-length output cut inside a tool call, so the parser
  emitted nothing. Not a server fault; a side effect of ignore_eos + recorded lengths with the tool parser.
- Surprise: KV is full at c=8 and the prefix cache is evicted (hit rate halves), so prefill work grows. Output throughput
  only 1.4x c=1.

### 2026-12-21 04:33-04:56: Baseline run 3: vLLM c=32 (results/20261221-0433-vllm-workloadA-c32/)
- `scripts/run_baseline.sh vllm 32`. aiperf exit 0, GPU freed after. No OOM / CUDA errors in server.log.
- 1,112 requests, 0 errors, 0 output-length mismatches. 38 sessions measured, 6 fully completed.
- Goodput 0.085 req/s (107/1,112 requests met both SLOs). TTFT p50/p90/p99 22,335/43,513/54,152 ms.
  ITL p50/p90/p99 26.5/53.7/95.8 ms. Output 382 tok/s. p90 SLOs NOT met.
- Prefix-cache hit 12.4%, peak KV usage 99.98%, preemptions 55, waiting queue peak 25, mean GPU util 91%.
- Surprise: output throughput rises only 1.55x from c=8 (246 -> 382 tok/s) while goodput falls 4x; most of the extra
  load waits in the queue (TTFT p50 22 s) and evicts the prefix cache.

### 2026-12-21 04:56-05:19: Baseline run 4: SGLang c=1 (results/20261221-0456-sglang-workloadA-c1/)
- `scripts/run_baseline.sh sglang 1`. aiperf exit 0, GPU freed after. No OOM / CUDA errors in server.log.
- 217 requests, 0 errors, 0 output-length mismatches. Same sessions as vLLM c=1 (positions 2-6), 4 fully completed.
- Goodput 0.180 req/s (216/217 met both SLOs). TTFT p50/p90/p99 160/277/407 ms. ITL p50/p90/p99 4.49/5.14/5.27 ms.
  Output 183 tok/s. Both p90 SLOs met.
- Prefix-cache hit 97.1%, peak full-pool KV usage 58% (of 136,703 tokens), SWA pool peak 0.4%, retractions 0, queue 0,
  mean GPU util 88%.
- vs vLLM c=1 on the same sessions: TTFT p90 277 vs 1,419 ms (SGLang prefill of new tokens is faster, matching the
  single-session fit: ~16K vs ~2K tok/s effective), ITL p50 4.49 vs 4.74 ms.

### 2026-12-21 05:19-05:42: Baseline run 5: SGLang c=8 (results/20261221-0519-sglang-workloadA-c8/)
- `scripts/run_baseline.sh sglang 8`. aiperf exit 0, GPU freed after. No OOM / CUDA errors in server.log.
- 512 requests, 0 errors, 0 output-length mismatches. 12 sessions measured, 5 fully completed.
- Goodput 0.109 req/s (133/512 met both SLOs). TTFT p50/p90/p99 11,187/26,163/42,882 ms. ITL p50/p90/p99
  10.4/25.0/45.8 ms. Output 183 tok/s. p90 SLOs NOT met (TTFT; ITL p90 25.008 ms, just over 25).
- Prefix-cache hit 18.2%, peak full-pool KV usage 100%, SWA pool peak 9%, retractions 0 (gauge 0 at every scrape; no
  "retract" in server.log), queue peak 7, mean GPU util 98%.
- Surprise: output throughput equals c=1 (183 tok/s). SGLang runs 2.9 requests on average (p50 3, max 8) with 4.2 queued
  (p50 5); vLLM c=8 ran 6.8 with 0.9 waiting. SGLang admits fewer sessions into its 136,703-token full-attention pool and
  queues the rest instead of preempting; queued sessions lose their radix-cached prefix (hit 18%) and re-prefill.

### 2026-12-21 05:42-06:06: Baseline run 6: SGLang c=32 (results/20261221-0542-sglang-workloadA-c32/)
- `scripts/run_baseline.sh sglang 32`. aiperf exit 0, GPU freed after. No OOM / CUDA errors in server.log.
- 843 requests, 1 error (0.12%, "no parsed content", session 64 turn 28), 0 output-length mismatches. 34 sessions
  measured, 3 fully completed.
- Goodput 0.018 req/s (23/843). TTFT p50/p90/p99 34,567/76,369/110,280 ms. ITL p50/p90/p99 21.8/41.5/61.5 ms.
  Output 291 tok/s. p90 SLOs NOT met.
- Prefix-cache hit 14.7%, full-pool KV peak 100%, SWA pool peak 12.8%, 1 retraction ("KV cache pool is full. Retract
  requests. #retracted_reqs: 1" at 05:53:57), running avg 6.7 / queue avg 23.4 (peak 29), mean GPU util 99%.

### 2026-12-21 06:10: Baseline complete: results/baseline.md (table, bottlenecks, same-request TTFT, SWA pool)
- At c=32 vLLM goodput 0.085 req/s vs SGLang 0.018 (4.7x); at c=8 0.363 vs 0.109. Both limited first by KV capacity:
  vLLM preempts + re-prefills (ITL also breaks), SGLang queues at admission (TTFT breaks, throughput flat at c=8).
- Surprise: vLLM c=1 has an intermittent ~1.2 s TTFT stall on 36 of 58 turns with >= 1,000 new tokens (not JIT; cause
  not identified); without it vLLM prefill is ~12% slower per token than SGLang on the same turns.
- SGLang --swa-full-tokens-ratio is 0.8 (from server_args); used SWA peak 9-13%. Not changed.

## Iteration 1: SGLang --swa-full-tokens-ratio 0.1 (user approved)

### 2026-12-21 06:12: Change: SGLang adds --swa-full-tokens-ratio 0.1 (everything else identical to the SGLang baseline)
- Reason: in the baseline the sliding-window (SWA) KV pool peaked at only 9.3% (c=8) / 12.8% (c=32) of its 109,362
  tokens, while the full-attention pool (136,703 tokens) was at 100% and limited admission. Default ratio was 0.8.
- Mechanism: serve_sglang.sh now passes any extra args through ("$@"); run_baseline.sh takes an optional tag + extra
  serve flags and adds the tag to the folder name. With no extra args both produce exactly the baseline commands.
  Runs: `run_baseline.sh sglang 8 swa0.1 --swa-full-tokens-ratio 0.1`, same for 32.
- Pool check (results/20261221-0612-sglang-swa0.1-poolcheck/): full pool 223,695 tokens (+64%, was 136,703), SWA pool
  22,369 tokens (was 109,362), KV memory unchanged at 8.45 GB. Matches the prediction. No errors at startup.

### 2026-12-21 06:14-06:38: Iteration 1 run: SGLang swa0.1 c=8 (results/20261221-0614-sglang-swa0.1-workloadA-c8/) - INVALID (server stall)
- `run_baseline.sh sglang 8 swa0.1 --swa-full-tokens-ratio 0.1`. aiperf exit 0, 0 errors, GPU freed after.
- 442 requests; goodput 0.198 req/s (258/442 = 58%); TTFT p50/p90/p99 410/12,744/488,186 ms; ITL p50/p90/p99
  11.8/35.6/99.3 ms; output 120 tok/s; cache hit 49.3%; full-pool peak 100%; SWA-pool peak 46% (baseline 9%);
  running avg 4.86 / queue avg 1.55; 0 retractions; mean GPU util 50% (baseline 98%).
- STALL: GPU <10% util 06:26:08-06:34:55. SGLang scheduler log silent 06:26:10-06:26:50; afterwards #running-req 0,
  #queue-req 0 and full KV usage 0.94 -> 0.05, while AIPerf had ~8 requests outstanding (HTTP 200 already sent). Those
  requests reached the scheduler one at a time minutes apart (06:26:53, 06:27:30, 06:30:34, 06:34:54); 10 requests had
  TTFT > 60 s (max 626 s). Cause not identified. Leading hypothesis (unproven): the 22,369-token SWA pool; one 8,192-token
  prefill chunk is ~37% of it and SWA usage was 40-44% just before the stall.
- First 600 s only (before the stall): 433 requests, 60% good (baseline c=8 first 600 s: 363, 37%), TTFT p50/p90
  383/11,890 ms (baseline 7,033/16,844), ITL p50/p90 11.9/35.6 ms (baseline 10.6/23.5), output tokens +10%.
- Stopped per safeguard 2 (implausible result). The c=32 run had started at 06:38 and was stopped by hand within ~1 min
  (before measurement): folder renamed 20261221-0638-sglang-swa0.1-workloadA-c32-ABORTED. Nothing retried or changed.

## Iteration 1b: SGLang --swa-full-tokens-ratio 0.2 (user approved; supersedes 0.1)

### 2026-12-21 06:50: Change: SGLang --swa-full-tokens-ratio 0.2 (one change from the SGLang baseline)
- Reason: the SWA pool must hold a full prefill batch (max_prefill_tokens 16,384) plus one window per running request
  plus radix-cached tails; 0.1 (22,369 tokens) left almost no margin and the c=8 run stalled. 0.2 gives ~41K SWA tokens
  (~2x that worst case) and ~205K full-attention tokens.
- Runs: `run_baseline.sh sglang <c> swa0.2 --swa-full-tokens-ratio 0.2`. c=32 only if c=8 is stable (no GPU-idle stretch
  while requests are outstanding, no TTFT > 60 s). If it stalls: stop, no other ratio.

### 2026-12-21 07:01: Pool check, ratio 0.2 (results/20261221-0701-sglang-swa0.2-poolcheck/)
- Full-attention pool 205,054 tokens (+50% vs 136,703), SWA pool 41,010 tokens, KV memory 8.45 GB. Clean startup.

### 2026-12-21 07:02-07:25: Iteration 1b run: SGLang swa0.2 c=8 (results/20261221-0702-sglang-swa0.2-workloadA-c8/) - STABLE
- `run_baseline.sh sglang 8 swa0.2 --swa-full-tokens-ratio 0.2`. aiperf exit 0, GPU freed, no server errors.
- 603 requests, 1 error ("no parsed content", 0.17%), 6 sessions fully completed.
- Goodput 0.178 req/s (217/603 = 36%). TTFT p50/p90/p99 6,826/16,444/22,229 ms. ITL p50/p90/p99 11.7/30.6/62.9 ms.
  Output 202 tok/s. Cache hit 32.0%. Full-pool peak 100%. Mean GPU util 99%.
- Stability (scripts/stability_check.py): no GPU-idle stretch >= 20 s in the window, 0 requests with TTFT > 60 s
  (max 26.5 s). True SWA peak from the scheduler's per-batch log: 25% of 41,010 = 10,252 tokens (Prefill batch, 07:09:18).
- Note on the 0.1 stall hypothesis: the scheduler-log SWA peak at 0.1 was 10,290 tokens (46% of 22,369), about the same
  absolute peak as the baseline (9,843) and here (10,252). The 0.1 pool never filled, so "SWA pool exhausted" is NOT
  supported by the data; the 0.1 stall cause remains unidentified.

### 2026-12-21 07:25-07:49: Iteration 1b run: SGLang swa0.2 c=32 (results/20261221-0725-sglang-swa0.2-workloadA-c32/)
- `run_baseline.sh sglang 32 swa0.2 --swa-full-tokens-ratio 0.2`. aiperf exit 0, GPU freed, no server errors, 0 retractions.
- 921 requests; goodput 0.022 req/s (3% good); TTFT p50/p90/p99 29,057/56,458/69,882 ms; ITL p50/p90/p99 28.8/60.0/81.3 ms;
  output 299 tok/s; cache hit 14.6%; running/queued avg 9.9/19.3. SWA peak (scheduler log) 35% = 14,353 tokens.
- No GPU-idle stretch with requests outstanding (no stall). 53 requests had TTFT > 60 s (max 73.9 s), which is load
  queueing at c=32: the baseline c=32 had 163 such requests (max 110 s). stability_check.py marks it "not stable" only on
  the TTFT > 60 s rule.
- Note: a first stability check at 07:39 ran on a run still in progress (the waiting SSH session had dropped); those
  numbers were discarded and the check re-run on the completed data.

### 2026-12-21 07:52: Iteration 1b summary (results/iteration1_swa_ratio.md, scripts/compare_iter.py)
- c=8: goodput 0.109 -> 0.178 req/s (+63%), good requests 26% -> 36%, TTFT p50 11.2 -> 6.8 s, running avg 2.9 -> 4.6,
  cache hit 18% -> 32%, output 183 -> 202 tok/s; ITL p90 25.0 -> 30.6 ms (worse). p90 SLOs still not met.
- c=32: goodput 0.018 -> 0.022 req/s; TTFT p90 76 -> 56 s; ITL p90 41.5 -> 60.0 ms (worse); output 291 -> 299 tok/s.
- True SWA peaks (scheduler log) are ~10K tokens at c=8 and ~14K at c=32 for every ratio; 0.2's 41K pool keeps >2x margin.

## 2026-12-21 07:57: Instance 80.188.223.202 retired; work continues on a new H100 on 2026-12-21
- Environment frozen in results/_setup/env_freeze_20261221/ (pip freeze per venv, nvidia-smi, nvidia-smi -q, driver
  595.91.07 / CUDA 13.2, nvcc 13.2.86, uv 0.14.0, Ubuntu 24.04.5 container, model + corpus revisions).
- Full repo (.git included) and /workspace/data/workload_a (306 session files + 306 ordered symlinks) copied to the Mac.
  The ordered/ symlinks are absolute (/workspace/data/workload_a/sessions/...): restore the folder to the same path on
  the new box, or rebuild them with scripts/make_order.py (seed 20261221).
- Model weights and venvs are not copied: re-download (scripts/download_model.sh) and reinstall (scripts/install_*.sh,
  exact versions in env_freeze_20261221/) on the new instance.
- Total GPU time on this instance: 01:54 -> 07:57 = 6 h 03 min wall-clock (instance still up until the user destroys it) (billing is wall-clock).

## 2026-12-21 19:58 UTC (11:58 PST): Work continues on box 2 (93.91.156.94), 2026-12-21
- Same GPU model (H100 80GB HBM3). Driver 620.70.10 / CUDA 13.5 (box 1: 595.91.07 / 13.2). CPU Xeon Platinum 8568Y+ 192 threads,
  1 TB RAM. Details: results/_setup/environment_box2.md.
- Deadline: all GPU work ends 15:10 PST (23:10 UTC). Plan: stock vLLM parity + BF16 accuracy reference (x2), box-2 baseline
  c=8, iteration 2 (vLLM --kv-cache-dtype fp8: accuracy, c=8, c=16, optional cap run), stretch = vLLM TTFT-stall diagnostic.
- Model re-downloaded at the pinned revision (26 files, sizes OK). vllm venv pinned to box-1 versions (only anthropic differs);
  bench venv synced to box-1 freeze (0 diffs); evalplus in its own venv.
- Workload A: Mac -> box upload ran at ~0.5 MB/s (2.3 GB would take > 1 h), so it is rebuilt on the box with
  scripts/build_workload_a.py and verified byte-for-byte against configs/workload_a_sessions.sha256 (box-1 checksums).

### Retroactive experiment records (format: hypothesis / one change / result / verdict)
**Iteration 1 (2026-12-21 box 1): SGLang --swa-full-tokens-ratio 0.1**
- Hypothesis: SGLang's c=8 KV limit is its 136,703-token full-attention pool; the sliding-window pool is mostly idle
  (peak 9-13%), so moving memory from SWA to full raises admitted sessions, cache hit and goodput.
- One change: --swa-full-tokens-ratio 0.8 (default) -> 0.1 (full pool 223,695 tokens, SWA pool 22,369).
- Result: first 600 s: 60% good requests vs 37% baseline, TTFT p50 383 vs 7,033 ms, ITL p90 35.6 vs 23.5 ms. Then a
  9-minute scheduler stall (GPU idle, requests outstanding, TTFT up to 626 s). c=32 aborted.
- Verdict: diagnostic (mechanism confirmed for the first 10 min; configuration unstable, stall cause not identified;
  the "SWA pool exhausted" explanation is NOT supported: scheduler-log SWA peak was 10,290 tokens = 46%).
**Iteration 1b (2026-12-21 box 1): SGLang --swa-full-tokens-ratio 0.2**
- Hypothesis: same as above, with a ~2x worst-case SWA margin it stays stable and improves c=8 goodput.
- One change: --swa-full-tokens-ratio 0.8 -> 0.2 (full pool 205,054 tokens, SWA pool 41,010).
- Result: c=8 stable; goodput 0.109 -> 0.178 req/s (+63%), good 26% -> 36%, TTFT p50 11.2 -> 6.8 s, running avg 2.9 -> 4.6,
  ITL p90 25.0 -> 30.6 ms (worse). c=32: goodput 0.018 -> 0.022, TTFT p90 76 -> 56 s, ITL p90 41.5 -> 60.0 ms.
- Verdict: confirmed for c=8 goodput (stable, +63%); p90 SLOs still missed; ITL got worse; SGLang still below vLLM
  (0.178 vs 0.363 req/s at c=8).

### 2026-12-21 20:03-20:28 UTC: Box 2 step 3: stock vLLM parity + BF16 accuracy reference (results/20261221-2003-vllm-box2-step3/)
- Server: `vllm serve /workspace/models/gpt-oss-120b --max-model-len 131072` (same as box-1 baseline). Startup 309 s (first start,
  FlashInfer JIT + graph capture 128 s).
- Parity vs box 1: weights 61.43 GiB (same), KV 9.91 GiB = 256,348 tokens (same, 0% difference).
- One-session check b77701ed: hit (turns 1-44) 96.9% vs 96.9%; max |hit-ideal| 0.003 vs 0.003; 5.39 vs 5.44 ms/output token
  (turns with >= 1,000 output tokens); total 199.5 vs 202.4 s. Verdict: box 2 matches box 1 (diagnostic).
- Workload A data rebuilt on the box: 306/306 SHA-256 match box 1, manifest identical, order file identical (empty diff),
  17,531 request bodies.
- BF16 accuracy reference (temperature 0, reasoning_effort low), run twice:
  - HumanEval+ (evalplus 0.3.1, 164 problems, 16 concurrent): run 1 base 0.915 (150) / plus 0.854 (140);
    run 2 base 0.902 (148) / plus 0.829 (136). Only 1/164 responses identical between runs; 14 problems flip on base,
    20 on base+plus. Noise floor: 2 problems (base), 4 (plus).
  - Long-context fidelity (configs/accuracy_longctx_turns.tsv: 40 Workload A turns, seed 20261221, 16 in 20-32K, 14 in
    32-64K, 10 in 64-120K by server prompt_tokens; 128 max tokens, one at a time): run 1 vs run 2 exact match 32/40 (80%);
    8 mismatches diverge at token 1-40 (median 13). Run 2 hit the prefix cache (run 1 cold).
  - Single-request decode (median tok/s, run 1 / run 2): 20-32K 207 / 206; 32-64K 194 / 193; 64-120K 178 / 178.
- Surprises / fixes: (1) HumanEval extraction v1 took the FIRST fenced block (often pseudocode) -> 0.494; re-extracted from
  saved raw responses (python block defining the entry point) -> 0.915. v1 files kept in accuracy/superseded_extraction_v1/.
  (2) Long-context decode timing v1 timed from the first VISIBLE text; the tool-call parser emits a whole tool call at the end,
  giving impossible 584 tok/s. Fixed to time first chunk of any kind -> last chunk; pass 1 re-run (v1 kept in
  accuracy/superseded_decode_timing_v1/). (3) cmp v1 mixed identical-pair lengths into the divergence median; fixed.
  (4) Batched temperature-0 generation is not deterministic (1/164 identical HumanEval responses).

### 2026-12-21 20:28-20:53 UTC: Run A: box-2 stock vLLM baseline c=8 (results/20261221-2028-vllm-box2-workloadA-c8/)
- Hypothesis: box 2 reproduces box 1's stock vLLM c=8 result (same GPU model, same software, same workload and order).
- One change: hardware host (box 2, driver 620.70.10) vs box 1 (driver 595.91.07); `run_baseline.sh vllm 8 box2`.
- Result: 721 requests, 0 errors, 7 sessions completed. Goodput 0.268 req/s (327/721 = 45% good) vs box 1 0.363 (443/756 = 59%).
  TTFT p50/p90/p99 354/9,320/14,639 ms (box 1 261/9,017/16,103). ITL p50/p90/p99 12.3/38.2/73.2 ms (box 1 12.4/38.2/73.4).
  Output 238 tok/s (box 1 246). Cache hit 47.6% (44.1%). Peak KV 99.9% (99.4%). Preemptions 0 (7). Waiting peak 4 (3).
  Stable: no GPU-idle stretch >= 20 s with requests outstanding, no TTFT > 60 s (max 21 s). Mean GPU util 76% (88%); share of
  1-s samples < 10% util 22.8% (11.4%): more short idle gaps, none >= 20 s.
- Verdict: diagnostic. Tail latencies (TTFT p90, ITL p50/p90/p99) match box 1 within 3%; goodput is 26% lower (fewer
  requests meeting both SLOs). Box 2 is the comparison point from here; the stock c=8 repeat will measure run-to-run spread.

### 2026-12-21 20:53-21:02 UTC: Long-context noise floor, cold vs cold (results/20261221-2053-vllm-box2-bf16cold/)
- Hypothesis: BF16 long-context outputs differ run to run even with temperature 0; the cold-vs-cold rate is the floor for
  KV-dtype comparisons (each dtype runs cold on a fresh server). Cached prefixes may add extra differences.
- One change: none (fresh stock server; long-context set run cold = BF16 run 3, then rerun immediately = cached).
- Result: run 1 (cold, step-3 server) vs run 3 (cold, fresh server): 31/40 exact (77.5%), 9 mismatches diverge at
  tokens 1-61 (median 14). Run 3 vs its cached rerun: 30/40 (75.0%), median 13. Run 2 (cached) vs run-3 rerun (cached):
  31/40 (77.5%), median 12. The same turns diverge in every pair (positions 1, 1, 4, 12, 14, 16, 19, 40, ...).
  Median single-request decode: 208 / 195 / 179 tok/s (20-32K / 32-64K / 64-120K).
- Verdict: confirmed. Floor = ~77.5% exact match, median first divergence ~14 tokens; cold vs cached is no worse than
  cold vs cold (no prefix-cache effect on outputs). The divergences come from a fixed subset of turns (near-tie tokens).

### 2026-12-21 21:03 UTC: Iteration 2 start: vLLM --kv-cache-dtype fp8
- Flag verified in `vllm serve --help=all` (fp8 = fp8_e4m3). Startup log: "Using fp8 data type to store kv cache ... may
  cause accuracy drop without a proper scaling factor"; all 36 attention layers FLASH_ATTN [kv_cache=fp8] (BF16 stock:
  FLASH_ATTN), i.e. sinks + sliding-window layers run in FP8 with the same backend; no fallback, no errors.
- KV capacity 512,697 tokens (2.00x of 256,348) in the same 9.91 GiB.

### 2026-12-21 21:07-21:15 UTC: Iteration 2 accuracy: FP8 KV vs BF16 (results/20261221-2103-vllm-fp8kv-accuracy/accuracy/)
- Hypothesis: FP8 KV (no calibrated scales) keeps code accuracy within the BF16 noise and long-context outputs near the
  BF16 cold-vs-cold floor.
- One change: --kv-cache-dtype fp8 (stock otherwise).
- Result: HumanEval+ base 149 / plus 137 (BF16 runs 150, 148 / 140, 136): within noise. Long-context vs BF16 run 1:
  4/40 exact (10%) vs floor 77.5%; 36 mismatches diverge at tokens 0-69 (median 6 vs floor 14). No empty or garbled output;
  outputs stay on the same reasoning with different wording (median 105 vs 114 output tokens). Single-request decode:
  210 / 204 / 190 tok/s vs BF16 208 / 195 / 179 (20-32K / 32-64K / 64-120K): +1% / +4% / +6%.
- Verdict: HumanEval accuracy confirmed (within noise). Long-context: lexical agreement falls well below the floor (falsified
  for "near the floor"), but not broken under the revised rule (exact >= 25% OR median divergence > 3 tokens; median 6), so
  the plan continues. Ship-readiness needs a task-level long-context check, not just token agreement.

### 2026-12-21 21:14-21:38 UTC: Run B: FP8 KV c=8 (results/20261221-2114-vllm-fp8kv-workloadA-c8/)
- Hypothesis: stock c=8 is KV-capacity bound (KV 100%, cache hit 48%); doubling KV capacity with FP8 KV removes eviction and
  re-prefill, so TTFT and ITL tails drop and goodput rises.
- One change: --kv-cache-dtype fp8 (KV 512,697 tokens vs 256,348). `run_baseline.sh vllm 8 fp8kv --kv-cache-dtype fp8`.
- Result: 1,608 requests, 2 errors (0.12%, no-content type). Goodput 1.176 req/s vs 0.268 (+339%), 89% good vs 45%.
  TTFT p50/p90/p99 247/447/2,580 ms (stock 354/9,320/14,639). ITL p50/p90/p99 11.5/14.8/42.8 ms (stock 12.3/38.2/73.2).
  Output 523 tok/s (+120%). Cache hit 97.8% (47.6%). Peak KV 63% (100%). Preemptions 0. Stable (max TTFT 6.4 s).
- Verdict: confirmed. Both p90 SLOs met at c=8 for the first time.

### 2026-12-21 21:38-22:01 UTC: Run C: FP8 KV c=16 (results/20261221-2138-vllm-fp8kv-workloadA-c16/)
- Hypothesis: with 2x KV capacity, c=16 fits (about 512K / 30K ~ 17 sessions) and goodput rises above FP8 c=8.
- One change vs Run B: concurrency 8 -> 16 (same FP8 config). `run_baseline.sh vllm 16 fp8kv --kv-cache-dtype fp8`.
- Result: 1,511 requests, 2 errors (0.13%). Goodput 0.785 req/s (63% good) vs 1.176 at c=8. TTFT p50/p90/p99 303/2,647/7,693 ms.
  ITL p50/p90/p99 16.7/46.5/103.1 ms. Output 495 tok/s (c=8: 523). Cache hit 73.6%. Peak KV 99%. Preemptions 0.
  Waiting peak 6. Stable (max TTFT 12.3 s). Mean GPU util 84%.
- Verdict: falsified. c=16 refills the KV cache (99%), the cache hit drops (98% -> 74%), and both p90 SLOs are missed
  (TTFT 2.6 s, ITL 46.5 ms). FP8 headline concurrency = c=8. ITL p90 > 25 ms keeps Run D (session cap) in the plan.

### 2026-12-21 22:01-22:24 UTC: Stock vLLM c=8 repeat on box 2 (results/20261221-2201-vllm-box2-repeat-workloadA-c8/)
- Hypothesis: run-to-run spread of the stock c=8 measurement is small relative to the FP8 effect.
- One change: none (repeat of Run A). `run_baseline.sh vllm 8 box2-repeat`.
- Result: 787 requests, 1 error. Goodput 0.389 req/s (60% good) vs Run A 0.268 (45%) and box 1 0.363 (59%).
  TTFT p50/p90/p99 325/9,719/15,267 ms (Run A 354/9,320/14,639). ITL p50/p90/p99 11.9/35.9/73.8 ms (Run A 12.3/38.2/73.2).
  Output 255 tok/s (238). Cache hit 44.2% (47.6%). Peak KV 100%. Preemptions 1 (0). Stable (max TTFT 28.2 s).
- Verdict: diagnostic. Stock c=8 goodput spread is large (0.268 vs 0.389: 45% between repeats; box 1 0.363 sits between);
  TTFT p90 and ITL p90 repeat within 4-6%. FP8 c=8 goodput (1.176) is 3x the highest stock value, far outside the spread.
  Goodput near the SLO boundary is sensitive to which requests land just under/over the thresholds; tails are the
  steadier comparison.

### 2026-12-21 22:24-22:28 UTC: KV ladder rung (a) BF16 recall, v1 (results/20261221-2224-vllm-kvladder-bf16/)
- Test as specified (scripts/longctx_recall.py, v1 question "Reply with only the reference code from NOTE-<k>.",
  max_tokens 64): BF16 18/40 correct (anywhere incl. reasoning 21/40); by bucket 9/16, 7/14, 2/10; by depth 0.1 4/13,
  0.5 5/9, 0.9 9/18. 20/40 hit the 64-token limit. Startup 121 s; KV 256,348 tokens.
- Finding: most failures are the question being read as "quote the code file the NOTE line sits on" (answers start
  "Here is the requested reference code from NOTE-494: ```go ..."), not recall failures. v1 is kept unchanged for every rung
  (same prompts = fair comparison) and a v2 is added: same needles (verified identical), question "Some tool outputs above
  contain a line of the form 'NOTE-<number>: reference code <10-character code>'. Reply with only the 10-character code from
  the NOTE-<k> line, nothing else." Both prompt sets' sha256 in configs/recall_prompts.sha256.
- Reorder (user): 4-bit KV is the focus (tests the user's OmniStack codec design through its closest production kernels):
  turboquant_4bit_nc, then int4_per_token_head, then residency prediction + c=16 on the better one, then fp8 + skip
  sliding_window, then EAGLE3 if the HF token is confirmed.

### 2026-12-21 22:29-22:35 UTC: KV ladder rung (a2) BF16 recall v1 repeat + v2 (results/20261221-2229-vllm-kvladder-bf16-r2/)
- v1 repeat: 18/40, identical breakdown to the first BF16 run (deterministic for these single requests).
- v2 (unambiguous wording): 32/40 (anywhere 33/40, 1 length-capped); by bucket 14/16, 12/14, 6/10; by depth 0.1 9/13,
  0.5 8/9, 0.9 15/18. v2 is the more informative recall baseline; v1 kept as specified.

### 2026-12-21 22:35-22:39 UTC: KV ladder rung: turboquant_4bit_nc, then turboquant_k8v4 - BOTH FAILED TO START
- Hypothesis: TurboQuant (Hadamard rotation + Lloyd-Max keys, closest production analogue of the OmniStack codec) runs
  gpt-oss-120b with ~4x BF16 KV capacity.
- One change: --kv-cache-dtype turboquant_4bit_nc (fallback turboquant_k8v4).
- Result: both exit during engine init (startup 61 s / 55 s, GPU freed). Warning first: "TurboQuant is not yet compatible with
  FlashAttention >= 3. Overriding flash_attn_version to 2." Exact error: "ValueError: No valid attention backend found for
  cuda with AttentionSelectorConfig(head_size=64, dtype=torch.bfloat16, kv_cache_dtype=turboquant_4bit_nc, ..., has_sink=True,
  ..., has_sliding_window=True, ...). Reasons: {FLASH_ATTN: [kv_cache_dtype not supported, attention sinks not supported,
  FP8 KV requires FA3 (SM90), equal-d512 FA4 (SM90), or FA4 (SM100).], FLASHINFER: [kv_cache_dtype not supported],
  TRITON_ATTN: [kv_cache_dtype not supported], FLEX_ATTENTION: [kv_cache_dtype not supported, attention sinks not supported],
  TURBOQUANT: [attention sinks not supported, sliding window not supported]}."
- Verdict: falsified for gpt-oss on vLLM 0.35. The only TurboQuant kernel lacks attention sinks and sliding windows, both
  required by gpt-oss's hybrid attention. A rotation+Lloyd-Max codec needs a sink/SWA-aware attention kernel to serve this model.
- What would make it work: attention-sink and sliding-window support in the TurboQuant attention kernel (vLLM's TURBOQUANT
  backend); the other backends do not accept the turboquant KV dtypes at all.

### 2026-12-21 22:39-23:16 UTC: KV ladder rung: int4_per_token_head (results/20261221-2239-vllm-kvladder-int4_per_token_head/) - FAILS ACCURACY GATE
- Hypothesis: randomized-Hadamard + packed INT4 per-token-head KV (closest working production analogue of a rotated 4-bit
  codec) gives ~4x BF16 capacity while staying within the accuracy rule.
- One change: --kv-cache-dtype int4_per_token_head ("Dynamic per-token-head scales will be computed at runtime").
- (a) Scale: KV 934,037 tokens (3.64x BF16 256,348; 1.82x FP8) in 10.16 GiB. c=16 load run: not tested, config failed the
  accuracy gate. Residency prediction (~934K / ~26-29K avg context ~ 32 sessions resident): not tested, config failed the gate.
- (b) Where it breaks: HumanEval+ 132 / 124 vs BF16 150, 148 / 140, 136 (16 below both runs on base: rule (a) STOP).
  Long-context vs BF16 run 1: 1/40 exact, median first divergence 2 (rule (b) "broken": < 25% and <= 3 tokens); by bucket
  20-32K 1/16 (median div 3), 32-64K 0/14 (1), 64-120K 0/10 (2.5) vs floor 11/16, 10/14, 10/10. Outputs stay on topic but
  are terser and skip reasoning BF16 does. Recall v2: 13/40 vs BF16 32/40 (lost 20, gained 1); by bucket 7/16, 4/14, 2/10
  (BF16 14/16, 12/14, 6/10); by depth 0.1 2/13, 0.5 2/9, 0.9 9/18 (BF16 9/13, 8/9, 15/18): early and middle needles hit
  hardest. Wrong answers include partial codes ("ACTUEOAE", "DF1") and raw harmony tokens.
- (c) Production readiness: startup 302 s; attention backend TRITON_ATTN [kv_cache=int4_per_token_head] (BF16/FP8 use
  FLASH_ATTN, so backend and dtype both changed: control run follows); 9 "Harmony parser ended in a non-terminal state"
  warnings during the tests; single-request decode 130 / 110 / 84 tok/s = 63% / 57% / 47% of BF16 (207 / 194 / 178): the
  cost grows with context (software dequant in the Triton kernel). No crashes.
- Verdict: falsified (STOP per the accuracy rule). Recall v1 (as originally specified) 6/40 vs BF16 18/40, kept for record.

### 2026-12-21 23:17-23:32 UTC: Control: BF16 + --attention-backend TRITON_ATTN (results/20261221-2317-vllm-kvladder-bf16-triton/)
- Hypothesis (question): int4's accuracy drop is caused by 4-bit quantization, not by the Triton attention kernel on gpt-oss
  (int4 ran on TRITON_ATTN; BF16/FP8 on FLASH_ATTN, so backend and dtype both changed).
- One change: --attention-backend TRITON_ATTN (BF16 KV). Flag verified in --help. Startup log: all 36 layers TRITON_ATTN.
  Startup 317 s. KV 269,075 tokens (10.41 GiB; FLASH_ATTN BF16: 256,348 / 9.91 GiB).
- Result: HumanEval+ 152 / 143 (FLASH BF16 150, 148 / 140, 136; int4 132 / 124). Long-context vs FLASH BF16 run 1: 6/40 exact
  (median div 9); by bucket 3/16, 1/14, 2/10 (floor 11/16, 10/14, 10/10). int4 vs this Triton BF16 run: 1/16, 0/14, 0/10
  (median div 3 / 1 / 2.5). Decode 170 / 137 / 102 tok/s = 82% / 71% / 57% of FLASH BF16; int4 = 76-83% of Triton BF16.
  Cold TTFT medians 3.7 / 7.4 / 19.6 s by bucket. Harmony "non-terminal state" warnings: 1 (int4 server: 9; FLASH BF16
  step-3 server: 3; FP8: 0; request counts differ per server).
- Verdict: confirmed: the int4 accuracy drop is caused by 4-bit quantization (Triton BF16 keeps HumanEval+ at or above
  FLASH BF16, int4 on the same kernel loses 16-20 problems and diverges at token 1-3). Diagnostic: the attention kernel alone
  changes long-context wording a lot (6/40 vs FLASH reference), so lexical agreement vs FLASH BF16 overstates dtype effects;
  most of int4's decode slowdown is the Triton kernel, not dequantization. Control clean on BF16 -> int4 + skip
  sliding_window (step 5) stays in the plan.

### 2026-12-21 23:33-23:37 UTC: KV ladder: plain FP8 recall v2 (results/20261221-2333-vllm-kvladder-fp8/)
- Result: 32/40 (= BF16 32/40); by bucket 14/16, 12/14, 6/10 (BF16 identical); by depth 0.1 7/13, 0.5 8/9, 0.9 17/18
  (BF16 9/13, 8/9, 15/18). Flips vs BF16: lost 3 (fe742a8e/t10 20-32K d0.5, 64d1371b/t42 32-64K d0.1, 19d8dcbc/t99 64-120K
  d0.1), gained 3 (33a569bc/t24, 10b548bb/t44, 2812ace9/t74). Startup 121 s.
- Verdict: confirmed: FP8 KV recall equals BF16 (wording drifts, retrieval does not).

### 2026-12-21 23:38 UTC: KV ladder rung: fp8 + --kv-cache-dtype-skip-layers sliding_window (hypothesis logged before the run)
- Hypothesis: gpt-oss alternates 18 sliding-window (128-token window) and 18 full-attention layers. Keeping the sliding-window
  layers' KV at BF16 and quantizing only the full-attention layers to FP8 (a) costs almost no capacity, because sliding-window
  KV is bounded at ~128 tokens per request, so capacity stays >= 1.9x BF16; and (b) moves long-context agreement and recall
  closer to BF16 than plain FP8, if part of FP8's drift comes from the sliding-window layers.
- One change vs plain FP8: --kv-cache-dtype-skip-layers sliding_window (flag verified in --help: "Layer patterns to skip KV
  cache quantization. Accepts layer indices ... or attention type names (e.g., 'sliding_window')").
- Result (fp8 + skip sliding_window, results/20261221-2338-vllm-kvladder-fp8-skipswa/): startup 257 s; 18 layers FLASH_ATTN (BF16
  KV, even layers 0-34 = sliding window) + 18 layers FLASH_ATTN [kv_cache=fp8] (odd layers 1-35 = full attention). KV 461,128
  tokens (1.80x BF16; plain FP8 2.00x). HumanEval+ 148 / 140 (BF16 150, 148 / 140, 136). Long-context vs BF16 run 1: 4/40
  (2/16, 2/14, 0/10; median first divergence 9 vs plain FP8 6, floor 14). Recall v2 33/40 (11/16, 13/14, 9/10; depth 9/13, 7/9,
  17/18) vs BF16 32/40: lost 4 (all 20-32K), gained 5. Decode 212 / 206 / 190 tok/s = 102% / 106% / 107% of BF16. Harmony warnings 0.
- Verdict: (a) capacity: falsified (1.80x, not >= 1.9x: the BF16 sliding-window layers cost 10%). (b) accuracy: falsified for
  long-context agreement (unchanged at 4/40; FP8 drift comes from the full-attention layers); recall 33/40 ~ BF16, HumanEval
  within range. No benefit over plain FP8 worth 10% capacity.

### 2026-12-21 23:51 UTC (15:51 PST): Step 4 prediction, logged before the run: FP8 KV + CPU KV offload at c=16
- Flags (verified in the saved --help): --kv-cache-dtype fp8 --kv-offloading-backend native --kv-offloading-size 186
  ("Size of the KV cache offloading buffer in GiB"; 186 GiB = 199.7 GB, the 200 GB cap). --cpu-offload-gb is weight offload, not used.
- Mechanism: at c=16 FP8 (Run C) the 512K-token GPU KV fills, prefixes are evicted (hit 73.6%) and re-prefilled. Offload keeps
  evicted blocks in host RAM and restores them instead of recomputing; running requests still need GPU KV.
- Prediction (a): prefix-cache hit rate > 90% (Run C 73.6%). Prediction (b): TTFT p90 <= 2 s and ITL p90 <= 25 ms
  (Run C 2,647 ms / 46.5 ms). Verdicts given separately after the run.
- 23:55 UTC: first attempt FAILED at engine init (folder renamed with suffix -FAILED-shm): "RuntimeError: Insufficient space in
  /dev/shm for CPU KV offload regions in /dev/shm: 190464 MiB required, 63488 MiB free. Increase /dev/shm (e.g. --shm-size or
  --ipc=host)." The offload buffer lives in /dev/shm, which is 62 GiB in this unprivileged container and cannot be resized from
  inside it. The log showed OffloadingConnector + CPUOffloadingSpec created and GPU KV 512,697 tokens before the failure.
- Change (within the 200 GB cap): --kv-offloading-size 186 -> 56 (GiB; largest round size that fits /dev/shm with headroom).
  56 GiB holds ~2.9M FP8 tokens (~20 KB/token), more than the ~0.6M tokens of the 16 sessions at full context. Prediction unchanged.

## KV codec study: OmniStack-RS (user's codec), simulated in vLLM (user request, 2026-12-21 ~16:00 PST)
- Codec source: https://github.com/deepsheth3/OmniStack-RS (cloned on the Mac at commit 92375e7; omnistack_rs/ copied to
  /workspace/omni/OmniStack-RS). Ported to PyTorch exactly: normalized WHT (kernels/hadamard.py), nearest-centroid INT4 on a
  sorted 16-entry Lloyd-Max codebook with no per-token scale (quantization/codebook.py, kernels/quantize.py), 1-bit
  Rademacher QJL residual as a reconstruction: x_hat = dq + (b @ G) * ||e|| * sqrt(2/pi) / head_dim, b = sign(G e),
  G seeded (user_id % 1024) ^ head_idx (quantization/qjl.py, kernels/quantize.py _batch_qjl_*). The repo's QJL is already a
  linear reconstruction, so <q, x_hat> is linear in q by construction.
- gpt-oss head_dim is 64 (repo hardcodes HEAD_DIM = 128). Bits/element at head_dim 64 as the repo stores them: INT4 4.0;
  QJL adds 64 sign bits + a float32 norm per 64-element vector = +1.5 -> full codec 5.5 bits/element (4.75 is the
  head_dim-128 figure). G is generated once on CPU from the repo seed (the repo draws it on the tensor's device).
- Unit test (Gaussian, dim 64, /workspace/omni/test_omni_kv.py, port vs repo functions with HEAD_DIM constants set to 64):
  max abs diff 1.7e-6 (no QJL) and 1.9e-6 (QJL). omni_noqjl 4.00 bits rel MSE 0.0095, IP rel RMSE 0.098; omni + QJL 5.50
  bits rel MSE 0.0073 (-23%), IP rel RMSE 0.086; vLLM-int4 mirror 4.50 bits rel MSE 0.0083, IP rel RMSE 0.091.
- vLLM patch: vllm/v1/attention/backends/flash_attn.py, original sha256 2bddc72b371695098a67836f1746264dca1a4cc50c74ba87fe1a6e6e43d38427
  saved as patches/flash_attn.py.orig (+ .sha256) and patches/flash_attn.py.diff. Three insertions, all inert unless
  OMNI_KV_MODE is set: import, a query observer in forward() (capture only), and key/value = omni_kv.apply(...) right before
  reshape_and_cache_flash in do_kv_cache_update. Module: site-packages/omni_kv.py (copy in /workspace/omni and scripts/).
  Stock import verified (mode None). CPU smoke test of every mode passed (/workspace/omni/smoke_omni_kv.py).
- int4_uniform mirrors vLLM int4_per_token_head from its source (RHT signs seed 0x9E3779B9, asymmetric per-(token, head) INT4,
  zero-point in the scale's low mantissa bits).
- Run A hypothesis/threshold (logged before the run): identity mode (hook active, K/V unchanged) reproduces stock BF16:
  long-context exact match vs BF16 run 1 near the floor (31/40). Calibration capture of q/k/v from the prefill of 4 prompts
  NOT in the test sets (configs/omni_calib_prompts.tsv), capture switched by a flag file, eager prefill only.

### 2026-12-21 23:58-00:24 UTC: Run: FP8 KV + CPU KV offload c=16 (results/20261221-2358-vllm-fp8kv-cpuoffload-workloadA-c16/)
- Flags: --kv-cache-dtype fp8 --kv-offloading-backend native --kv-offloading-size 56 (OffloadingConnector, CPUOffloadingSpec).
- Result: 1,716 requests, 1 error. Goodput 0.995 req/s (1,231/1,716 = 72% good) vs Run C 0.785 (63%). TTFT p50/p90/p99
  324/2,406/5,429 ms (Run C 303/2,647/7,693). ITL p50/p90/p99 17.2/42.0/110.5 ms (Run C 16.7/46.5/103.1). Output 557 tok/s
  (495). Prefix-cache hit: device 78.9% + host (CPU-restored) 18.5% = 97.4% total (Run C 73.6%). Peak GPU KV 98%.
  Preemptions 0. Offload traffic: GPU->CPU 26.1 GB, CPU->GPU 161.9 GB (transfer time 1.5 s / 7.2 s).
- Stability: 4 GPU-idle stretches (27, 25, 26, 25 s, at 00:08-00:11 UTC) with 16 requests outstanding; max TTFT 31 s; none
  > 60 s; mean GPU util 63%. Flagged as a stall by the stability rule (GPU idle >= 20 s with requests outstanding); cause not
  investigated. Nothing queued uses this config.
- Verdict (a) prefix-cache hit > 90%: confirmed (97.4% incl. host). (b) TTFT p90 <= 2 s and ITL p90 <= 25 ms: falsified
  (2,406 ms, 42.0 ms). Goodput +27% vs Run C, but with idle stalls.

### 2026-12-22 00:25-00:27 UTC: Run A, first attempt FAILED (my driver bugs) (folder suffix -FAILED-driverbug)
- Server start fine (identity mode, FLASH_ATTN on 36 layers, KV 256,348 tokens, healthy in 121 s).
- Bug 1: runA.sh passed each calibration prompt (hundreds of KB of JSON) as a command-line argument: "Argument list too long";
  none of the 4 prompts was sent. Bug 2: the dump request then hit omni_kv._maybe_dump with empty lists:
  "ValueError: torch.cat(): expected a non-empty list of Tensors" inside the engine -> EngineDeadError; long-context set not run.
- Fixes: prompts sent by Python reading the JSONL file; dump skips empty lists and never raises (errors go to
  /workspace/omni/capture_error.txt). Relaunched 00:28 UTC.

### 2026-12-22 00:28-00:32 UTC: Run A (identity + capture) (results/20261222-0028-vllm-kvladder-omni-identity/)
- Capture OK: 4 calibration prompts (33,040 / 33,175 / 33,381 / 38,618 prompt tokens, configs/omni_calib_prompts.tsv),
  /workspace/omni/capture.pt (906 MB): 36 layers x 4,096 K/V tokens and 512 query tokens per layer.
- Long-context set (after capture, same server) vs BF16 run 1: 8/40 exact (2/16, 3/14, 3/10), median divergence 14.
  Threshold (near the 31/40 floor): NOT met. Stopped before the sweep to find out why.
- Check 1 (falsified): recompilation after patching flash_attn.py. The identity server loaded the same AOT compile artifact
  as the stock BF16 rung (torch_aot_compile/cf592ac6..., compile 0.35 s), same FLASH_ATTN backend, same KV 256,348 tokens.
- Hypothesis 2 (testing next): the 4 calibration prompts ran first and share system/tool prefixes with the test sessions, so
  the test requests reused prefix-cache KV computed inside different batches (MoE per-expert batching changes low-order bits),
  which greedy decoding amplifies. BF16 runs 1 and 3 had no such warm-up. Test: fresh identity server, long-context set only.

### 2026-12-22 00:38-00:42 UTC: Identity check resolved (results/20261222-0034-...-omni-identity-fresh, 20261222-0038-...-bf16-stock-now)
- Fresh identity server (no calibration warm-up), long-context set: 7/40 vs BF16 run 1 -> hypothesis 2 (cache warm-up) falsified.
- Stock BF16 now (ORIGINAL flash_attn.py restored, sha256 verified OK): vs fresh identity 40/40 exact (hook changes nothing);
  vs BF16 run 1 7/40, vs run 3 8/40; vs run A identity (with warm-up) 15/40.
- Verdict: the identity hook is exact. A stock BF16 server on this box no longer reproduces the 20:03/20:53 long-context
  outputs: some persistent state changed after 20:53 UTC (cause not identified; same compile artifact cf592ac6...).
  Consequence: every long-context exact-match number measured against BF16 run 1 after 20:53 (FP8 4/40, Triton control 6/40,
  int4 1/40, fp8 + skip-SWA 4/40) may be confounded by this drift. HumanEval+ and recall are unaffected (fixed answers).
  Codec runs below report long-context agreement vs today's stock run (bf16-stock-now) and, for continuity, vs run 1.
- Patch re-applied from the saved original; resulting diff identical to patches/flash_attn.py.diff.

### 2026-12-22 00:44 UTC: Offline sweep (results/omni_sweep/: sweep_summary.md, per_layer.md, sweep_rows.json)
- Batched Lloyd-Max == repo LloydMaxCalibrator on a check sample (max diff 1.7e-6). Codebooks: repo granularity (per head,
  pooled over layers and K/V, 2M values per head) and per layer (per layer, K/V, head), 16 and 32 centroids.
- 40 rows (2 granularities x 5 variants x outlier on/off x N in {0, 4}); score = mean over layers of (key IP rel err +
  sqrt(value rel MSE)) / 2. Outlier fraction (> 4 x layer median norm): keys 3.39% mean (max 22.7%), values 0.0004%.
- omni_repo (repo granularity, lm4 + QJL both, no fixes): 5.50 bits/elem, key IP err 0.178, value MSE 0.0354, score 0.174.
- omni_best (rule: N=4 protected, avg bits < 5.5, lowest score): per-layer codebooks, lm4, QJL none, outlier off, protect
  [16, 19, 21, 35]: 5.333 bits/elem, key IP err 0.071, value MSE 0.0097, score 0.082. Every QJL combination with N=4 is
  >= 6.0 bits (QJL is +1.5 bits/elem at head_dim 64), so none is eligible.
- Note: per-layer lm5 with N=0 (5.0 bits) has a lower score (0.050) but is not eligible under the N=4 rule.
- int4_uniform (vLLM mirror) per-layer ranking, worst first: 21, 16, 19, 25, 35 (0.1277, 0.1248, 0.1204, 0.1140, 0.1137);
  mean key IP err 0.0815, value MSE 0.0083. Run F protects 21, 16, 19, 25 (3 of 4 shared with omni_best).

### 2026-12-22 00:46 UTC: Run B hypothesis (logged before the run): omni_best
- Config: results/omni_sweep/cfg_omni_best.json (OMNI_KV_MODE=omni). Bits 5.333/elem -> computed capacity 16/5.333 = 3.0x BF16.
- Hypothesis: omni_best PASSES (HumanEval+ base >= 146 and recall v2 >= 28/40). FAIL = base <= 140 or recall <= 22/40;
  otherwise PARTIAL.

### 2026-12-22 00:45-00:55 UTC: Run B: omni_best (results/20261222-0045-vllm-kvladder-omni-best/) - FAIL
- Config: per-layer codebooks (layer, K/V, head), 4-bit Lloyd-Max, no QJL, no outlier exemption, protect [16, 19, 21, 35];
  5.333 bits/elem -> computed capacity 3.0x BF16. Startup 126 s; CUDA graphs captured with the codec ops (42 s, 1.26 GiB).
- HumanEval+ 147 / 134 (BF16 150, 148 / 140, 136). Recall v2 20/40 (BF16 32/40; lost 16, gained 4); by bucket 11/16, 7/14,
  2/10 (BF16 14/16, 12/14, 6/10); by depth 0.1 3/13, 0.5 3/9, 0.9 14/18 (BF16 9/13, 8/9, 15/18). Long-context vs today's
  stock (bf16-stock-now) 1/40 (0/16, 1/14, 0/10), median first divergence 1; vs BF16 run 1 1/40. Harmony warnings 7.
  Decode tok/s not meaningful (simulation runs the codec in the write path; speed is not measured).
- Verdict: FAIL (recall 20 <= 22). HumanEval base passes (147 >= 146). Same failure pattern as real int4: early/middle needles lost.

### Run F hypothesis (logged before the run): REAL int4_per_token_head + skip the sweep's 4 worst layers
- Config: stock vLLM file (original flash_attn.py restored, sha256 verified) with --kv-cache-dtype int4_per_token_head
  --kv-cache-dtype-skip-layers 21 16 19 25 (the 4 worst layers under the sweep's int4_uniform per-layer ranking).
- Hypothesis: protecting the layers the sweep ranks worst recovers most of the int4 accuracy loss at under 15% capacity cost.
  Concretely: int4 lost 16 / 18 HumanEval+ base problems vs BF16 (132 vs 148 / 150) and 19 recall-v2 prompts (13 vs 32);
  "most" = more than half recovered: HumanEval+ base >= 141 and recall v2 >= 23/40. Capacity cost < 15%: KV tokens
  >= 0.85 x 934,037 = 793,931. Codec-study thresholds also reported: PASS = base >= 146 and recall >= 28; FAIL = base <= 140
  or recall <= 22.

### 2026-12-22 00:59 UTC: Run F stopped by the user (folder suffix -ABORTED-by-user); moves to after the 17:40 report
- Before stopping, its log showed 32 layers TRITON_ATTN [kv_cache=int4_per_token_head] + 4 layers FLASH_ATTN (BF16) as intended;
  KV capacity had not been printed yet. Patch re-applied (diff identical). Scoring from here: HumanEval+ and recall v2 only.

### 2026-12-22 01:00-01:02 UTC: Offline: per-vector scale switch + lm5/lm6 (results/omni_sweep/lm56_summary.md, scripts/omni/fit_lm56.py)
- Scale switch (fix, not in the repo): each rotated vector divided by its RMS (fp16, +0.25 bits/elem) before the codebook lookup;
  codebooks fitted per layer on the normalized values. Per-layer (layer, K/V, head) codebooks, no QJL, no protection.
- lm5 5.00 bits: key IP 0.0458, value MSE 0.0029, score 0.0500. lm5_scale 5.25: 0.0433 / 0.0024 / 0.0461.
  lm6 6.00: 0.0248 / 0.0010 / 0.0279. lm6_scale 6.25: 0.0231 / 0.0007 / 0.0251.
  References: omni_best 5.33 bits 0.0714 / 0.0097 / 0.0821; int4_uniform 4.50 bits 0.0815 / 0.0083 / 0.0862.
- Run G = lm5_scale (lower 5-bit score); run H (only if G does not pass) = lm6_scale.

### Run G hypothesis (logged before the run): lm5_scale, no protected layers, no QJL
- Config results/omni_sweep/cfg_lm5_scale.json; 5.25 bits/elem -> computed capacity 16/5.25 = 3.05x BF16.
- Hypothesis: PASS (HumanEval+ base >= 146 and recall v2 >= 28/40). FAIL = base <= 140 or recall <= 22; otherwise PARTIAL.

### 2026-12-22 01:03-01:11 UTC: Run G: lm5_scale (results/20261222-0103-vllm-kvladder-omni-lm5-scale/) - PASS
- Config: per-layer (layer, K/V, head) 32-level Lloyd-Max on RMS-normalized rotated vectors (fp16 scale), no QJL, no protection,
  no outlier exemption; 5.25 bits/elem -> computed capacity 3.05x BF16. Startup 131 s. Harmony warnings 1.
- HumanEval+ 147 / 141 (BF16 150, 148 / 140, 136). Recall v2 31/40 (BF16 32/40; lost 6, gained 5); by bucket 14/16, 11/14,
  6/10 (BF16 14/16, 12/14, 6/10); by depth 0.1 9/13, 0.5 5/9, 0.9 17/18 (BF16 9/13, 8/9, 15/18).
- Verdict: PASS (hypothesis confirmed). Run H (6-bit) not needed.

### Run D hypothesis (logged before the run): int4_uniform simulation, recall v2 only
- Config OMNI_KV_MODE=int4_uniform (mirror of vLLM int4_per_token_head), on FLASH_ATTN with BF16 storage.
- Hypothesis: the simulation reproduces the real int4 run: recall v2 close to 13/40 (real int4_per_token_head).

### 2026-12-22 01:11-01:15 UTC: Run D: int4_uniform simulation, recall v2 (results/20261222-0111-vllm-kvladder-omni-int4-uniform/)
- Recall v2 17/40 (real int4_per_token_head 13/40); by bucket 8/16, 6/14, 3/10 (real 7/16, 4/14, 2/10); by depth 0.1 2/13,
  0.5 3/9, 0.9 12/18 (real 2/13, 2/9, 9/18). Per-prompt agreement with the real run 24/40; correct in both 7. Startup 141 s.
- Verdict: confirmed within limits: the simulation reproduces the real int4's failing regime and depth pattern (both FAIL),
  ~4 prompts more optimistic (the real kernel also runs on TRITON_ATTN, which by itself changes outputs).

### Run C hypothesis (logged before the run): omni_repo (codec exactly as in the repo), recall v2 only
- Config results/omni_sweep/cfg_omni_repo.json: per-head codebooks pooled over layers and K/V, lm4, QJL on K and V, no fixes;
  5.5 bits/elem -> computed capacity 2.91x. Offline error 2.1x omni_best's (score 0.174 vs 0.082).
- Hypothesis: FAIL (recall v2 <= 22/40), worse than omni_best's 20/40.

### 2026-12-22 01:16-01:20 UTC: Run C: omni_repo (codec exactly as in the repo), recall v2 (results/20261222-0116-vllm-kvladder-omni-repo/) - FAIL
- Recall v2 1/40 (by bucket 1/16, 0/14, 0/10; by depth 0/13, 0/9, 1/18); 32/40 hit the 64-token limit. The reasoning is on task
  ("We need to output the 10-character code from the line NOTE-781 ...") but the recalled codes are wrong. Startup 130 s; Harmony 2.
- Verdict: hypothesis confirmed (FAIL, worse than omni_best 20/40). The fixes (per-layer codebooks, then the per-vector scale and
  5 bits) are what move the codec from 1/40 to 20/40 to 31/40.

### 2026-12-22 01:21 UTC: Codec study report table: results/omni_report.md (scripts/omni/report_table.py) + results/omni_sweep/per_layer.md
- 01:21 UTC: original vllm flash_attn.py restored after the codec study; sha256 2bddc72b371695098a67836f1746264dca1a4cc50c74ba87fe1a6e6e43d38427 verified OK (0 OMNI references). site-packages/omni_kv.py left in place (not imported when the hook is absent). Run F (real int4 + skip 21 16 19 25) starting on the stock file.

### 2026-12-22 01:21-01:52 UTC: Run F: REAL int4_per_token_head + skip layers 21 16 19 25 (results/20261222-0121-vllm-kvladder-int4-skip4/)
- Stock vLLM file (original flash_attn.py, sha256 verified). Flags: --kv-cache-dtype int4_per_token_head
  --kv-cache-dtype-skip-layers 21 16 19 25. Startup 167 s: 32 layers TRITON_ATTN [kv_cache=int4_per_token_head], 4 layers
  FLASH_ATTN (BF16), as intended.
- (a) Scale: measured KV 225,679 tokens (72,832 blocks, 8.89 GiB) = 0.88x BF16, vs 934,037 for plain int4 (-76%).
  Computed from bits ((32 x 4.5 + 4 x 16) / 36 = 5.78 bits/elem) it would be 2.77x. Cause of the collapse not determined.
- (b) Accuracy: HumanEval+ 141 / 132 (BF16 150, 148 / 140, 136; plain int4 132 / 124). Recall v2 28/40 (plain int4 13/40,
  BF16 32/40; lost 8, gained 4); by bucket 14/16, 11/14, 3/10; by depth 0.1 5/13, 0.5 5/9, 0.9 18/18.
- (c) Decode (single request) 136 / 116 / 91 tok/s = 66% / 60% / 51% of BF16. Harmony warnings 2. No errors.
- Verdict vs its hypothesis: accuracy part confirmed (base 141 >= 141, recall 28 >= 23: most of int4's loss recovered);
  capacity part falsified (76% capacity loss, not < 15%). Codec-study thresholds: PARTIAL (base 141 between 140 and 146,
  recall 28 >= 28). Net: worse than FP8 on every axis (0.88x vs 2.00x capacity, lower accuracy, slower decode).

### 2026-12-22 ~02:00 UTC: Three short simulated runs (user): how solid is run G, what does the scale contribute (hypotheses before the runs)
- Patch re-applied for these runs (original restored and sha256-verified again afterwards). Scoring: HumanEval+ and recall v2 only.
- (a) Repeat of run G (cfg_lm5_scale.json, 5.25 bits). Hypothesis: recall v2 again 31/40 (single requests on a fresh server have
  been deterministic for recall so far, e.g. BF16 18/40 twice) and HumanEval+ base within BF16's run-to-run spread (+/- 2 of 147).
- (b) lm5 without the scale (cfg_lm5.json, 5.00 bits; offline score 0.0500 vs 0.0461 with the scale). Hypothesis: also PASS, recall
  within 2 of run G: the scale contributes little at 5 bits.
- (c) lm6 with the scale (cfg_lm6_scale.json, 6.25 bits; offline score 0.0251). Hypothesis: PASS with recall >= run G's 31/40.

### 2026-12-22 ~02:13 UTC: PLAN (before any code change): packed 5-bit Lloyd-Max KV cache by extending int4_per_token_head
Goal: real packed storage for run G's codec (per-layer 32-level Lloyd-Max codebooks + per-vector RMS scale, no QJL), same
format on all 36 layers, behind env switch OMNI_KV_LM5=<codebook file> (unset = stock int4_per_token_head, byte-identical code path).
What I read (vLLM 0.35.0 site-packages): every place that names INT4_PER_TOKEN_HEAD / int4_per_token_head. All of it is Python/Triton:
- entry size: v1/attention/backends/triton_attn.py TritonAttentionBackend.customize_spec -> state_content_bytes =
  (hs/2 + hs/2) + 2 x 4 B fp32 scale = 72 B per (token, kv head). The allocator/scheduler size pages from that generically
  (kv_cache_interface.AttentionSpec.state_content_size_bytes). Scale views: TritonAttentionImpl._ensure_scale_caches carves an fp32
  view at byte offset (content/2 - 4) of each K and V half (needs 4-byte alignment).
- quantize-on-write: triton_attn.do_kv_cache_update -> triton_reshape_and_cache_flash_per_token_head_quant -> int4_per_token_head.
  reshape_and_cache_int4: single_rht (fp32, cast back to bf16) then Triton _reshape_cache_int4_kernel.
- dequantize-in-attention: triton_attn.forward -> triton_unified_attention.unified_attention -> unified_attention_int4: rotate q,
  softmax_scale / 8, Triton _attn_packed (split-dot: even/odd streams, scale applied on the score side and to P), inverse RHT / 8.
  The same kernel serves prefill (2D) and decode (3D segments + reduce_segments).
- No compiled C++/CUDA in this path (hadacore is only an optional fast Hadamard; the RHT itself is kept as is).
Files and functions to change (originals + sha256 + diffs to patches/):
1. v1/attention/ops/int4_per_token_head.py: + loader for the codebook file (per layer: levels [2,8,32] and thresholds = midpoints);
   + Triton _reshape_cache_lm5_kernel (rms = sqrt(mean(y^2)), code = #thresholds < y/rms, 5-bit pack); reshape_and_cache_int4 and
   unified_attention_int4 take an optional lm5 argument; _attn_packed gets constexpr LM5 + codebook pointers: replaces the nibble
   unpack with a 5-bit unpack + codebook gather, zero-point = 0, scale read as plain fp32. Rest of the kernel unchanged.
2. v1/attention/backends/triton_attn.py: customize_spec uses 40 B (64 x 5 bit) per K and per V instead of 32 B when the switch is
   set; the impl resolves its layer index from layer.layer_name once and passes that layer's codebooks to write and read.
3. triton_reshape_and_cache_flash.py, triton_unified_attention.py: pass-through keyword (default None) to the INT4 entry points.
New byte layout per (token, kv head) = 88 B (was 72): [K codes 40 B | K rms fp32 4 B | V codes 40 B | V rms fp32 4 B].
Element e's 5-bit code is bits [5e, 5e+5) of the 40-byte little-endian bit string. Dequant: y_rot = level[layer, K/V, head, code] x rms.
Real bits/element: (40 + 4) x 8 / 64 = 5.5 (run G was billed 5.25 with an fp16 scale). I reuse the fp32 scale slot: an fp16
scale (84 B) breaks the 4-byte alignment the scale views need, for +4.8% capacity. Expected KV: 934,037 x 72/88 = ~764K tokens
(2.98x BF16's 256,348), assuming the int4 run's memory budget.
Codebooks: refit on capture.pt with vLLM's own RHT (y = bf16(single_rht(x)), as the write path), divided by the per-vector rms,
Lloyd-Max 32 levels per (layer, K/V, head) = [36,2,8,32], same init/stop rule as lloyd_batched (nearest centroid via midpoints).
Risks: (1) decode speed: 4 byte gathers + 1 codebook gather per K and V tile instead of 1 load; may be slower than int4.
(2) CUDA graphs: codebook tensors must exist before capture (they load on the first call, during the profile run).
(3) ties at thresholds: Triton vs torch rounding can move a value by one level; the unit test counts these. (4) layer-name
parsing (model.layers.N.self_attn.attn). (5) stock path must stay unchanged when the switch is unset: checked by diff review and
a stock-mode start. (6) codebook fit on 4096 tokens of calibration text; same data as run G.
Milestones: M1 pack/unpack + attention vs PyTorch reference (Triton interpreter on CPU while the GPU is busy, then on GPU);
M2 server start (layers, backend, KV capacity); M3 HumanEval+ and recall v2 vs run G; M4 decode by bucket, then Workload A c=16.

### 2026-12-22 01:58-02:22 UTC: Results of the three simulated runs (scripts/omni/run_GHI.sh; HumanEval+ and recall v2 each)
| run | bits/elem | HumanEval+ base / plus | recall v2 | by bucket 20-32K / 32-64K / 64-120K | verdict (thresholds) |
|---|---|---|---|---|---|
| G (01:03, earlier) | 5.25 | 147 / 141 | 31/40 | 14/16, 11/14, 6/10 | PASS |
| (a) G repeat, results/20261222-0158-vllm-kvladder-omni-lm5-scale-r2 | 5.25 | 145 / 135 | 31/40 | 14/16, 11/14, 6/10 | PARTIAL (145 < 146) |
| (b) lm5 no scale, results/20261222-0206-vllm-kvladder-omni-lm5 | 5.00 | 146 / 138 | 33/40 | 15/16, 12/14, 6/10 | PASS |
| (c) lm6 + scale, results/20261222-0214-vllm-kvladder-omni-lm6-scale | 6.25 | 151 / 138 | 33/40 | 13/16, 13/14, 7/10 | PASS |
- (a) Recall: hypothesis confirmed: 31/40, the same 40 answer strings as run G (40/40 identical text). HumanEval+: 145/135 vs
  147/141; base within +/-2 as predicted, plus fell 6. G's HumanEval PASS is marginal: G and its repeat straddle the 146 line.
- (b) Hypothesis confirmed (PASS, recall within 2 of G): 33/40; vs G lost 3, gained 5. The scale's offline gain (0.0500 -> 0.0461)
  does not show up here: with one run each, lm5 with and without the scale are within noise on both tests.
- (c) Hypothesis confirmed (PASS, recall >= 31): 33/40, HumanEval+ base 151 (BF16 150 / 148). vs G lost 4, gained 6.
- Startup logs: all three 36 layers FLASH_ATTN (simulation on the BF16 cache), KV 250,894-254,530 tokens (BF16 cache, as expected).
- 02:22 UTC: original flash_attn.py restored, sha256 2bddc72b... verified OK (run_GHI.sh). GPU free (0 MiB) afterwards.

### 2026-12-22 02:16-02:28 UTC: Packed LM5 KV, milestone 1: code + codebooks + pack/unpack and attention test
- Originals saved before any change: patches/{int4_per_token_head,triton_attn,triton_reshape_and_cache_flash,
  triton_unified_attention}.py.orig + .sha256 (3d42a06f..., 8f80fcc3..., c04f325a..., 804f6414...). Patched copies are developed in
  /workspace/lm5 (NOT installed yet; installed vLLM untouched). Diffs: patches/*.lm5.diff.
- Changes (as planned): int4_per_token_head.py +265/-38 (38 = the stock unpack block re-indented under `else:` + its
  zero-point lines); triton_attn.py +19 (customize_spec 40 B per K/V when OMNI_KV_LM5 is set; per-layer table lookup from
  layer.layer_name; pass lm5= to write and read); triton_reshape_and_cache_flash.py +2, triton_unified_attention.py +2 (pass-through).
- Codebooks: scripts/lm5/fit_lm5_rht.py on capture.pt (CPU; vLLM single_rht via the PyTorch butterfly because the CUDA-only
  hadacore op cannot take CPU tensors; same H x D x; then bf16 like the write path; / rms). Output
  results/omni_sweep/codebooks_lm5_rht.pt, cb [36,2,8,32]. Normalized-domain rel MSE per layer K 0.0018-0.0023, V 0.0023-0.0024
  (results/lm5/fit.log).
- Test scripts/lm5/test_lm5.py on GPU (real Triton compile, live hadacore RHT), real K/V/Q of layers 0, 1, 21, 35, three sequences
  (300, 77, 513 tokens) in shuffled 16-token blocks, both physical cache layouts (HND, NHD), one slot = -1 (must not be written),
  backend's own scale/K/V views (TritonAttentionImpl._ensure_scale_caches / _pth_key_value_caches). results/lm5/test_gpu.log:
  - pack/unpack vs PyTorch reference (same codebooks, same RHT call): code mismatches 0; scale max rel diff 1.4e-7;
    dequantized max rel diff 2.3e-7 (fp32 rounding). Slot -1 not written. PASS (well inside BF16 rounding, 2^-8).
  - stock INT4 through the patched file vs the original file: 0 bytes differ in the cache, 0 output elements differ. PASS.
  - attention vs PyTorch over the reference-dequantized K/V in the original space: max abs err / max|out| 0.064 (3D decode),
    0.168 (2D). Too large for BF16 rounding, so diagnosed (scripts/lm5/diag_lm5.py, results/lm5/diag.log), layers 1 and 0:
    | path | LM5 vs exact fp32 ref | LM5 vs ref with the kernel's own rounding (bf16 rotated q, tf32 dots) | exact refs: rotated-q (bf16) vs original | STOCK int4 vs exact fp32 ref |
    | layer 1 3D | 0.045 (mean 0.023) | 0.0077 (mean 0.0037) | 0.041 | 0.040 (mean 0.021) |
    | layer 1 2D | 0.058 | 0.0047 (mean 0.0034) | 0.058 | 0.069 |
    | layer 0 3D | 0.049 | 0.0074 (mean 0.0032) | 0.053 | 0.033 |
    | layer 0 2D | 0.072 | 0.0091 (mean 0.0030) | 0.072 | 0.065 |
    The gap to an exact reference is in vLLM's int4 design (q rotated then cast to bf16, fp32 dots run as tf32): two exact
    references that differ only in that bf16 rounding of q are 4-7% apart, and stock int4 shows the same 3-7%. Against a
    reference with the same rounding the LM5 kernel agrees to max 0.5-0.9%, mean 0.3% (a few bf16 ulps of the output).
- Verdict M1: pack/unpack CONFIRMED (exact). Attention read path: matches its own math to bf16-level error; not exact vs an
  fp32 reference, for the same reason stock int4 is not (diagnostic; not something this change introduced).

### 2026-12-22 02:29 UTC: Packed LM5 KV, milestones 2+3 (one server): hypotheses before the run
- Installed: the 4 patched files (scripts/lm5/lm5_install.sh install; cmp-verified). Restore = lm5_install.sh restore (copies
  patches/*.orig back, sha256 -c). ladder_rung.sh now also passes OMNI_KV_LM5 into the server env (one-line change).
- Run: OMNI_KV_LM5=results/omni_sweep/codebooks_lm5_rht.pt SKIP_LC=1 ladder_rung.sh lm5-packed pair+recall
  --kv-cache-dtype int4_per_token_head (same flag as the plain int4 run; same tests as run G).
- M2 hypothesis: starts within the 12-min limit; 36/36 layers TRITON_ATTN [kv_cache=int4_per_token_head]; KV capacity
  934,037 x 72/88 = ~764K tokens (2.98x BF16 256,348), i.e. inside the expected 760-800K.
- M3 hypothesis (user's): HumanEval+ and recall v2 within noise of run G (147 / 141, 31/40; G repeat 145 / 135, 31/40).
  Real path differences vs G: vLLM's RHT instead of the plain WHT, fp32 scale, refit codebooks, bf16-rotated q / tf32 dots.
- 02:29 UTC: corrected heading times to the box clock (plan was labelled 02:20, M1 02:20-02:50, this entry ~02:55).

### 2026-12-22 02:29-02:32 UTC: Packed LM5 KV, milestone 2: server start (results/20261222-0229-vllm-kvladder-lm5-packed/)
- Startup 161 s, healthy. Attention table: 36 layers TRITON_ATTN [kv_cache=int4_per_token_head] (model.layers.[0-35]); same
  format on all layers. Available KV cache memory 14.06 GiB (same as the BF16/simulated runs).
- KV capacity: 766,887 tokens (13,498 blocks, 10.20 GiB) = 2.99x BF16 (256,348) and 0.821x plain int4 (934,037; 72/88 = 0.818).
  Real storage: 88 B per (token, kv head) = 5.5 bits/element (5-bit codes + fp32 rms in the reused scale slot).
- Switch reached the engine: the capacity line comes from the EngineCore process (pid 59094) and only the 88-byte entry gives it;
  the read/write path loads the codebook file named by the switch on first use (it would fail with no path), 0 errors in server.log.
  (/proc/59094/environ does not list OMNI_KV_LM5; it only shows the environment at exec, so it is not evidence either way.)
- Verdict M2: hypothesis confirmed (36/36 TRITON_ATTN int4_per_token_head; 766,887 vs predicted ~764K, inside 760-800K).

### 2026-12-22 02:32-03:09 UTC: Packed LM5 KV, milestone 3 (first attempt, interrupted): results/20261222-0229-vllm-kvladder-lm5-packed/
- HumanEval+ 144 / 134 (run G 147 / 141, G repeat 145 / 135; BF16 150, 148 / 140, 136). Completed before the interruption.
- Recall v2 did NOT complete: the container restarted (PID 1 started 03:20:02 UTC; ssh refused ~03:08-03:20; server.log ends
  03:09:18 mid-request; no cause visible on the box; /workspace survived, tmux sessions and the server did not).
  Partial 27/37 (20-32K 13/16, 32-64K 11/14, 64-120K 3/7); run G on the same 37 prompts: 29/37. Missing 3 (all 64-120K; G had 2
  of them right), so the final would be 27-30: no verdict possible. Folder backed up to the Mac (backup_run.sh).
- Observed: recall is much slower than in the simulated runs (37 prompts in ~27 min vs ~5 min): prefill of 20-120K prompts runs
  through the Triton packed kernel instead of FlashAttention. Measured properly in M4.

### 2026-12-22 03:21 UTC: diag_lm5.py for layers 21 and 35 (user item 2; results/lm5/diag_21_35.log), same columns as before
| layer / path | LM5 vs exact fp32 ref | LM5 vs ref with the kernel's own rounding | exact refs: bf16 rotated q vs original | STOCK int4 vs exact fp32 ref |
|---|---|---|---|---|
| 21 3D decode | 0.066 (mean 0.024) | 0.0087 (mean 0.0044) | 0.067 | 0.110 (mean 0.020) |
| 21 2D prefill | 0.170 (mean 0.028) | 0.0187 (mean 0.0051) | 0.174 | 0.115 (mean 0.024) |
| 35 3D decode | 0.037 (mean 0.015) | 0.0048 (mean 0.0036) | 0.037 | 0.017 (mean 0.014) |
| 35 2D prefill | 0.056 (mean 0.015) | 0.0082 (mean 0.0036) | 0.056 | 0.055 (mean 0.014) |
- Same pattern as layers 0 and 1: the gap to the exact reference equals the gap that the bf16 rounding of the rotated query alone
  makes (column 3); stock int4 has gaps of the same size. Layer 21 (the worst layer in the codec study) is the largest: the
  kernel's own-math agreement is 1.9% max there (0.5-0.9% elsewhere), mean <= 0.5% everywhere.

### 2026-12-22 03:22 UTC: Milestone 3 recall re-run: hypotheses before the run (one change: one-time log lines, user item 1)
- Installed triton_attn.py now also logs once per layer "OMNI_KV_LM5 tables loaded: layer N ..., levels (2, 8, 32), thresholds
  (2, 8, 32), file ..." and "OMNI_KV_LM5 write kernel first run: ... 88 B per (token, kv head) entry (K 44 B + V 44 B incl. fp32
  scale)". Logging only; no change to the kernels.
- Run: fresh server, recall v2 only (HumanEval+ kept from the first attempt). Hypotheses: (1) 36 "tables loaded" and 36 "write
  kernel first run" lines, 88 B; (2) the 37 prompts already answered give the same 37 answers (fresh-server determinism held
  for G and its repeat, 40/40 identical text); (3) final recall within noise of G's 31/40.

### 2026-12-22 03:47 UTC: Step 2b (user): hypothesis logged before the run
- Config: lm5-packed + --kv-cache-dtype-skip-layers sliding_window (vLLM accepts attention-type names here, config/cache.py:298):
  18 sliding-window layers BF16 on FLASH_ATTN, 18 full-attention layers packed LM5 on TRITON_ATTN.
- Hypothesis (user): KV capacity about 10% lower than 766,887 (around 690K tokens); cold TTFT and decode clearly faster.
  Precedent: fp8 + skip sliding_window measured 1.80x vs fp8's 2.00x of BF16 (-10%); run F's collapse came from skipping
  layers by index inside the full-attention group, which this does not do.
- If it holds: this config becomes the base for steps 3-5, with recall v2 re-checked at the end.
- M4 single-request subset: configs/accuracy_longctx_m4_12.tsv (sha256 4ff98f73...), scripts/lm5/pick_m4_subset.py, seed
  20261222, 4 per bucket by real prompt_tokens of the stock-now run. Existing rows on those 12 (scripts/lm5/speed_table.py;
  cold TTFT = first streamed chunk of any kind):
| run | TTFT 20-32K (s) | TTFT 32-64K (s) | TTFT 64-120K (s) | decode 20-32K (tok/s) | decode 32-64K (tok/s) | decode 64-120K (tok/s) | n |
|---|---|---|---|---|---|---|---|
| BF16 FlashAttention (stock-now, 00:38) | 0.93 | 2.21 | 5.57 | 207 | 192 | 177 | 12 |
| BF16 FlashAttention (run 3 cold, 20:53) | 0.97 | 3.92 | 6.63 | 208 | 192 | 176 | 12 |
| BF16 Triton (23:17) | 2.31 | 8.07 | 24.37 | 167 | 131 | 95 | 12 |
| int4_per_token_head (22:39) | 3.62 | 13.11 | 39.64 | 129 | 105 | 79 | 12 |

### 2026-12-22 03:22-03:47 UTC: M3 recall re-run (results/20261222-0322-vllm-kvladder-lm5-packed-recall/): interrupted at 33/40
- Startup 156 s; 36/36 "OMNI_KV_LM5 tables loaded" lines and 36/36 "OMNI_KV_LM5 write kernel first run ... 88 B per (token, kv
  head) entry (K 44 B + V 44 B incl. fp32 scale)" lines in server.log; KV 766,887 tokens. Hypothesis (1) confirmed.
- Stopped at 33/40 when the user paused the instance (~03:47 UTC; container start 03:49:40). Cause of the 03:08-03:20 outage
  still not determined.
- Determinism: the 33 prompts answered in both attempts have identical answer text (33/33). Hypothesis (2) confirmed.
  Re-run 26/33; first attempt 26 on the same 33; run G 26 on the same 33. Both attempts together: 27/37 answered; G 29 on those 37.
- Not yet answered: b1f03c34/t99, 1d10ca91/t165, 0bec75d0/t104 (all 64-120K; G: wrong, right, right).
- Next: given 73/73 identical answers across fresh-server repeats (G vs repeat 40/40, these two attempts 33/33), the 3 missing
  prompts are run alone on a fresh server (same config, same script) instead of a third 30-minute full run; the final recall is
  the union. Logged as a methodology choice.
- 03:52 UTC: ladder_rung.sh: added RECALL_PROMPTS and LC_TURNS env overrides (defaults unchanged). 3-prompt file /workspace/data/recall_prompts_v2_m3missing3.jsonl (sha256 e59589c2...). Hypothesis for the 3: same answers a full run would give (determinism); final union within noise of G 31/40.

### 2026-12-22 04:02 UTC: Speed plan (user; replaces the old M4 order). Steps 2 and 2b chained behind step 1 (no idle GPU)
- Rule (user): no repeat runs; every GPU run must produce a new number; interrupted runs resume only the missing part.
- Probe file configs/accuracy_longctx_probe3.tsv (sha256 68e373e3...): first prompt of each bucket of the 12-prompt subset:
  53d01619/t23 (25,814 tokens), c90f45c5/t47 (52,433), 1d10ca91/t165 (92,072). Existing rows on these 3 (speed_table.py):
| run | TTFT 20-32K (s) | TTFT 32-64K (s) | TTFT 64-120K (s) | decode 20-32K (tok/s) | decode 32-64K (tok/s) | decode 64-120K (tok/s) | n |
|---|---|---|---|---|---|---|---|
| BF16 FlashAttention (stock-now, 00:38) | 0.91 | 2.27 | 5.29 | 207 | 192 | 177 | 3 |
| BF16 Triton (23:17) | 2.15 | 7.63 | 24.46 | 167 | 129 | 96 | 3 |
| int4_per_token_head (22:39) | 3.37 | 12.49 | 38.50 | 128 | 104 | 81 | 3 |
- Step 2 prediction (lm5-packed, single request, ladder_rung.sh lc with LC_TURNS=probe3): slower than int4 on both, since the read
  does 2 byte gathers + 1 codebook gather per element instead of 1 nibble load: cold TTFT ~1.2-1.5x int4 (~4-5 / 15-19 / 45-58 s),
  decode below int4's 128 / 104 / 81 tok/s.
- Step 2b: hypothesis logged at 03:47 (capacity ~690K, clearly faster). Chain: scripts/lm5/chain_2_2b.sh (tmux chain).

### 2026-12-22 03:52-04:02 UTC: M3 completed: the 3 missing recall prompts (results/20261222-0352-vllm-kvladder-lm5-packed-recall3/)
- Fresh server, same config; 36/36 tables-loaded and 36/36 write-kernel lines; KV 766,887. Answers: b1f03c34/t99 wrong (G wrong),
  1d10ca91/t165 right (G right), 0bec75d0/t104 wrong (G right; output hit the 64-token limit).
- M3 result (union of the two interrupted runs + these 3; every prompt answered once on a fresh server):
  | | HumanEval+ base / plus | recall v2 | 20-32K | 32-64K | 64-120K |
  |---|---|---|---|---|---|
  | lm5-packed (measured, real 5.5-bit storage) | 144 / 134 | 28/40 | 13/16 | 11/14 | 4/10 |
  | run G (simulated, 5.25 bits) | 147 / 141 | 31/40 | 14/16 | 11/14 | 6/10 |
  | G repeat (simulated) | 145 / 135 | 31/40 | 14/16 | 11/14 | 6/10 |
- Verdict vs hypothesis "within noise of G": partly. HumanEval+ base 144 is within 1 of the G repeat (145); recall is 3 below
  G, net by bucket: -1 in 20-32K (13/16 vs 14/16), 0 in 32-64K (11/14 both), -2 in 64-120K (4/10 vs 6/10) [corrected
  2026-12-22, see the correction entry below]. By the codec thresholds: PARTIAL (base 144 < 146; recall 28 >= 28).
  By the user's gate for the precision test (recall < 28 or base < 143): not triggered, so no fp16/fp32-dot experiment; the
  speed plan proceeds.

### 2026-12-22 04:03-04:19 UTC: Steps 2 and 2b results (3-prompt probe; cold TTFT = first streamed chunk; prompts 25,814 / 52,433 / 92,072 tokens)
| run | TTFT (s) | decode (tok/s) | KV tokens |
|---|---|---|---|
| BF16 FlashAttention (00:38, existing) | 0.91 / 2.27 / 5.29 | 207 / 192 / 177 | 256,348 |
| BF16 Triton (23:17, existing) | 2.15 / 7.63 / 24.46 | 167 / 129 / 96 | - |
| int4_per_token_head (22:39, existing) | 3.37 / 12.49 / 38.50 | 128 / 104 / 81 | 934,037 |
| lm5-packed (results/20261222-0403-vllm-kvladder-lm5-packed-probe3) | 16.04 / 61.04 / 185.37 | 89 / 61 / 43 | 766,887 |
| lm5 + skip sliding_window (results/20261222-0409-vllm-kvladder-lm5-packed-swa-probe3) | 20.32 / 65.56 / 186.56 | 100 / 66 / 45 | 456,222 |
- Step 2 prediction falsified: prefill is ~5x int4 (not 1.2-1.5x) and ~35x FlashAttention at 92K; decode 53-70% of int4.
  36/36 LM5 table + write lines, 0 errors.
- Step 2b hypothesis falsified: capacity -40.5% (456,222, not ~690K; 18 FLASH_ATTN BF16 + 18 TRITON_ATTN LM5 layers, 9.81 GiB,
  startup 262 s), TTFT not faster (full-attention layers dominate prefill), decode +4-12%. Not adopted as the base. 18/18 LM5
  lines, 0 errors. Why the mixed page sizes (88 B vs 256 B per token-head) cost 40% here, when fp8 + skip sliding_window cost
  10%, is not determined.
- 04:20 UTC: step 3 benchmark started (scripts/lm5/bench_lm5.py; synthetic 64K context; write / 2D prefill read with BLOCK_M
  16-128 / 3D decode read; lm5 vs int4 vs BF16 Triton / FlashAttention). Patched copy gained OMNI_KV_PREFILL_BLOCK_M
  (multi-query batches only; unset = stock); not installed.

### 2026-12-22 04:20-04:27 UTC: Step 3: where LM5 loses time vs int4 (scripts/lm5/bench_lm5.py, fa_ref.py; results/lm5/bench1.log, step3_check.log)
Synthetic cache, one sequence, 64K context, gpt-oss shapes (64 q / 8 kv heads, head 64, block 16, full attention, sinks), ms per call:
| call | lm5 | int4 | BF16 Triton | BF16 FlashAttention v3 |
|---|---|---|---|---|
| write 8192 tokens: RHT + kernel / kernel only | 0.907 / 0.386 | 0.706 / 0.173 | - | - |
| prefill read 8192 q x 64K, BLOCK_M 16 (stock tile) | 970.5 | 188.7 | 112.0 | 16.7 |
| prefill read, BLOCK_M 32 / 64 / 128 | 714.5 / 263.4 / 163.4 | 215.3 / 128.3 / 97.5 | - | - |
| decode read 1 q x 64K (3D) | 1.091 | 0.889 | 0.490 | 0.100 |
- The loss is the 2D prefill read (5.1x int4 at the stock tile; matches the probe's ~5x TTFT). Write path < 1 ms per 8K-token
  chunk per layer: negligible. Decode read 1.23x int4.
- Fix kept: LM5 prefill/mixed batches use BLOCK_M 128 (16 query tokens per program instead of 2): 970 -> 163 ms (5.9x), faster
  than stock int4 at its own tile. LM5 only (int4_per_token_head.py LM5_PREFILL_BLOCK_M), so stock int4 is untouched.
- M1 after the fix: codes 0 mismatches, scale 1.4e-7, dequant 2.3e-7; stock write 0 bytes differ, stock attention 0 elements
  differ. Own-math agreement (diag B, layers 1, 0, 21): max 0.0047-0.0183, mean 0.0030-0.0051 (unchanged in size).
  tile_check.py: the tile is applied (0.91 -> 0.62 ms on the M1-size case); 5,753 of 3,645,440 outputs (0.16%) differ between
  BLOCK_M 16 and 128 (MMA shape; rounding level).
- Even at BLOCK_M 128, LM5 prefill is ~10x FlashAttention (163 vs 16.7 ms): step 4 (unpack once + FlashAttention) targets this.
- 04:27 UTC: installed (BLOCK_M 128 for LM5). Step 5 probe after step 3: prediction: TTFT ~1/3 to 1/5 of step 2 (16 / 61 / 185 s); the 3.3-5.9x read speed-up is diluted by everything else in prefill (MoE, other ops); decode unchanged (89 / 61 / 43).

### 2026-12-22 04:31 UTC: Step 4 PLAN (before code): LM5 prefill through FlashAttention on a once-per-layer BF16 unpack
Why: after step 3, LM5 prefill read is 163 ms per 8192-token chunk at 64K vs 16.7 ms for FlashAttention v3 on BF16 (bench).
Which sequences: in a batch with max_query_len > 1 (these are never CUDA-graph batches: uniform decode batches have
max_query_len 1 and stay on the packed kernel), rows with query length >= 16 tokens ("prefill rows") go to FlashAttention;
rows with fewer query tokens (decodes in a mixed batch, short extends) stay on the packed Triton kernel (BLOCK_M 128).
How mixed batches are split: the Triton backend does not reorder decodes before prefills, so rows are split by index.
  The builder copies common_attn_metadata.query_start_loc_cpu (exact) and seq_lens_cpu_upper_bound (precise for prefill rows,
  exact without spec decode) into TritonAttentionMetadata (2 new optional fields): no GPU sync to split. Each part gets its own
  cu_seqlens / seqused_k / block-table rows; q rows are gathered, outputs written back with index_copy_. If either CPU field is
  None, everything stays on the packed kernel (fallback, logged once).
Scratch memory: one BF16 buffer per process, reused by every layer (layers run one after another): K and V
  [n_blocks, 16, 8, 64] for the blocks the prefill rows reference = 2 KiB per cached token (K+V, 8 heads x 64 x 2 B).
  Full-attention layers unpack all blocks of each prefill row's context; sliding-window layers only the blocks that can fall
  inside the window (from (context_start - 127) to the end), other block-table entries point at block 0 (never read: FA skips
  blocks outside the window). Grown on demand; capped at 1 GiB (512K cached tokens of prefill rows); over the cap the step
  falls back to the packed kernel (logged). Not in vLLM's memory profile: it comes out of the ~10% headroom outside
  gpu_memory_utilization; peak usage is logged.
Rotated or original space: rotated. The unpack writes y_rot = level[layer, K/V, head, code] x rms (exactly what the packed
  kernel computes before its dot), q is the same bf16 rotated q, softmax_scale / 64, output inverse-RHT / 64, all already done
  in unified_attention_int4 around the call. No extra Hadamard on the context; the math is the packed kernel's, with FA's
  bf16 tensor-core dots instead of tf32.
Kernels: new Triton unpack kernel (grid = (blocks, kv heads); reuses _lm5_load_levels). FlashAttention: vllm_flash_attn
  flash_attn_varlen_func with block_table / seqused_k / s_aux=sinks / window_size, fa_version = get_flash_attn_version()
  (3 on this H100; the stock backend reaches the same function through its wrapper).
Files: int4_per_token_head.py (unpack kernel, scratch, split + FA call inside unified_attention_int4, LM5 only);
  triton_attn.py (2 CPU metadata fields; passes them in the lm5 tuple). Stock int4 untouched.
Verification: M1 test (codes exact, stock bitwise unchanged) + attention vs the M1 reference with the q_lens that hit the FA path
  (prefill rows >= 16 tokens) and a mixed batch (decodes + prefills interleaved); then the 3-prompt probe.
Risks: (1) scratch OOM if the 1 GiB cap does not fit beside the KV cache (watch first runs); (2) FA3 sinks dtype (bf16 required;
  the bench needed bf16 sinks); (3) index bookkeeping in mixed batches (tested with interleaved rows); (4) prefill rows whose
  seq_lens_cpu_upper_bound overstates the length would unpack extra blocks (harmless, beyond the cap = fallback).

### 2026-12-22 04:32 UTC: Plan change (user): step 4 plan-only tonight (decode read 1.09 ms vs FlashAttention 0.10 ms: unpack-once prefill alone cannot meet the latency target). Step 5 probe after step 3, then ONE c=16 load run.
- Probe, lm5-packed with BLOCK_M 128 (results/20261222-0427-vllm-kvladder-lm5-bm128-probe3; 36/36 LM5 lines, 0 errors, 766,887 tokens):
| lm5-packed BLOCK_M 128 (04:27) | 10.45 | 12.41 | 37.72 | 89 | 62 | 43 | 3 |
  vs step 2 (BLOCK_M 16): TTFT 16.04 / 61.04 / 185.37 s -> above; decode unchanged (89 / 61 / 43 -> 89 / 62 / 43). The first
  prompt includes the one-time Triton compile of the new tile, so its 1.5x understates the gain; 52K and 92K: 4.9x faster,
  now at int4 level (int4 12.49 / 38.50 s). Prediction (1/3 to 1/5 of step 2) confirmed for 52K/92K.
- Step 4 code: a draft exists (scripts/lm5/draft_step4/), NOT installed, NOT tested. Not used tonight.
- run_baseline.sh: passes OMNI_KV_LM5 into the server tmux session (one line, as ladder_rung.sh).
- c=16 Workload A predictions (user), lm5-packed + BLOCK_M 128, full 20 min, run_baseline.sh vllm 16 lm5-bm128 --kv-cache-dtype int4_per_token_head:
  (a) prefix-cache hit rate > 90% and peak KV < 90% (766,887-token cache vs FP8 513K, where c=16 filled it);
  (b) TTFT p90 misses 2 s; (c) ITL p90 misses 25 ms by a wide margin (decode read 1.09 ms/layer, single-request decode 43-89 tok/s).
  Comparison rows: FP8 c=16 (20261221-2138), FP8 + CPU offload c=16 (20261221-2358).

### 2026-12-22 04:32-04:58 UTC: Workload A c=16, lm5-packed + BLOCK_M 128, 20 min (results/20261222-0432-vllm-lm5-bm128-workloadA-c16/)
- Server: 36 layers TRITON_ATTN int4_per_token_head; 36/36 LM5 tables-loaded + 36/36 write-kernel lines (88 B per entry);
  KV 766,887 tokens; aiperf exit 0; GPU 0 MiB after. 0 errors in server.log.
| c=16 | FP8 (20261221-2138) | FP8 + CPU offload 56 GiB (20261221-2358) | **lm5-packed (this run)** |
|---|---|---|---|
| KV capacity (tokens) | 513K | 513K + host | 766,887 |
| TTFT p50 / p90 / p99 (s) | 0.30 / 2.65 / 7.69 | 0.32 / 2.41 / 5.43 | 0.70 / 1.19 / 3.67 |
| ITL p50 / p90 / p99 (ms) | 16.7 / 46.5 / 103.1 | 17.2 / 42.0 / 110.5 | 46.0 / 73.7 / 94.5 |
| requests completed (20 min) | 1,511 | 1,716 | 888 |
| output tokens/s | 495 | 557 | 251 |
| requests meeting both targets | 63.1% | 71.7% | 12.8% |
| goodput (req/s) | 0.785 | 0.995 | 0.086 |
| prefix-cache hit rate (GPU) | 73.6% | 78.9% | 96.9% |
| peak KV use | 99.4% | 98.3% | 56.5% |
| preemptions / waiting peak | 0 / 6 | 0 / 6 | 0 / 6 |
| time per request: queue / prefill / decode (s) | 0.14 / 0.52 / 11.72 | 0.02 / 0.42 / 10.38 | 0.01 / 0.45 / 21.16 |
| share in decode | 95% | 96% | 98% |
  (time shares from vLLM's request_{queue,prefill,decode}_time_seconds counters, after - before, scripts/lm5/metrics_share.py;
  "decode" runs from first to last token, so it includes decode steps that wait behind other requests' prefills.)
- 1 error record of 888 (0.11%): aiperf InvalidInferenceResultError "No parsed content responses were received" (empty
  completion; no server or worker error).
- Verdicts: (a) CONFIRMED: prefix hit 96.9% > 90%, peak KV 56.5% < 90% (the cache is no longer the bottleneck).
  (b) FALSIFIED: TTFT p90 1.19 s meets the 2 s target (p99 3.67 s). With the cache 57% full and 97% prefix hits, prefill per
  turn is short (0.45 s per request, less than FP8's 0.52 s). (c) CONFIRMED: ITL p90 73.7 ms, 2.9x the 25 ms target; decode is
  98% of request time and twice FP8's per request (21.2 s vs 11.7 s); throughput is about half of FP8 (888 vs 1,511 requests).
- Bottleneck now: the decode read (1.09 ms per layer-call at 64K vs FlashAttention's 0.10 ms in the step-3 bench).
- 04:59 UTC: README updated (packed-storage capacity / accuracy / speed / load row measured; simulated rows labelled; sliding-window-in-BF16 listed as tried and failed; what is left). capture.pt copied to the Mac (outside the repo, sha256 78b43415...). GPU idle since 04:58 UTC.

### 2026-12-22 (after the box was stopped; edited on the Mac): correction
- The M3 verdict said the 3-prompt recall gap to run G was "all of it in the 64-120K bucket (4/10 vs 6/10)". Wrong: the
  bucket rows of the same entry give net -1 in 20-32K (13/16 vs 14/16), 0 in 32-64K (11/14 both), -2 in 64-120K (4/10 vs
  6/10). Corrected in place (marked) and in the README. Found by the user.
- README wording fixes (user, no new runs): verdict "partial" instead of "near-stock"; vLLM 4-bit added to the top table; note
  on the one-time compile in the first probe TTFT; load-table note that sessions advanced less (888 vs 1,511 requests);
  setup date line; ship-readiness line.


### 2026-12-22 05:20 UTC (box stopped; Mac only): Decode-read speed-up plan: what the three sources say for us
Goal (user): LM5 decode read >= 2x faster (1.09 ms -> <= 0.55 ms per layer-call at 64K, step-3 bench) with Triton-only changes.
- AMD ROCm blog "Productionizing TurboQuant on AMD GPUs" (kernel ablation table, cumulative decode-kernel speed-up on MI355X):
  GQA grouping + unified prefill/decode 2.5-3.3x; + SoA KV layout + pair LUT + BF16 tl.dot 2.7-3.6x; native MFMA ~same;
  4-wave QK + LDS V staging 2.9-4.1x; BF16 Q input + matrix-core PV 4.5-8.5x; wider MFMA / in-register softmax 7.6-12.7x.
  Applies to us: GQA grouping is already in vLLM's kernel (8 q heads of a kv head in one tile). Pair LUT (FLUTE: 10-bit index
  -> two levels, one gather per 2 values) and BF16 dots (Triton casts q to fp32; our fp32 operands run as tf32) apply
  directly. Coalesced wide loads apply (ours are byte gathers). SoA layout and HIP/LDS-level control: not Triton-only here,
  not done. Their note that V tolerates 4 bits better than K supports test C (K 6-bit + V 4-bit). Also: boundary layers
  (first/last) are the most quantization-sensitive on gpt-oss.
- vLLM PR #69170 (merged; in our 0.35.0 as kv_tile_alignment / K_ALIGN / V_ALIGN): per-token-head caches were read one byte
  per load instruction; the PR derives the widest provable alignment from strides and lets the compiler emit 4-8 byte loads,
  bit-identical output. Applies to us: the stock int4 path gets it, our LM5 path does NOT: _lm5_load_levels gathers single
  bytes at computed offsets (2 per value + 1 codebook gather), so alignment hints cannot help. Fix: load each token's 40 code
  bytes as 10 aligned 32-bit words (both K and V entries start 4-byte aligned in the 88-byte layout) and decode in registers.
- InnerQ (arXiv 2602.23200): group-wise scales along the inner dimension of the attention matmuls, so the dequant scale
  factors out of the dot. For K (inner dim = head dim) our per-vector RMS is exactly that: one scale per token over the inner
  dimension, applied to the score after the dot. The measured kernel already does this (score x rms; V: P x rms before P@V),
  so item A1 is already in place; only the zero-point terms (zeros for LM5) are dead work to drop. For V the inner dim is
  tokens; per-token V scales are folded into P (elementwise on [rows, tile]), equivalent cost; InnerQ-style V groups would need a
  layout change (not done). Their high-precision windows (recent + sink tokens) are a possible accuracy lever, not pursued.
- Offline tools on the Mac: no container runtime and no PyTorch at start. Installed colima + docker CLI (Homebrew) and a CPU
  PyTorch venv; Triton 3.8.0 (the box's version) CPU interpreter runs in a Linux arm64 container (05:17 UTC, 3 min into
  the 20-min budget), tl.gather included. vLLM v0.35.0 helper sources fetched from the GitHub tag; tag files match the
  installed ones byte for byte (sha256 of int4_per_token_head.py and triton_unified_attention.py).
- Prediction for C (K 6-bit + V 4-bit + scale = 48 + 32 + 8 = 88 B, same entry as lm5): key inner-product error ~0.5x of
  lm5_scale (one more bit roughly halves the error), value rel MSE ~3.5-4x lm5_scale's; worst layers stay the same
  (layer 21 and neighbours). Whether that trade helps recall cannot be told offline.

### 2026-12-22 05:20-05:45 UTC (Mac only): v2 LM5 read path (A), offline checks (B, C), GPU script (D)
A. New copy scripts/lm5/v2/lm5_decode_v2.py (measured int4_per_token_head.py untouched; v2 imports vLLM's own helpers and
   reduce_segments). Same 88-B cache format. Variants: LOAD 0 (5 byte loads per 8-code group) / 1 (10 aligned 32-bit words per
   token + tl.gather funnel shift); TABLE 0 (bf16 32-entry table, one gather per value) / 1 (pair table: 10-bit index -> two bf16
   levels in one 32-bit word, one gather per 2 values); DOT_BF16 0 (fp32 operands = tf32, as stock) / 1 (bf16 operands).
   A1 (scale out of the inner loop) was already true of the measured kernel; v2 also drops the zero-point terms. Knobs:
   num_segments, tile_size (defaults = measured: decode 16, prefill 32), num_warps, block_m (prefill default 128 = measured).
   Full [tile, 64] K/V tiles (no even/odd split streams).
B. CPU correctness, Triton 3.8.0 interpreter in a Linux arm64 container (scripts/lm5/v2/test_v2_cpu.py,
   results/lm5_v2/test_v2_cpu.log): real K/V/Q (capture.pt) of layers 0 (window 128) and 1, sinks, 3 sequences in shuffled
   blocks, packed in PyTorch (own bit packing), v2 kernel vs a PyTorch reference of the same math:
   - DOT_BF16=0, all 4 LOAD x TABLE combinations: max abs err / max |ref| 1.9e-7 to 4.4e-7 (3D decode, 4 segments) and
     3.4e-7 to 4.2e-7 (2D prefill). VERIFIED on CPU: 5-bit unpack (both load schemes), single and pair tables, scale placement,
     masks, window, sinks, segments + reduce.
   - DOT_BF16=1: NOT verified on CPU. The interpreter's bf16 tl.dot is itself wrong (bf16dot.py: a 16x16 bf16 dot off by
     ~1.5e9, results/lm5_v2/bf16dot_interpreter.log), so the 1e7-size errors say nothing about the kernel. Checked on GPU in D.
   - NOT verifiable on CPU: speed, GPU codegen (wide loads, tl.gather lowering), tf32 rounding.
   Timeline: container runtime installed and the interpreter running in ~3 min (05:14-05:17); first full test 05:23.
C. Codec split, CPU (scripts/lm5/v2/fit_split_cpu.py; results/lm5_v2/split_k6v4.md/.json; codebooks_k6v4_rht.pt):
   | config | bits/value (incl. fp32 scale) | key IP rel err | value rel MSE | score | worst key layers | worst value layers |
   |---|---|---|---|---|---|---|
   | lm5_scale | 5.50 | 0.0434 | 0.00239 | 0.0461 | 16 (0.082), 21 (0.080), 19 (0.078) | 0, 21, 25 |
   | lm6_scale | 6.50 | 0.0232 | 0.00073 | 0.0251 | 21 (0.044), 16 (0.042), 19 (0.042) | 0, 25, 23 |
   | K6 + V4 + scale | 5.50 | 0.0232 | 0.00905 | 0.0592 | 21 (0.044), 16 (0.042), 19 (0.042) | 21, 25, 2 |
   Prediction confirmed: key error 0.53x lm5_scale's (predicted ~0.5x), value MSE 3.8x (predicted 3.5-4x); worst key layers
   16 / 21 / 19 in all three. The refit lm5 codebooks reproduce the box file to 6.4e-5 (same rotation, same data).
   Offline score is worse (0.059 vs 0.046) because it weighs sqrt(value MSE); whether recall prefers sharper keys is a GPU
   question (accuracy runs), not answered here.
D. GPU script (NOT run; box stopped): scripts/lm5/v2/run_v2_gpu.sh -> results/lm5_v2/gpu_v2.log. No model load.
   (0) test_lm5.py on the installed build (codes exact, stock int4 bitwise); (1) gpu_v2.py accuracy of all 8 v2 variants on
   layers 0/1/21/35, decode and prefill: vs the measured kernel, vs the exact fp32 reference (diag column A), vs a PyTorch
   reference of v2's own math (this is the GPU check of DOT_BF16=1); (2) decode micro-benchmark at 64K, measured vs all 8
   variants (same-session baseline), knob sweep for the fastest (segments 16/32/64 x tile 16/32/64 x warps 1/2/4/8),
   prefill 8192 q for the fastest at tile 32/64. A variant that fails to compile is recorded, not fatal.
   Only syntax-checked offline (it imports vLLM backend classes the CPU shim does not have).
   Estimated GPU time: ~10-12 min (M1 test ~1.5 min; ~32 accuracy compiles + runs ~3-4 min; 9 bench + 36 sweep configs at
   ~3-5 s compile each ~3-5 min; prefill ~0.5 min), plus box start and copying scripts/lm5/v2 to the box.
   Predictions (before any GPU run): fastest = LOAD 1 + TABLE 1 + DOT_BF16 1; decode 0.45-0.6 ms vs measured ~1.09 ms
   (target <= 0.55 ms: about even odds); DOT_BF16=1 vs own-math reference <= 1% max; vs the exact reference about the same
   gap as the measured kernel (4-17% max, dominated by the bf16 rotated q); vs the measured kernel 1-3% max.

### 2026-12-22 05:45-05:52 UTC: Box 3 setup (NEW machine: a different physical H100 from all earlier runs; box 2 could not be restarted)
- ssh -p 56642 root@152.42.139.251. GPU: NVIDIA H100 80GB HBM3, 81,559 MiB, VBIOS 96.00.89.00.01 (box 2: 96.00.84.00.03).
  Driver 595.99.02, CUDA 13.2 (driver max; nvcc 13.2) - box 1 ran the same cu132 build on CUDA 13.2. Ubuntu 24.04.5,
  Python 3.12.3, 20 CPUs, 235 GB RAM, 256 GB overlay disk. Timings on this box are not directly comparable with box 2's.
- /workspace/envs/vllm: `uv pip install vllm==0.35.0 torch==2.14.0 --torch-backend=cu132` (as box 2), then anthropic and
  fastapi-cli pinned to the recorded versions (installed 2.24.0 / 0.0.35): pip freeze now identical to
  results/_setup/env_freeze_20261221/pip_freeze_vllm.txt (200 packages). vllm 0.35.0, torch 2.14.0+cu132, triton 3.8.0,
  CUDA available.
- Repo: GitHub clone refused (private repo, no credentials on the box; user chose: copy from the Mac). git bundle of the Mac's
  main = origin/main d3d628ff (fetched), cloned on the box, HEAD d3d628ff, origin URL set (no credentials: pushes stay on the Mac).
- capture.pt copied from the Mac: sha256 78b43415c8fb6dd2... OK.
- Installed vLLM files before patching = recorded originals (sha256 of int4_per_token_head 3d42a06f, triton_attn 8f80fcc3,
  triton_reshape_and_cache_flash c04f325a, triton_unified_attention 804f6414, flash_attn 2bddc72b). Measured LM5 build rebuilt
  from patches/*.orig + *.lm5.diff: int4_per_token_head.py 44be45ed (BLOCK_M 128; same as the Mac rebuild), triton_attn.py
  57355af8 (same as box 2's /workspace/lm5 copy with the one-time LM5 log lines); installed with scripts/lm5/lm5_install.sh.
- Model download started in the background (tmux model, same revision b5c939de and excludes as scripts/download_model.sh,
  log /workspace/model_download.log). Not needed for the v2 session.
- Model download finished 05:48 UTC (DL_EXIT 0): 26 files, 65,276,859,410 bytes = results/_setup/model_verify.txt. Not loaded.
  Box-3 setup records: results/_setup/box3/ (install log, pip freeze, nvidia-smi, download log).

### 2026-12-22 05:51:45-05:53:26 UTC: Step D GPU session on box 3 (scripts/lm5/v2/run_v2_gpu.sh; results/lm5_v2/gpu_v2.log)
Box 3 is a different physical H100 from the earlier runs: only the same-session measured-vs-v2 comparisons below are like
for like (measured decode read here 0.897 ms vs 1.091 ms on box 2). No model load, no server. Took 1.7 min (estimate 10-12).
- (0) M1 exact checks on the installed measured build: code mismatches 0, scale 1.4e-7, dequant 2.3e-7, stock int4 write
  0 bytes / attention 0 elements differ (identical to box 2).
- (1) accuracy, worst over layers 0/1/21/35 (max abs diff / max |reference|):
  | path | kernel | vs measured | vs exact fp32 ref | vs own-math ref |
  |---|---|---|---|---|
  | decode (3D) | measured | 0 | 0.0640 | - |
  | decode (3D) | v2, DOT_BF16=0 (all 4 LOAD x TABLE) | 0.0217 | 0.0727 | 0.0046 |
  | decode (3D) | v2, DOT_BF16=1 (all 4) | 0.0217 | 0.0727 | 0.0087 |
  | prefill (2D) | measured | 0 | 0.1694 | - |
  | prefill (2D) | v2, DOT_BF16=0 (all 4) | 0.0860 | 0.2192 | 0.0061 |
  | prefill (2D) | v2, DOT_BF16=1 (all 4) | 0.0872 | 0.2192 | 0.0061 |
  All 8 variants pass the gate (own-math <= 1% on decode and prefill). LOAD and TABLE do not change the numbers (same values,
  different loads). The extra distance from the measured kernel and from the exact reference is the same with fp32 and bf16
  dots, so it comes from storing the levels in bf16 (the measured kernel uses fp32 levels), not from the bf16 dot.
- (2) decode read, 1 q x 64K, ms (median), same session:
  | kernel (16 segments, tile 16, 4 warps) | ms |
  |---|---|
  | measured LM5 | 0.897 |
  | v2 LOAD=0 TABLE=0 DOT_BF16=0 / 1 | 0.793 / 0.788 |
  | v2 LOAD=0 TABLE=1 DOT_BF16=0 / 1 | 1.583 / 1.607 |
  | v2 LOAD=1 TABLE=0 DOT_BF16=0 / 1 | 0.608 / 0.604 |
  | v2 LOAD=1 TABLE=1 DOT_BF16=0 / 1 | 0.690 / 0.669 |
  Sweep on the fastest passing variant (LOAD=1 TABLE=0 DOT_BF16=1), 36 settings: best 64 segments, tile 32, 1 warp
  = 0.339 ms (2.64x the measured kernel); 0.339-0.35 ms for several 32/64-segment settings; tile 16 / 16 segments worst.
  Prefill read, 8192 q x 64K: measured 168.1 ms; v2 (same variant, BLOCK_M 128, 4 warps) tile 32: 91.0 ms, tile 64: 78.6 ms.
- Verdicts on the logged predictions:
  (1) "fastest = LOAD 1 + TABLE 1 + DOT_BF16 1": FALSIFIED. Fastest is LOAD 1 + TABLE 0 (+ DOT_BF16 1 by 0.004 ms). The pair table
      is slower: 0.669 vs 0.604 ms with word loads, and 2x slower with byte loads (1.6 vs 0.79 ms).
  (2) "decode 0.45-0.6 ms": at the default knobs the fastest variant is 0.604 ms (just above the range); after the sweep 0.339 ms
      (below it). Target <= 0.55 ms: MET by the swept setting (0.339 ms; 2.64x, goal was >= 2x). Not met at default knobs.
  (3) "DOT_BF16=1 vs own-math <= 1% max": CONFIRMED (0.87% decode, 0.61% prefill).
  (4) "vs exact about the same gap as the measured kernel": decode confirmed (7.3% vs 6.4%); prefill FALSIFIED (21.9% vs 16.9%).
  (5) "vs measured 1-3% max": decode confirmed (2.2%); prefill FALSIFIED (8.6-8.7%).
  The bf16 levels (A3) cost accuracy on these max-error metrics, mainly in prefill. Whether that shows up in HumanEval+ /
  recall is untested; an fp32-level table variant (same loads) would isolate it.
- Not done (user): v2 not wired into the server; no server started. GPU idle at 05:53 UTC (0 MiB, no processes).

### 2026-12-22 ~06:05 UTC: Session 2 plan, predictions and decision rule (before any GPU run)
- vLLM facts for the server setting (triton_attn.py builder, read on the Mac): on H100 (SM 9.0) max_seqs_64_segments = 0, so the
  metadata always provides 16 softmax segments (64 only on SM 12.0); seq_threshold_3D = 128 // 8 kv heads = 16 (a CUDA-graph
  capture size), so decode batches of <= 16 sequences use the 3D path with 16 segments, larger ones the 2D path. The
  one-sequence sweep winner (64 segments) is therefore not available to the server.
- Step 1: v2 TABLE=2 = fp32 levels (as the measured kernel), same word loads. CPU interpreter: TABLE=2 with fp32 dot matches
  its reference to <= 5.2e-7 (results/lm5_v2/test_v2_cpu_table2.log); with bf16 dot untestable on CPU (interpreter bug).
  Decision rule (user): use fp32 levels if prefill "vs measured" <= 3% AND the decode read stays <= 0.45 ms (one sequence x 64K,
  the best one-sequence setting); otherwise report both and stop for the user's decision.
  Prediction: TABLE=2 + tf32 dot: prefill vs measured <= 1% (same arithmetic as the measured kernel up to order), vs exact
  ~= measured (16.9%); decode 0.36-0.42 ms -> rule met. TABLE=2 + bf16 dot: numerics like bf16 levels (prefill vs measured
  ~8.6%) -> rule not met by that one.
- Step 2 prediction (16 sequences x 40K, decode, 16 segments): measured 5-7 ms per call; v2 2-2.5x faster; best tile 64 with
  4 warps.

### 2026-12-22 06:02-06:03 UTC: Session 2 results (box 3; results/lm5_v2/gpu_v2_s2.log)
Step 1, accuracy (worst over layers 0/1/21/35):
| path | kernel | vs measured | vs exact fp32 ref | vs own-math ref |
|---|---|---|---|---|
| decode | measured | 0 | 0.0640 | - |
| decode | v2 bf16 levels + bf16 dot (TABLE 0) | 0.0217 | 0.0727 | 0.0087 |
| decode | v2 fp32 levels + tf32 dot (TABLE 2, DOT 0) | 0.0011 | 0.0640 | 0.0074 |
| decode | v2 fp32 levels + bf16 dot (TABLE 2, DOT 1) | 0.0217 | 0.0727 | 0.0087 |
| prefill | measured | 0 | 0.1694 | - |
| prefill | v2 bf16 levels + bf16 dot | 0.0872 | 0.2192 | 0.0061 |
| prefill | v2 fp32 levels + tf32 dot | 0.0030 | 0.1694 | 0.0092 |
| prefill | v2 fp32 levels + bf16 dot | 0.0872 | 0.2192 | 0.0061 |
Step 1, speed, one sequence x 64K (ms): decode at the best one-sequence setting (64 seg / tile 32 / 1 warp) | decode at 16 seg /
tile 64 / 4 warps | prefill 8192 q (tile 64 / 4 warps): measured 0.905 | - | 167.3; bf16 levels 0.344 | 0.394 | 78.1;
fp32 levels + tf32 0.440 | 0.528 | 125.4; fp32 levels + bf16 dot 0.484 | 0.497 | 387.6.
Step 2, load-test shape, 16 sequences x 40K, decode, 16 segments (ms): measured 2.420; bf16 levels: tile 32 1.143 (1 warp) /
1.155 (4), tile 64 1.402 (1) / 1.055 (4); fp32 levels + tf32: tile 32 2.387 / 2.133, tile 64 2.419 / 2.181; fp32 levels + bf16
dot: tile 32 2.334 / 2.187, tile 64 2.830 / 2.155.
Verdicts: step 1 prediction for fp32 + tf32: prefill vs measured 0.30% (predicted <= 1%: confirmed), vs exact = measured
(confirmed), decode 0.440 ms (predicted 0.36-0.42: falsified, slightly slower); fp32 + bf16 dot ~ bf16 levels (confirmed).
Decision rule: MET by fp32 levels + tf32 dot (0.30% <= 3%; 0.440 <= 0.45 ms, by 0.01 ms). Step 2 prediction: measured 2.42 ms
(predicted 5-7: falsified), v2 best 1.055 ms = 2.29x (bf16 levels, tile 64, 4 warps: speed-up and setting confirmed), but
fp32 levels reach only 2.133 ms = 1.13x at this shape. The rule (one-sequence metric) and the load-shape table point different
ways; wiring done with both formats selectable (OMNI_KV_LM5_V2_LEVELS, default fp32 per the rule); server runs held for the
user's decision.

### 2026-12-22 06:04-06:06 UTC: Step 3 (wiring) and step 4 (entry-point tests) on box 3 (results/lm5_v2/v2_entry.log)
- Wiring (patches/*.lm5v2.diff vs the originals, sha256 in patches/*.lm5v2.sha256 and lm5_decode_v2.py.sha256; installed with
  scripts/lm5/v2/lm5v2_install.sh, which checks originals and results by sha256): OMNI_KV_LM5_V2=1 makes triton_attn pass a third
  lm5 element (layer name + unsupported features); unified_attention_int4 then sends decode (3D, the metadata's segment count
  and buffers) and prefill / mixed batches (2D, BLOCK_M 128) to lm5_decode_v2.lm5_v2_attention. Unset = the measured code path
  (lm5 stays a 2-tuple). Fallback to the measured path, logged once, if alibi / qq_bias / softcap / mm prefix / output scale /
  chunk lookback / R-SWA / tensor descriptors is active. One log line per layer on v2's first run (variant + knobs).
  OMNI_KV_LM5_V2_LEVELS = fp32 (default: TABLE 2, tf32 dot, decode tile 32 / 4 warps) or bf16 (TABLE 0, bf16 dot, decode tile
  64 / 4 warps); prefill tile 64 / 4 warps for both. Write path unchanged.
- M1 exact checks on the installed v2 build: code mismatches 0, scale 1.4e-7, dequant 2.3e-7, stock int4 write 0 bytes /
  attention 0 elements differ.
- Entry-point tests (layers 0/1/21/35; sequences 300/77/513/129; decode = 3D, prefill, mixed = decode rows interleaved with
  prefill rows; worst over layers):
  | levels | case | switch unset: elements != measured | fallback (R-SWA): elements != measured | v2 vs own math | v2 vs measured |
  |---|---|---|---|---|---|
  | fp32 | decode / prefill / mixed | 0 / 0 / 0 | 0 / 0 / 0 | 0.0074 / 0.0103 / 0.0076 | 0.0023 / 0.0051 / 0.0055 |
  | bf16 | decode / prefill / mixed | 0 / 0 / 0 | 0 / 0 / 0 | 0.0087 / 0.0094 / 0.0063 | 0.0304 / 0.1152 / 0.0499 |
  fp32 prefill vs own math is 1.03% (own-math reference is fp32; the kernel's dot runs as tf32), just over the 1% used for
  variant selection; vs the measured kernel it is 0.5%.
- Not testable without a server: triton_attn building the third lm5 element from real layers and metadata; CUDA-graph capture
  and replay of the v2 decode launch; the real segment buffers and seq_threshold_3D; scheduler-formed mixed / chunked-prefill
  batches with prefix-cache hits; the one-time log lines; end-to-end speed and accuracy.

### 2026-12-22 06:10 UTC: User decision: server runs use v2 with bf16 levels (OMNI_KV_LM5_V2=1 OMNI_KV_LM5_V2_LEVELS=bf16)
- Box 3 needs the run inputs too: Workload A sessions uploaded from the Mac copy (box-1 data; verified against
  configs/workload_a_sessions.sha256 before use); recall prompts v2 rebuilt with longctx_recall.py build and checked against
  configs/recall_prompts.sha256 (7dcc0d0e...); bench venv synced to env_freeze_20261221/pip_freeze_bench.txt; evalplus 0.3.1 venv.
- Step 5 prediction (3-prompt probe, v2 bf16, box 3; box-2 measured BLOCK_M-128 row: TTFT 10.45* / 12.41 / 37.72 s, decode
  89 / 62 / 43 tok/s): server log shows 36 "OMNI_KV_LM5_V2 read path first run" lines, no fallback line, KV 766,887; decode
  ~1.6-2x box 2 (about 140-170 / 100-120 / 70-85 tok/s; the read is 2.3x faster at 16 x 40K but attention is not all of a
  decode step); TTFT at 52K / 92K ~0.5-0.6x box 2 (prefill read 78 vs 167 ms per 8K chunk at 64K). Different box: the same
  measured kernel reads 0.897 ms here vs 1.091 ms on box 2, so part of any gain is the box.
- Step 6 gate: decode at the 92K prompt < 70 tok/s -> stop and report.
- 06:10:02 UTC: box 3 dropped the connection during the Workload A upload ("Connection closed by remote host"); SSH refused
  06:10-06:14 UTC (8 tries). Cause not visible from here. Nothing was running on the GPU (no server started; steps 5-7 not
  begun). Everything measured on box 3 is already on the Mac (results/lm5_v2/gpu_v2.log, gpu_v2_s2.log, v2_entry.log).

### 2026-12-22 06:16-06:40 UTC: Box 3 resumed (same disk; container restarted 06:16:27)
- Re-checked by sha256: saved originals (4/4 OK); installed v2 build int4_per_token_head 633cc312, triton_attn bbedc59d,
  lm5_decode_v2 9771d8d3; measured-build triton_reshape_and_cache_flash 3779851e, triton_unified_attention b809022; original
  flash_attn 2bddc72b; capture.pt 78b43415; model 26 files / 65,276,859,410 bytes. Nothing needed rebuilding.
- bench and evalplus venvs: both installs had finished (EXIT=0) before the outage (a redundant re-run also ended EXIT=0).
- Workload A: the resumed Mac upload ran at ~0.3 MB/s (176 MB in 10 min, ~2 h for 2.2 GB); stopped and replaced by the box-2
  method: rebuild on the box (scripts/build_workload_a.py, pinned dataset revision) and verify against the repo's records
  (configs/workload_a_sessions.sha256 via normalize_verify.py, workload_a_sessions.tsv, workload_a_order.tsv), then rebuild
  recall prompts v2 and check configs/recall_prompts.sha256 (7dcc0d0e...). Script: /workspace/rebuild_box3.sh.
- FlashAttention v3 reference on box 3 (scripts/lm5/fa_ref.py, synthetic 64K, same shapes): prefill read 8192 q x 64K 16.048 ms
  (box 2: 16.675), decode read 1 q x 64K 0.095 ms (box 2: 0.100): box 3 is 4-5% faster on FlashAttention, but 18% faster on the
  measured LM5 kernel (0.897 vs 1.091 ms): the box difference is not uniform across kernels.
- Predictions for steps 6-7 (before any run), v2 bf16 levels: recall v2 24-30/40 (measured LM5 28/40; v2's output is 8.7% /
  2.2% from the measured kernel's in prefill / decode on max error); HumanEval+ base 141-147 (measured LM5 144). c=16: TTFT p90
  <= 2 s (measured LM5 1.19 s), ITL p90 40-55 ms (measured LM5 73.7 ms; the decode read is 2.3x faster at 16 x 40K, the rest of
  the step is not), so the 25 ms ITL target is still missed; requests completed and goodput well above measured LM5's 888 /
  0.086 req/s, below FP8's 1,511 / 0.785 (box 2).
- 06:27:39-06:32:34 UTC: rebuild verified (/workspace/rebuild_box3.log): 306 kept / 4 dropped; manifest identical to
  configs/workload_a_sessions.tsv; sha256 match 306/306, mismatch 0, missing 0, extra 0; order identical to
  configs/workload_a_order.tsv (seed 20261221); 40 recall prompts, recall_prompts_v2.jsonl sha256 OK (7dcc0d0e); needles identical
  to configs/longctx_recall_needles_v2.tsv.
- 06:31 UTC: steps 5-7 chained with the gates in scripts/lm5/v2/chain_v2.sh (waits for a clean rebuild; probe; stop if decode at
  the 92K prompt < 70 tok/s; recall v2 then HumanEval+ on fresh servers; stop if base <= 140 or recall <= 22; c=16 20 min).

### 2026-12-22 06:32-06:37 UTC: Step 5, 3-prompt probe, v2 bf16 levels (results/20261222-0632-vllm-kvladder-lm5v2-bf16-probe3/)
- Server: 36 layers TRITON_ATTN [kv_cache=int4_per_token_head]; 36/36 "OMNI_KV_LM5_V2 read path first run" lines (variant
  LOAD 1 / TABLE 0 / DOT_BF16 1, decode tile 64 / 4 warps with the metadata's 16 segments, prefill tile 64 / 4 warps, BLOCK_M
  128); 0 fallback lines; 0 errors. Startup 236 s. KV capacity 764,217 tokens, NOT 766,887: -2,670 (-0.35%); available KV
  memory 14.05 GiB (box 2: 14.06 GiB). Box (startup free memory) or v2 warm-up memory; not separable without a measured-build
  start on this box (not run: no repeats).
| run | TTFT 25.8K / 52.4K / 92.1K (s) | decode (tok/s) |
|---|---|---|
| box 2, measured LM5 BLOCK_M 128 (20261222-0427) | 10.45* / 12.41 / 37.72 | 89 / 62 / 43 |
| box 3, v2 bf16 levels | 4.54 / 8.63 / 16.39 | 129 / 114 / 97 |
  *includes the one-time compile of the new tile. Different boxes: the measured kernel reads 0.897 ms on box 3 vs 1.091 ms on
  box 2 (FlashAttention 0.095 vs 0.100 ms), so part of the gain is the box.
- Verdicts: v2 on all 36 layers, no fallback: confirmed. KV 766,887: not confirmed (764,217). Decode predicted 140-170 /
  100-120 / 70-85: 26K below the range, 52K inside, 92K above. TTFT predicted 0.5-0.6x box 2 at 52K / 92K: 0.70x / 0.43x.
- Gate (decode at the 92K prompt >= 70 tok/s): PASSED (97.3). Recall v2 started 06:37.

### 2026-12-22 ~06:45-07:10 UTC (Mac only, chain untouched): session-3 preparation
1. Breakdown benchmark (scripts/lm5/v2/gpu_v2_s3.py part A; NOT RUN): the v2 read call at 1 x 64K and 16 x 40K decode, server
   configuration (bf16 levels, tile 64 / 4 warps, 16 segments): q.float(), single_rht(q), .to(bf16), attention kernel alone,
   reduce_segments alone (new `parts` option of lm5_v2_attention), out.float(), inverse single_rht, / rht_norm, cast + copy_;
   plus the whole entry call and the sum of parts. Same timing method as gpu_v2.py.
2. ROT=1 variant (repo lm5_decode_v2.py; the installed copy used by the running chain is unchanged): q tile ->
   bf16((q x d) @ H) and output accumulator -> (acc @ H) x d / 64 inside the kernel (exact fp32 dots, input_precision="ieee";
   applied before the store, so it also commutes with the 3D segment reduce). CPU interpreter (test_v2_rot_cpu.py,
   results/lm5_v2/test_v2_rot_cpu.log), ROT=1 vs the existing v2 path with the rotations done outside, fp32 dot, LOAD 1,
   TABLE 0 and 2, layers 0 and 1, decode (4 segments) and prefill:
   - inputs whose rotation is exact in any order ({-1,0,1}/8): max abs err / max |ref| <= 4.3e-7: both rotations correct;
   - real q: first 1.0-3.5%. Cause found: the interpreter TRUNCATES fp32 -> bf16 casts (interpreter_bf16_cast.log: 48% of
     values differ from round-to-nearest-even, 0% from truncation); GPU Triton rounds to nearest even. With the reference
     q_rot truncated the same way: <= 3.6e-7. VERIFIED on CPU: rotation math, placement, 3D reduce compatibility.
   - NOT verified on CPU: GPU rounding of the in-kernel q_rot (round-to-nearest-even of an fp32 ieee dot) against vLLM's
     hadacore path; given the measured sensitivity of this attention to q_rot rounding (4-17% max on diag), ROT=1 vs the entry
     point may differ by several % max on GPU. Measured in gpu_v2_s3.py part B1 (vs entry and vs own math).
   - Prediction (GPU time): the entry call's rotation / cast / copy launches (~6 small kernels) cost ~0.04-0.06 ms per call;
     ROT=1 adds two 16x64x64 fp32 dots per program (negligible). So ROT=1 = kernel + reduce + < 0.005 ms, saving ~0.04-0.06 ms
     per layer-call at both shapes (~0.39 -> ~0.34 ms at 1 x 64K; ~1.06 -> ~1.0 ms at 16 x 40K), i.e. ~1.5-2 ms per decode
     step over 36 layers.
3. Attention mass (scripts/lm5/v2/attn_mass_cpu.py, results/lm5_v2/attn_mass.md; CPU, exact fp32, original K/V, no sinks):
   | layer | (query, 64-key tile) pairs with max p < 1e-4 | < 1e-3 | skip < 1e-4: row rel err mean / p99 / max | skip < 1e-3 |
   |---|---|---|---|---|
   | 1 | 52.8% | 67.0% | 0.08% / 0.43% / 1.0% | 1.0% / 5.1% / 11.2% |
   | 16 (window 128: 2 tiles) | 0.2% | 0.5% | ~0 / 0 / 0.02% | ~0 / 0 / 0.27% |
   | 21 | 15.6% | 44.9% | 0.09% / 0.50% / 1.5% | 2.4% / 8.8% / 15.8% |
   | 35 | 38.0% | 59.9% | 0.14% / 0.51% / 1.2% | 1.8% / 6.7% / 21.6% |
   Limits: capture.pt holds randomly sampled keys and queries (256 keys / 32 queries per prefill step, across prompts and
   positions), so a "tile" is 64 random keys: this measures score concentration, not real tile locality (recent tokens,
   sinks, needles cluster in real contexts); no causal mask; sinks not included (they would push more tiles under the
   thresholds). Reading: at 1e-4, 16-53% of value-tile reads on full layers could be skipped at ~0.1% mean / ~1.5% worst row
   error; 1e-3 is too lossy (up to 22% worst row). Needs a real-context measurement before building anything.
4. One GPU script for 1 and 2: scripts/lm5/v2/run_v2_s3.sh -> results/lm5_v2/gpu_v2_s3.log (refuses to start if the GPU is in
   use; to run after the chain and any FP8 baseline). No model load. Estimated 3-4 GPU minutes (compiles for ROT=1 and the
   parts, 4 layers of accuracy, two cache fills incl. 16 x 40K, ~20 timed items x 100 calls).

### 2026-12-22 06:37-07:12 UTC: Steps 6-7 on box 3, v2 bf16 levels (chain_v2.sh; results/_setup/box3/chain_v2.log)
All three servers: 36/36 "OMNI_KV_LM5_V2 read path first run" lines, 0 fallback lines, 0 errors, KV 764,217 tokens.
- Recall v2 (results/20261222-0637-vllm-kvladder-lm5v2-bf16-recall/): 27/40 (anywhere 32/40; 6 hit the 64-token limit);
  by bucket 20-32K 13/16, 32-64K 9/14, 64-120K 5/10; by depth 0.1 5/13, 0.5 7/9, 0.9 15/18. vs the measured LM5 union (28/40,
  box 2): lost 8, gained 7 (net -1, all buckets move); vs run G (31/40): lost 9, gained 5.
- HumanEval+ (results/20261222-0643-vllm-kvladder-lm5v2-bf16-humaneval/): base 143 / plus 134 (measured LM5 144 / 134; G 147 /
  141; G repeat 145 / 135; BF16 150, 148 / 140, 136).
- Pass rule: base 143 < 146 and recall 27 < 28 -> PARTIAL; not a fail (fail = base <= 140 or recall <= 22), so c=16 ran.
  Predictions: recall 24-30 confirmed (27); HumanEval+ base 141-147 confirmed (143).
- c=16 Workload A, 20 min (results/20261222-0649-vllm-lm5v2-bf16-workloadA-c16/; aiperf exit 0, 0 error records, GPU 0 MiB after):
  | c=16 | FP8 (box 2) | FP8 + CPU offload (box 2) | measured LM5 (box 2) | **v2 bf16 levels (box 3)** |
  |---|---|---|---|---|
  | KV capacity / peak use | 513K / 99.4% | 513K + host / 98.3% | 766,887 / 56.5% | 764,217 / 62.3% |
  | prefix-cache hit rate (GPU) | 73.6% | 78.9% | 96.9% | 97.4% |
  | TTFT p50 / p90 / p99 (s) | 0.30 / 2.65 / 7.69 | 0.32 / 2.41 / 5.43 | 0.70 / 1.19 / 3.67 | 0.34 / 0.66 / 1.91 |
  | ITL p50 / p90 / p99 (ms) | 16.7 / 46.5 / 103.1 | 17.2 / 42.0 / 110.5 | 46.0 / 73.7 / 94.5 | 27.4 / 36.8 / 60.5 |
  | requests completed (20 min) | 1,511 | 1,716 | 888 | 1,492 |
  | output tokens/s | 495 | 557 | 251 | 482 |
  | requests meeting both targets | 63.1% | 71.7% | 12.8% | 38.6% |
  | goodput (req/s) | 0.785 | 0.995 | 0.086 | 0.467 |
  | time per request: prefill / decode (s), decode share | 0.52 / 11.72, 95% | 0.42 / 10.38, 96% | 0.45 / 21.16, 98% | 0.29 / 12.46, 98% |
  Scorecard row (c=16): v2 bf16 levels, box 3 | 764K KV (2.98x BF16) | 97% prefix hits | TTFT p90 0.66 s (target 2 s: met) |
  ITL p90 36.8 ms (target 25 ms: missed) | 38.6% of requests meet both | goodput 0.47 req/s | HumanEval+ 143 | recall 27/40 (partial).
  Different boxes: the FP8 and measured-LM5 rows are box 2; box 3 runs the same measured kernel 18% faster (0.897 vs 1.091 ms)
  and FlashAttention 4-5% faster, so the v2-vs-FP8 comparison is not like for like.
  Predictions: TTFT p90 <= 2 s confirmed (0.66 s); ITL p90 40-55 ms falsified (36.8 ms: better than predicted, better than
  FP8's 46.5 ms on box 2, still misses 25 ms); requests and goodput well above measured LM5 and below FP8: confirmed (1,492 vs
  888 / 1,511; goodput 0.467 vs 0.086 / 0.785). ITL p50 27.4 ms vs FP8's 16.7 ms is why fewer requests meet the 25 ms target
  even though the p90 is lower.
- 07:12 UTC: GPU idle (0 MiB). Session-3 script (run_v2_s3.sh) not run yet.

### 2026-12-22 07:17 UTC: Session 3 on box 3 (scripts/lm5/v2/run_v2_s3.sh; results/lm5_v2/gpu_v2_s3.log; 20 s)
(A) Breakdown of the v2 read call (server config: bf16 levels, tile 64 / 4 warps, 16 segments), ms per call, each part alone:
| part | 1 x 64K | 16 x 40K |
|---|---|---|
| q.float() | 0.0186 | 0.0181 |
| single_rht(q) (hadacore) | 0.0638 | 0.0638 |
| q_rot.to(bf16) | 0.0192 | 0.0199 |
| attention kernel | 0.2050 | 0.8422 |
| reduce_segments | 0.0384 | 0.0387 |
| out.float() | 0.0180 | 0.0179 |
| single_rht(out, inverse) | 0.0624 | 0.0616 |
| / rht_norm | 0.0188 | 0.0189 |
| out.copy_(.to(bf16)) | 0.0257 | 0.0263 |
| sum of parts | 0.4698 | 1.1074 |
| whole entry call (test harness, incl. its segm-buffer allocation) | 0.5742 | 2.1419 |
Rotation + cast + copy launches: 0.227 ms (1 x 64K) / 0.226 ms (16 x 40K) = 48% / 20% of the sum of parts. These are eager,
one-at-a-time timings; inside the server's CUDA graphs launch gaps shrink, so they overstate the small ops.
(B) ROT=1: accuracy (worst over layers 0/1/21/35): vs entry point (vLLM's own rotations) decode 2.40% / prefill 12.73%; vs own math
decode 2.50% / prefill 8.06%. FAILS the <= 1% own-math gate. The CPU check showed the rotation logic exact (<= 4.3e-7 on
exactly-rotatable inputs); on GPU the in-kernel q_rot (fp32 ieee dot, round to nearest even) rounds differently from vLLM's
hadacore path, and this attention is sensitive to q_rot rounding (see diag). Time: ROT=1 kernel + reduce 0.2287 ms vs ROT=0
kernel + reduce 0.2088 (1 x 64K); 1.0258 vs 0.8543 (16 x 40K): the in-kernel rotations cost 0.02 / 0.17 ms; vs the sum of
parts it saves 0.24 / 0.08 ms.
Verdict on the prediction ("kernel + reduce + < 0.005 ms; saves 0.04-0.06 ms per call"): falsified on cost (+0.02 / +0.17 ms)
and on saving (0.24 / 0.08 ms in eager timing, larger than predicted because the separate rotation ops cost more).
Step-3 condition (own-math <= 1% AND >= 0.03 ms saved at 16 x 40K): NOT met (accuracy fails). ROT=1 not wired; step 4 skipped.

### 2026-12-22 07:20 UTC: Same-box FP8 c=16 (user-approved), prediction before the run
- Command as box 2's Run C: `run_baseline.sh vllm 16 fp8kv --kv-cache-dtype fp8` (fresh server, Workload A, 20 min). FP8 uses
  the FLASH_ATTN backend (original flash_attn.py, sha256 2bddc72b); OMNI_* unset.
- Prediction: close to box 2's FP8 c=16 (goodput 0.785, TTFT p90 2.65 s, ITL p90 46.5 ms, 1,511 requests, KV ~513K at 99% peak,
  hit 73.6%) with box 3 a little faster (FlashAttention 4-5%): goodput 0.75-0.95 req/s, TTFT p90 2-3 s, ITL p90 40-48 ms,
  1,500-1,650 requests. Against v2 on this box: FP8 higher goodput and share meeting both targets; v2 better TTFT p90 and
  ITL p90 (v2: 0.66 s / 36.8 ms).

### 2026-12-22 ~07:35 UTC: Optional run (user): simulated K6 + V4 + scale, prediction before the run
- Codebooks fitted on the Mac for the simulation path of run G (scripts/omni/fit_k6v4_sim.py: normalized WHT, fp16 rms; K 64
  levels; V 16 levels repeated x4 to fit the hook's [36,2,8,C] format = exact 16-level quantization): results/omni_sweep/
  codebooks_k6v4_scale.pt, cfg_k6v4_scale.json. Offline (same code and seed for all three; results/omni_sweep/k6v4_sim_summary.md):
  lm5_scale (run G) key 0.0433 / value 0.00239 / score 0.0461; lm6_scale 0.0231 / 0.00073 / 0.0251; K6+V4 0.0231 / 0.00906 / 0.0591
  (lm5 / lm6 reproduce lm56_summary.md exactly). Bits/value as billed for G: 5.25 (packed: 88 B = 5.5 incl. fp32 scale).
- Run: same simulation path as run G (OMNI_KV_MODE=omni hook in flash_attn.py, BF16 cache), recall v2 then HumanEval+, fresh server
  each; original flash_attn.py restored and sha256-checked afterwards.
- Prediction: keys as sharp as lm6+scale, values ~3.8x noisier than lm5: recall 30-33/40 (G 31, lm6+scale 33), HumanEval+ base
  145-150 (G 147, lm6+scale 151). Reminder: the simulation ran ~3 recall prompts optimistic against packed storage (G 31 vs
  packed 28 / 27).

### 2026-12-22 07:18-07:42 UTC: Same-box FP8 c=16 (box 3; results/20261222-0718-vllm-fp8kv-box3-workloadA-c16/)
- 36 layers FLASH_ATTN [kv_cache=fp8], KV 512,697 tokens (same as box 2); no OMNI lines; aiperf exit 0; 1 error record of 1,657
  (InvalidInferenceResultError: empty completion, as in earlier runs); GPU 0 MiB after.
| c=16, box 3 | FP8 | v2 bf16 levels |
|---|---|---|
| KV capacity / peak use | 512,697 / 99.9% | 764,217 / 62.3% |
| prefix-cache hit rate (GPU) | 79.8% | 97.4% |
| TTFT p50 / p90 / p99 (s) | 0.19 / 1.87 / 5.28 | 0.34 / 0.66 / 1.91 |
| ITL p50 / p90 / p99 (ms) | 17.8 / 40.1 / 98.4 | 27.4 / 36.8 / 60.5 |
| requests completed (20 min) | 1,657 | 1,492 |
| output tokens/s | 538 | 482 |
| requests meeting both targets | 66.3% | 38.6% |
| goodput (req/s) | 0.887 | 0.467 |
| time per request: prefill / decode (s), decode share | 0.41 / 11.03, 96% | 0.29 / 12.46, 98% |
- Prediction verdicts: goodput 0.75-0.95 confirmed (0.887); TTFT p90 2-3 s falsified (1.87 s: meets the 2 s target on this box,
  box 2 gave 2.65 s); ITL p90 40-48 ms confirmed (40.1); requests 1,500-1,650 falsified narrowly (1,657); FP8 higher goodput and
  share meeting both than v2: confirmed; v2 better TTFT p90 and ITL p90: confirmed (0.66 vs 1.87 s; 36.8 vs 40.1 ms).
- Same box: FP8 completes 11% more requests and has 1.9x the goodput; v2 has lower tail latency (TTFT p90 2.8x lower, ITL p90
  8% lower, p99 38% lower) but higher median ITL (27.4 vs 17.8 ms), which is what costs it the 25 ms target per request.
  Both miss ITL p90 <= 25 ms. FP8's cache is full (99.9%) with 80% prefix hits; v2's is 62% full with 97% hits.
- 07:43 UTC: optional K6+V4 simulated run started (scripts/omni/run_k6v4_sim.sh): original flash_attn.py sha256 OK before
  patching, hook diff identical to patches/flash_attn.py.diff.
- 07:44 UTC: README updated (same-box FP8 comparison, In Coral's terms table, load scorecard with box column, pass-rule verdicts, ship readiness, what is left).

### 2026-12-22 07:42-07:52 UTC: Simulated K6 + V4 + scale (box 3; results/20261222-0742-...-omni-k6v4-scale-recall, -0747-...-humaneval)
- Same simulation path as run G (OMNI_KV_MODE=omni, cfg_k6v4_scale.json, BF16 cache: 36 FLASH_ATTN layers, KV 249,985); 0 errors.
  Original flash_attn.py restored 07:52, sha256 2bddc72b... OK (results/_setup/box3/k6v4_sim.log).
| simulated (5.25 bits billed as G; packed would be 88 B = 5.5) | HumanEval+ base / plus | recall v2 | 20-32K | 32-64K | 64-120K |
|---|---|---|---|---|---|
| run G (lm5 + scale, box 2) | 147 / 141 | 31/40 | 14/16 | 11/14 | 6/10 |
| lm6 + scale (6.25 bits, box 2) | 151 / 138 | 33/40 | 13/16 | 13/14 | 7/10 |
| K6 + V4 + scale (box 3) | 150 / 145 | 33/40 | 14/16 | 13/14 | 6/10 |
  vs G: lost 3, gained 5; vs lm6+scale: lost 2, gained 2. Pass rule: PASS (150 >= 146, 33 >= 28).
- Prediction (recall 30-33, base 145-150): confirmed (33, 150). Simulated, so expect it optimistic against packed storage by
  about 3 recall prompts (G 31 simulated vs 28 / 27 packed). Different box from G (box 2), same model and code path.
- 07:53 UTC: README: K6+V4 simulated row added; its 'what is left' bullet updated (was 'accuracy not yet known'). GPU idle (0 MiB) since 07:52 UTC.
- 08:08 UTC (Mac only; box being destroyed): PROMPTS.md regenerated by scripts/make_prompts_md.py (67 prompts, 2026-12-21 01:58 to 2026-12-22 08:06 UTC; first 35 identical to the earlier file); README read top to bottom: box labels added to every number (accuracy table Box column, top table, In Coral's terms, sections 2-3), PROMPTS description updated.

### 2026-12-22 08:10 UTC: Track A (user): c=24 on box 3, v2 (5-bit, bf16 levels) then FP8, fresh server each, 20 min; predictions
- Why c=24: at c=16 FP8's cache was full (99.9%) while v2's peaked at 62%; 24 sessions need ~1.5x the KV, so FP8 should evict
  and v2 should still fit.
- A1 v2 c=24 prediction: prefix hit 90-97%; peak KV 85-100%; TTFT p90 1-3 s; ITL p50 33-40 ms / p90 45-55 ms (more concurrent
  decoders than c=16's 27.4 / 36.8); requests meeting both 15-30%.
- A2 FP8 c=24 prediction: prefix hit 55-70% (evictions); peak KV ~100%; TTFT p90 4-8 s; ITL p50 20-25 ms / p90 50-70 ms;
  requests meeting both 35-55%.
- Chain: scripts/trackA_c24.sh (A1 then A2; summarize_run.py + metrics_share.py after each).

### 2026-12-22 08:15 UTC: Track B1 PLAN (before code): K 6-bit + V 4-bit on packed storage (OMNI_KV_K6V4=1)
Entry, per token and kv head, 88 B (same page size as the 5-bit format, so capacity is unchanged):
  [K: 48 code bytes (64 x 6 bit) | K rms fp32 4 B | V: 32 code bytes (64 x 4 bit) | V rms fp32 4 B] = 52 + 36.
  Code e of a side = bits [b*e, b*e + b) of that side's little-endian byte string (b = 6 for K, 4 for V). K starts at byte 0, V
  at byte 52 of the 88-B slot: both 4-byte aligned (word loads stay legal). Bits/value 5.5 (K 6.5, V 4.5 incl. scales).
What vLLM 0.35.0 already has: AttentionSpec.head_size_v and TritonAttentionBackend.customize_spec size K and V separately
  (hs_k, hs_v -> content = (hs_k + hs_v) x dtype + 2 x fp32 scale), so 48 + 32 + 8 = 88 B goes through the existing page-size
  and allocator plumbing unchanged. The write kernels take head_size_v, but in elements, not bytes. NOT asymmetric:
  TritonAttentionImpl._ensure_scale_caches (padded_hs = content // 2; K scale at padded_hs - 4, V at 2 x padded_hs - 4) and
  _pth_key_value_caches (split(content // 2)). Under the switch these two use explicit K / V byte sizes (52 / 36): K scale
  at byte 48, V scale at byte 84, K view [.., 52], V view [.., 36]. Written as one helper k6v4_views() in the new module so the
  CPU test exercises the same offsets.
Files (new copies, built on the v2 build; switch unset = v2 build = measured 5-bit path / stock paths, bitwise):
  - new vllm/v1/attention/ops/lm5_k6v4.py: tables (K 64 levels + 63 midpoints, V 16 + 15, per layer/head, from
    results/lm5_v2/codebooks_k6v4_rht.pt; bf16 and fp32 copies), write kernel, read kernel, views helper.
  - int4_per_token_head.py: reshape_and_cache_int4 and unified_attention_int4 hand a K6V4-tagged lm5 tuple to the new module
    (after vLLM's RHT, as now).
  - triton_attn.py: customize_spec 48 / 32 B under the switch; asymmetric views; loads the K6V4 tables and tags the lm5 tuple.
  - ladder_rung.sh / run_baseline.sh: pass OMNI_KV_K6V4 into the server env.
Write kernel: as _lm5_quant_pack, generalised to b bits and L levels per side: rms = sqrt(mean(y^2)) (fp32), code = number of
  thresholds below y / rms, bytes assembled from the <= 3 codes that overlap each byte (b = 6: a byte spans 2 codes; b = 4: 2).
Read kernel: v2's, generalised: per side the code bytes are loaded as 32-bit words (K 12, V 8), split into 8 groups of 8 codes
  (K: 48-bit groups funnel-shifted from two words with tl.gather; V: one word per group), codes shifted out, levels gathered from
  a bf16 (or fp32) table of 64 (K) or 16 (V) entries. Scale out of the inner loop, bf16 dots, same knobs (decode tile 64 / 4 warps,
  the metadata's 16 segments; prefill tile 64, BLOCK_M 128).
Risks: (1) a missed asymmetric offset anywhere silently reads K bytes as V (the CPU test packs with the real view helper and
  checks codes exactly); (2) no fallback: the measured path cannot read this format, so unsupported features (alibi, softcap,
  qq_bias, mm prefix, output scale, chunk lookback, R-SWA) must raise, not fall back; (3) K 64-entry and V 16-entry tables differ
  in size per head (pointer strides); (4) the interpreter cannot check bf16 dots (broken) and truncates fp32 -> bf16, so the
  DOT_BF16=1 path is only checked on GPU; (5) offline the trade is K error x0.53, V error x3.8 vs 5-bit (sim accuracy PASS
  150 / 33, but simulation ran ~3 recall prompts optimistic).

### 2026-12-22 08:15-08:20 UTC: Track B2 (code) and B3 (CPU verification) for K6V4
- B2: new module scripts/lm5/k6v4/lm5_k6v4.py (= patches/lm5_k6v4.py, sha256 in lm5_k6v4.py.sha256): k6v4_views()
  (asymmetric K 52 B / V 36 B views, K rms at byte 48, V rms at byte 84), k6v4_layer_tables() (K 64 + V 16 levels per
  layer / head from results/lm5_v2/codebooks_k6v4_rht.pt, bf16 and fp32 copies, midpoint thresholds), write kernel
  (_k6v4_quant_pack generalised to b bits / L levels), read kernel (v2's: aligned 32-bit words, 8 groups of 8 codes
  funnel-shifted with tl.gather, K 48-bit / V 32-bit groups, bf16 or fp32 level tables, bf16 or tf32 dots, same knobs).
  vLLM build (patches/*.k6v4.diff vs the originals, *.k6v4.sha256; scripts/lm5/k6v4/k6v4_install.sh): the v2 build plus:
  triton_attn customize_spec 48 / 32 B under OMNI_KV_K6V4=1 (OMNI_KV_LM5 = the K6V4 codebook file), asymmetric
  _ensure_scale_caches / _pth_key_value_caches through k6v4_views(), ("k6v4", tables[, info]) lm5 tuples and a tables log line;
  int4_per_token_head hands those tuples to the new module (write after vLLM's RHT; read decode 3D with the metadata's
  segments, prefill / mixed 2D BLOCK_M 128, bf16 levels, bf16 dots, tile 64 / 4 warps); unsupported features raise (no
  fallback can read this format). Switch unset: lm5 tuples never carry a string tag, so every earlier path is unchanged.
  ladder_rung.sh / run_baseline.sh pass OMNI_KV_K6V4.
- B3, CPU (Triton 3.8.0 interpreter, container; scripts/lm5/k6v4/test_k6v4_cpu.py; results/lm5_v2/test_k6v4_cpu.log): real K/V/Q
  of layers 0 (window 128), 1, 21; both physical cache layouts through k6v4_views(); sinks:
  K and V code mismatches 0; rms max rel diff 1.6e-7 (fp32 sum order); -1 slot not written; 0 bytes changed outside written
  slots; attention vs PyTorch reference of the same math (fp32 dots): decode <= 6.1e-7, prefill <= 2.5e-6, mixed <= 1.1e-6,
  bf16 and fp32 level tables. VERIFIED on CPU: packing / unpacking, asymmetric views, read math, window, sinks, segments.
  NOT verified on CPU: the bf16-dot path (interpreter bf16 dot wrong; no fp32->bf16 cast is involved in the checked path, so
  the interpreter's truncation does not enter), the vLLM wiring (needs vLLM's platform modules), GPU codegen, speed.
- B4 predictions (scripts/lm5/k6v4/run_k6v4_gpu.sh, no model, ~3-5 GPU min): switch unset 0 elements differ vs the v2 build;
  K6V4 code mismatches 0 (possible rare one-level flips if GPU and torch rms differ by an ulp: would stop the run);
  own math <= 1% (decode ~0.9%, prefill ~0.6%, as v2); vs the exact reference about as v2 (decode 6-8%, prefill 15-22%);
  decode read 1.0-1.2x the 5-bit v2 time (more words for K, smaller V), prefill about equal.
- B5 predictions (scripts/lm5/k6v4/chain_k6v4.sh, gated as before): 36/36 K6V4 tables and read lines, KV 764,217 (same
  88-B entry); probe decode at 92K 85-100 tok/s (gate >= 70 passes); recall 27-31/40 (simulated 33 minus the ~3-prompt
  simulation optimism), HumanEval+ base 143-150; c=16 like v2 bf16 (TTFT p90 0.6-0.8 s, ITL p50 26-30 / p90 35-40 ms,
  goodput 0.40-0.50 req/s). Estimated GPU time: probe ~5 min, recall ~6, HumanEval+ ~6, c=16 ~25: ~45 min.

### 2026-12-22 08:10-08:58 UTC: Track A results, c=24 on box 3 (A1 results/20261222-0810-vllm-lm5v2-bf16-workloadA-c24/, A2 results/20261222-0835-vllm-fp8kv-box3-workloadA-c24/)
Both: aiperf exit 0, GPU 0 MiB after, 0 server errors. A1: 36/36 v2 lines, KV 764,217, 4 error records of 1,147. A2: FLASH_ATTN fp8,
KV 512,697, 1 error record of 1,316.
| c=24, box 3 (measured) | FP8 | v2 (5-bit, bf16 levels) |
|---|---|---|
| peak KV use | 99.99% | 93.2% |
| prefix-cache hit rate (GPU) | 32.6% | 92.8% |
| preemptions / waiting peak | 8 / 11 | 0 / 12 |
| TTFT p50 / p90 / p99 (s) | 1.37 / 15.36 / 21.32 | 0.46 / 0.80 / 4.52 |
| ITL p50 / p90 / p99 (ms) | 22.5 / 66.4 / 96.3 | 53.0 / 75.8 / 125.4 |
| requests completed (20 min) | 1,316 | 1,147 |
| output tokens/s | 429 | 319 |
| requests meeting both targets | 45.1% | 10.3% |
| goodput (req/s) | 0.463 | 0.086 |
| time per request: queue / prefill / decode (s), decode share | 3.83 / 0.70 / 16.96, 79% | 0.01 / 0.34 / 24.09, 99% |
Verdicts: A1 (v2): prefix hit 90-97% confirmed (92.8); peak KV 85-100% confirmed (93.2); TTFT p90 1-3 s falsified (0.80 s, better);
ITL p50 33-40 / p90 45-55 ms falsified (53.0 / 75.8, worse); meeting both 15-30% falsified (10.3%, worse).
A2 (FP8): prefix hit 55-70% falsified (32.6%, worse: the cache thrashes); peak ~100% confirmed; TTFT p90 4-8 s falsified (15.4 s,
worse); ITL p50 20-25 / p90 50-70 ms confirmed (22.5 / 66.4); meeting both 35-55% confirmed (45.1%).
Reading: at 24 sessions the extra cache does what it should for prefill: FP8's hit rate falls from 80% (c=16) to 33%, with 8
preemptions and TTFT p90 15.4 s, while v2 keeps 93% hits and TTFT p90 0.80 s. But v2's decode slows from ITL p50 27.4 ms (c=16) to
53.0 ms and its throughput drops below its own c=16 run (1,147 vs 1,492 requests), so FP8 still has 5.4x the goodput. Hypothesis,
NOT verified: vLLM sends decode batches of more than seq_threshold_3D = 16 sequences to the 2D kernel (no softmax segments), so at
c=24 each v2 decode program reads a whole 40K context alone; FP8 runs FlashAttention, which has no such switch. Testable without a
model with the gpu_v2_s2.py harness at 24 sequences (2D vs 3D).

### 2026-12-22 08:58-08:59 UTC: B4 (K6V4 no-model session) on box 3: STOPPED at the own-math gate (results/lm5_v2/gpu_k6v4.log)
- Attempt 1 (08:58) died on an import path bug in gpu_k6v4.py (lm5_decode_v2 not on sys.path; results/lm5_v2/
  gpu_k6v4_attempt1_importerror.log); no test ran. Fixed (one sys.path line) and restarted at 08:59. K6V4 build installed with
  all sha256 checks OK both times.
- (1a) switch unset, K6V4 build vs v2 build (5-bit write, measured read, v2 read, layers 0 and 1): 0 elements differ.
- (1b) K6V4 write through reshape_and_cache_int4 on GPU (vLLM's hadacore RHT) vs PyTorch reference, layers 0/1/21/35: K and V code
  mismatches 0; rms max rel diff 1.4e-7 / 1.3e-7; -1 slot not written; 0 bytes changed outside written slots. Packing EXACT.
- (2) through unified_attention_int4, worst over layers 0/1/21/35: K6V4 vs own math decode 0.0079, prefill 0.0101, mixed 0.0063;
  vs the exact reference over its own dequantized K/V decode 0.0583, prefill 0.1471, mixed 0.1519. The prefill own-math error
  0.0101 exceeds the 1% gate -> STOP (B5 not started). Context: the 5-bit v2 path gave 0.94-1.03% on the same kind of
  entry-point test, so this looks like the reference's rounding points, not a kernel fault; but the gate is as set.
- The table's two other columns are broken diagnostics, not results: "5-bit v2 vs exact" compares the 5-bit output with K6V4's
  exact reference (my error); "K6V4 vs 5-bit v2 output" (0.77-1.07) is most likely stale v2 tables: _LM5_V2_TABLES is keyed by the
  levels tensor's data_ptr, and in a per-layer test loop a freed address can be reused by the next layer's codebook (in the
  server the tables live for the whole run). Not used by any gate.
- (3) timing: not run (the script exits at the gate). GPU idle since 08:59:42 UTC.
- B4 prediction verdicts: switch unset 0 differ: confirmed; code mismatches 0: confirmed; own math <= 1%: falsified by 0.0001 in
  prefill (decode 0.79%, mixed 0.63% confirmed); vs exact about as v2: confirmed (5.8% / 14.7% vs v2 7.3% / 21.9%).

### 2026-12-22 ~09:15 UTC: User decision after B4: (1) c=24 decode check, then (2) B5 anyway
- (1) Prediction: per decode step at 40K, v2 in the 2D path (no segments; what vLLM uses for batches of > 16 sequences) is >= 3x
  slower than 3D with 16 segments at 24 x 40K, and 24 x 40K 3D costs ~1.5x 16 x 40K 3D. If so, the c=24 decode slowdown comes
  from the 16-sequence threshold, not the cache. scripts/lm5/k6v4/c24_decode_check.py.
- (2) GATE OVERRIDE (user): B4's own-math gate was missed by 0.01 points (prefill 1.01% vs 1%). The user overrode it because
  packing is exact and 1.01% is within the reference's rounding noise (the 5-bit v2 path scored 0.94-1.03% on the same kind of
  test). B5 runs with all its gates (decode at 92K >= 70 tok/s; accuracy fail = base <= 140 or recall <= 22).
- (1) result, 09:19 UTC (results/lm5_v2/c24_decode_check.log; installed v2 kernel, 5-bit bf16, tile 64 / 4 warps, ms per layer call):
  16 x 40K 3D (16 segments) 0.849; 24 x 40K 3D (16 segments) 1.216; 24 x 40K 2D (no segments, what vLLM uses above 16 sequences)
  2.367. Prediction: 2D >= 3x slower falsified (1.95x); 24 vs 16 sequences in 3D ~1.5x confirmed (1.43x). Over the 18
  full-attention layers the 2D switch adds ~27 ms per decode step vs c=16 (18 x (2.367 - 0.849)); the measured ITL p50 rose
  25.6 ms (27.4 -> 53.0). Estimate, not measured: with 3D allowed at 24 sequences, ITL p50 ~34 ms. Supports the hypothesis that
  the c=24 decode slowdown is vLLM's 16-sequence threshold for the segmented path (seq_threshold_3D), not the cache.
- (2) 09:20 UTC: B5 chain started (scripts/lm5/k6v4/chain_k6v4.sh) on the installed K6V4 build.

### 2026-12-22 ~09:30 UTC: PLAN (user, queued after B5): segmented (3D) decode above 16 sequences for the v2 / K6V4 paths
What sets it (vLLM 0.35.0 triton_attn.py, TritonAttentionMetadataBuilder.__init__): seq_threshold_3D = MIN_LAUNCH_GRID_SIZE_2D
  (128) // num_kv_heads (8) = 16, then snapped to the nearest CUDA-graph capture size (16). build() passes it in the attention
  metadata; the INT4 / v2 / K6V4 dispatch uses 3D only if num_seqs <= seq_threshold_3D (and max_query_len == 1). The softmax
  scratch is allocated once in __init__ for max_num_tokens_3d = min(seq_threshold_3D, max_num_seqs) x max_query_len_3d (1):
  softmax_segm_output [tokens, 64 q heads, 16 segments, 64] fp32 + segm_max / segm_expsum [tokens, 64, 16] fp32 =
  270,336 B per token (sequence). The 64-segment variant (max_seqs_64_segments) is SM 12.0 only (0 on H100).
Change (triton_attn.py only, on top of the K6V4 build; patches/triton_attn.py.k6v4_3d.diff): in __init__, after the stock
  threshold is set and before the scratch is allocated, if the backend's KV dtype is int4_per_token_head AND OMNI_KV_LM5 is set
  AND (OMNI_KV_LM5_V2=1 or OMNI_KV_K6V4=1): seq_threshold_3D = max(stock, OMNI_KV_LM5_3D_MAX_SEQS or 32, snapped to the nearest
  capture size), logged once. Switches unset: the stock value and buffers, bitwise unchanged code path.
Memory: 32 sequences -> 32 x 270,336 B = 8.65 MiB of scratch (vs 4.33 MiB at 16), allocated before the KV-cache profile, so
  KV capacity drops by ~8.65 MiB / 25,344 B per token (88 B x 8 heads x 36 layers) = ~350 tokens (764,217 -> ~763,900).
CUDA graphs: full decode graphs are captured per batch size; the 3D / 2D choice is Python-side at capture and the scratch
  pointers are fixed, so sizes 17-32 are simply captured on the 3D path with the larger (preallocated) buffers. Mixed / prefill
  batches (max_query_len > 1) stay 2D. Batches above 32 sequences stay 2D (c=24 never reaches them).
Verification (no model): at 24 x 40K, v2 5-bit and K6V4: 3D (16 segments) vs 2D output (max abs diff / max |out|) and timing;
  the builder change itself is only exercisable with a server: its log line and decode speed are checked in the c=24 run.
- Prediction, 3D fix (no model, 24 x 40K): 3D vs 2D output differs only by summation order (max abs diff / max |out| <= 1e-2,
  bf16 output rounding); 3D ~1.9x faster for 5-bit v2 (as the c=24 check: 2.367 -> 1.216 ms) and about the same for K6V4.
- Prediction, ONE c=24 run with the fix (codec chosen by the user's rule after B5): server log shows the threshold line
  (16 -> 32), KV ~763,900 tokens; prefix hit ~93%, peak KV ~93%; TTFT p90 0.8-1.2 s; ITL p50 32-38 ms / p90 45-55 ms (vs 53.0 /
  75.8 without the fix); requests meeting both 15-30%; goodput 0.15-0.35 req/s (vs 0.09 without the fix; FP8 c=24 0.46);
  requests 1,300-1,500. Queued: scripts/lm5/k6v4/after_b5.sh (waits for B5; ~1 min verify + ~25 min run).

### 2026-12-22 09:19-09:32 UTC: B5 on K6V4 (packed, box 3): probe and accuracy gates PASSED
- Every server: 36/36 "OMNI_KV_K6V4 tables loaded" and 36/36 "OMNI_KV_K6V4 read path first run" lines, 0 errors, KV 764,217 tokens.
- Probe (results/20261222-0919-vllm-kvladder-k6v4-probe3): TTFT (text) 2.19 / 5.86 / 15.81 s, decode 128.9 / 113.3 / 96.9 tok/s
  (5-bit v2: 129 / 114 / 97). Gate (>= 70 tok/s at 92K): passed. Prediction 85-100 tok/s: confirmed.
- Recall v2 (results/20261222-0921-...-k6v4-recall): 29/40 (anywhere 33/40; 4 at the length limit); by bucket 13/16, 11/14, 5/10;
  by depth 5/13, 6/9, 18/18.
- HumanEval+ (results/20261222-0927-...-k6v4-humaneval): base 146 / plus 138.
- Pass rule: PASS (146 >= 146, 29 >= 28): the first packed-storage configuration to pass. Predictions (recall 27-31, base
  143-150): confirmed. Same 88-B entry and capacity as the 5-bit format (5-bit v2 on this box: 143 / 134, 27/40).
- 09:32 UTC: c=16 Workload A on K6V4 started (last B5 step); then the queued 3D-threshold verification and c=24 run, which per the
  user's rule uses K6V4 (not a fail; 146 >= 143 and 29 >= 27).
- Recall prompt by prompt: K6V4 packed vs 5-bit v2 lost 4, gained 6; vs K6V4 simulated lost 6, gained 2 (simulated 33 -> packed 29: the ~3-4-prompt simulation optimism seen before).

### 2026-12-22 09:32-09:54 UTC: B5 c=16 on K6V4 (results/20261222-0932-vllm-k6v4-workloadA-c16/): aiperf exit 0, 2 error records of 1,577
36/36 K6V4 lines, 0 server errors, KV 764,217.
| c=16, box 3 | FP8 | 5-bit v2 | K6V4 |
|---|---|---|---|
| peak KV / prefix hit | 99.9% / 79.8% | 62.3% / 97.4% | 62.3% / 97.4% |
| TTFT p50 / p90 / p99 (s) | 0.19 / 1.87 / 5.28 | 0.34 / 0.66 / 1.91 | 0.35 / 0.56 / 1.18 |
| ITL p50 / p90 / p99 (ms) | 17.8 / 40.1 / 98.4 | 27.4 / 36.8 / 60.5 | 25.5 / 33.5 / 41.5 |
| requests / output tok/s | 1,657 / 538 | 1,492 / 482 | 1,577 / 508 |
| meeting both / goodput | 66.3% / 0.887 | 38.6% / 0.467 | 47.2% / 0.600 |
| prefill / decode per request (s) | 0.41 / 11.03 | 0.29 / 12.46 | 0.22 / 11.80 |
Prediction verdicts (B5 c=16: TTFT p90 0.6-0.8 s, ITL p50 26-30 / p90 35-40 ms, goodput 0.40-0.50): all falsified on the better
side (0.56 s; 25.5 / 33.5 ms; 0.600). K6V4 reaches 95% of FP8's requests, 94% of its output tokens/s and 68% of its goodput on
the same box, with lower tail latency on every percentile above the median and passing accuracy (146 / 29). Why K6V4 decodes
faster than 5-bit v2 is not measured (B4's timing section did not run); one candidate: V's 4-bit groups are single 32-bit words.
- 09:54 UTC: B5 complete. Queued step started: 3D-threshold build installed (sha256 OK), 24 x 40K verification, then c=24 on K6V4.
- 09:55 UTC: 3D-threshold verification at 24 x 40K (results/lm5_v2/c24_3d_verify.log): 3D vs 2D output max abs diff / max |2D|
  5.35e-3 (5-bit v2) / 5.38e-3 (K6V4): summation-order / bf16 output rounding; ms per call 2D -> 3D: 2.371 -> 1.209 (1.96x),
  2.433 -> 1.156 (2.10x). Prediction (<= 1e-2; ~1.9x): confirmed. Codec for c=24 per the user's rule: K6V4 (146 / 29).

### 2026-12-22 09:55-10:19 UTC: c=24 on K6V4 with the 3D-threshold fix (results/20261222-0954-vllm-k6v4-3d-workloadA-c24/)
- aiperf exit 0, 1 error record of 1,275; 0 server errors; server log "OMNI_KV_LM5 3D decode threshold: 16 -> 32 sequences";
  KV 764,217 tokens (the extra 4.3 MiB of scratch did not change the reported capacity). GPU 0 MiB after: idle since 10:19 UTC.
| c=24, box 3 | FP8 | 5-bit v2, no fix | K6V4 + 3D fix |
|---|---|---|---|
| peak KV / prefix hit | 99.99% / 32.6% | 93.2% / 92.8% | 99.8% / 79.8% |
| TTFT p50 / p90 / p99 (s) | 1.37 / 15.36 / 21.32 | 0.46 / 0.80 / 4.52 | 0.36 / 1.62 / 10.59 |
| ITL p50 / p90 / p99 (ms) | 22.5 / 66.4 / 96.3 | 53.0 / 75.8 / 125.4 | 31.7 / 79.9 / 247.1 |
| requests / output tok/s | 1,316 / 429 | 1,147 / 319 | 1,275 / 378 |
| meeting both / goodput | 45.1% / 0.463 | 10.3% / 0.086 | 25.2% / 0.237 |
| queue / prefill / decode per request (s) | 3.83 / 0.70 / 16.96 | 0.01 / 0.34 / 24.09 | 0.10 / 0.61 / 21.51 |
- Predictions: threshold line confirmed; KV ~763,900 falsified (764,217 unchanged); prefix hit ~93% falsified (79.8%); peak ~93%
  falsified (99.8%); TTFT p90 0.8-1.2 s falsified (1.62 s); ITL p50 32-38 ms narrowly falsified on the better side (31.7);
  ITL p90 45-55 ms falsified (79.9, worse); meeting both 15-30% confirmed (25.2%); goodput 0.15-0.35 confirmed (0.237);
  requests 1,300-1,500 narrowly falsified (1,275).
- Reading: the fix brings median decode back (ITL p50 53.0 -> 31.7 ms) and nearly triples goodput vs the unfixed 5-bit run,
  but at 24 sessions the codec is still about half of FP8 (goodput 0.237 vs 0.463). Its cache now fills too (99.8%, 80% hits)
  because sessions advance further than in the unfixed run; its ITL tail (p90 79.9, p99 247 ms) is the weak point (not
  diagnosed; mixed prefill + decode batches run on the 2D path). Not a like-for-like codec comparison with the unfixed run
  (5-bit vs K6V4 and fix vs no fix changed together, as the user's rule chose the codec).

### 2026-12-22 10:21 UTC: Wrap-up (Mac only; GPU idle since 10:19 UTC)
- README rewritten from the final numbers: K6V4 as the headline codec (packed, box 3: 146 / 29 PASS, 764,217 tokens); same-box
  FP8 comparison at 16 and 24 sessions; In Coral's terms table (K6V4 vs FP8, box 3); accuracy table with K6V4 packed row;
  probe table with K6V4; load scorecard for every load run with box and session columns; pass-rule verdicts; ship readiness
  (closer, not yet; FP8 today); what is left. Every number labelled with its box, measured or simulated.
- prompts/PROMPTS.md regenerated (scripts/make_prompts_md.py): 77 prompts through tonight.
