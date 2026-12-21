# Baseline: gpt-oss-120b on 1x H100, stock vLLM vs stock SGLang

Workload A: Open-SWE session replay, closed loop, no think time (configs/workload_a_README.md). Seeded session order
(configs/workload_a_order.tsv), identical on both engines. Per run: fresh server (empty prefix cache), warmup of
max(8, 2 x c) requests, 20-minute measurement window, 180 s grace. AIPerf 0.15.0 with --use-server-token-count and
--goodput "time_to_first_token:2000 inter_token_latency:25". Commands: each run folder (server_command.sh, bench_command.sh).

- vLLM 0.35.0: `vllm serve /workspace/models/gpt-oss-120b --max-model-len 131072` (default memory utilization 1.0).
- SGLang 1.0.1: `sglang serve --model-path ... --context-length 131072 --enable-metrics --mem-fraction-static 0.95
  --reasoning-parser gpt-oss --tool-call-parser gpt-oss`.

| Engine | Sessions (c) | Requests (errors) | Sessions completed | Goodput req/s (good/total) | TTFT p50 / p90 / p99 (ms) | ITL p50 / p90 / p99 (ms) | Output tok/s | Prefix-cache hit | Peak KV | Preemptions / retractions | p90 SLOs met |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | 1 | 205 (0) | 4 | 0.170 (204/205) | 161 / 1,419 / 1,587 | 4.7 / 5.4 / 5.6 | 178 | 96.6% | 24.2% | 0 | yes |
| vLLM | 8 | 756 (2) | 7 | 0.363 (443/756) | 261 / 9,017 / 16,103 | 12.4 / 38.2 / 73.4 | 246 | 44.1% | 99.4% | 7 | no |
| vLLM | 32 | 1,112 (0) | 6 | 0.085 (107/1,112) | 22,335 / 43,513 / 54,152 | 26.5 / 53.7 / 95.8 | 382 | 12.4% | 100.0% | 55 | no |
| SGLang | 1 | 217 (0) | 4 | 0.180 (216/217) | 160 / 277 / 407 | 4.5 / 5.1 / 5.3 | 183 | 97.1% | 58.0% | 0 | yes |
| SGLang | 8 | 512 (0) | 5 | 0.109 (133/512) | 11,187 / 26,163 / 42,882 | 10.4 / 25.0 / 45.8 | 183 | 18.2% | 100.0% | 0 | no |
| SGLang | 32 | 843 (1) | 3 | 0.018 (23/843) | 34,567 / 76,369 / 110,280 | 21.8 / 41.5 / 61.5 | 291 | 14.7% | 100.0% | 1 | no |

Peak KV is each engine's own gauge (vLLM: shared pool, 256,348 tokens; SGLang: full-attention pool, 136,703 tokens).
SGLang c=8 ITL p90 is 25.008 ms (just over 25). Errors (3 in total) are all "no parsed content" on 200 OK responses
(forced-length output cut inside a tool call), all under 0.3% per run.

Average concurrency inside the server (AIPerf server-metrics export):

| Run | running (avg / p50) | waiting (avg / p50) |
|---|---|---|
| vLLM c=8 | 6.8 / 7 | 0.9 / 1 |
| vLLM c=32 | 13.7 / 12 | 17.3 / 20 |
| SGLang c=8 | 2.9 / 3 | 4.2 / 5 |
| SGLang c=32 | 6.7 / 6 | 23.4 / 25 |

## What limits each engine as concurrency rises

- Both: **KV capacity** is the first limit. Average decode-time context is ~26-29K tokens per session, so vLLM's
  256K-token pool holds ~10 sessions and SGLang's 137K-token full pool ~5. At c=8 both pools hit ~100%, the prefix cache
  is evicted (hit rate 97% -> 44% vLLM, 18% SGLang), sessions re-prefill their whole history, and TTFT p90 jumps to 9-26 s.
- vLLM handles the overflow by **preempting** (7 at c=8, 55 at c=32) and keeps more requests running (6.8 at c=8,
  13.7 at c=32), so throughput still grows (178 -> 246 -> 382 tok/s), but the re-prefill chunks share batches with
  decode, so ITL p90 also breaks (38 ms at c=8, 54 ms at c=32).
- SGLang handles it by **admission queueing** (0 preemptions at c=8, 1 retraction at c=32): only ~3 (c=8) / ~7 (c=32)
  requests run, the rest wait (TTFT p50 11 s / 35 s). Output throughput is flat at c=8 (183 tok/s, same as c=1).
- Decode speed is not the first limit: ITL p50 at c=1 is 4.5-4.7 ms on both. Prefill speed differs at c=1 (below).

## Same requests at c=1 (results/_setup/ttft_same_requests_c1.txt)

Both engines replayed the same sessions (positions 2-6); 205 requests matched by (session, turn).
- First turns (n=5, cold apart from a shared system/tools prefix): median TTFT vLLM 117 ms vs SGLang 144 ms;
  aggregate 4,540 vs 13,918 tok/s (n is tiny; one 1.35 s vLLM outlier dominates).
- Later turns (n=200, new tokens only): median TTFT 162 vs 157 ms, p90 1,421 vs 278 ms; aggregate 2,192 vs 5,626 tok/s.
- vLLM TTFT is not proportional to new tokens: same as SGLang up to ~1,000 new tokens (130 vs 118 ms; 154 vs 159 ms),
  then ~1.4 s whether 2,000 or 5,500 tokens. Of 58 turns with >= 1,000 new tokens, 36 have this ~1.2 s extra delay
  (median excess over SGLang 1,183 ms); the other 22 prefill at 6,317 tok/s vs SGLang's 7,195 on the same turns.
  The stall persists the whole run (not first-shape JIT: vLLM's JIT warnings all occur in the first second). Cause not
  yet identified. So vLLM's prefill on new tokens is ~12% slower per token when it doesn't stall; the TTFT gap is the
  intermittent fixed stall.

## SGLang sliding-window pool (report only, nothing changed)

- Flag: `--swa-full-tokens-ratio` ("ratio of SWA layer KV tokens / full layer KV tokens ... between 0 and 1").
  `--help` shows no default; the server_args log shows 0.8 in effect (109,362 / 136,703 = 0.8).
- Both pools cost the same per token (18 full + 18 sliding-window layers, same KV shape), so the 8.45 GB holds 246,065
  token slots in total. Used peaks: 9.3% of the SWA pool at c=8 (10,209 tokens), 12.8% at c=32 (14,016 tokens).
- If the SWA pool were sized to those peaks: 235,856 (c=8 peak) / 232,049 (c=32 peak) full-attention tokens, +70-73%
  over 136,703 (ratio ~0.04-0.06). With headroom, e.g. ratio 0.1: 223,695 tokens (+64%). The SWA pool must still hold one
  window per running request, in-flight prefill chunks and radix-cached tails, so the bare peak has no safety margin.
