# A KV-cache codec for gpt-oss-120b on one H100: 3× the cache on real packed storage at a measured accuracy cost; decode not yet fast enough

| | Result |
|---|---|
| **My codec**, measured on packed storage | Hadamard rotation + per-layer 5-bit Lloyd-Max + per-vector scale: **766,887 tokens = 2.99× the BF16 KV cache**; HumanEval+ 144, recall 28/40: partial by the pass rule (stock 150, 32/40; vLLM's 4-bit: 132, 13/40 at 3.64×) |
| **Its speed**, measured | 16 agent sessions: TTFT p90 **1.19 s** (meets 2 s; FP8 2.65 s), but ITL p90 **74 ms** (target 25 ms; FP8 46.5 ms): decode is the bottleneck |
| **The bar to beat:** FP8, measured | 2× the KV cache: TTFT p90 ~9.5 s → 0.45 s at 8 agent sessions, accuracy unchanged |
| **Why it matters:** the cache bottleneck | Stock vLLM runs out of KV cache at 8 concurrent coding-agent sessions: TTFT p90 ≈ 9.5 s |
| **What failed** | vLLM 4-bit KV (fails accuracy) · TurboQuant (can't run gpt-oss) · my codec as first written (recall 1/40) · keeping the sliding-window layers in BF16 (−40% capacity, no speed-up) |

**Setup:** gpt-oss-120b · vLLM 0.35.0 · 1× H100 80 GB · replay of real coding-agent sessions
([Open-SWE traces](configs/workload_a_README.md)) · targets: TTFT p90 ≤ 2 s, ITL p90 ≤ 25 ms.

Dec 20: dry run to build and debug the harness and take first baselines on both engines. Dec 21: rebuilt on a fresh H100
from pinned versions, reproduced the vLLM baseline, and did the optimization work. Dec 21 evening PT (Dec 22 UTC in the logs): packed-storage kernel.

---

## 1. My KV codec

| KV format | Bits / value | Capacity | HumanEval+ base | Recall | |
|---|---|---|---|---|---|
| BF16 (stock) | 16 | 1× (256,348 tokens) | 150 | 32/40 | ✅ |
| FP8 | 8 | 2× (513K tokens) | 149 | 32/40 | ✅ |
| **My codec on packed storage** (measured) | **5.5** | **2.99× (766,887 tokens)** | **144** | **28/40** | ⚠️ partial (HumanEval+ 144 < 146; recall at the bar) |
| My codec, simulated (run G and its repeat) | 5.25 | 3.0× (computed) | 147, 145 | 31/40, 31/40 | ✅ / ⚠️ |
| … simulated, 5-bit without the scale | 5.0 | 3.2× (computed) | 146 | 33/40 | ✅ |
| … simulated, 6-bit with the scale | 6.25 | 2.6× (computed) | 151 | 33/40 | ✅ |
| My codec, as first written (simulated) | 5.5 | 2.9× (computed) | – | 1/40 | ❌ |
| My codec + sliding-window layers kept in BF16 (measured) | – | 1.78× (456,222 tokens) | – | – | ❌ tried, failed |
| vLLM `int4_per_token_head` (measured) | 4.5 | 3.6× | 132 | 13/40 | ❌ |
| vLLM int4 + 4 BF16 layers (measured) | 5.8 | 0.88× | 141 | 28/40 | ⚠️ partial |
| vLLM TurboQuant | – | – | – | – | ❌ no gpt-oss support |

Pass = HumanEval+ base ≥ 146 and recall ≥ 28/40. "Measured" rows are real runs; "simulated" rows quantize and dequantize
each vector before a BF16 cache, so their accuracy is real but capacity is computed from bits per value.

**The codec:** a Hadamard rotation (vLLM's own, kept for the packed version), then each vector divided by its RMS, then
each value mapped to one of 32 Lloyd-Max levels fitted per layer, per key/value, per head. Three changes from the original
made it pass: per-layer codebooks, 5 bits instead of 4 (the 1-bit QJL residual dropped: at head size 64 it costs 1.5 bits
per value), and the per-vector scale. Recall along the way: 1/40 → 20/40 → 31/40 (simulated).

**Packed storage (measured):** built by extending vLLM's `int4_per_token_head` path; no new attention kernel. Per token and
KV head: 64 five-bit codes in 40 bytes plus the fp32 scale in the existing scale slot = 88 bytes per K+V (int4: 72; BF16: 256),
5.5 bits per value. Same format on all 36 layers. The server log confirms the path for every layer (codebooks loaded,
88 bytes per entry). Unit test: packed codes and scales equal a PyTorch reference exactly; the stock int4 path is
bitwise unchanged. Accuracy vs the simulation: HumanEval+ 144 vs 147 / 145; recall 28 vs 31, net by bucket −1 in
20–32K (13/16 vs 14/16), 0 in 32–64K (11/14), −2 in 64–120K (4/10 vs 6/10). → [patches](patches/) · [kernel log](LOG.md)

**Speed (measured).** Single request, cold, on 3 prompts (26K / 52K / 92K tokens):

| | Time to first token (s) | Decode (tok/s) |
|---|---|---|
| BF16, FlashAttention (stock) | 0.91 / 2.27 / 5.29 | 207 / 192 / 177 |
| BF16, vLLM Triton kernel | 2.15 / 7.63 / 24.46 | 167 / 129 / 96 |
| vLLM int4 (Triton) | 3.37 / 12.49 / 38.50 | 128 / 104 / 81 |
| My codec, first version | 16.04 / 61.04 / 185.37 | 89 / 61 / 43 |
| **My codec, prefill tile fix** | **10.45\* / 12.41 / 37.72** | **89 / 62 / 43** |

\*Includes the one-time compile of the new tile (first request on a fresh server).

Where the time went (micro-benchmark, one layer, 64K context): the prefill kernel re-decoded the whole cache for every 2
query tokens (970 ms per 8K-token chunk vs 189 ms for int4 and 16.7 ms for FlashAttention). A 16-token query tile cut
it to 163 ms with identical codes. Decode reads 1.09 ms per layer vs 0.89 ms for int4 and 0.10 ms for FlashAttention.

**Under load (measured, 16 sessions, 20 minutes):**

| 16 sessions | FP8 | FP8 + CPU offload | **My codec, packed** |
|---|---|---|---|
| KV capacity / peak use | 513K / 99% | 513K + host / 98% | **767K / 57%** |
| Prefix-cache hit rate (GPU) | 74% | 79% | **97%** |
| TTFT p90 | 2.65 s | 2.41 s | **1.19 s** ✅ |
| ITL p90 | 46.5 ms | 42.0 ms | **73.7 ms** ❌ |
| Requests meeting both targets | 63% | 72% | 13% |
| Goodput | 0.79 req/s | 0.99 req/s | 0.09 req/s |

The codec run completed 888 requests against FP8's 1,511 in the same 20 minutes, so its sessions advanced less: peak KV
and hit rate are not at matched progress. Decode is 98% of its request time.

**Ship readiness: not yet.** Memory and accuracy hold on real storage; decode speed needs a native kernel. FP8 is what I'd
run in the meantime.

**What is left:** a native decode kernel (decode is 11× slower than FlashAttention per layer, and that sets ITL), then
unpack-once prefill (decode the referenced cache blocks once per layer into BF16 and run FlashAttention; planned in
[LOG.md](LOG.md), not built).

→ [Codec study, with per-layer errors](results/omni_report.md)

## 2. The bar: FP8 KV cache

| 8 sessions | Stock (BF16 KV) | **FP8 KV** |
|---|---|---|
| KV capacity | 256K tokens | **513K tokens** |
| TTFT p90 | 9.3–9.7 s | **0.45 s** |
| ITL p90 | 36–38 ms | **14.8 ms** |
| Requests meeting both targets | 45–60% | **89%** |
| Goodput | 0.27–0.39 req/s | **1.18 req/s** |
| HumanEval+ (base / plus, of 164) | 150 / 140 | 149 / 137 |
| Long-context recall (40 prompts, 20–120K tokens) | 32 / 40 | 32 / 40 |

One flag (`--kv-cache-dtype fp8`). At 16 sessions the cache fills again (TTFT p90 2.6 s).
→ [All runs and the KV ladder](results/submission_snapshot.md)

## 3. Baseline and bottleneck: stock vLLM

| Concurrent sessions | TTFT p90 | ITL p90 | Goodput (req/s) | Targets met |
|---|---|---|---|---|
| 1 | 1.4 s | 5.4 ms | 0.17 | ✅ |
| 8 | 9.0–9.7 s | 36–38 ms | 0.27–0.39 | ❌ |
| 32 | 43.5 s | 53.7 ms | 0.09 | ❌ |

At 8 sessions the 256K-token KV cache is full: the prefix cache gets evicted (hit rate 97% → 44%) and every turn
re-reads its whole history. Stock SGLang hits the same wall earlier (smaller cache).
→ [Engine baselines, vLLM vs SGLang](results/baseline.md)

---

## Details

| File | What's in it |
|---|---|
| [LOG.md](LOG.md) | Every run in order: hypothesis, change, result, verdict, including failures |
| [results/](results/) | Raw results for every run (commands, server logs, per-request data) |
| [configs/](configs/) | Workload definition and session order |
| [scripts/](scripts/) · [patches/](patches/) | Benchmark runners; the vLLM patches (codec simulation, packed-storage kernel: originals, checksums, diffs) |
| [prompts/PROMPTS.md](prompts/PROMPTS.md) | The prompts used to direct the coding agent: Dec 21 session |

*Caveats: single GPU; most configs measured once (stock repeats varied ±20% in goodput, ±5% in tail latency);
accuracy claims use HumanEval+ and the recall test.*
