# A KV-cache codec for gpt-oss-120b on one H100: 1.5× FP8's cache on real packed storage, passing accuracy, 95% of FP8's throughput and lower tail latency at 16 sessions, but 68% of its goodput

| | Result (measured, box 3, unless marked) |
|---|---|
| **My codec** (K 6-bit + V 4-bit, packed) | Hadamard rotation + per-layer Lloyd-Max codebooks + per-vector scale, 88 bytes per token per KV head: **764,217 tokens = 2.98× BF16, 1.49× FP8**; HumanEval+ 146, recall 29/40: **passes** the bar (stock BF16 150, 32/40; FP8 149, 32/40; both box 2) |
| **Against FP8 on the same GPU, 16 agent sessions** | 95% of FP8's requests and 94% of its output tokens/s; TTFT p90 **0.56 vs 1.87 s**, ITL p90 **33.5 vs 40.1 ms**, p99 41.5 vs 98.4 ms; but median ITL 25.5 vs 17.8 ms, so **47% vs 66%** of requests meet both targets: goodput **0.60 vs 0.89 req/s** |
| **24 sessions** | FP8's cache thrashes (33% prefix hits, TTFT p90 15.4 s). The codec, with decode kept on vLLM's segmented path: TTFT p90 1.6 s, median ITL 31.7 ms, goodput **0.24 vs 0.46 req/s** |
| **Why it matters:** the cache bottleneck | Stock vLLM runs out of KV cache at 8 concurrent coding-agent sessions: TTFT p90 9.0–9.7 s (boxes 1–2) |
| **What failed** | vLLM 4-bit KV (fails accuracy) · TurboQuant (can't run gpt-oss) · my codec as first written (recall 1/40, simulated) · 5-bit codes on packed storage (partial: 143–144, 27–28/40) · keeping sliding-window layers in BF16 (−40% capacity) · moving the rotations into the kernel (output 2.5–8% off its own reference) |

**Setup:** gpt-oss-120b · vLLM 0.35.0 · 1× H100 80 GB · replay of real coding-agent sessions
([Open-SWE traces](configs/workload_a_README.md)) · targets: TTFT p90 ≤ 2 s, ITL p90 ≤ 25 ms.

Dec 20: dry run to build and debug the harness and take first baselines on both engines. Dec 21: rebuilt on a fresh H100
from pinned versions, reproduced the vLLM baseline, and did the optimization work. Dec 21 evening PT (Dec 22 UTC in the logs):
packed-storage kernel (box 2), then a faster read path, the K6+V4 format and the same-box FP8 comparison on a third H100
(box 3; the same kernel ran 18% faster there, so only same-box rows are compared directly).

---

## 1. My KV codec

### In Coral's terms (one H100, box 3, 20-minute runs, measured)

| | FP8 KV (one flag) | My codec (K6V4) |
|---|---|---|
| Cache room at 16 sessions (peak use) | none (99.9%) | 38% free (62%) |
| Turns served from the prefix cache, 16 / 24 sessions | 80% / 33% | 97% / 80% |
| First token, 90th percentile, 16 / 24 sessions | 1.87 s ✅ / 15.4 s ❌ | **0.56 s** ✅ / **1.62 s** ✅ |
| Time per output token, median / 90th pct, 16 sessions | **17.8** / 40.1 ms | 25.5 / **33.5** ms |
| Requests meeting both latency targets, 16 / 24 sessions | **66% / 45%** | 47% / 25% |
| Requests completed in 20 minutes, 16 / 24 sessions | **1,657 / 1,316** | 1,577 / 1,275 |
| Accuracy (HumanEval+ base, recall) | 149, 32/40 (box 2) | 146, 29/40 |

### Accuracy and capacity

| KV format | Box | Bits / value | Capacity | HumanEval+ base | Recall | Verdict |
|---|---|---|---|---|---|---|
| BF16 (stock) | 2 | 16 | 1× (256,348 tokens) | 150 | 32/40 | ✅ |
| FP8 | 2 | 8 | 2× (512,697 tokens) | 149 | 32/40 | ✅ |
| **My codec, K 6-bit + V 4-bit, packed** (measured) | 3 | **5.5** | **2.98× (764,217 tokens)** | **146** | **29/40** | ✅ pass |
| My codec, 5-bit, packed, v2 read path (measured) | 3 | 5.5 | 2.98× (764,217 tokens) | 143 | 27/40 | ⚠️ partial |
| My codec, 5-bit, packed, first read path (measured) | 2 | 5.5 | 2.99× (766,887 tokens) | 144 | 28/40 | ⚠️ partial |
| My codec, K 6-bit + V 4-bit, simulated | 3 | 5.25 | 3.0× (computed) | 150 | 33/40 | ✅ |
| My codec, 5-bit, simulated (run G and its repeat) | 2 | 5.25 | 3.0× (computed) | 147, 145 | 31/40, 31/40 | ✅ / ⚠️ |
| … simulated, 5-bit without the scale | 2 | 5.0 | 3.2× (computed) | 146 | 33/40 | ✅ |
| … simulated, 6-bit with the scale | 2 | 6.25 | 2.6× (computed) | 151 | 33/40 | ✅ |
| My codec, as first written (simulated) | 2 | 5.5 | 2.9× (computed) | – | 1/40 | ❌ |
| My codec + sliding-window layers kept in BF16 (measured) | 2 | – | 1.78× (456,222 tokens) | – | – | ❌ tried, failed |
| vLLM `int4_per_token_head` (measured) | 2 | 4.5 | 3.64× | 132 | 13/40 | ❌ |
| vLLM int4 + 4 BF16 layers (measured) | 2 | 5.8 | 0.88× | 141 | 28/40 | ⚠️ partial |
| vLLM TurboQuant | 2 | – | – | – | – | ❌ no gpt-oss support |

Pass = HumanEval+ base ≥ 146 and recall ≥ 28/40; fail = base ≤ 140 or recall ≤ 22. "Measured" rows are real runs;
"simulated" rows quantize and dequantize each vector before a BF16 cache, so their accuracy is real but capacity is computed.
Simulation ran 3–4 recall prompts optimistic against packed storage (5-bit: 31 vs 28 / 27; K6+V4: 33 vs 29). FP8 and BF16
accuracy were not re-run on box 3. K6V4 passes at the line (146 = bar, 29 vs 28): one run each.

**The codec:** vLLM's Hadamard rotation, each vector divided by its RMS (fp32), each value mapped to a Lloyd-Max level fitted
per layer, per key/value, per head: 64 levels for keys, 16 for values (the 5-bit version used 32 for both). Same 88 bytes per
token and KV head either way (K 48 + 4, V 32 + 4; BF16: 256), same capacity.

**Packed storage and read path** (switches `OMNI_KV_LM5_V2=1` / `OMNI_KV_K6V4=1` in an extended `int4_per_token_head` path;
unset = stock, bitwise): codes loaded as aligned 32-bit words and unpacked in registers, bf16 level tables, bf16 dot products,
decode with the 16 softmax segments vLLM provides on H100 and that segmented path kept up to 32 sequences (vLLM's default
stops at 16). Unit tests: packed codes equal a PyTorch reference exactly on GPU and CPU; outputs within 0.6–1.0% of their
own reference (K6V4 prefill 1.01% missed the 1% gate by 0.01 points; run on the user's override). → [patches](patches/) ·
[kernel log](LOG.md)

**Speed, single request, cold, 3 prompts (26K / 52K / 92K tokens), measured:**

| | Box | Time to first token (s) | Decode (tok/s) |
|---|---|---|---|
| BF16, FlashAttention (stock) | 2 | 0.91 / 2.27 / 5.29 | 207 / 192 / 177 |
| vLLM int4 (Triton) | 2 | 3.37 / 12.49 / 38.50 | 128 / 104 / 81 |
| My codec, 5-bit, first version | 2 | 16.04 / 61.04 / 185.37 | 89 / 61 / 43 |
| My codec, 5-bit, prefill tile fix | 2 | 10.45\* / 12.41 / 37.72 | 89 / 62 / 43 |
| My codec, 5-bit, v2 read path | 3 | 4.54\* / 8.63 / 16.39 | 129 / 114 / 97 |
| **My codec, K6V4** | 3 | **2.16 / 5.84 / 15.78** | **129 / 113 / 97** |

\*Includes a one-time kernel compile. Rows from different boxes are not directly comparable.

### Load-test scorecard (20 minutes per run, measured)

| Run | Box | Sessions | KV tokens / peak | Prefix hits | TTFT p90 | ITL p50 / p90 | Meet both | Requests | Goodput |
|---|---|---|---|---|---|---|---|---|---|
| FP8 | 2 | 16 | 513K / 99% | 74% | 2.65 s | 16.7 / 46.5 ms | 63% | 1,511 | 0.79 req/s |
| FP8 + CPU offload (56 GiB) | 2 | 16 | 513K + host / 98% | 79% | 2.41 s | 17.2 / 42.0 ms | 72% | 1,716 | 0.99 req/s |
| My codec, 5-bit, first read path | 2 | 16 | 767K / 57% | 97% | 1.19 s | 46.0 / 73.7 ms | 13% | 888 | 0.09 req/s |
| **FP8** | **3** | 16 | 513K / 99.9% | 80% | 1.87 s | 17.8 / 40.1 ms | 66% | 1,657 | 0.89 req/s |
| My codec, 5-bit, v2 read path | 3 | 16 | 764K / 62% | 97% | 0.66 s | 27.4 / 36.8 ms | 39% | 1,492 | 0.47 req/s |
| **My codec, K6V4** | **3** | 16 | 764K / 62% | 97% | 0.56 s | 25.5 / 33.5 ms | 47% | 1,577 | 0.60 req/s |
| **FP8** | **3** | 24 | 513K / 99.99% | 33% | 15.36 s | 22.5 / 66.4 ms | 45% | 1,316 | 0.46 req/s |
| My codec, 5-bit, v2 (decode on vLLM's default path) | 3 | 24 | 764K / 93% | 93% | 0.80 s | 53.0 / 75.8 ms | 10% | 1,147 | 0.09 req/s |
| **My codec, K6V4, segmented decode up to 32** | **3** | 24 | 764K / 99.8% | 80% | 1.62 s | 31.7 / 79.9 ms | 25% | 1,275 | 0.24 req/s |

Decode is 79–99% of request time in every run. Runs that complete fewer requests advance their sessions less, so peak KV and
hit rate are not at matched progress. FP8 at 24 sessions lost 18% of request time to queueing; the codec runs did not queue.

**Ship readiness: closer, not yet.** On the same GPU the K6V4 codec passes accuracy, holds 1.5× FP8's context and beats FP8 on
first-token and tail per-token latency, but FP8 still meets the latency targets for more requests (66% vs 47% at 16 sessions,
45% vs 25% at 24) because the codec's median decode step is slower. FP8 is what I'd run today; the codec is the better choice
only where first-token latency under cache pressure matters more than per-token speed.

**What is left:**
- A faster decode kernel: the median ITL gap (25.5 vs 17.8 ms at 16 sessions) is the whole goodput gap; per layer the codec's
  decode read (5-bit v2 kernel) is ~3.6× FlashAttention's (0.34 vs 0.095 ms at 64K, box 3); the K6V4 kernel timing (B4 part 3)
  did not run, so its per-layer cost is not measured.
- The ITL tail at 24 sessions (p90 79.9, p99 247 ms): not diagnosed; mixed prefill + decode batches still use the 2D path.
- Skipping value reads for tiles with negligible attention: sized offline (16–53% of tiles below 1e-4 on full layers) on
  randomly sampled keys only: unverified on real contexts.
- Unpack-once prefill through FlashAttention: planned in [LOG.md](LOG.md), not built.

→ [Codec study, with per-layer errors](results/omni_report.md)

## 2. The bar: FP8 KV cache

| 8 sessions (measured, box 2) | Stock (BF16 KV) | **FP8 KV** |
|---|---|---|
| KV capacity | 256K tokens | **513K tokens** |
| TTFT p90 | 9.3–9.7 s | **0.45 s** |
| ITL p90 | 36–38 ms | **14.8 ms** |
| Requests meeting both targets | 45–60% | **89%** |
| Goodput | 0.27–0.39 req/s | **1.18 req/s** |
| HumanEval+ (base / plus, of 164) | 150 / 140 | 149 / 137 |
| Long-context recall (40 prompts, 20–120K tokens) | 32 / 40 | 32 / 40 |

One flag (`--kv-cache-dtype fp8`). Box 2. At 16 sessions the cache fills again (peak 99–100%; TTFT p90 2.65 s on box 2, 1.87 s on box 3).
→ [All runs and the KV ladder](results/submission_snapshot.md)

## 3. Baseline and bottleneck: stock vLLM

| Concurrent sessions (measured; box 1, c=8 also box 2) | TTFT p90 | ITL p90 | Goodput (req/s) | Targets met |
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
| [prompts/PROMPTS.md](prompts/PROMPTS.md) | Every prompt used to direct the coding agent, verbatim with timestamps (77, Dec 20–22) |

*Caveats: single GPU; most configs measured once (stock repeats varied ±20% in goodput, ±5% in tail latency);
accuracy claims use HumanEval+ and the recall test.*
