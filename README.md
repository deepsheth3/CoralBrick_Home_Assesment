# A KV-cache codec for gpt-oss-120b on one H100: 3× the cache on real packed storage; against FP8 on the same GPU it has lower tail latency but half the goodput and a measured accuracy cost

| | Result (measured unless marked) |
|---|---|
| **My codec**, packed storage | Hadamard rotation + per-layer 5-bit Lloyd-Max + per-vector scale: **2.98–2.99× the BF16 KV cache** (764,217 tokens box 3; 766,887 box 2); HumanEval+ 143 / 144, recall 27 / 28 of 40 (box 3 / box 2): **partial** by the pass rule (stock 150, 32/40; vLLM's 4-bit: 132, 13/40 at 3.64×; box 2) |
| **Against FP8, same GPU (box 3), 16 agent sessions** | TTFT p90 **0.66 s vs 1.87 s**, ITL p90 **36.8 vs 40.1 ms**, but median ITL 27.4 vs 17.8 ms: **38.6% vs 66.3%** of requests meet both targets, goodput **0.47 vs 0.89 req/s**. Both miss ITL p90 ≤ 25 ms |
| **Why it matters:** the cache bottleneck | Stock vLLM runs out of KV cache at 8 concurrent coding-agent sessions: TTFT p90 9.0–9.7 s (boxes 1–2). FP8 doubles the cache; at 16 sessions FP8's cache is full again (99.9%), the codec's is 62% full (box 3) |
| **What failed** | vLLM 4-bit KV (fails accuracy) · TurboQuant (can't run gpt-oss) · my codec as first written (recall 1/40, simulated) · keeping the sliding-window layers in BF16 (−40% capacity) · moving the rotations into the kernel (output 2.5–8% off its own reference, box 3) |

**Setup:** gpt-oss-120b · vLLM 0.35.0 · 1× H100 80 GB · replay of real coding-agent sessions
([Open-SWE traces](configs/workload_a_README.md)) · targets: TTFT p90 ≤ 2 s, ITL p90 ≤ 25 ms.

Dec 20: dry run to build and debug the harness and take first baselines on both engines. Dec 21: rebuilt on a fresh H100
from pinned versions, reproduced the vLLM baseline, and did the optimization work. Dec 21 evening PT (Dec 22 UTC in the logs):
packed-storage kernel (box 2), then a faster read path and the same-box FP8 comparison on a third H100 (box 3; boxes differ:
the same kernel ran 18% faster on box 3, so only same-box rows are compared directly).

---

## 1. My KV codec

### In Coral's terms (16 concurrent coding-agent sessions, one H100, both on box 3, 20 minutes, measured)

| | FP8 KV (one flag) | My codec (v2 read path) |
|---|---|---|
| Room left in the KV cache at peak | none (99.9% used) | 38% free |
| Turns served from the prefix cache | 80% | 97% |
| First token, 90th percentile | 1.87 s ✅ | **0.66 s** ✅ |
| Time per output token, median / 90th percentile | **17.8** / 40.1 ms | 27.4 / **36.8** ms |
| Requests meeting both latency targets | **66%** | 39% |
| Requests completed in 20 minutes | **1,657** | 1,492 |
| Accuracy (HumanEval+ base, recall) | 149, 32/40 (box 2; not re-run on box 3) | 143, 27/40 (box 3) |

### Accuracy and capacity

| KV format | Box | Bits / value | Capacity | HumanEval+ base | Recall | Verdict |
|---|---|---|---|---|---|---|
| BF16 (stock) | 2 | 16 | 1× (256,348 tokens) | 150 | 32/40 | ✅ |
| FP8 | 2 | 8 | 2× (512,697 tokens) | 149 | 32/40 | ✅ |
| **My codec, packed, v2 read path** (measured, box 3) | 3 | **5.5** | **2.98× (764,217 tokens)** | **143** | **27/40** | ⚠️ partial (143 < 146; 27 < 28) |
| My codec, packed, first read path (measured, box 2) | 2 | 5.5 | 2.99× (766,887 tokens) | 144 | 28/40 | ⚠️ partial (144 < 146) |
| My codec, simulated (run G and its repeat) | 2 | 5.25 | 3.0× (computed) | 147, 145 | 31/40, 31/40 | ✅ / ⚠️ |
| … simulated, 5-bit without the scale | 2 | 5.0 | 3.2× (computed) | 146 | 33/40 | ✅ |
| … simulated, 6-bit with the scale | 2 | 6.25 | 2.6× (computed) | 151 | 33/40 | ✅ |
| … simulated, keys 6-bit + values 4-bit with the scale (same 88 bytes packed as 5-bit) | 3 | 5.25 | 3.0× (computed) | 150 | 33/40 | ✅ (simulation ran ~3 recall prompts optimistic) |
| My codec, as first written (simulated) | 2 | 5.5 | 2.9× (computed) | – | 1/40 | ❌ |
| My codec + sliding-window layers kept in BF16 (measured) | 2 | – | 1.78× (456,222 tokens) | – | – | ❌ tried, failed |
| vLLM `int4_per_token_head` (measured) | 2 | 4.5 | 3.64× | 132 | 13/40 | ❌ |
| vLLM int4 + 4 BF16 layers (measured) | 2 | 5.8 | 0.88× | 141 | 28/40 | ⚠️ partial |
| vLLM TurboQuant | 2 | – | – | – | – | ❌ no gpt-oss support |

Pass = HumanEval+ base ≥ 146 and recall ≥ 28/40; fail = base ≤ 140 or recall ≤ 22. "Measured" rows are real runs;
"simulated" rows quantize and dequantize each vector before a BF16 cache, so their accuracy is real but capacity is computed.
BF16 accuracy: HumanEval+ 150 / 148 on two box-2 runs, recall 32/40 (box 2).
The simulation ran about 3 recall prompts optimistic against packed storage (31 vs 28 / 27). The two packed read paths agree
on recall only in total: v2 lost 8 and gained 7 prompts against the first path.

**The codec:** a Hadamard rotation (vLLM's own), then each vector divided by its RMS, then each value mapped to one of 32
Lloyd-Max levels fitted per layer, per key/value, per head. Three changes from the original made it pass in simulation:
per-layer codebooks, 5 bits instead of 4 (the 1-bit QJL residual dropped: at head size 64 it costs 1.5 bits per value), and
the per-vector scale. Recall along the way: 1/40 → 20/40 → 31/40 (simulated).

**Packed storage:** built by extending vLLM's `int4_per_token_head` path. Per token and KV head: 64 five-bit codes in 40
bytes plus the fp32 scale = 88 bytes per K+V (int4: 72; BF16: 256), 5.5 bits per value, same format on all 36 layers. The
server log shows the path on every layer. Unit tests: packed codes equal a PyTorch reference exactly; the stock int4 path is
bitwise unchanged. → [patches](patches/) · [kernel log](LOG.md)

**v2 read path** (switch `OMNI_KV_LM5_V2=1`; unset = the first path, bitwise; measured on box 3): each token's 40 code bytes loaded as ten
aligned 32-bit words and unpacked in registers (the first path gathered single bytes), levels stored in bf16, bf16 dot
products, decode tile 64 with the 16 segments vLLM provides on H100. Per layer at 16 sessions × 40K context the decode read
goes from 2.42 to 1.06 ms (2.29×); the output is within 0.9% of its own reference, 3% (decode) / 11% (prefill) from the first
path's on the max-error metric. Keeping fp32 levels stayed within 0.5% of the first path but was only 1.13× faster at this shape.

**Speed, single request, cold, 3 prompts (26K / 52K / 92K tokens):**

| | Box | Time to first token (s) | Decode (tok/s) |
|---|---|---|---|
| BF16, FlashAttention (stock) | 2 | 0.91 / 2.27 / 5.29 | 207 / 192 / 177 |
| vLLM int4 (Triton) | 2 | 3.37 / 12.49 / 38.50 | 128 / 104 / 81 |
| My codec, first version | 2 | 16.04 / 61.04 / 185.37 | 89 / 61 / 43 |
| My codec, prefill tile fix | 2 | 10.45\* / 12.41 / 37.72 | 89 / 62 / 43 |
| **My codec, v2 read path** | 3 | **4.54 / 8.63 / 16.39** | **129 / 114 / 97** |

\*Includes the one-time compile of the new tile. Rows from different boxes are not directly comparable.

### Load-test scorecard (16 sessions, 20 minutes, measured)

| Run | Box | KV tokens / peak | Prefix hits | TTFT p90 | ITL p50 / p90 | Meet both | Requests | Goodput |
|---|---|---|---|---|---|---|---|---|
| FP8 | 2 | 513K / 99% | 74% | 2.65 s | 16.7 / 46.5 ms | 63% | 1,511 | 0.79 req/s |
| FP8 + CPU offload (56 GiB) | 2 | 513K + host / 98% | 79% | 2.41 s | 17.2 / 42.0 ms | 72% | 1,716 | 0.99 req/s |
| My codec, first read path | 2 | 767K / 57% | 97% | 1.19 s | 46.0 / 73.7 ms | 13% | 888 | 0.09 req/s |
| **FP8** | **3** | 513K / 99.9% | 80% | 1.87 s | 17.8 / 40.1 ms | 66% | 1,657 | 0.89 req/s |
| **My codec, v2 read path** | **3** | 764K / 62% | 97% | 0.66 s | 27.4 / 36.8 ms | 39% | 1,492 | 0.47 req/s |

Decode is 96–98% of request time in every run. Runs that complete fewer requests also advance their sessions less, so peak
KV and hit rate are not at matched progress.

**Ship readiness: not yet.** On the same GPU, FP8 completes 11% more requests and has 1.9× the goodput at stock accuracy;
the codec wins tail latency (TTFT p90 2.8× lower) and keeps a third of its cache free, but its median decode is slower and its
accuracy is partial. FP8 is what I'd run today.

**What is left:**
- A native decode kernel: v2's attention kernel alone takes 0.84 ms per layer at 16 × 40K, and the separate rotation / cast
  launches add ~0.23 ms per call outside CUDA graphs (moving them into the kernel failed accuracy).
- Skipping value reads for tiles with negligible attention: sized offline (16–53% of tiles below 1e-4 on full layers at
  ~0.1% mean output error), but on randomly sampled keys, not real contexts: unverified.
- K 6-bit + V 4-bit (same 88 bytes): passes in simulation (150, 33/40); not yet built on packed storage.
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
| [prompts/PROMPTS.md](prompts/PROMPTS.md) | Every prompt used to direct the coding agent, verbatim with timestamps (67, Dec 20–22) |

*Caveats: single GPU; most configs measured once (stock repeats varied ±20% in goodput, ±5% in tail latency);
accuracy claims use HumanEval+ and the recall test.*
