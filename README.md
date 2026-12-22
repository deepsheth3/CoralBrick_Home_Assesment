# A KV-cache codec for gpt-oss-120b on one H100: about 3x the cache at stock accuracy (simulated); packed kernel in progress

| | Result |
|---|---|
| **My codec** (simulated) | Hadamard rotation + per-layer 5-bit Lloyd-Max + per-vector scale: **3.0× the KV cache**, HumanEval+ 147 and recall 31/40 vs stock 150 and 32/40 |
| **The bar to beat:** FP8, measured | 2× the KV cache: TTFT p90 ~9.5 s → 0.45 s at 8 agent sessions, accuracy unchanged |
| **Why it matters:** the cache bottleneck | Stock vLLM runs out of KV cache at 8 concurrent coding-agent sessions: TTFT p90 ≈ 9.5 s |
| **What failed** | vLLM 4-bit KV (fails accuracy) · TurboQuant (can't run gpt-oss) · my codec as first written (recall 1/40) |

**Setup:** gpt-oss-120b · vLLM 0.35.0 · 1× H100 80 GB · replay of real coding-agent sessions
([Open-SWE traces](configs/workload_a_README.md)) · targets: TTFT p90 ≤ 2 s, ITL p90 ≤ 25 ms.

Dec 20: dry run to build and debug the harness and take first baselines on both engines. Dec 21: rebuilt on a fresh H100
from pinned versions, reproduced the vLLM baseline, and did the optimization work.

---

## 1. My KV codec

| KV format | Bits / value | Capacity | HumanEval+ base | Recall | |
|---|---|---|---|---|---|
| BF16 (stock) | 16 | 1× | 150 | 32/40 | ✅ |
| FP8 | 8 | 2× | 149 | 32/40 | ✅ |
| **My codec: per-layer codebooks, 5-bit, per-vector scale*** | **5.25** | **3.0×** | **147** | **31/40** | ✅ |
| My codec, as first written* | 5.5 | 2.9× | – | 1/40 | ❌ |
| vLLM `int4_per_token_head` | 4.5 | 3.6× | 132 | 13/40 | ❌ |
| vLLM int4 + 4 BF16 layers | 5.8 | 0.88× (measured) | 141 | 28/40 | ⚠️ partial |
| vLLM TurboQuant | – | – | – | – | ❌ no gpt-oss support |

\*Simulated (see below).

**Three changes made it pass:**
1. **Per-layer codebooks**, fitted separately for keys and values (the original shares one codebook per head across all
   layers and between keys and values).
2. **5 bits instead of 4** (32 Lloyd-Max levels). The original 1-bit QJL residual was dropped: at gpt-oss's head size of 64
   it costs 1.5 bits per value, and in the offline error sweep spending those bits on more levels did better.
3. **A per-vector scale** (each rotated vector divided by its RMS, stored in fp16, +0.25 bits).

Recall along the way: as first written 1/40; per-layer 4-bit codebooks with 4 layers kept in BF16 20/40; all three changes,
no BF16 layers, 31/40.

**How it was tested:** HumanEval+ (164 problems) and a long-context recall test (40 real agent conversations of 20–120K
tokens, each with hidden reference codes at 10%, 50% and 90% depth; same prompts for every config).
Pass = HumanEval+ base ≥ 146 and recall ≥ 28/40.

**Simulated vs measured:** the codec runs inside vLLM by quantizing and dequantizing each key/value vector just before it
is cached, so **accuracy is real** but storage stays BF16: **capacity is computed** from bits per value and **speed is not
measured**. The BF16, FP8 and vLLM int4 rows are real runs. The simulation was checked by mirroring
vLLM's int4: 17/40 simulated vs 13/40 real, the same failure pattern.

**Next:** a packed-storage kernel (5-bit codes + scale, with gpt-oss's attention sinks and sliding window) to measure real
capacity and speed. This README will be updated then.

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
| [scripts/](scripts/) · [patches/](patches/) | Benchmark runners; the vLLM patch used for the codec simulation |
| [prompts/PROMPTS.md](prompts/PROMPTS.md) | The prompts used to direct the coding agent: Dec 21 session |

*Caveats: single GPU; most configs measured once (stock repeats varied ±20% in goodput, ±5% in tail latency);
accuracy claims use HumanEval+ and the recall test.*
