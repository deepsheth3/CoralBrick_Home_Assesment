# CoralBrick_Home_Assesment

**gpt-oss-120b on one H100: where coding-agent serving breaks, and how much KV-cache compression fixes it.**

| | Result |
|---|---|
| Bottleneck | Stock vLLM runs out of KV cache at 8 concurrent agent sessions: TTFT p90 ≈ 9.5 s |
| **Ship** | **FP8 KV cache: 2× capacity, TTFT p90 0.45 s, ~3–4× goodput, accuracy unchanged** |
| Doesn't work | vLLM's 4-bit KV cache fails accuracy; TurboQuant can't run gpt-oss |
| In progress | Own KV codec (Hadamard + Lloyd-Max): holds accuracy at ~3× capacity in simulation; packed kernel next |

**Setup:** gpt-oss-120b · vLLM 0.35.0 · 1× H100 80 GB · replay of real coding-agent sessions
([Open-SWE traces](configs/workload_a_README.md)) · targets: TTFT p90 ≤ 2 s, ITL p90 ≤ 25 ms.

Dec 20: dry run to build and debug the harness and take first baselines on both engines. Dec 21: rebuilt on a fresh H100
from pinned versions, reproduced the vLLM baseline, and did the optimization work.

---

## 1. Baseline: stock vLLM

| Concurrent sessions | TTFT p90 | ITL p90 | Goodput (req/s) | Targets met |
|---|---|---|---|---|
| 1 | 1.4 s | 5.4 ms | 0.17 | ✅ |
| 8 | 9.0–9.7 s | 36–38 ms | 0.27–0.39 | ❌ |
| 32 | 43.5 s | 53.7 ms | 0.09 | ❌ |

At 8 sessions the 256K-token KV cache is full: the prefix cache gets evicted (hit rate 97% → 44%) and every turn
re-reads its whole history. Stock SGLang hits the same wall earlier (smaller cache).
→ [Engine baselines, vLLM vs SGLang](results/baseline.md)

## 2. FP8 KV cache: the win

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

## 3. Going below 8 bits: KV-cache codecs

| KV format | Bits / value | Capacity | HumanEval+ base | Recall | |
|---|---|---|---|---|---|
| BF16 (stock) | 16 | 1× | 150 | 32/40 | ✅ |
| FP8 | 8 | 2× | 149 | 32/40 | ✅ |
| vLLM `int4_per_token_head` | 4.5 | 3.6× | 132 | 13/40 | ❌ |
| vLLM int4 + 4 BF16 layers | 5.8 | 0.88× (measured) | 141 | 28/40 | ⚠️ partial |
| vLLM TurboQuant | – | – | – | – | ❌ no gpt-oss support |
| OmniStack codec, as written* | 5.5 | 2.9× | – | 1/40 | ❌ |
| OmniStack + per-layer codebooks, 5-bit, per-vector scale* | 5.25 | 3.0× | 147 | 31/40 | ✅ |

\*Simulated inside vLLM (each K/V vector is quantized and dequantized before it is cached). Accuracy is real;
capacity is computed from bits per value; speed is not measured yet.
→ [Codec study, with per-layer errors](results/omni_report.md)

**Next:** a packed-storage kernel for the codec, to measure real capacity and speed. This README will be updated then.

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
