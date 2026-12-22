# Submission snapshot (box 2, 2026-12-21), written 2026-12-22 00:26 UTC

gpt-oss-120b, vLLM 0.35.0, 1x H100 80GB HBM3 (box 2, driver 620.70.10). Workload A: Open-SWE session replay (306 sessions, seeded order), closed loop, no think time, 131,072 max context, 20-minute window, fresh server per run. SLO targets: TTFT <= 2,000 ms and ITL <= 25 ms per request (goodput) and at p90.

## 1. Load table (Dec 21, box 2)

| Config | KV capacity (tokens) | TTFT p50 / p90 / p99 (ms) | ITL p50 / p90 / p99 (ms) | Output tok/s | Prefix-cache hit | Peak KV use | % requests meeting both targets | Goodput (req/s) | Requests | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock BF16 KV, c=8 (Run A) | 256,348 | 354 / 9,320 / 14,639 | 12.3 / 38.2 / 73.2 | 238 | 47.6% | 99.9% | 45.4% (327/721) | 0.268 | 721 | 0 |
| Stock BF16 KV, c=8 (repeat) | 256,348 | 325 / 9,719 / 15,267 | 11.9 / 35.9 / 73.8 | 255 | 44.2% | 100.0% | 60.1% (473/787) | 0.389 | 787 | 1 |
| FP8 KV, c=8 (Run B) | 512,697 | 247 / 447 / 2,580 | 11.5 / 14.8 / 42.8 | 523 | 97.8% | 63.3% | 89.3% (1436/1608) | 1.176 | 1,608 | 2 |
| FP8 KV, c=16 (Run C) | 512,697 | 303 / 2,647 / 7,693 | 16.7 / 46.5 / 103.1 | 495 | 73.6% | 99.4% | 63.1% (954/1511) | 0.785 | 1,511 | 2 |

Sources: results/20261221-2028-vllm-box2-workloadA-c8/summary.json (KV capacity: results/20261221-2028-vllm-box2-workloadA-c8/server.log); results/20261221-2201-vllm-box2-repeat-workloadA-c8/summary.json (KV capacity: results/20261221-2201-vllm-box2-repeat-workloadA-c8/server.log); results/20261221-2114-vllm-fp8kv-workloadA-c8/summary.json (KV capacity: results/20261221-2114-vllm-fp8kv-workloadA-c8/server.log); results/20261221-2138-vllm-fp8kv-workloadA-c16/summary.json (KV capacity: results/20261221-2138-vllm-fp8kv-workloadA-c16/server.log)

## 2. KV ladder (one --kv-cache-dtype / backend change per row; accuracy vs BF16 run 1)

| Config | Attention backend | Startup (s) | KV capacity (tokens) | HumanEval+ base / plus (of 164) | Long-context exact match vs BF16 run 1 (20-32K / 32-64K / 64-120K) | Recall v2 overall (bucket; depth) | Median decode tok/s 20-32K / 32-64K / 64-120K (% of BF16) |
|---|---|---|---|---|---|---|---|
| bf16 (stock) | 36 layers FLASH_ATTN | 121 (rung bf16; first start on box: 309) | 256,348 | 150 / 140; 148 / 136 | 31/40 (11/16 / 10/14 / 10/10) = cold-vs-cold floor (run 3) | 32/40 (bucket 14/16 / 12/14 / 6/10; depth 0.1/0.5/0.9 9/13 / 8/9 / 15/18) | 207 (100%) / 194 (100%) / 178 (100%) |
| bf16 + TRITON_ATTN (control) | 36 layers TRITON_ATTN | 317 | 269,075 | 152 / 143 | 6/40 (3/16 / 1/14 / 2/10) | not run | 170 (82%) / 137 (71%) / 102 (57%) |
| fp8 | 36 layers FLASH_ATTN [kv_cache=fp8] | 121 | 512,697 | 149 / 137 | 4/40 (2/16 / 2/14 / 0/10) | 32/40 (bucket 14/16 / 12/14 / 6/10; depth 0.1/0.5/0.9 7/13 / 8/9 / 17/18) | 210 (101%) / 204 (105%) / 190 (106%) |
| fp8 + skip sliding_window | 18 layers FLASH_ATTN; 18 layers FLASH_ATTN [kv_cache=fp8] | 257 | 461,128 | 148 / 140 | 4/40 (2/16 / 2/14 / 0/10) | 33/40 (bucket 11/16 / 13/14 / 9/10; depth 0.1/0.5/0.9 9/13 / 7/9 / 17/18) | 212 (102%) / 206 (106%) / 190 (106%) |
| int4_per_token_head | 36 layers TRITON_ATTN [kv_cache=int4_per_token_head] | 302 | 934,037 | 132 / 124 | 1/40 (1/16 / 0/14 / 0/10) | 13/40 (bucket 7/16 / 4/14 / 2/10; depth 0.1/0.5/0.9 2/13 / 2/9 / 9/18) | 130 (63%) / 110 (57%) / 84 (47%) |
| turboquant_4bit_nc | none (failed to start) | 61 | FAILED: ValueError: No valid attention backend found for cuda with AttentionSelectorConfig(head_size=64, dtype=torch.bfloat16, kv_cache_dtype=turboquant_4bit_nc, block_size=None, use_mla=False, has_sink=True, use_sparse=False, use_mm_prefix=False, use_per_head_quant_scales=False, attn_type=decoder, has_sliding_window=True, use_non_causal=False, use_batch_invariant=False, use_kv_connector=False, use_adaptive_verification=False, use_pcp=False, use_dcp=False, use_rswa=False, use_hisparse=False). Reasons: {FLASH_ATTN: [kv_cache_dtype not supported, attention sinks not supported, FP8 KV requires FA3 (SM90), equal-d512 FA4 (SM90), or FA4 (SM100).], FLASHINFER: [kv_cache_dtype not supported], TRITON_ATTN: [kv_cache_dtype not supported], FLEX_ATTENTION: [kv_cache_dtype not supported, attention sinks not supported], TURBOQUANT: [attention sinks not supported, sliding window not supported]}. | - | - | - | - |
| turboquant_k8v4 | none (failed to start) | 55 | FAILED: ValueError: No valid attention backend found for cuda with AttentionSelectorConfig(head_size=64, dtype=torch.bfloat16, kv_cache_dtype=turboquant_k8v4, block_size=None, use_mla=False, has_sink=True, use_sparse=False, use_mm_prefix=False, use_per_head_quant_scales=False, attn_type=decoder, has_sliding_window=True, use_non_causal=False, use_batch_invariant=False, use_kv_connector=False, use_adaptive_verification=False, use_pcp=False, use_dcp=False, use_rswa=False, use_hisparse=False). Reasons: {FLASH_ATTN: [kv_cache_dtype not supported, attention sinks not supported, FP8 KV requires FA3 (SM90), equal-d512 FA4 (SM90), or FA4 (SM100).], FLASHINFER: [kv_cache_dtype not supported], TRITON_ATTN: [kv_cache_dtype not supported], FLEX_ATTENTION: [kv_cache_dtype not supported, attention sinks not supported], TURBOQUANT: [attention sinks not supported, sliding window not supported]}. | - | - | - | - |

Sources: BF16 reference results/20261221-2003-vllm-box2-step3/accuracy/ (HumanEval runs 1-2, longctx_bf16_run1.jsonl); floor results/20261221-2053-vllm-box2-bf16cold/accuracy/ (cmp_run1_vs_run3.json); FP8 accuracy results/20261221-2103-vllm-fp8kv-accuracy/accuracy/; ladder rungs results/*-vllm-kvladder-<label>/ (ladder_start.txt, server.log, accuracy/). Recall v2 = configs/recall_prompts.sha256 (v2 line), needles configs/longctx_recall_needles_v2.tsv. Exact match by bucket computed with scripts/lc_by_bucket.py. BF16 recall v1 (as first specified) 18/40 is in LOG.md.

## 3. Experiment log (hypothesis / change / result / verdict)

| # | Run (results folder) | Hypothesis | One change | Result | Verdict |
|---|---|---|---|---|---|
| 1 | Box-1 baselines, 6 runs (20261221-0345 ... 0542) | Stock vLLM and SGLang hit KV capacity before decode speed on agent sessions | stock engines, c=1/8/32 | Both p90 SLOs met only at c=1; at c=8 KV 99-100%, cache hit 97% -> 44% (vLLM) / 18% (SGLang) | confirmed |
| 2 | SGLang --swa-full-tokens-ratio 0.1, c=8 (20261221-0614-sglang-swa0.1-...) | More full-attention KV (SWA pool idle at 9-13%) raises admitted sessions and goodput | ratio 0.8 -> 0.1 | First 10 min: 60% good vs 37%; then 9-minute scheduler stall (TTFT up to 626 s); c=32 aborted | blocked (unstable; cause not found) |
| 3 | SGLang --swa-full-tokens-ratio 0.2, c=8 / c=32 (20261221-0702 / 0725-sglang-swa0.2-...) | Same, with 2x SWA margin, stable | ratio 0.8 -> 0.2 | c=8 goodput 0.109 -> 0.178 req/s, stable; ITL p90 25.0 -> 30.6 ms; c=32 0.018 -> 0.022 | confirmed (c=8); p90 SLOs still missed |
| 4 | Box-2 parity + BF16 accuracy reference (20261221-2003-vllm-box2-step3) | Box 2 reproduces box 1 | new host (driver 620.70.10) | Same KV (256,348) and weights; one-session hit 96.9% vs 96.9%; 5.39 vs 5.44 ms/token | confirmed |
| 5 | Run A: stock c=8 on box 2 (20261221-2028-vllm-box2-workloadA-c8) | Reproduces box-1 stock c=8 | host | Tails within 3% of box 1; goodput 0.268 vs 0.363 req/s | confirmed (tails); goodput differs |
| 6 | Long-context noise floor (20261221-2053-vllm-box2-bf16cold) | Cold BF16 runs differ run to run; cache adds no extra drift | none (cold run 3 + cached rerun) | Cold vs cold 31/40 (step3/longctx_bf16_run1.jsonl vs bf16cold/longctx_bf16_run3.jsonl); cold vs cached 30/40 (bf16cold/longctx_bf16_run3.jsonl vs bf16cold/longctx_bf16_run3_cached.jsonl); for reference run 1 vs run 2 = 32/40 (step3/longctx_bf16_run1.jsonl vs step3/longctx_bf16_run2.jsonl, run 2 cached); same turns diverge | confirmed |
| 7 | FP8 KV accuracy (20261221-2103-vllm-fp8kv-accuracy) | FP8 keeps code accuracy and long-context near the floor | --kv-cache-dtype fp8 | HumanEval+ 149/137 (in BF16 range); long-context 4/40 vs floor 31/40, coherent | confirmed (code); falsified (lexical agreement), not broken |
| 8 | Run B: FP8 KV c=8 (20261221-2114-vllm-fp8kv-workloadA-c8) | 2x KV removes eviction; SLO tails fall, goodput rises | --kv-cache-dtype fp8 | Goodput 1.176 vs 0.268-0.389; TTFT p90 447 ms; ITL p90 14.8 ms; hit 97.8%; KV 63% | confirmed |
| 9 | Run C: FP8 KV c=16 (20261221-2138-vllm-fp8kv-workloadA-c16) | c=16 fits in 512K tokens, goodput rises | c 8 -> 16 | KV 99%, hit 74%; TTFT p90 2.6 s, ITL p90 46.5 ms; goodput 0.785 | falsified |
| 10 | Stock c=8 repeat (20261221-2201-vllm-box2-repeat-workloadA-c8) | Run-to-run spread is small vs the FP8 effect | none | Goodput 0.389 vs 0.268 (+45%); TTFT/ITL p90 within 4-6% | confirmed (tails stable; goodput noisy) |
| 11 | Recall test, BF16 (20261221-2224 / 2229-vllm-kvladder-bf16 / bf16-r2) | Ground-truth recall baseline | v1 wording as specified; v2 reworded | v1 18/40 (question misread; 20 length-capped); v2 32/40 | diagnostic (v2 adopted) |
| 12 | turboquant_4bit_nc, turboquant_k8v4 (20261221-2235 / 2238-vllm-kvladder-turboquant_*) | Rotation + Lloyd-Max 4-bit KV runs gpt-oss at ~4x capacity | --kv-cache-dtype turboquant_* | Both fail at engine init: TURBOQUANT backend lacks attention sinks and sliding window | blocked |
| 13 | int4_per_token_head (20261221-2239-vllm-kvladder-int4_per_token_head) | Hadamard + INT4 KV gives ~4x capacity within the accuracy rule | --kv-cache-dtype int4_per_token_head | 3.64x capacity; HumanEval+ 132/124 (16 below BF16); long-context 1/40, div at token 2; recall 13/40; decode 47-63% of BF16 | falsified (accuracy gate) |
| 14 | int4 c=16 load run, residency prediction | ~23 sessions resident (KV tokens / 40K per session: 934,037 / 40,000; 40K basis = FP8 c=8 peaked at 63% of 512,697 over 8 sessions) | (would be c=16 on int4) | not run | not tested: config failed the accuracy gate |
| 15 | Control: BF16 + TRITON_ATTN (20261221-2317-vllm-kvladder-bf16-triton) | int4's drop is the 4-bit precision, not the Triton kernel | --attention-backend TRITON_ATTN | HumanEval+ 152/143 (fine); long-context 6/40 vs FLASH reference; decode 57-82% of FLASH | confirmed (4-bit precision causes the drop) |
| 16 | Plain FP8 recall v2 (20261221-2333-vllm-kvladder-fp8) | FP8 retrieval equals BF16 | --kv-cache-dtype fp8 | 32/40 = BF16, identical by bucket; 3 lost / 3 gained | confirmed |
| 17 | FP8 + skip sliding_window (20261221-2338-vllm-kvladder-fp8-skipswa) | BF16 sliding-window layers cost almost no capacity (>= 1.9x) and move accuracy toward BF16 | --kv-cache-dtype-skip-layers sliding_window | Capacity 461,128 (1.80x); HumanEval+ 148/140; long-context 4/40 (= plain FP8); recall v2 33/40; decode 102-107% of BF16 | falsified (capacity 1.80x < 1.9x; long-context agreement not recovered) |
| 18 | FP8 KV + CPU KV offload c=16 (20261221-2358-vllm-fp8kv-cpuoffload-workloadA-c16; first attempt with 186 GiB failed: /dev/shm 62 GiB) | Offload restores evicted prefixes: (a) cache hit > 90%; (b) TTFT p90 <= 2 s and ITL p90 <= 25 ms | --kv-offloading-backend native --kv-offloading-size 56 (on FP8 KV) | Hit 97.4% incl. host (device 78.9%); TTFT p90 2.41 s; ITL p90 42.0 ms; goodput 0.995 vs 0.785; 4 GPU-idle stalls of 25-27 s | (a) confirmed; (b) falsified; stall flagged |

Full entries: LOG.md.

## 4. The 2 failed requests in the FP8 c=8 run (Run B)

| Session | Turn | Phase | Error type | Error code | Error text |
|---|---|---|---|---|---|
| session_000011 | 3 | profiling | InvalidInferenceResultError | None | InvalidInferenceResultError('Invalid inference result: No parsed content responses were received from the server (only usage/metadata, null data, or [DONE] markers)') |
| session_000032 | 6 | profiling | InvalidInferenceResultError | None | InvalidInferenceResultError('Invalid inference result: No parsed content responses were received from the server (only usage/metadata, null data, or [DONE] markers)') |

Source: results/20261221-2114-vllm-fp8kv-workloadA-c8/aiperf/profile_export.jsonl. The server answered both (no HTTP error code recorded); AIPerf rejected them because no parsed content arrived (likely a forced-length output cut inside a tool call, so the parser emitted nothing). session_000011 turn 3 also failed the same way in box 1's stock c=8 run.

## 5. Unfinished at snapshot time (in order; run A of the codec study was starting on the GPU)

The earlier queue (FP8 c=8 repeat, EAGLE3, int4 + skip sliding_window) was dropped for today by the user. Remaining, in order:

1. KV codec study (user's OmniStack-RS codec, simulated in vLLM; code built and unit-tested, vLLM patch applied but inert):
   - Run A: identity mode + calibration capture of q/k/v (4 prompts outside the test sets), then the long-context set.
   - Offline sweep on the captured samples: per-layer errors for every switch combination; choose omni_best (N=4 protected
     layers, average bits < 5.5).
   - Run B: omni_best (HumanEval+, long-context, recall v2). Run C: omni_repo (same three). Run D: int4_uniform (recall v2).
   - Run E: depends on B (remove one fix at a time if B passes; N=8 then lm5 if B fails).
   - Then: restore the original vLLM flash_attn.py and verify its sha256 (2bddc72b...d38427).
2. Push to GitHub: no remote configured on box 2 and no gh CLI; the repo is backed up to the Mac (rsync incl. .git).

