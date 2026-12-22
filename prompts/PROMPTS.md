# Prompts given in this session

Verbatim, in order, from the Claude Code session transcript (session f9dd9dcd, project CoralBrick). Timestamps are UTC.
Not rewritten. Removed only: system context the tool attaches to a prompt (browser-automation instructions, an
"opened file" editor note) and the paste-wrapper tag lines around pasted text. Automated task notifications are
not prompts and are excluded.

## 1. 2026-12-21T01:58:07.414Z (turn)

````text
Task: practice run of an LLM inference benchmark (gpt-oss-120b on one H100)

You are working on a rented Vast.ai machine with one NVIDIA H100 SXM 80 GB. This is a practice run of a take-home assignment for an inference engineering role. The goal of today is to get the whole pipeline working end to end and produce trustworthy baseline numbers. Do not start optimizing yet.

The assignment (for context):

Pick a model with 50B+ parameters.
Identify a coding benchmark for latency and throughput.
Use vLLM and SGLang to improve on that benchmark.
Discuss trade-offs and ship readiness.

Decisions already made:

Model: openai/gpt-oss-120b (117B total / 5.1B active MoE, MoE weights in MXFP4, rest BF16, fits one 80 GB GPU, uses the Harmony chat format).
Engines: stock vLLM and stock SGLang, compared head to head.
Workload: coding-agent traffic. Headline metric is goodput: sessions served while meeting TTFT p90 <= 2 s and TPOT p90 <= 25 ms.
Ground rules
Verify, don't assume. Package versions, CLI flags and dataset names change. Before using any flag, check --help or the official docs for the installed version. If something in this prompt is wrong for the installed version, say so and use the correct form.
No Docker. Vast instances cannot run Docker inside the container. Use separate Python virtual environments.
One server at a time. Never run vLLM and SGLang together. Kill a server fully and confirm GPU memory is free (nvidia-smi) before starting the next.
One change per run. Baselines use defaults plus only what is needed to load.
Long jobs in tmux, so they survive SSH disconnects.
Log everything (see "Logging" below). Every number must be traceable to a command.
Report at the end of each phase with a short summary and numbers, then continue unless a phase says to stop.
Ask before anything that costs money beyond this machine, deletes data, or takes more than ~30 minutes without producing output.
Never print, log or commit secrets (Hugging Face tokens, GitHub tokens). If a token is needed, ask me to set it as an environment variable myself.
Phase 0: check the machine (report results)

Run and report: nvidia-smi (GPU model, memory, driver, CUDA version), df -h (free disk on the working volume), free -g, nproc, python3 --version, and a quick download-speed check. Expect: 1x H100 SXM 80 GB, CUDA >= 12.8,

= 250 GB free disk, >= 128 GB RAM. If anything is short, stop and tell me.

Create the working layout under /workspace (or the largest volume if different):

/workspace/
  envs/vllm/        # venv for vLLM
  envs/sglang/      # venv for SGLang
  envs/bench/       # venv for benchmark tools (AIPerf, datasets)
  models/           # model weights (shared by both engines)
  takehome/         # git repo: scripts/, configs/, results/, LOG.md

Install tmux, git, uv (or use pip if uv is unavailable), and nvtop or similar.

Phase 1: downloads and installs (run in parallel where sensible)
Model weights into /workspace/models/gpt-oss-120b: hf download openai/gpt-oss-120b --local-dir /workspace/models/gpt-oss-120b (use the Hugging Face CLI; enable fast transfer if available). It is Apache 2.0; check whether a token is needed. Expected size is roughly 60-65 GB. Verify the download completed (file count and total size).
vLLM in envs/vllm: latest stable release that supports gpt-oss on Hopper. Check the vLLM gpt-oss recipe for the recommended install for H100.
SGLang in envs/sglang: latest stable release with gpt-oss support. Check the SGLang docs for the recommended install for H100.
Benchmark tools in envs/bench: NVIDIA AIPerf, plus datasets, transformers, pandas.
Record exact versions of torch, CUDA, vLLM, SGLang, AIPerf, and the driver in takehome/results/environment.md.

Do not download the EAGLE3 drafter yet; that is for a later iteration.

Phase 2: smoke test each engine (report results)

For each engine, one at a time:

Start the server with defaults plus only:
memory fraction about 0.95 (known single-H100 OOM workaround for this model)
max context length 32768
the local model path Find the exact flag names for each engine (vllm serve --help, python -m sglang.launch_server --help).
Record from the startup log: whether prefix caching is on by default (vLLM automatic prefix caching / SGLang RadixAttention), how much memory is left for KV cache, the KV cache size in tokens, CUDA graph capture sizes, and startup time (launch to ready).
Send one chat-completions request through the OpenAI-compatible endpoint with reasoning effort low (check how each engine accepts it: request field or "Reasoning: low" in the system message). Confirm the output is coherent.
Find the engine's metrics endpoint (e.g. /metrics) and note which metrics give prefix-cache hit rate, KV-cache usage and preemptions.
Shut down, confirm GPU memory is freed.
Phase 3: build the two workloads

Workload A: coding-agent session replay (the main benchmark). Use AIPerf's replay of the public agentic-coding traces (the Weka traces behind SemiAnalysis's AgentX benchmark). Read the AIPerf docs for the trace-replay / AgentX scenario and adapt it for one GPU:

The full AgentX scenario holds 256 sessions for 30 minutes, too heavy here.
Instead: concurrency sweep at 1, 8 and 32 concurrent sessions, about 5 minutes each.
Keep prompts within the 32K context.
Label results "AgentX-style", not official AgentX. Write the exact command into takehome/scripts/run_workload_a.sh, parameterized by engine port and concurrency.

Workload B: real coding text. Build a prompt set from NVIDIA's nvidia/Open-SWE-Traces dataset (CC BY 4.0) using streaming (do not download the whole dataset). Take about 300 agent turns, keep the conversation up to that turn as the prompt, cap at 32K tokens with the model's tokenizer, and save as JSONL in the format AIPerf (or the engines' own bench tools) accept for custom datasets. Real generations, no forced output length. This workload is used later for speculative decoding and quality checks; today just build it and run it once per engine at concurrency 8 as a sanity check.

Sanity control. One synthetic run per engine with fixed 1,024 input / 256 output tokens at concurrency 8, to confirm numbers are in a plausible range.

Phase 4: baselines (the deliverable for today)

For each engine (stock, as in Phase 2), run Workload A at 1, 8 and 32 sessions. Discard one short warm-up run first. For every run collect:

TTFT p50 / p90 / p99, TPOT p50 / p90 / p99
output tokens/s and requests/s
prefix-cache hit rate, KV-cache usage, preemptions (from server metrics)
whether both SLOs were met (TTFT p90 <= 2 s and TPOT p90 <= 25 ms)

Fill a table (engine x sessions) in takehome/results/baseline.md. If a result looks odd, rerun once before trusting it.

Then STOP and report

Give me:

The baseline table.
Which engine is better on Workload A at 32 sessions, and by how much (goodput).
Answers to these, from the numbers only:
Which SLO breaks first, and at how many sessions?
Is the miss in TTFT (waiting to start) or TPOT (slow tokens)?
What do cache hit rate, KV usage, preemptions and GPU utilization show at that point?
The bottleneck in one sentence, with its number.
Two or three options to attack that bottleneck, with your reasoning for which to try first. Do not run any of them until I approve.
Logging
Every run gets a folder takehome/results/<YYYYMMDD-HHMM>-<engine>-<workload>-c<N>/ containing: the exact command, the server launch command, engine version, the raw benchmark output (JSON/CSV), and the server log.
Append one entry per run to takehome/LOG.md: time, what was run, key numbers, and anything surprising.
Commit after every run. If I give you a GitHub remote, push after every commit (the machine can disappear). Ask me to set up GitHub auth myself; never handle tokens.
Track GPU time used so far in LOG.md (I need cost per experiment).
````

## 2. 2026-12-21T01:58:40.310Z (turn)

````text
ssh -p 19777 root@80.188.223.202 -L 8080:localhost:8080
````

## 3. 2026-12-21T02:07:08.775Z (sent while a turn was running)

````text
Good work so far: excluding metal/ and original/ is correct, and catching the broken download was right. Three things before you run any benchmark:

1. AgentX change: log in LOG.md that the official --scenario preset was replaced by plain Weka replay because the preset requires >= 900 s runs. Then show me the exact aiperf command you plan to use, and a table of every rule the AgentX scenario locks (streaming, ignore_eos, cache-bust first_turn_prefix, system idle gap cap 10 s, trajectory start ratios 0.0/1.0, warmup) with "kept" or "changed" for each and why. Use the date-pinned with-subagents corpus (semianalysis_cc_traces_weka_062126), not a rolling or no-subagents alias. If you think another corpus is better, ask me first.

2. Context filter: before any run, report how many of the corpus traces (and how many total requests) survive a 32768-token limit (recorded input + output), plus the token-length distribution (median, p90, max). If more than about a third are dropped, STOP and ask me whether to raise the server's max context or accept the subset.

3. SGLang CUDA: SGLang's torch is cu134 and the driver max is 13.2. When you smoke-test SGLang, check for PTX or "unsupported toolchain" errors. If it fails, stop and report the error. Don't switch versions on your own.

Then continue with Phase 2 (smoke tests) once the installs finish.
````

## 4. 2026-12-21T02:22:13.560Z (turn)

````text
Good call stopping. Agreed: no option B. Do this next, in parallel:

1. Corpus statistics (CPU only, no benchmark runs). Same method as before (a session is dropped if any request exceeds the limit; recorded input + output), at limits 32K / 65K / 131K, for:
   a. the 98-trace no-subagents Weka corpus
   b. TraceLab
   c. nvidia/Open-SWE-Traces, treated as multi-turn sessions: each assistant turn becomes a request whose prompt is the whole conversation up to that turn. Use streaming and a sample of about 500 sessions across both agents (openhands, sweagent). Count tokens with the gpt-oss tokenizer at /workspace/models/gpt-oss-120b, not Claude's.
   For each: sessions kept, requests kept, median/p90/max request length, and median turns per session.

2. Meanwhile, the Phase 2 smoke test for vLLM only: stock settings plus memory utilization 0.95, max context 131072, local model path. Record from the startup log the actual KV-cache size in tokens and GB, plus everything else Phase 2 asks for. Then shut it down and confirm GPU memory is freed. Don't start SGLang yet.

3. Stop and report both, with your recommendation for the main workload. Don't run benchmarks until I choose.

Note: GitHub auth is on me. I'll run gh auth login on the box myself.
````

## 5. 2026-12-21T02:38:25.074Z (turn)

````text
Approved: Workload A = Open-SWE-Traces session replay at max context 131072. Drop "AgentX-style" from all labels. Keep the 82 Weka traces as an optional long-context check later, not now.

Before building, two changes and one check:

1. Remove --gpu-memory-utilization 0.95 from the vLLM baseline (use the default), since your log shows it withholds 1.2 GiB of KV cache. Log the change in LOG.md with the server warning as the reason. For SGLang, likewise use the default memory setting.

2. Build Workload A: about 300 sessions sampled evenly across the openhands and sweagent subsets (fixed seed, list of trajectory_ids saved to the repo). Replay each session turn by turn with the recorded conversation history (not the model's own outputs) and the recorded output length per turn. Closed loop, no think time; label results "closed loop, no think time". If AIPerf's multi-turn format can't carry tool calls and tool results faithfully, tell me how you plan to represent them before running.

3. Prefix-cache validation (vLLM, 1 session only, not a benchmark): replay one full session and report the per-turn prefix-cache hit rate from /metrics deltas. Hits should rise as the conversation grows. If they're low, stop and show me why (e.g. the rendered prompt changing between turns) before going further.

Then do the SGLang smoke test (same checks as vLLM, watch for CUDA 13.4 vs driver 13.2 errors), then stop and report. Don't start the baseline sweep yet.\
````

## 6. 2026-12-21T02:52:09.428Z (sent while a turn was running)

````text
Good progress. The prefix-cache validation (96.9%, within 0.3 pts of ideal) is exactly what we needed. One fix before any benchmark: the rendered prompt shows "Reasoning: medium" because the Workload A bodies don't set it. Add "reasoning_effort": "low" to every request body (rebuild or patch the JSONL files), confirm with one rendered prompt that it now says "Reasoning: low", and log the change. Then continue the SGLang smoke test as planned and stop and report when it's done.
````

## 7. 2026-12-21T02:58:39.484Z (turn)

````text
Decisions:
1. SGLang: keep --mem-fraction-static 0.95 (minimum needed to load, value from the brief). No memory tuning in the baseline.
2. SGLang: add --reasoning-parser gpt-oss and --tool-call-parser gpt-oss for the baseline. Reason to log: without them tool calls come back as raw text, which isn't a usable agent API, and vLLM parses gpt-oss output by default. Correctness, not tuning.

Before any baseline run:
a) Update prefix_cache_check.py for SGLang metrics and run the same 1-session check (b77701ed) on SGLang with the parsers on. Report per-turn hit rate vs ideal. If it diverges, stop and show me why.
b) On one Workload A request per engine, confirm AIPerf's TTFT counts the first generated token, whether it arrives as content or reasoning_content (parser on). Report what you find.
c) At the next vLLM start, do the server-side "Reasoning: low" render check.
d) Report KV capacity for both engines in GiB, and note that the token counts aren't directly comparable (sliding-window vs full-attention pools).
e) In the Workload A README, add one line: "seeded sample drawn from the leading files of each subset (streaming shuffle, buffer 64), not uniform over the full subset."

Then stop and report. No baseline sweep yet.
````

## 8. 2026-12-21T03:15:25.888Z (turn)

````text
Yes, add --use-server-token-count to the Workload A runner. But don't start the sweep yet.

First, estimate runtime: from the manifest and the per-turn latencies you measured, estimate how long a full 306-session replay takes at concurrency 1, 8 and 32 on each engine. Show the numbers.

Proposed run definition (same for every run, both engines):
- Fixed measurement window of 20 minutes per run, after a warmup (use AIPerf's warmup option; verify the flag in --help).
- Sessions started in the same fixed order (the manifest order, seeded) on both engines.
- Restart the server between runs so each run starts with an empty prefix cache.
- Goodput with AIPerf's goodput option at TTFT <= 2000 ms and inter-token latency <= 25 ms (verify flag syntax), plus p50/p90/p99 TTFT and ITL, completed requests and sessions, and server metrics (KV usage, preemptions/retractions, cache hit rate).
- Sweep: concurrency 1, 8, 32 x vLLM and SGLang = 6 runs.

Show me the exact AIPerf command for one run and the estimated total GPU time, then stop and wait for my go-ahead. Also add to LOG.md as a finding: SGLang renders tool output with the HF template's tojson (~10% more prompt tokens than vLLM's harmony rendering); unchanged in the baseline, a candidate experiment later.
````

## 9. 2026-12-21T03:45:28.678Z (turn)

````text
Approved: use the seeded shuffled session order (configs/workload_a_order.tsv). Log it in LOG.md as a change with the reason (manifest is grouped by subset; a 20-min window at c=1 would cover only one subset).

Run the six baseline runs with scripts/run_baseline.sh, exactly as defined, in this order:
vLLM c=1, c=8, c=32, then SGLang c=1, c=8, c=32. No flag changes between runs.

Safeguards:
1. After the FIRST run (vLLM c=1) finishes, sanity-check it before continuing: aiperf exit code, error count, server token counts used (OSL matches server usage), TTFT/ITL look plausible vs. the single-session checks, GPU freed. If anything is off, stop and report. If it's clean, continue with the rest without waiting for me.
2. Stop and report immediately (don't retry, don't change settings) if: a server crashes or runs out of memory, error rate exceeds 1% of requests, or a run's results look implausible.
3. Backup: after every run, rsync that run's results folder plus LOG.md and configs/ from the box to my Mac (into the local project folder). Don't copy the 2.3 GB session data.

For each run, report: requests completed, sessions fully completed (from per-request records), goodput (AIPerf's, at TTFT ≤ 2000 ms and ITL ≤ 25 ms), TTFT and ITL p50/p90/p99, output tokens/s total, prefix-cache hit rate, peak KV usage, and preemptions (vLLM) or retracted requests (SGLang).

When all six are done, put them in one comparison table, state which constraint limits each engine as concurrency rises (KV capacity, decode speed, or prefill/queueing), and stop. Don't start any optimization.
````

## 10. 2026-12-21T03:55:29.078Z (turn)

````text
No changes to the plan. Keep going exactly as you are.

One requirement: after each run finishes, run ./backup_run.sh for that run so every result is copied to my Mac, and confirm it arrived (folder size). Start with run 1 as soon as it finishes.

After run 1, do the sanity check we agreed on, show me its summary, then continue with the other five runs.
````

## 11. 2026-12-21T05:57:32.037Z (turn)

````text
In your final report, also include:
1. TTFT on the SAME requests across engines at c=1: match turns by session position and turn index (both engines replayed the same sessions), and compare TTFT for (a) first turns of a session (cold prefill) and (b) later turns (new tokens only). Is vLLM's prefill on new tokens actually slower than SGLang's? Give tokens/s for each.
2. SGLang's sliding-window pool: confirm from --help the flag that sets the SWA-to-full pool ratio, its default, and how many full-attention tokens we'd get if the SWA pool were sized to what we actually used (peak 9%). Do not change or run anything; just report.
Then stop.
````

## 12. 2026-12-21T06:12:07.949Z (turn)

````text
Approved: Iteration 1 = SGLang with --swa-full-tokens-ratio 0.1. Everything else identical to the SGLang baseline (same serve flags, same runner, same session order, fresh server per run).

1. Start SGLang with the new ratio and report the pool sizes from the startup log (expect ~224K full-attention tokens). If the full pool didn't grow as expected, stop and report.
2. Run Workload A at c=8 and c=32 only, with run_baseline.sh (add the flag via the serve script, logged as a change with the reason: SWA pool peaked at 9-13% in the baseline).
3. Back up each run to my Mac as before.
4. Report a before/after table vs the SGLang baseline at c=8 and c=32: goodput, % good requests, TTFT and ITL p50/p90/p99, output tok/s, cache hit rate, full-pool and SWA-pool peak usage, running/queued averages, retractions. Then stop.
````

## 13. 2026-12-21T07:01:00.667Z (turn)

````text
Good call stopping. Iteration 1b: SGLang with --swa-full-tokens-ratio 0.2 (one change from the SGLang baseline; supersedes 0.1). Reason to log: the SWA pool must hold a full prefill batch (max_prefill_tokens 16,384) plus one window per running request plus radix tails; 0.1 (22K tokens) left almost no margin and the run stalled. 0.2 gives ~41K SWA tokens (~2x worst case) and ~205K full tokens.

1. Start once, report pool sizes from the startup log, stop.
2. Run c=8. During the run, also log the SWA usage from the scheduler's own "window_127 token usage" lines (finer than /metrics) so we capture the true peak.
3. If c=8 is stable (no GPU-idle stretch while requests are outstanding, no TTFT > 60 s), run c=32. If it stalls again, stop and report; don't try another ratio.
4. Back up each run. Report the same before/after table vs the SGLang baseline (and vs ratio 0.1's first 10 minutes), plus the true SWA peak from the scheduler log. Then stop.
````

## 14. 2026-12-21T07:56:20.010Z (turn)

````text
We're moving to a fresh GPU tomorrow; this instance will be destroyed. Before that, back up everything to my Mac and verify:

1. rsync the whole repo /workspace/takehome (including .git, scripts/, configs/, results/, LOG.md) into the local takehome folder. Then run `git log --oneline | head -3` and `git status` locally to confirm the history is intact and matches the box's latest commit.
2. rsync /workspace/data/workload_a (sessions + ordered symlinks, ~2.3 GB) to the Mac, so tomorrow uses the identical workload without rebuilding. Verify file count (306 sessions) and total size match the box.
3. Save the exact environment: pip freeze for each venv (vllm, sglang, bench), nvidia-smi output, driver/CUDA versions, into results/_setup/env_freeze_<date>/, committed and synced.
4. Log in LOG.md: "Instance 80.188.223.202 retired; work continues on a new H100 on <date>", commit, sync.
5. Confirm nothing is running and the GPU is free. Do NOT destroy or stop the instance yourself; tell me when it's safe and I'll do it.
````

## 15. 2026-12-21T19:51:30.236Z (turn)

````text
Time is now the main constraint: all GPU work must end by 3:10 PM Pacific. Changes to the plan I sent:

A. Step 3 addition (same stock vLLM server, before shutdown): BF16 accuracy reference, temperature 0, reasoning_effort low.
   1) HumanEval+ (evalplus), 164 problems, pass@1.
   2) Long-context fidelity: 30 Workload A turns with 20K-60K prompt tokens (seeded, ids saved), 128 greedy output tokens each, sent one at a time. Save the outputs.
   Run both TWICE and report BF16-vs-BF16 agreement (pass@1 difference; exact-match rate and median first-divergence token). That is the noise floor.

B. Step 4: run ONLY c=8 (tag box2). Drop c=32. Report old box vs new box. If they differ, say by how much and continue; box 2 is the comparison point from here.

C. Do not stop after step 4. Continue, one change per run, c=8 unless stated:
   Iteration 2: vLLM --kv-cache-dtype fp8. Verify the flag and that FP8 KV works for gpt-oss on H100 (attention sinks, sliding window). If it errors or silently falls back, STOP.
   - Start: report KV capacity (expect about 2x 256,348 tokens). If it didn't grow, STOP.
   - Accuracy on the FP8 server: same two tests as A, compared to BF16 run 1. If pass@1 is more than 3 problems below both BF16 runs, or long-context agreement is clearly below the BF16-vs-BF16 noise floor, STOP and report.
   - Run B: Workload A at c=8 (tag fp8kv).
   - Run C: Workload A at c=16 (tag fp8kv).
   - Run D, only if Run C misses ITL p90 <= 25 ms: add --max-num-seqs set to the number of sessions that fit (KV tokens / 30K, rounded down), at c=16 (tag fp8kv-cap).
   - Stretch, only if it is before 2:25 PM: vLLM n-gram speculative decoding on the FP8 config (verify the flag in --help). 10-minute limit to get it started. Test with the one-session replay on b77701ed only, and report ITL versus the same replay without it. If it doesn't start cleanly in 10 minutes, drop it and log why.

D. After every run: stability check, summary, backup to the Mac, a one-line result to me, then continue. Stop only on: server crash or OOM, error rate above 1%, a stall, or a STOP condition above.

E. Log every experiment in LOG.md as: hypothesis, the one change, result, verdict (confirmed / falsified / diagnostic). Do the same retroactively for last night's ratio 0.1 and 0.2 runs.

F. At the end (or at 3:00 PM, whichever comes first): one table of all box-2 runs versus the box-2 baseline (ITL and TTFT p50/p90/p99, goodput, % good, output tok/s, cache hit, peak KV, preemptions), the accuracy table, final backup, and tell me it's safe to destroy the box.
````

## 16. 2026-12-21T19:57:53.516Z (turn)

````text
ssh -p 41131 root@93.91.156.94 -L 8080:localhost:8080

Time is now the main constraint: all GPU work must end by 3:10 PM Pacific. Changes to the plan I sent:

A. Step 3 addition (same stock vLLM server, before shutdown): BF16 accuracy reference, temperature 0, reasoning_effort low.
   1) HumanEval+ (evalplus), 164 problems, pass@1.
   2) Long-context fidelity: 30 Workload A turns with 20K-60K prompt tokens (seeded, ids saved), 128 greedy output tokens each, sent one at a time. Save the outputs.
   Run both TWICE and report BF16-vs-BF16 agreement (pass@1 difference; exact-match rate and median first-divergence token). That is the noise floor.

B. Step 4: run ONLY c=8 (tag box2). Drop c=32. Report old box vs new box. If they differ, say by how much and continue; box 2 is the comparison point from here.

C. Do not stop after step 4. Continue, one change per run, c=8 unless stated:
   Iteration 2: vLLM --kv-cache-dtype fp8. Verify the flag and that FP8 KV works for gpt-oss on H100 (attention sinks, sliding window). If it errors or silently falls back, STOP.
   - Start: report KV capacity (expect about 2x 256,348 tokens). If it didn't grow, STOP.
   - Accuracy on the FP8 server: same two tests as A, compared to BF16 run 1. If pass@1 is more than 3 problems below both BF16 runs, or long-context agreement is clearly below the BF16-vs-BF16 noise floor, STOP and report.
   - Run B: Workload A at c=8 (tag fp8kv).
   - Run C: Workload A at c=16 (tag fp8kv).
   - Run D, only if Run C misses ITL p90 <= 25 ms: add --max-num-seqs set to the number of sessions that fit (KV tokens / 30K, rounded down), at c=16 (tag fp8kv-cap).
   - Stretch, only if it is before 2:25 PM: vLLM n-gram speculative decoding on the FP8 config (verify the flag in --help). 10-minute limit to get it started. Test with the one-session replay on b77701ed only, and report ITL versus the same replay without it. If it doesn't start cleanly in 10 minutes, drop it and log why.

D. After every run: stability check, summary, backup to the Mac, a one-line result to me, then continue. Stop only on: server crash or OOM, error rate above 1%, a stall, or a STOP condition above.

E. Log every experiment in LOG.md as: hypothesis, the one change, result, verdict (confirmed / falsified / diagnostic). Do the same retroactively for last night's ratio 0.1 and 0.2 runs.

F. At the end (or at 3:00 PM, whichever comes first): one table of all box-2 runs versus the box-2 baseline (ITL and TTFT p50/p90/p99, goodput, % good, output tok/s, cache hit, peak KV, preemptions), the accuracy table, final backup, and tell me it's safe to destroy the box.

Two amendments:

1. Replace the n-gram speculative decoding stretch. Coral's own published measurement shows prompt-copy coverage is near zero on agent turns. New stretch, only if it is before 2:25 PM and everything else is done: a 10-minute feasibility check of whether vLLM 0.35 can load an NVIDIA Eagle3 drafter for gpt-oss-120b (nvidia/gpt-oss-120b-Eagle3-long-context) via its speculative decoding config. Report whether it loads, how much KV capacity it costs, and single-session ITL on b77701ed. If it doesn't load cleanly in 10 minutes, log why and drop it.

2. In the long-context fidelity runs (BF16 and FP8), also record decode speed per request and report median decode tok/s by prompt-length bucket (20-32K, 32-64K), BF16 vs FP8, single request at a time. Extend the set with 10 turns of 64K-120K prompt tokens so there is a third bucket. This is the format Coral reports.

Change to the stretch step: drop the Eagle3 drafter check. Instead, only if it is before 2:25 PM and Runs A-C are done: diagnose the vLLM TTFT stall (about 1.2 s extra on turns with more than ~1,000 new tokens at c=1).
- On a fresh stock vLLM server, replay session b77701ed up to a turn that stalled last night, then send that same turn's request 3 times in a row (the prefix is cached after the first). Record TTFT each time.
- Then send 5 different turns with 1,500-5,000 new tokens, each twice.
- Report: does the stall repeat for the same request, or only on the first time a given size is seen? Check the server log around each stalled request for compile, autotune or graph-capture messages.
- Diagnostic only: do not change any setting. Log it as hypothesis / result / verdict.
````

## 17. 2026-12-21T20:06:43.263Z (sent while a turn was running)

````text
You're on the right track. These were in a setup prompt you didn't receive; apply them now:

1. Versions: diff the new vllm and bench venvs' pip freeze against last night's freeze files. Report every difference. If torch, triton, flashinfer, transformers, openai-harmony or aiperf differ, pin them to last night's versions before starting any server.
2. Workload: after the SHA-256 check (all 306 must match, otherwise upload from the Mac), recreate the ordered symlinks with scripts/make_order.py and confirm the new order file is identical to configs/workload_a_order.tsv (empty diff). Confirm 17,531 request bodies.
3. Parity check on the first stock vLLM start: box 1 had 61.43 GiB weights and 9.91 GiB KV = 256,348 tokens. If KV differs by more than 2%, stop and report. Then the one-session check on b77701ed: box 1 was 96.9% cache hit and about 5 ms per output token. Report side by side.
4. Housekeeping: point backup_run.sh at the new host and port; write results/_setup/environment_box2.md (GPU, driver 620.70.10 vs 595.91.07, CUDA 13.5 vs 13.2, CPU, RAM); add the LOG.md entry "Work continues on box 2 (93.91.156.94), 2026-12-21".
5. To be clear on the stretch: it is the vLLM TTFT stall diagnostic only. No n-gram and no Eagle3.
````

## 18. 2026-12-21T20:20:17.365Z (sent while a turn was running)

````text
No GPU needed, don't interrupt any run: from the saved --help outputs, report the allowed values of --kv-cache-dtype for vLLM 0.35.0 and SGLang 1.0.1. If either lists a 4-bit option (fp4 / nvfp4 / int4), report its help text and whether the docs say it works on H100 (Hopper) or only Blackwell. Report only; do not run it.
````

## 19. 2026-12-21T20:23:10.476Z (sent while a turn was running)

````text
Time limits are relaxed. Remove the 3:10 PM cutoff and every "only if it is before X PM" gate. New soft cutoff for GPU work: 5:00 PM Pacific. All stop conditions and the one-change-per-run rule still apply.

Order after Run C:
1. 4-bit KV ladder as specified (nvfp4, then int4_per_token_head: start, capacity, accuracy pair). Then one Workload A run at c=16 on the better option if it passes the accuracy rule.
2. Run D restored: best accuracy-passing KV config + --max-num-seqs (KV tokens / 30K, rounded down) at c=16.
3. Best config at c=32 (with and without the cap only if Run D helped; otherwise without).
4. Repeats for run-to-run variation: stock vLLM at c=8 once more, and the best config at its headline concurrency once more. Report the spread between repeats for goodput, TTFT p90 and ITL p90.
5. vLLM TTFT stall diagnostic as specified.

Then stop and report the full table plus the KV ladder table. Don't start SGLang or any speculative decoding work; I'll decide those after seeing the results.
````

## 20. 2026-12-21T20:35:45.523Z (turn)

````text
Timeline update. I submit at 5-6 PM today; work can continue after that. No more "only if before X PM" gates. Stop conditions and one change per run still apply.

1. Right after Run A, before FP8: start a fresh stock vLLM server and run the long-context set once with an empty cache (BF16 run 3), then once more immediately (cached). Report run 1 vs run 3 (cold vs cold) and run 3 vs its rerun (cold vs cached). Cold vs cold is the noise floor for every KV dtype comparison, since each dtype runs cold on a fresh server. If cold vs cached differs but cold vs cold doesn't, log that as a finding.

2. Accuracy rule, revised. STOP only if (a) HumanEval+ base or plus is more than 3 problems below both BF16 runs, or (b) long-context output is broken (exact match under 25% with median first divergence at 3 tokens or fewer, or empty/garbled output). Otherwise continue, and report exact-match rate and divergence positions next to the cold-vs-cold floor.

3. Order: FP8 KV (capacity, accuracy, Run B at c=8, Run C at c=16). Then the 4-bit KV ladder (nvfp4, then int4_per_token_head), with one c=16 load run on the better option if it passes the rule. Then repeats (stock c=8 once more; best config at its headline concurrency once more; report the spread). Then Run D (max-num-seqs cap, c=16). Then best config at c=32. Then the TTFT stall diagnostic on a fresh stock server.

4. Submission snapshot at 4:00 PM: at the first run boundary after 4:00, write results/submission_snapshot.md with the box-2 comparison table (stock vs each config: ITL and TTFT p50/p90/p99, goodput, % good, output tok/s, cache hit, peak KV, preemptions), the KV ladder table (capacity, HumanEval+ base/plus, long-context agreement vs the floor, median decode tok/s by bucket), box 1 vs box 2 agreement, and what is still running. Commit, back up to the Mac, push to GitHub if auth is set up. Then continue. Stop and report when the list is done or at 5:30 PM.
````

## 21. 2026-12-21T21:21:50.720Z (turn)

````text
Good work, and the right call to continue. Keep Run B, Run C and the stock c=8 repeat as planned. Then the KV ladder, expanded, because plain fp8 changed 36 of 40 long-context outputs.

1. Add a long-context recall test with ground truth (scripts/longctx_recall.py): for each of the 40 long-context turns, insert three seeded lines "NOTE-<n>: reference code <random 10-char code>" into tool-result messages at about 10%, 50% and 90% depth, then append a user message "Reply with only the reference code from NOTE-<k>." (k seeded). Temperature 0, reasoning_effort low, max_tokens 64, one request at a time. Score exact code match; report overall, by context bucket and by needle depth. Same prompts for every dtype.

2. Ladder rungs, one --kv-cache-dtype change each, 5-minute start limit per rung, capacity from the startup log:
   a. bf16 (stock): recall test only (twice, for its noise).
   b. fp8: recall test only.
   c. fp8 + --kv-cache-dtype-skip-layers sliding_window: capacity, accuracy pair, recall. Confirm in the log that the sliding-window layers are not quantized.
   d. fp8_per_token_head: capacity, accuracy pair, recall.
   e. nvfp4: same.
   f. int4_per_token_head: same.
   Skip a rung that errors or silently falls back; log why.

3. Ladder table: dtype x KV capacity, HumanEval+ base/plus, long-context exact match vs BF16 run 1 (floor 31/40), median first divergence, recall accuracy, median decode tok/s by bucket.

4. Pick the recommended config: HumanEval+ within the rule, recall equal to BF16, capacity at least 1.9x BF16, and the highest long-context agreement. If it isn't plain fp8, run it once at the headline concurrency from Runs B/C (tag it by dtype). Then continue with the remaining list (best-config repeat, Run D, c=32, stall diagnostic).

5. Backups: from now on also sync results/_setup/, scripts/ and .git to the Mac at each run boundary.
````

## 22. 2026-12-21T21:42:58.641Z (turn)

````text
Change the ladder start limit from 5 to 12 minutes per rung. A first start with a new KV dtype may compile kernels. Only treat a rung as failed if the server exits, errors, or is still not healthy after 12 minutes. Log the startup time for each rung.
````

## 23. 2026-12-21T22:22:27.728Z (turn)

````text
New plan after the stock repeat. No repeat or limit-finding runs. 12-minute start limit per server; verify every flag in --help first.

1. bf16: recall test once.
2. int4_per_token_head: capacity, accuracy pair, recall.
3. turboquant_4bit_nc: capacity, accuracy pair, recall. If it refuses gpt-oss (hybrid sliding-window/sinks), log the error and try turboquant_k8v4 instead.
4. Better 4-bit option by accuracy (HumanEval+ within the rule, recall equal to BF16, highest long-context agreement): one Workload A run at c=16 (tag kv4bit). If none passes, skip.
5. FP8 KV + CPU KV offloading (find the flag in --help; NVIDIA's gpt-oss recipe calls it SimpleCPUOffload; give it 200 GB of host RAM): Workload A at c=16 (tag fp8kv-cpuoffload). Compare to Run C: cache hit rate, TTFT p90, ITL p90. If the flag doesn't exist or errors, log and skip.
6. Submission snapshot at the first run boundary after 4:00 PM, as specified. Then continue with, in order: fp8 recall test; the best KV format + --kv-cache-dtype-skip-layers for sliding_window plus the first and last layers (capacity, accuracy pair, recall); a single-session check of the MoE backend flashinfer_cutlass against the default (ITL on b77701ed, plus the long-context decode speeds). Stop at 5:15 PM and report.

Insert after step 4, once I confirm the HF token is set on the box (never print or log it):

Speculative decoding test with NVIDIA's EAGLE3 head for gpt-oss-120b. Download nvidia/gpt-oss-120b-Eagle3-v3 (if not accessible, nvidia/gpt-oss-120b-Eagle3-long-context). Config: FP8 KV plus vLLM's speculative decoding option (verify the flag and syntax in --help; start with the draft length the model card recommends). 15-minute limit to get a healthy server; if it fails, log why and move on.

Report, against FP8 KV without the drafter:
- KV capacity with the drafter loaded (what it costs in tokens).
- Acceptance: mean accepted tokens per verification step (from /metrics), overall and by prompt-length bucket.
- Single-request decode tok/s by bucket on the long-context set, and ITL on the one-session replay of b77701ed.
- Output check: exact-match rate vs the FP8 long-context outputs (greedy speculation should stay within the noise floor).
If single-request decode improves, run Workload A at c=8 (tag fp8kv-eagle3) and compare to Run B. Log it as hypothesis / result / verdict. The CPU-offload run moves to after the 4:00 snapshot.
````

## 24. 2026-12-21T22:27:02.093Z (sent while a turn was running)

````text
Reorder. The 4-bit KV work is now the centre. It tests my own KV codec design (OmniStack: Hadamard rotation + 4-bit Lloyd-Max + 1-bit QJL residual) through its closest production implementations. Verify flags in --help; 12-minute start limit per server.

After the stock repeat:
1. bf16: recall test once.
2. turboquant_4bit_nc (Hadamard rotation + Lloyd-Max keys, closest to my codec): capacity, accuracy pair, recall. If it rejects gpt-oss, log the exact error and try turboquant_k8v4.
3. int4_per_token_head (randomized Hadamard + packed INT4): capacity, accuracy pair, recall.
4. Log the residency-model prediction with the measured capacity, then run Workload A at c=16 on the better 4-bit option (tag kv4bit).
5. fp8 + --kv-cache-dtype-skip-layers sliding_window, hypothesis logged first: capacity, accuracy pair, recall.
6. EAGLE3 drafter test, only if I confirm the HF token is set.
Submission snapshot at the first run boundary after 4:00 PM.

For each 4-bit rung, report in three groups:
(a) Scale: KV capacity; the c=16 result if run.
(b) Where it breaks: HumanEval+ base/plus; recall by context bucket and by needle depth; long-context exact match and first-divergence position by bucket (20-32K, 32-64K, 64-120K) against the BF16 noise floor.
(c) Production readiness: startup time, any warnings or fallbacks, decode tok/s by bucket vs BF16 and FP8 (the cost of software dequantization on H100), errors and stability under load.
````

## 25. 2026-12-21T22:48:19.185Z (turn)

````text
Three updates:

1. Recall: use v2 only from here, exactly as run for BF16 (max_tokens 64). Drop v1. Ignore my earlier instructions to raise max_tokens or to drop recall below 36/40: BF16's 32/40 is the baseline. For each rung report v2 by bucket and which prompts flipped relative to BF16.

2. Control for int4: it runs on TRITON_ATTN while BF16 and FP8 ran on FLASH_ATTN, so backend and dtype both changed. After the c=16 run, start stock bf16 with the attention backend forced to Triton (find the flag in --help) and run the long-context set once, cold. Report exact match by bucket vs BF16 run 1 and vs int4, plus TTFT and decode tok/s by bucket. If the backend can't be forced for bf16, log that and move on.

3. TurboQuant failure: well handled. Add one line to its LOG entry on what would make it work: attention-sink and sliding-window support in the TurboQuant attention kernel.

4. Send me the one-line result of the stock c=8 repeat next to Run A (goodput, % good, TTFT p90, ITL p90, cache hit).
````

## 26. 2026-12-21T23:14:29.596Z (sent while a turn was running)

````text
int4 fails the accuracy rule; stopping was correct. Skip the c=16 load run and record the residency prediction as "not tested: config failed the accuracy gate".

Next, in this order:
1. Control: bf16 + --attention-backend TRITON_ATTN: HumanEval+ and the long-context set (no recall). Question: is the int4 drop caused by 4-bit quantization, or by the Triton kernel on gpt-oss (sinks, sliding window)? Report HumanEval+ base/plus, long-context exact match by bucket vs BF16 run 1, and decode tok/s by bucket.
2. fp8 + --kv-cache-dtype-skip-layers sliding_window (hypothesis logged first): capacity, accuracy pair, recall v2. Also run recall v2 on plain fp8 if it fits before 4:00.
3. int4_per_token_head + --kv-cache-dtype-skip-layers sliding_window: capacity, HumanEval+ and long-context only. Hypothesis to log first: keeping the sliding-window layers at full precision recovers part of the accuracy for almost no capacity.

Submission snapshot at the first run boundary after 4:00 PM. After it: a repeat of FP8 KV at c=8, then the EAGLE3 test if I confirm the HF token.

In the ladder table add decode speed as a percentage of BF16 per bucket.
````

## 27. 2026-12-21T23:19:23.353Z (turn)

````text
Updated order (replaces my previous list if you have it). int4 failed the accuracy rule; stopping was correct. Skip the int4 c=16 run and record the residency prediction as "not tested: config failed the accuracy gate".

Before the 4:00 PM snapshot, in this order:
1. Control: bf16 + --attention-backend TRITON_ATTN. Confirm in the startup log that all 36 layers use TRITON_ATTN. Run HumanEval+ and the long-context set (no recall). Question: is the int4 accuracy drop caused by 4-bit quantization or by the Triton kernel on gpt-oss? Report HumanEval+ base/plus, long-context exact match by bucket vs BF16 run 1, decode tok/s by bucket, and the count of Harmony parser warnings.
2. Plain fp8: recall v2 only. Report overall, by bucket, by depth, and recall_flips vs BF16 v2.
3. fp8 + --kv-cache-dtype-skip-layers sliding_window. Log the hypothesis first. Capacity, HumanEval+, long-context set, recall v2.

Snapshot at the first run boundary after 4:00 PM, even if step 3 is unfinished (list it as unfinished).

After the snapshot, continue in this order:
4. fp8 + CPU KV offload at c=16, full 20-minute Workload A. Find the flag in the saved serve help, cap it at 200 GB, log the exact flags. Log the prediction first: (a) prefix-cache hit rate above 90%; (b) TTFT p90 <= 2 s and ITL p90 <= 25 ms. Give a verdict on each separately. Report offloaded and restored blocks if the metrics expose them.
5. int4_per_token_head + skip sliding_window: capacity, HumanEval+, long-context only. Run it only if the step 1 control is clean on BF16. If the control fails, skip this and say so.
6. A repeat of fp8 at c=8.
EAGLE3 only after I confirm the HF token is set.

Same rules: no substitutions, log every flag change, stop and ask if blocked.
````

## 28. 2026-12-21T23:28:35.748Z (turn)

````text
Two things. Do not stop or reorder the current runs for either.

A. Answer now, read-only: what is the stock-vs-stock long-context exact-match count (BF16 run 1 vs BF16 run 2, 40 turns)? Give the number, the two files compared, and the command. I have 31/40 in one place and 32/40 in another and need the correct one.

B. Submission snapshot, at the first run boundary after 4:00 PM. Write results/submission_snapshot.md with every number taken from files, and the source file path next to each table:

1. Load table, Dec 21 runs only: stock c=8 (both runs), fp8 c=8, fp8 c=16. Columns: KV capacity, TTFT p50/p90/p99, ITL p50/p90/p99, output tok/s, prefix-cache hit rate, peak KV use, % requests meeting both targets, goodput, total requests, errors.
2. KV ladder table, one row per config tried: bf16, bf16+TRITON_ATTN, fp8, fp8+skip sliding_window, int4_per_token_head, turboquant_4bit_nc, turboquant_k8v4. Columns: attention backend, startup seconds, KV capacity, HumanEval+ base/plus, long-context exact match overall and by bucket, recall v2 overall / by bucket / by depth, decode tok/s by bucket and as % of BF16. For configs that failed to start, give the exact error line instead.
3. Experiment log: one line per run with hypothesis, change, result, verdict (confirmed / falsified / blocked / not tested). Include the falsified and blocked ones.
4. The 2 failed requests in the fp8 c=8 run: status and error text from the AIPerf records.
5. Unfinished: every planned step not done by the snapshot, in order.

Then: commit, and sync the run folders, LOG.md, configs, scripts and .git to the Mac with backup_run.sh.

C. After the snapshot, in the Mac copy of the repo, create prompts/PROMPTS.md: every prompt I gave you in this session, verbatim and in order, with its timestamp, taken from your session log and not rewritten. Before committing, check the file contains no tokens, keys or passwords, and tell me if you removed anything. Do not push anywhere until I give you the repository URL.

Then continue with steps 4 to 6 as planned.
````

## 29. 2026-12-21T23:29:58.494Z (turn)

````text
In the accuracy table, the long-context row for Stock is wrong. Change "32 (stock run 2)" to "31 (stock run 3)". Source: results/20261221-2053-vllm-box2-bf16cold/accuracy/cmp_run1_vs_run3.json (cold vs cold, which is the fair floor because FP8 also ran cold on a fresh server). Change the footnote to: "Stock run 3 vs run 1 is the run-to-run floor: identical settings on two fresh servers still give different outputs." Re-render table.png. Change nothing else.
````

## 30. 2026-12-21T23:31:33.377Z (turn)

````text
Yes, update explain.md lines 61 and 65–66 to the cold-vs-cold floor: 31 of 40 and median first divergence at token 14, source cmp_run1_vs_run3.json. Rename the column from "Stock run 2" to "Stock run 3" in that table only for the long-context row, or add a note that HumanEval used runs 1 and 2 and long-context used runs 1 and 3. Change nothing else, and keep the control running.
````

## 31. 2026-12-21T23:40:55.597Z (sent while a turn was running)

````text
Update: the long-context check came back clean. On a recall test at 20–120K tokens of context FP8 scores 32/40, same as stock. The wording changes but what it retrieves doesn't, so FP8 KV is the config I'd ship.

I also tried a 4-bit KV cache (3.6× capacity). It fails accuracy, and a control run shows that's the 4-bit precision and not the kernel. Now testing whether CPU cache overflow gets 16 sessions to fit.
````

## 32. 2026-12-22T00:00:01.035Z (sent while a turn was running)

````text
Reviewed, all correct. Three things, none of which should interrupt the offload run:

1. If the offload server is not healthy 12 minutes after start, stop it and retry once with --kv-offloading-size 64, logging the change. If that also fails, record it as blocked and move on.

2. In the snapshot experiment log: row 14 says "~32 sessions resident at 934K tokens". The residency model is KV tokens / 40K per session (FP8 c=8 peaked at 63% of 512,697 over 8 sessions), which gives ~23. Fix it or state the basis you used. In row 6, name the two file pairs, because "cold vs cached" is 30/40 there and 32/40 for run 1 vs run 2.

3. New order after the snapshot: (a) the fp8 c=8 repeat; (b) EAGLE3 if I have confirmed the HF token by then; (c) last, int4_per_token_head + skip sliding_window. For (c) log this prediction first: no rescue, because fp8 + skip showed the drift comes from the full-attention layers (expect HumanEval+ base below 140 and long-context match 0-2 of 40).
````

## 33. 2026-12-22T00:04:05.408Z (turn)

````text
New priority, replacing everything queued after the snapshot (fp8 repeat, EAGLE3, int4 + skip are dropped for today). Do not interrupt the offload run. Start the code work below now, on CPU, while it runs. When it finishes, write the snapshot as specified, then the GPU goes to this study.

GOAL: test my own KV codec (OmniStack: Hadamard rotation + INT4 Lloyd-Max + 1-bit QJL residual, 4.75 bits/element) on gpt-oss-120b, scored on the same tests as today's ladder. Deadline: results table by 5:40 PM PT with whatever is finished.

METHOD: fake quantization inside vLLM. Storage stays BF16 on FLASH_ATTN. Each key and value vector is replaced by dequantize(quantize(x)) just before it is written to the KV cache, on all 36 layers. This emulates accuracy only. Capacity is computed from bits/element, not measured. Speed is not measured.

STEPS
1. Get the codec from my repo: https://github.com/deepsheth3/OmniStack-RS (clone on the Mac). Port its quantize/dequantize to a PyTorch function, following the repo exactly. Do not redesign it. If you cannot access the repo or cannot find the codec, stop and ask at once.
2. QJL is an inner-product estimator. Emulate it as a reconstruction: x_hat = Q(x) + r_hat, where r_hat is the linear form that makes <q, x_hat> equal the repo's estimator for every q. Apply it to keys and values the way the repo does. If the repo's estimator is not linear in q, stop and ask.
3. Unit-test the port on random Gaussian vectors (dim 64): bits/element, relative MSE, and inner-product error with and without the QJL bit. Compare against the repo's own implementation if it runs in under 10 minutes.
4. Patch the installed vLLM where the FLASH_ATTN backend writes key/value to the KV cache. Control it with an env var OMNI_KV_MODE (unset = stock code path). Only pure tensor ops, constants allocated at startup, so CUDA graphs still capture. Save the original file and the diff in patches/. If graph capture fails, find the flag to disable it in the saved --help, log it, and use the same flag for every mode including identity.
5. Modes: identity | int4_uniform (mirror vLLM's int4_per_token_head from its source: Hadamard + uniform 4-bit, per-token-head scale) | omni_noqjl (Hadamard + Lloyd-Max INT4) | omni_full (+ QJL bit).
6. Calibration, if the codec needs fitted codebooks: capture K/V samples in a short run on 4 long-context prompts that are NOT in the 40-turn test set or the recall set, and fit as the repo does. From the same samples report per-layer relative MSE for K and V under each mode.

RUNS, in this order, hypothesis and thresholds logged before each:
 A. identity: long-context set only. Must match BF16 run 1 near the floor (about 31/40). If it does not, stop and tell me.
 B. omni_full: HumanEval+, long-context, recall v2.
 C. omni_noqjl: same three.
 D. int4_uniform: same three. This checks the emulation against the real int4 run (132 / 124, recall 13/40).
Thresholds: PASS = HumanEval+ base >= 146 and recall v2 >= 28/40. FAIL = base <= 140 or recall <= 22/40. Otherwise PARTIAL. Prediction from my Phi-2 result: omni_noqjl beats int4_uniform, and the QJL bit recovers about half of the remaining gap.

LIMITS: if run A is not healthy by 4:50 PM PT, stop and report what blocks it. At 5:40 PM PT report the table with whatever is done: mode, bits/element, implied capacity vs BF16 (computed), HumanEval+ base/plus, long-context match, recall v2 overall / bucket / depth, verdict. Report failures as they are.

AFTER: restore the original vLLM file, verify its checksum, commit everything, back up to the Mac. Same rules as always: no substitutions, log every change, never invent a result.
````

## 34. 2026-12-22T00:09:43.289Z (sent while a turn was running)

````text
This replaces my last two messages about the codec study. There is no early cut-off. Everything queued after the snapshot is dropped for today. Do not interrupt the offload run; start the code now on CPU. When the run ends, write the snapshot, then the GPU goes to this.

GOAL: by 5:40 PM PT, show my own KV codec (OmniStack: Hadamard rotation + INT4 Lloyd-Max + 1-bit QJL residual, 4.75 bits/element) running gpt-oss-120b with the known fixes applied, scored on today's tests.

METHOD: simulated quantization in vLLM. Storage stays BF16 on FLASH_ATTN. Each key/value vector is replaced by dequantize(quantize(x)) just before the KV-cache write, controlled by env var OMNI_KV_MODE (unset = stock path). Accuracy is real; capacity is computed from bits/element; speed is not measured. Pure tensor ops, constants allocated at startup. Save the original file and the diff in patches/.

BUILD
1. Clone https://github.com/deepsheth3/OmniStack-RS on the Mac and port its quantize/dequantize to PyTorch exactly as written. If you cannot access it or cannot find the codec, stop and ask at once.
2. QJL as a reconstruction: x_hat = Q(x) + r_hat, where r_hat is the linear form that reproduces the repo's inner-product estimator for every q.
3. Unit test on Gaussian vectors (dim 64): bits/element, relative MSE, inner-product error with and without QJL.
4. Fix switches:
   - per-layer codebooks: Lloyd-Max fitted per layer, separately for K and V
   - outlier exempt: vectors with norm > 4x the layer median stay BF16 (report the fraction)
   - role split: QJL on keys only / values only / both / none; and lm5 = 5-bit Lloyd-Max without QJL
   - layer protection: the N most sensitive layers stay BF16, counted at 16 bits
5. Modes: identity; int4_uniform (mirror vLLM's int4_per_token_head from its source); omni_repo (the codec exactly as in the repo, no fixes); omni_best (chosen below).

RUN A = identity + capture, one server start. First send 4 long-context prompts that are not in the 40-turn set or the recall set, and capture q/k/v samples per layer from their prefill. Then stop capturing and run the long-context set. Identity must match BF16 run 1 near the floor (about 31/40). If it does not, find out why before going on, and tell me.

OFFLINE SWEEP on the captured samples, no server: per layer and per switch combination, relative MSE on values and relative inner-product error <q,k> on keys. omni_best = the combination with the lowest error under 5.5 average bits/element, with N=4 protected layers chosen by the error ranking. Log the table and the choice before any accuracy run.

RUNS, hypothesis and thresholds logged first:
B. omni_best: HumanEval+, long-context, recall v2.
C. omni_repo: the same three. This shows what the fixes bought.
D. int4_uniform: recall v2 only. This checks the simulation against the real int4 run (13/40).
E. If B passes: remove one fix at a time (layer protection first), recall v2 + HumanEval+, to find the cheapest config that still passes. If B fails: N=8 protected layers, then lm5 everywhere, recall v2 only.
PASS = HumanEval+ base >= 146 and recall v2 >= 28/40. FAIL = base <= 140 or recall <= 22/40. Otherwise PARTIAL.

REPORT at 5:40 PM PT with whatever is done. Per mode: exact switches, bits/element, computed capacity vs BF16, HumanEval+ base/plus, long-context match, recall v2 (overall / bucket / depth), verdict. Include the per-layer error table. Report failures as they are. Then restore the original vLLM file, verify its checksum, commit, back up. Same rules: follow this exactly, log every change, never invent a result.
````

## 35. 2026-12-22T00:17:14.956Z (turn)

````text
Add run F, to start right after run B and before C, D and E:
F. REAL packed storage, no simulation, stock vLLM file: --kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers <the 4 most sensitive layers from the offline sweep, as layer indices>. Report measured KV capacity, HumanEval+ base/plus, recall v2, and decode tok/s by bucket. Hypothesis to log first: protecting the layers the sweep ranks worst recovers most of the int4 accuracy loss at under 15% capacity cost. If B and F leave no time before 5:40 PM PT, C, D and E run after the report.
````

