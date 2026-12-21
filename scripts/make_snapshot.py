"""Write results/submission_snapshot.md from result files (every table lists its sources).
Usage: make_snapshot.py <repo_dir> <experiment_log.md> <unfinished.md> <out.md>"""
import glob, json, os, re, statistics as st, sys, datetime as dt

T, LOGMD, UNF, OUT = sys.argv[1:5]
R = f"{T}/results"
BK = ("20-32K", "32-64K", "64-120K")


def j(p): return json.load(open(p))
def jl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def kvcap(run):
    for f in (f"{run}/ladder_start.txt", f"{run}/server.log"):
        if os.path.exists(f):
            m = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", open(f).read())
            if m:
                return m[-1]
    return "-"


def backend(run):
    m = re.findall(r"attention \|\s+(\d+) \| ([^|]+?)\s*\|", open(f"{run}/server.log").read()) if os.path.exists(f"{run}/server.log") else []
    return "; ".join(f"{n} layers {b}" for n, b in m) or "-"


out = [f"# Submission snapshot (box 2, 2026-12-21), written {dt.datetime.utcnow():%Y-%m-%d %H:%M} UTC\n",
       "gpt-oss-120b, vLLM 0.35.0, 1x H100 80GB HBM3 (box 2, driver 620.70.10). Workload A: Open-SWE session replay "
       "(306 sessions, seeded order), closed loop, no think time, 131,072 max context, 20-minute window, fresh server per run. "
       "SLO targets: TTFT <= 2,000 ms and ITL <= 25 ms per request (goodput) and at p90.\n"]

# 1. Load table
LOAD = [("Stock BF16 KV, c=8 (Run A)", "20261221-2028-vllm-box2-workloadA-c8"),
        ("Stock BF16 KV, c=8 (repeat)", "20261221-2201-vllm-box2-repeat-workloadA-c8"),
        ("FP8 KV, c=8 (Run B)", "20261221-2114-vllm-fp8kv-workloadA-c8"),
        ("FP8 KV, c=16 (Run C)", "20261221-2138-vllm-fp8kv-workloadA-c16")]
out.append("## 1. Load table (Dec 21, box 2)\n")
out.append("| Config | KV capacity (tokens) | TTFT p50 / p90 / p99 (ms) | ITL p50 / p90 / p99 (ms) | Output tok/s | Prefix-cache hit "
           "| Peak KV use | % requests meeting both targets | Goodput (req/s) | Requests | Errors |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")
for name, run in LOAD:
    s = j(f"{R}/{run}/summary.json")
    out.append(f"| {name} | {kvcap(f'{R}/{run}')} | {s['ttft_p50_ms']:,.0f} / {s['ttft_p90_ms']:,.0f} / {s['ttft_p99_ms']:,.0f} "
               f"| {s['itl_p50_ms']:.1f} / {s['itl_p90_ms']:.1f} / {s['itl_p99_ms']:.1f} | {s['output_tokens_per_s']:,.0f} "
               f"| {s['prefix_cache_hit_rate']:.1%} | {s['kv_usage_peak']:.1%} "
               f"| {100 * s['good_request_count'] / s['requests_completed']:.1f}% ({s['good_request_count']:.0f}/{s['requests_completed']:.0f}) "
               f"| {s['goodput_req_per_s']:.3f} | {s['requests_completed']:,.0f} | {s['error_records']} |")
out.append("\nSources: " + "; ".join(f"results/{run}/summary.json (KV capacity: results/{run}/server.log)" for _, run in LOAD) + "\n")

# 2. KV ladder
REF = f"{R}/20261221-2003-vllm-box2-step3/accuracy"
BASE = {}
for r in jl(f"{REF}/longctx_bf16_run1.jsonl"):
    BASE.setdefault(BK[0] if r["prompt_tokens"] < 32000 else (BK[1] if r["prompt_tokens"] < 64000 else BK[2]), []).append(r["decode_tok_s"])
BASE = {k: st.median(v) for k, v in BASE.items()}


def he(p):
    if not os.path.exists(p): return "-"
    e = j(p)["eval"]
    return f"{sum(v[0]['base_status'] == 'pass' for v in e.values())} / " \
           f"{sum(v[0]['base_status'] == 'pass' and v[0]['plus_status'] == 'pass' for v in e.values())}"


def lcb(ref, test):
    import subprocess
    if not os.path.exists(test): return "-"
    o = subprocess.run(["/workspace/envs/bench/bin/python", "-I", f"{T}/scripts/lc_by_bucket.py", ref, test,
                        "/workspace/models/gpt-oss-120b"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    d = json.loads(o)
    tot = sum(int(d[k]["exact"].split("/")[0]) for k in d); n = sum(int(d[k]["exact"].split("/")[1]) for k in d)
    return f"{tot}/{n} ({' / '.join(d[k]['exact'] for k in BK if k in d)})"


def rec(p):
    if not os.path.exists(p): return "-"
    r = j(p)
    return f"{r['overall']} (bucket {' / '.join(r['by_bucket'][k] for k in BK)}; depth 0.1/0.5/0.9 " \
           f"{' / '.join(r['by_depth'][k] for k in ('0.1', '0.5', '0.9'))})"


def dec(p):
    d = {}
    for r in jl(p):
        d.setdefault(BK[0] if r["prompt_tokens"] < 32000 else (BK[1] if r["prompt_tokens"] < 64000 else BK[2]), []).append(r["decode_tok_s"])
    if not d: return "-"
    m = {k: st.median(v) for k, v in d.items()}
    return " / ".join(f"{m[k]:.0f} ({100 * m[k] / BASE[k]:.0f}%)" for k in BK if k in m)


def startup(run):
    f = f"{run}/ladder_start.txt"
    m = re.findall(r"startup_s=(\d+)", open(f).read()) if os.path.exists(f) else []
    return m[0] if m else "-"


lad = {os.path.basename(p).split("-kvladder-")[1]: p for p in sorted(glob.glob(f"{R}/*-vllm-kvladder-*"))}
ref1 = f"{REF}/longctx_bf16_run1.jsonl"
fa = f"{R}/20261221-2103-vllm-fp8kv-accuracy"
rows = [
    ("bf16 (stock)", backend(f"{R}/20261221-2003-vllm-box2-step3"), startup(lad.get("bf16", "")) + " (rung bf16; first start on box: 309)",
     kvcap(f"{R}/20261221-2003-vllm-box2-step3"),
     f"{he(f'{REF}/humaneval_bf16_run1-sanitized_eval_results.json')}; {he(f'{REF}/humaneval_bf16_run2-sanitized_eval_results.json')}",
     lcb(ref1, f"{R}/20261221-2053-vllm-box2-bf16cold/accuracy/longctx_bf16_run3.jsonl") + " = cold-vs-cold floor (run 3)",
     rec(f"{lad['bf16-r2']}/accuracy/recall_bf16-r2_v2.json") if "bf16-r2" in lad else "-", dec(ref1)),
]
if "bf16-triton" in lad:
    p = lad["bf16-triton"]
    rows.append(("bf16 + TRITON_ATTN (control)", backend(p), startup(p), kvcap(p), he(f"{p}/accuracy/humaneval_bf16-triton-sanitized_eval_results.json"),
                 lcb(ref1, f"{p}/accuracy/longctx_bf16-triton.jsonl"), "not run", dec(f"{p}/accuracy/longctx_bf16-triton.jsonl")))
rows.append(("fp8", backend(fa), startup(lad["fp8"]) if "fp8" in lad else "-", kvcap(fa), he(f"{fa}/accuracy/humaneval_fp8kv-sanitized_eval_results.json"),
             lcb(ref1, f"{fa}/accuracy/longctx_fp8kv.jsonl"), rec(f"{lad['fp8']}/accuracy/recall_fp8_v2.json") if "fp8" in lad else "-",
             dec(f"{fa}/accuracy/longctx_fp8kv.jsonl")))
for label, name in (("fp8-skipswa", "fp8 + skip sliding_window"), ("int4_per_token_head", "int4_per_token_head"),
                    ("turboquant_4bit_nc", "turboquant_4bit_nc"), ("turboquant_k8v4", "turboquant_k8v4")):
    p = lad.get(label)
    if not p:
        rows.append((name, "not run yet", "-", "-", "-", "-", "-", "-")); continue
    st_txt = open(f"{p}/ladder_start.txt").read() if os.path.exists(f"{p}/ladder_start.txt") else ""
    if "RUNG FAILED" in st_txt:
        err = [l for l in open(f"{p}/server.log") if l.startswith("ValueError: No valid attention backend")]
        rows.append((name, "none (failed to start)", startup(p), "FAILED: " + (err[0].strip() if err else "see server.log"), "-", "-", "-", "-"))
        continue
    a = f"{p}/accuracy"
    rows.append((name, backend(p), startup(p), kvcap(p), he(f"{a}/humaneval_{label}-sanitized_eval_results.json"),
                 lcb(ref1, f"{a}/longctx_{label}.jsonl"), rec(f"{a}/recall_{label}_v2.json"), dec(f"{a}/longctx_{label}.jsonl")))
out.append("## 2. KV ladder (one --kv-cache-dtype / backend change per row; accuracy vs BF16 run 1)\n")
out.append("| Config | Attention backend | Startup (s) | KV capacity (tokens) | HumanEval+ base / plus (of 164) | Long-context exact match vs BF16 run 1 "
           "(20-32K / 32-64K / 64-120K) | Recall v2 overall (bucket; depth) | Median decode tok/s 20-32K / 32-64K / 64-120K (% of BF16) |")
out.append("|---|---|---|---|---|---|---|---|")
for r in rows:
    out.append("| " + " | ".join(str(x) for x in r) + " |")
out.append("\nSources: BF16 reference results/20261221-2003-vllm-box2-step3/accuracy/ (HumanEval runs 1-2, longctx_bf16_run1.jsonl); "
           "floor results/20261221-2053-vllm-box2-bf16cold/accuracy/ (cmp_run1_vs_run3.json); FP8 accuracy "
           "results/20261221-2103-vllm-fp8kv-accuracy/accuracy/; ladder rungs results/*-vllm-kvladder-<label>/ (ladder_start.txt, "
           "server.log, accuracy/). Recall v2 = configs/recall_prompts.sha256 (v2 line), needles configs/longctx_recall_needles_v2.tsv. "
           "Exact match by bucket computed with scripts/lc_by_bucket.py. BF16 recall v1 (as first specified) 18/40 is in LOG.md.\n")

# 3. Experiment log
out.append("## 3. Experiment log (hypothesis / change / result / verdict)\n")
out.append(open(LOGMD).read().strip() + "\n\nFull entries: LOG.md.\n")

# 4. Failed requests in FP8 c=8
out.append("## 4. The 2 failed requests in the FP8 c=8 run (Run B)\n")
src = glob.glob(f"{R}/20261221-2114-vllm-fp8kv-workloadA-c8/aiperf/**/profile_export.jsonl", recursive=True)[0]
out.append("| Session | Turn | Phase | Error type | Error code | Error text |")
out.append("|---|---|---|---|---|---|")
for l in open(src):
    r = json.loads(l)
    if r.get("error"):
        md, e = r["metadata"], r["error"]
        out.append(f"| {md['conversation_id']} | {md['turn_index']} | {md['benchmark_phase']} | {e.get('type')} | {e.get('code')} | {e.get('message')} |")
out.append(f"\nSource: {os.path.relpath(src, T)}. The server answered both (no HTTP error code recorded); AIPerf rejected them because no "
           "parsed content arrived (likely a forced-length output cut inside a tool call, so the parser emitted nothing). "
           "session_000011 turn 3 also failed the same way in box 1's stock c=8 run.\n")

# 5. Unfinished
out.append("## 5. Unfinished at snapshot time (in order)\n")
out.append(open(UNF).read().strip() + "\n")
open(OUT, "w").write("\n".join(out) + "\n")
print(f"wrote {OUT}")
