"""Build results/baseline.md table from the six run summaries. Usage: baseline_table.py <results_dir>"""
import glob, json, sys
rows = []
for p in sorted(glob.glob(f"{sys.argv[1]}/*-workloadA-c*/summary.json")):
    s = json.load(open(p))
    eng = "vLLM" if "-vllm-" in s["run"] else "SGLang"
    c = int(s["run"].rsplit("-c", 1)[1])
    rows.append((0 if eng == "vLLM" else 1, c, eng, s))
rows.sort()
f = lambda v, d=0: "-" if v is None else f"{v:,.{d}f}"
print("| Engine | Sessions (c) | Requests (errors) | Sessions completed | Goodput req/s (good/total) | TTFT p50 / p90 / p99 (ms) "
      "| ITL p50 / p90 / p99 (ms) | Output tok/s | Prefix-cache hit | Peak KV | Preemptions / retractions | p90 SLOs met |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, c, eng, s in rows:
    pre = f(s.get("preemptions")) if eng == "vLLM" else f(s.get("retracted_peak_gauge"))
    print(f"| {eng} | {c} | {f(s['requests_completed'])} ({s['error_records']}) | {s['sessions_fully_completed']} "
          f"| {f(s['goodput_req_per_s'], 3)} ({f(s['good_request_count'])}/{f(s['requests_completed'])}) "
          f"| {f(s['ttft_p50_ms'])} / {f(s['ttft_p90_ms'])} / {f(s['ttft_p99_ms'])} "
          f"| {f(s['itl_p50_ms'], 1)} / {f(s['itl_p90_ms'], 1)} / {f(s['itl_p99_ms'], 1)} | {f(s['output_tokens_per_s'])} "
          f"| {s['prefix_cache_hit_rate']:.1%} | {s['kv_usage_peak']:.1%} | {pre} | {'yes' if s['slo_met_p90'] else 'no'} |")
