"""Summarize one Workload A baseline run folder. Usage: summarize_run.py <run_dir> <order.tsv>
Prints a JSON summary and writes <run_dir>/summary.json.
Sessions: records carry conversation_id "session_%06d" = position in the loaded (seeded) order, and turn_index
(session_num is a per-phase request counter, not a session id). A session counts as fully completed if every one of
its turns has a successful PROFILING record (sessions begun in warmup can't count)."""
import csv, glob, json, os, re, sys
from collections import defaultdict

run, order_path = sys.argv[1], sys.argv[2]
A = f"{run}/aiperf"
agg = json.load(open(glob.glob(f"{A}/**/profile_export_aiperf.json", recursive=True)[0]))
order = [int(r["turns"]) for r in csv.DictReader(open(order_path), delimiter="\t")]


def m(key, stat="avg"):
    v = agg.get(key)
    return None if not isinstance(v, dict) else v.get(stat)


# --- per-request records -> sessions
recs = [json.loads(l) for l in open(glob.glob(f"{A}/**/profile_export.jsonl", recursive=True)[0])]
ok_turns, bad_index, errors, prof = defaultdict(set), 0, 0, 0
for r in recs:
    md = r["metadata"]
    if md.get("benchmark_phase") != "profiling":
        continue
    prof += 1
    if r.get("error"):
        errors += 1
        continue
    s, t = int(md["conversation_id"].rsplit("_", 1)[1]), md["turn_index"]
    if t >= order[s % len(order)]:
        bad_index += 1  # mapping check: a turn index beyond the session's length means session_num != order position
    ok_turns[s].add(t)
full = [s for s, ts in ok_turns.items() if len(ts) == order[s % len(order)]]

# --- server metrics (AIPerf export covers the profiling phase only)
sm = json.load(open(glob.glob(f"{A}/**/server_metrics_export.json", recursive=True)[0]))["metrics"]


def sstat(name, stat, label=None):
    met = sm.get(name)
    if not met:
        return None
    vals = [s["stats"].get(stat) for s in met["series"]
            if s.get("stats") and (label is None or label in json.dumps(s.get("labels", {})))]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


eng = "vllm" if "-vllm-" in os.path.basename(run) else "sglang"
if eng == "vllm":
    hits, queries = sstat("vllm:prefix_cache_hits", "total"), sstat("vllm:prefix_cache_queries", "total")
    server = {"prefix_cache_hit_rate": hits / queries if hits is not None and queries else None,
              "kv_usage_peak": sstat("vllm:kv_cache_usage_perc", "max"),
              "preemptions": sstat("vllm:num_preemptions", "total"),
              "waiting_peak": sstat("vllm:num_requests_waiting", "max")}
else:
    c = sstat("sglang:realtime_tokens", "total", "prefill_cache")
    p = sstat("sglang:realtime_tokens", "total", "prefill_compute")
    server = {"prefix_cache_hit_rate": c / (c + p) if c is not None and p is not None and (c + p) else None,
              "kv_usage_peak": sstat("sglang:token_usage", "max"),
              "swa_usage_peak": sstat("sglang:swa_token_usage", "max"),
              "retracted_peak_gauge": sstat("sglang:num_retracted_reqs", "max"),
              "queue_peak": sstat("sglang:num_queue_reqs", "max")}

gpu = [float(x[1].strip().split()[0]) for x in csv.reader(open(f"{run}/gpu_util.csv")) if x and x[1].strip()[:1].isdigit()]
out = {
    "run": os.path.basename(run),
    "aiperf_exit_status": open(f"{run}/run_status.txt").read().strip() if os.path.exists(f"{run}/run_status.txt") else None,
    "requests_completed": m("completed_request_count"),
    "profiling_records": prof, "error_records": errors,
    "error_rate_pct": m("request_error_rate"),
    "osl_mismatch_count": m("osl_mismatch_count"),
    "sessions_with_profiling_records": len(ok_turns), "sessions_fully_completed": len(full),
    "session_positions_measured": sorted(ok_turns),
    "session_mapping_violations": bad_index,
    "goodput_req_per_s": m("goodput"), "good_request_count": m("good_request_count"),
    **{f"ttft_{p}_ms": m("time_to_first_token", p) for p in ("p50", "p90", "p99")},
    **{f"itl_{p}_ms": m("inter_token_latency", p) for p in ("p50", "p90", "p99")},
    "output_tokens_per_s": m("output_token_throughput"), "requests_per_s": m("request_throughput"),
    "benchmark_duration_s": m("benchmark_duration"),
    "isl_p50": m("input_sequence_length", "p50"), "osl_p50": m("output_sequence_length", "p50"),
    "slo_met_p90": (m("time_to_first_token", "p90") or 1e9) <= 2000 and (m("inter_token_latency", "p90") or 1e9) <= 25,
    **server,
    "gpu_util_mean_pct": sum(gpu) / len(gpu) if gpu else None,
}
json.dump(out, open(f"{run}/summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
