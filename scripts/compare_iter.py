"""Before/after table for SGLang SWA-ratio iterations. Usage: compare_iter.py <results_dir>
Rows: label, run folder, SWA pool tokens, optional first-N-seconds cut (to compare the 0.1 run before its stall)."""
import glob, json, re, statistics as st, subprocess, sys

R = sys.argv[1]
ROWS = [("c=8 baseline (0.8)", "20261221-0519-sglang-workloadA-c8", 109362, None),
        ("c=8 ratio 0.1, first 600 s", "20261221-0614-sglang-swa0.1-workloadA-c8", 22369, 600),
        ("c=8 baseline (0.8), first 600 s", "20261221-0519-sglang-workloadA-c8", 109362, 600),
        ("c=8 ratio 0.2", "20261221-0702-sglang-swa0.2-workloadA-c8", 41010, None),
        ("c=32 baseline (0.8)", "20261221-0542-sglang-workloadA-c32", 109362, None),
        ("c=32 ratio 0.2", "20261221-0725-sglang-swa0.2-workloadA-c32", 41010, None)]
q = lambda a, p: sorted(a)[min(len(a) - 1, int(p * len(a)))]


def records(run):
    out = []
    for l in open(glob.glob(f"{R}/{run}/aiperf/**/profile_export.jsonl", recursive=True)[0]):
        r = json.loads(l)
        md, m = r["metadata"], r.get("metrics", {})
        if md["benchmark_phase"] != "profiling" or r.get("error"):
            continue
        out.append((md["request_start_ns"] / 1e9, m["time_to_first_token"]["value"],
                    m.get("inter_token_latency", {}).get("value"), m["output_sequence_length"]["value"]))
    return out


def sched(run, t0=None, t1=None):
    pat = re.compile(r"^\[(\S+ \S+) PID\d+\] (?:Prefill|Decode) batch.*?full token usage: ([0-9.]+).*?window_127 token usage: ([0-9.]+)")
    swa = []
    import datetime as dt
    for line in open(f"{R}/{run}/server.log"):
        m = pat.search(line)
        if m:
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
            if (t0 is None or t >= t0) and (t1 is None or t <= t1):
                swa.append(float(m.group(3)))
    return max(swa) if swa else None


def gauges(run):
    sm = json.load(open(glob.glob(f"{R}/{run}/aiperf/**/server_metrics_export.json", recursive=True)[0]))["metrics"]
    g = lambda n: sm[n]["series"][0]["stats"]["avg"]
    return g("sglang:num_running_reqs"), g("sglang:num_queue_reqs")


hdr = ("| Run | Requests | Goodput req/s | % good | TTFT p50 / p90 / p99 (ms) | ITL p50 / p90 / p99 (ms) | Output tok/s "
       "| Cache hit | Full-pool peak | SWA peak (scheduler log) | Running / queued avg | Retractions | TTFT > 60 s |")
print(hdr); print("|" + "---|" * hdr.count("|")[:-1] if False else "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for label, run, pool, cut in ROWS:
    recs = records(run)
    t0 = min(r[0] for r in recs)
    s = json.load(open(f"{R}/{run}/summary.json"))
    retr = int(subprocess.run(["grep", "-c", "Retract requests", f"{R}/{run}/server.log"], capture_output=True, text=True).stdout.strip() or 0)
    if cut:
        recs = [r for r in recs if r[0] - t0 < cut]
        tt = [r[1] for r in recs]; it = [r[2] for r in recs if r[2] is not None]
        good = sum(1 for r in recs if r[1] <= 2000 and (r[2] is None or r[2] <= 25))
        swa = sched(run, t0, t0 + cut)
        print(f"| {label} | {len(recs)} | - | {100*good/len(recs):.0f}% | {q(tt,.5):,.0f} / {q(tt,.9):,.0f} / {q(tt,.99):,.0f} "
              f"| {q(it,.5):.1f} / {q(it,.9):.1f} / {q(it,.99):.1f} | {sum(r[3] for r in recs)/cut:,.0f} | - | - "
              f"| {swa:.0%} ({swa*pool:,.0f} tok) | - | - | {sum(1 for r in recs if r[1] > 60000)} |")
        continue
    run_avg, q_avg = gauges(run)
    swa = sched(run)
    print(f"| {label} | {s['requests_completed']:,.0f} | {s['goodput_req_per_s']:.3f} | {100*s['good_request_count']/s['requests_completed']:.0f}% "
          f"| {s['ttft_p50_ms']:,.0f} / {s['ttft_p90_ms']:,.0f} / {s['ttft_p99_ms']:,.0f} "
          f"| {s['itl_p50_ms']:.1f} / {s['itl_p90_ms']:.1f} / {s['itl_p99_ms']:.1f} | {s['output_tokens_per_s']:,.0f} "
          f"| {s['prefix_cache_hit_rate']:.1%} | {s['kv_usage_peak']:.0%} | {swa:.0%} ({swa*pool:,.0f} tok) "
          f"| {run_avg:.1f} / {q_avg:.1f} | {retr} | {sum(1 for r in recs if r[1] > 60000)} |")
