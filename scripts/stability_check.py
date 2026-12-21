"""Stability + true SWA peak for one SGLang run. Usage: stability_check.py <run_dir> [swa_pool_tokens]
- SWA usage from the scheduler's own per-batch log lines ("window_127 token usage"), finer than /metrics.
- GPU-idle stretches: >= 20 s of consecutive nvidia-smi samples < 10% util, inside the measured window, with the number
  of AIPerf requests outstanding (sent, not finished) at the stretch midpoint.
- Requests with TTFT > 60 s.
Stable = no idle stretch with requests outstanding and no TTFT > 60 s. Writes <run_dir>/stability.json."""
import csv, datetime as dt, glob, json, re, sys

run = sys.argv[1]
pool = int(sys.argv[2]) if len(sys.argv) > 2 else None
ts = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()

# scheduler log
swa, full = [], []
pat = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) PID\d+\] (Prefill|Decode) batch.*?full token usage: ([0-9.]+).*?"
                 r"window_127 token usage: ([0-9.]+)")
for line in open(f"{run}/server.log"):
    m = pat.search(line)
    if m:
        t = ts(m.group(1))
        full.append((float(m.group(3)), t, m.group(2)))
        swa.append((float(m.group(4)), t, m.group(2)))

# aiperf records
recs = []
for l in open(glob.glob(f"{run}/aiperf/**/profile_export.jsonl", recursive=True)[0]):
    r = json.loads(l)
    md = r["metadata"]
    if md["benchmark_phase"] != "profiling":
        continue
    recs.append((md["request_start_ns"] / 1e9, md["request_end_ns"] / 1e9,
                 r.get("metrics", {}).get("time_to_first_token", {}).get("value")))
w0, w1 = min(r[0] for r in recs), max(r[1] for r in recs)
slow = sorted([r for r in recs if r[2] and r[2] > 60000], key=lambda r: -r[2])

# GPU idle stretches inside the window
gpu = []
for row in csv.reader(open(f"{run}/gpu_util.csv")):
    if row and row[1].strip()[:1].isdigit():
        gpu.append((ts(row[0].strip()[:19].replace("/", "-")), int(row[1].split()[0])))
stretches, start = [], None
for t, u in gpu:
    if u < 10 and start is None:
        start = t
    elif u >= 10 and start is not None:
        if t - start >= 20 and w0 <= start <= w1:
            mid = (start + t) / 2
            stretches.append({"start_utc": dt.datetime.utcfromtimestamp(start).strftime("%H:%M:%S"),
                              "seconds": round(t - start),
                              "requests_outstanding": sum(1 for r in recs if r[0] <= mid <= r[1])})
        start = None
bad = [s for s in stretches if s["requests_outstanding"] > 0]

peak = max(swa) if swa else (None, None, None)
out = {
    "swa_usage_peak_scheduler": peak[0],
    "swa_usage_peak_time_utc": dt.datetime.utcfromtimestamp(peak[1]).strftime("%H:%M:%S") if peak[1] else None,
    "swa_usage_peak_batch": peak[2],
    "swa_peak_tokens": round(peak[0] * pool) if pool and peak[0] is not None else None,
    "full_usage_peak_scheduler": max(full)[0] if full else None,
    "scheduler_batch_lines": len(swa),
    "gpu_idle_stretches_in_window": stretches,
    "idle_stretches_with_requests_outstanding": len(bad),
    "requests_ttft_over_60s": len(slow),
    "max_ttft_s": round(max((r[2] for r in recs if r[2]), default=0) / 1000, 1),
    "stable": not bad and not slow,
}
json.dump(out, open(f"{run}/stability.json", "w"), indent=2)
print(json.dumps(out, indent=2))
