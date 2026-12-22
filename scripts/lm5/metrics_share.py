"""Share of request time in prefill vs decode (and queue), from vLLM Prometheus snapshots before/after a load run.
Uses the *_seconds_sum counters of vllm:request_queue_time / request_prefill_time / request_decode_time (after - before).
Usage: metrics_share.py <run_dir> [<run_dir> ...]"""
import re, sys

def sums(path):
    out = {}
    for line in open(path):
        m = re.match(r'(vllm:request_(?:queue|prefill|decode)_time_seconds_(?:sum|count))\{[^}]*\}\s+([0-9.eE+-]+)', line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out

for d in sys.argv[1:]:
    a, b = sums(f"{d}/metrics_before.txt"), sums(f"{d}/metrics_after.txt")
    dl = {k: b.get(k, 0) - a.get(k, 0) for k in b}
    q, p, dc = (dl.get(f"vllm:request_{x}_time_seconds_sum", 0) for x in ("queue", "prefill", "decode"))
    n = dl.get("vllm:request_decode_time_seconds_count", 0)
    tot = q + p + dc
    print(f"{d.rstrip('/').split('/')[-1]}: requests {n:.0f}; per request queue {q/n:.2f} s, prefill {p/n:.2f} s, decode {dc/n:.2f} s; "
          f"share queue {q/tot:.0%} prefill {p/tot:.0%} decode {dc/tot:.0%}")
