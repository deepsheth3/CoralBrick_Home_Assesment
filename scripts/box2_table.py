"""Box-2 comparison table: every *-vllm-*-workloadA-* run on box 2 (after 20:00 UTC 2026-12-21) vs the box-2 stock baseline.
Usage: box2_table.py <results_dir> [baseline_run_folder]"""
import glob, json, os, sys

R = sys.argv[1]
base_name = sys.argv[2] if len(sys.argv) > 2 else "20261221-2028-vllm-box2-workloadA-c8"
runs = sorted(p for p in glob.glob(f"{R}/2026122[1-9]-*-vllm-*-workloadA-c*") if os.path.basename(p) >= "20261221-2000"
              and os.path.exists(f"{p}/summary.json"))
S = {os.path.basename(p): json.load(open(f"{p}/summary.json")) for p in runs}
b = S.get(base_name)


def d(v, ref, fmt="{:,.0f}", rel=True):
    if v is None:
        return "-"
    s = fmt.format(v)
    if ref and b is not None and ref in b and b[ref] and rel:
        s += f" ({(v / b[ref] - 1) * 100:+.0f}%)"
    return s


print("| Run | c | Requests (errors) | Goodput req/s | % good | TTFT p50 / p90 / p99 (ms) | ITL p50 / p90 / p99 (ms) "
      "| Output tok/s | Cache hit | Peak KV | Preemptions |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, s in S.items():
    tag = name.split("-vllm-")[1].rsplit("-workloadA-", 1)[0]
    c = name.rsplit("-c", 1)[1]
    good = 100 * s["good_request_count"] / s["requests_completed"]
    print(f"| {tag}{' (baseline)' if name == base_name else ''} | {c} | {s['requests_completed']:,.0f} ({s['error_records']}) "
          f"| {d(s['goodput_req_per_s'], 'goodput_req_per_s', '{:.3f}')} | {good:.0f}% "
          f"| {s['ttft_p50_ms']:,.0f} / {d(s['ttft_p90_ms'], 'ttft_p90_ms')} / {s['ttft_p99_ms']:,.0f} "
          f"| {s['itl_p50_ms']:.1f} / {d(s['itl_p90_ms'], 'itl_p90_ms', '{:.1f}')} / {s['itl_p99_ms']:.1f} "
          f"| {d(s['output_tokens_per_s'], 'output_tokens_per_s')} | {s['prefix_cache_hit_rate']:.1%} | {s['kv_usage_peak']:.0%} "
          f"| {s['preemptions']:.0f} |")
print(f"\n(Percentages in parentheses: change vs {base_name}.)")
