"""Replay ONE Workload A session turn by turn and report per-turn prefix-cache hits from /metrics deltas.
Not a benchmark. Usage: prefix_cache_check.py <engine: vllm|sglang> <port> <session.jsonl> <out_prefix>
Writes <out_prefix>.tsv. 'ideal' = previous turn's prompt tokens / this turn's prompt tokens
(the most a prefix cache could reuse if the rendered prompt only grows by appending).
hit_rate = cached / (cached + computed) prompt tokens from counter deltas:
  vllm:   hits = vllm:prefix_cache_hits_total, queried = vllm:prefix_cache_queries_total
  sglang: hits = sglang:realtime_tokens_total{mode="prefill_cache"},
          queried = hits + sglang:realtime_tokens_total{mode="prefill_compute"}
SGLang updates realtime_tokens_total on its log interval, so we poll /metrics until the counters
account for this turn's prompt (or 30 s pass)."""
import json, re, sys, time, urllib.request

engine, port, path, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
base = f"http://localhost:{port}"


def series(text, name, label=None):
    tot = 0.0
    for labels, v in re.findall(rf"^{re.escape(name)}(\{{[^}}]*\}})? ([0-9.e+-]+)$", text, re.M):
        if label is None or label in (labels or ""):
            tot += float(v)
    return tot


def scrape():
    t = urllib.request.urlopen(f"{base}/metrics", timeout=30).read().decode()
    if engine == "vllm":
        return series(t, "vllm:prefix_cache_hits_total"), series(t, "vllm:prefix_cache_queries_total")
    hit = series(t, "sglang:realtime_tokens_total", 'mode="prefill_cache"')
    comp = series(t, "sglang:realtime_tokens_total", 'mode="prefill_compute"')
    return hit, hit + comp


def send(body):
    body = dict(body, stream=False)  # usage + simpler parsing; generation length is unchanged
    body.pop("stream_options", None)
    req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


prev_prompt = None
turns = [json.loads(l) for l in open(path)]
with open(f"{out}.tsv", "w") as f:
    f.write("turn\tprompt_tokens\tcompletion_tokens\tmax_tokens\tcached_tokens_metric\tqueried_tokens_metric"
            "\thit_rate\tideal\tusage_cached_tokens\tlatency_s\n")
    for i, body in enumerate(turns):
        h0, q0 = scrape(); t = time.time()
        r = send(body)
        dt = time.time() - t
        pt = r["usage"]["prompt_tokens"]; ct = r["usage"]["completion_tokens"]
        deadline = time.time() + 30
        while True:
            time.sleep(0.5)
            h1, q1 = scrape()
            if q1 - q0 >= pt or time.time() > deadline:
                break
        hit, q = h1 - h0, q1 - q0
        ucached = ((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
        ideal = (prev_prompt / pt) if prev_prompt else 0.0
        rate = hit / q if q else float("nan")
        f.write(f"{i}\t{pt}\t{ct}\t{body['max_tokens']}\t{hit:.0f}\t{q:.0f}\t{rate:.3f}\t{ideal:.3f}\t{ucached}\t{dt:.2f}\n"); f.flush()
        print(f"turn {i:3d} prompt {pt:6d} out {ct:5d}/{body['max_tokens']:5d} queried {q:7.0f} hit {rate:6.1%} "
              f"ideal {ideal:6.1%} usage_cached {ucached} {dt:5.2f}s", flush=True)
        prev_prompt = pt
