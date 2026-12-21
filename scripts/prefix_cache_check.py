"""Replay ONE Workload A session turn by turn and report per-turn prefix-cache hits from /metrics deltas.
Not a benchmark. Usage: prefix_cache_check.py <engine: vllm|sglang> <port> <session.jsonl> <out_prefix>
Writes <out_prefix>.tsv. 'ideal' = previous turn's prompt tokens / this turn's prompt tokens
(the most a prefix cache could reuse if the rendered prompt only grows by appending)."""
import json, re, sys, time, urllib.request

engine, port, path, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
base = f"http://localhost:{port}"
METRICS = {  # (hits counter, queries counter) in tokens
    "vllm": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
    "sglang": ("sglang:cached_tokens_total", "sglang:prompt_tokens_total"),
}[engine]


def scrape():
    text = urllib.request.urlopen(f"{base}/metrics", timeout=30).read().decode()
    vals = {}
    for name in METRICS:
        m = [float(x) for x in re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9.e+-]+)$", text, re.M)]
        vals[name] = sum(m) if m else float("nan")
    return vals


def send(body):
    body = dict(body, stream=False)  # usage + simpler parsing; generation length is unchanged
    body.pop("stream_options", None)
    req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


rows, prev_prompt = [], None
turns = [json.loads(l) for l in open(path)]
with open(f"{out}.tsv", "w") as f:
    f.write("turn\tprompt_tokens\tcompletion_tokens\tmax_tokens\tcached_tokens_metric\tqueried_tokens_metric\thit_rate\tideal\tlatency_s\n")
    for i, body in enumerate(turns):
        a = scrape(); t = time.time()
        r = send(body)
        dt = time.time() - t; time.sleep(0.5); b = scrape()
        hit = b[METRICS[0]] - a[METRICS[0]]; q = b[METRICS[1]] - a[METRICS[1]]
        pt = r["usage"]["prompt_tokens"]; ct = r["usage"]["completion_tokens"]
        ideal = (prev_prompt / pt) if prev_prompt else 0.0
        rate = hit / q if q else float("nan")
        f.write(f"{i}\t{pt}\t{ct}\t{body['max_tokens']}\t{hit:.0f}\t{q:.0f}\t{rate:.3f}\t{ideal:.3f}\t{dt:.2f}\n"); f.flush()
        print(f"turn {i:3d} prompt {pt:6d} out {ct:5d}/{body['max_tokens']:5d} hit {rate:6.1%} ideal {ideal:6.1%} {dt:5.2f}s", flush=True)
        prev_prompt = pt
