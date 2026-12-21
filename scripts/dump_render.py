"""Dump a server's own rendering of one Workload A request (via /tokenize + /detokenize).
Usage: dump_render.py <vllm|sglang> <port> <session.jsonl> <line_no_1based> <out.txt>"""
import json, sys, urllib.request
engine, port, path, line, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
base = f"http://localhost:{port}"
pre = "/v1" if engine == "sglang" else ""


def post(ep, body):
    req = urllib.request.Request(base + ep, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e:
        sys.exit(f"{ep}: HTTP {e.code}: {e.read().decode()[:800]}")


body = json.loads(open(path).readlines()[line - 1])
b = {k: body[k] for k in ("model", "messages", "tools", "reasoning_effort") if k in body}
if engine == "vllm":
    b["add_generation_prompt"] = True
tok = post(f"{pre}/tokenize", b)
ids = tok.get("tokens") or tok.get("input_ids") or tok.get("token_ids")
text = post(f"{pre}/detokenize", {"model": body["model"], "tokens": ids})
text = text.get("text") or text.get("prompt")
open(out, "w").write(text)
print(f"{engine}: {len(ids)} tokens; Reasoning lines: {[l for l in text.splitlines() if l.startswith('Reasoning:')]}")
