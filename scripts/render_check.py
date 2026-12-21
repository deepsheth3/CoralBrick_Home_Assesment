"""Ask the server to render Workload A turn 0 for one session, with and without reasoning_effort.
Server-side proof of what the template receives. Usage: render_check.py <port> <session.jsonl> <out.json>"""
import json, sys, urllib.request
port, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://localhost:{port}"


def post(ep, body):
    req = urllib.request.Request(base + ep, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode()[:500]}


body = json.loads(open(path).readline())
res = {}
for label, eff in (("with_low", "low"), ("without", None)):
    b = {k: v for k, v in body.items() if k in ("model", "messages", "tools")}
    if eff:
        b["reasoning_effort"] = eff
    tok = post("/v1/tokenize", b)
    ids = tok.get("tokens") or tok.get("input_ids") or tok.get("token_ids")
    if not ids:
        res[label] = {"tokenize_response": tok}
        continue
    text = post("/v1/detokenize", {"model": body["model"], "tokens": ids})
    text = text.get("text") or text.get("prompt") or json.dumps(text)[:300]
    res[label] = {"n_tokens": len(ids), "reasoning_lines": [l for l in text.splitlines() if l.startswith("Reasoning:")]}
json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res, indent=2))
