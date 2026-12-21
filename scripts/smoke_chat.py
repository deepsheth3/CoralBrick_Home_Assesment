"""One chat-completions smoke request. Usage: smoke_chat.py <port> <model> <out.json>"""
import json, sys, time, urllib.request
port, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
body = {
    "model": model,
    "messages": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively. Code only."}],
    "reasoning_effort": "low",
    "max_tokens": 512,
}
req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
t = time.time()
resp = json.load(urllib.request.urlopen(req, timeout=300))
dt = time.time() - t
json.dump({"request": body, "response": resp, "latency_s": dt}, open(out, "w"), indent=2)
m = resp["choices"][0]["message"]
print(f"latency {dt:.2f}s usage {resp.get('usage')} finish={resp['choices'][0]['finish_reason']}")
print("reasoning:", (m.get("reasoning_content") or m.get("reasoning") or "")[:400])
print("content:", (m.get("content") or "")[:800])
