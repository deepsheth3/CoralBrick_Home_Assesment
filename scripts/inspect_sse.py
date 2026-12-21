"""Inspect one AIPerf raw record: what each SSE chunk carries, timing of first reasoning/content/tool chunk,
and the server's usage. Usage: inspect_sse.py <profile_export_raw.jsonl>"""
import json, sys
from collections import Counter
r = json.loads(open(sys.argv[1]).readline())
t0 = r["start_perf_ns"]
kinds, first, usage, n_tool_chars, n_content_chars, n_reason_chars = Counter(), {}, None, 0, 0, 0
for i, resp in enumerate(r["responses"]):
    ts = resp.get("perf_ns")
    for pk in resp.get("packets") or []:
        if pk.get("name") != "data" or pk.get("value") == "[DONE]":
            continue
        obj = json.loads(pk["value"])
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            k = []
            if d.get("reasoning_content") or d.get("reasoning"):
                k.append("reasoning"); n_reason_chars += len(d.get("reasoning_content") or d.get("reasoning"))
            if d.get("content"):
                k.append("content"); n_content_chars += len(d["content"])
            if d.get("tool_calls"):
                k.append("tool_calls"); n_tool_chars += len(json.dumps(d["tool_calls"]))
            if ch.get("finish_reason"):
                k.append(f"finish={ch['finish_reason']}")
            key = "+".join(k) or "empty"
            kinds[key] += 1
            first.setdefault(key, (i, (ts - t0) / 1e6 if ts else None))
print("response keys:", list(r["responses"][0].keys()))
print("chunk kinds:", dict(kinds))
print("first occurrence (response index, ms after request start):", first)
print("server usage:", usage)
print(f"chars: reasoning {n_reason_chars}, content {n_content_chars}, tool_calls {n_tool_chars}")
