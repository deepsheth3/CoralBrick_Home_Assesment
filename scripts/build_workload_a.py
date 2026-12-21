"""Build Workload A: Open-SWE-Traces session replay (closed loop, no think time).

Output: aiperf raw_payload directory mode -> one <trajectory_id>.jsonl per session, one line per
assistant turn. Each line is a complete /v1/chat/completions body sent verbatim:
  messages   = recorded conversation up to (not including) assistant turn i (recorded history,
               never the model's own outputs; aiperf MESSAGE_ARRAY_WITH_RESPONSES discards live replies)
  tools      = the session's recorded tool schemas
  max_tokens = recorded output length of assistant turn i (reasoning + content + tool_calls,
               gpt-oss tokenizer), with ignore_eos so exactly that many tokens are generated
History representation:
  - assistant turns keep content + tool_calls (ids as recorded); prior reasoning is not re-sent
  - role:tool results get tool_call_id restored from the preceding assistant message's calls,
    in call order (the data has no tool_call_id; parallel calls are followed by their results in order)
Sampling: per subset, datasets streaming shuffle(seed, buffer) then the first K rows.
A session is dropped if its last turn's rendered prompt (gpt-oss chat template) + max_tokens > 131072.

Usage: build_workload_a.py <out_dir> <manifest.tsv> <model_name> <tokenizer_dir> [target_sessions]
"""
import json, sys, time
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer

REV = "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8"
SEED, BUFFER, MAX_CTX = 20261221, 64, 131072
out_dir, manifest, model, tok_dir = sys.argv[1:5]
target = int(sys.argv[5]) if len(sys.argv) > 5 else 300
tok = AutoTokenizer.from_pretrained(tok_dir)
ntok = lambda s: len(tok.encode(s, add_special_tokens=False)) if s else 0


def to_history(msgs):
    """Recorded messages -> OpenAI chat messages (see module docstring)."""
    hist, pending = [], []
    for m in msgs:
        if m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            h = {"role": "assistant", "content": m.get("content") or ""}
            if calls:
                h["tool_calls"] = calls
            pending = [c["id"] for c in calls]  # parallel calls: results follow in call order
            hist.append(h)
        elif m["role"] == "tool":
            assert pending, "tool result without a pending tool call"
            hist.append({"role": "tool", "tool_call_id": pending.pop(0), "content": m.get("content") or ""})
        else:
            hist.append({"role": m["role"], "content": m.get("content") or ""})
    return hist


def out_len(m):
    calls = json.dumps(m["tool_calls"]) if m.get("tool_calls") else ""
    return max(1, ntok(m.get("reasoning_content") or "") + ntok(m.get("content") or "") + ntok(calls))


def build(r):
    tools = [json.loads(t) for t in (r["tools"] or [])]
    hist = to_history(r["messages"])
    turns = []
    for i, m in enumerate(r["messages"]):
        if m["role"] != "assistant":
            continue
        body = {"model": model, "messages": hist[:i], "max_tokens": out_len(m), "ignore_eos": True,
                "reasoning_effort": "low",
                "stream": True, "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        turns.append(body)
    if not turns:
        return None, 0
    last = turns[-1]
    text = tok.apply_chat_template(last["messages"], tools=last.get("tools"), tokenize=False,
                                   add_generation_prompt=True, reasoning_effort="low")
    prompt = len(tok.encode(text, add_special_tokens=False))
    return turns, prompt + last["max_tokens"]


files = [s.rfilename for s in HfApi().dataset_info("nvidia/Open-SWE-Traces", revision=REV).siblings]
import os
os.makedirs(out_dir, exist_ok=True)
mf = open(manifest, "w")
mf.write("trajectory_id\tsubset\tturns\tpeak_ctx_tokens\tkept\n")
kept = dropped = 0
for agent in ("openhands", "sweagent"):
    subsets = sorted({f.rsplit("/", 1)[0] for f in files if f.startswith(f"data/{agent}/") and f.endswith(".parquet")})
    per = -(-(target // 2) // len(subsets))
    print(f"{agent}: {len(subsets)} subsets x {per}", flush=True)
    for sub in subsets:
        for attempt in range(5):
            try:
                ds = load_dataset("nvidia/Open-SWE-Traces", data_files=f"{sub}/*.parquet", split="train",
                                  streaming=True, revision=REV).shuffle(seed=SEED, buffer_size=BUFFER)
                rows = [r for _, r in zip(range(per), ds)]
                break
            except Exception as e:
                print(f"  retry {sub} ({attempt + 1}/5): {e!r}"[:200], flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError(f"giving up on {sub}")
        for r in rows:
            turns, peak = build(r)
            ok = turns is not None and peak <= MAX_CTX
            mf.write(f"{r['trajectory_id']}\t{sub.removeprefix('data/')}\t{len(turns or [])}\t{peak}\t{int(ok)}\n")
            if ok:
                with open(f"{out_dir}/{r['trajectory_id']}.jsonl", "w") as f:
                    for t in turns:
                        f.write(json.dumps(t) + "\n")
                kept += 1
            else:
                dropped += 1
        print(f"  {sub}: kept so far {kept}, dropped {dropped}", flush=True)
mf.close()
print(f"DONE kept={kept} dropped={dropped}")
