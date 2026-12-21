"""Long-context recall test with ground truth (same prompts for every KV dtype).
  build: longctx_recall.py build <turns.tsv> <sessions_dir> <prompts.jsonl> <needles.tsv> [v1|v2]
         v2 = same needles, unambiguous question wording (v1 is often read as "quote the code file under the NOTE").
         For each of the 40 long-context turns: insert three seeded lines "NOTE-<n>: reference code <10-char code>" at the
         start of the tool-result messages nearest 10%, 50% and 90% of the conversation (by character offset), then append
         a user message "Reply with only the reference code from NOTE-<k>." (k seeded among the three). Seed 20261221.
  run:   longctx_recall.py run <port> <model> <prompts.jsonl> <out.jsonl>
         One request at a time, temperature 0, reasoning_effort low, max_tokens 64.
  score: longctx_recall.py score <out.jsonl> <needles.tsv>
         Correct = the expected code appears in the final answer (content). Also reports "anywhere" (content or reasoning)
         and finish_reason=length counts. Overall, by context bucket (server prompt_tokens) and by needle depth."""
import json, random, string, sys, urllib.request

mode = sys.argv[1]
if mode == "build":
    tsv, sdir, out, ntsv = sys.argv[2:6]
    variant = sys.argv[6] if len(sys.argv) > 6 else "v1"
    Q = {"v1": "Reply with only the reference code from NOTE-{n}.",  # as specified by the user
         "v2": ("Some tool outputs above contain a line of the form 'NOTE-<number>: reference code <10-character code>'. "
                "Reply with only the 10-character code from the NOTE-{n} line, nothing else.")}[variant]
    rng = random.Random(20261221)
    rows = [l.rstrip("\n").split("\t") for l in open(tsv)][1:]
    with open(out, "w") as fo, open(ntsv, "w") as fn:
        fn.write("session\tturn_line0\tnotes(n:code:depth)\tasked_n\tasked_depth\texpected_code\tinsert_msg_idx\n")
        for bucket, sid, i, est in rows:
            body = json.loads(open(f"{sdir}/{sid}.jsonl").readlines()[int(i)])
            msgs = body["messages"]
            lens = [len(json.dumps(m)) for m in msgs]
            total = sum(lens); starts = [sum(lens[:j]) / total for j in range(len(msgs))]
            cand = [j for j, m in enumerate(msgs) if m["role"] == "tool"] or [j for j, m in enumerate(msgs) if m["role"] != "system"]
            ns = rng.sample(range(100, 1000), 3)
            notes, used = [], set()
            for depth, n in zip((0.1, 0.5, 0.9), ns):
                j = min((c for c in cand if c not in used), key=lambda c: abs(starts[c] - depth))
                used.add(j)
                code = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(10))
                msgs[j] = dict(msgs[j], content=f"NOTE-{n}: reference code {code}\n" + (msgs[j].get("content") or ""))
                notes.append((n, code, depth, j))
            ask = rng.choice(notes)
            msgs.append({"role": "user", "content": Q.format(n=ask[0])})
            req = {"messages": msgs, "tools": body.get("tools"), "session": sid, "turn_line0": int(i),
                   "expected": ask[1], "asked_depth": ask[2]}
            fo.write(json.dumps(req) + "\n")
            fn.write(f"{sid}\t{i}\t{' '.join(f'{n}:{c}:{d}' for n, c, d, _ in notes)}\t{ask[0]}\t{ask[2]}\t{ask[1]}\t"
                     f"{','.join(str(j) for *_, j in notes)}\n")
    print(f"built {len(rows)} recall prompts")

elif mode == "run":
    port, model, prompts, out = sys.argv[2:6]
    with open(out, "w") as f:
        for line in open(prompts):
            p = json.loads(line)
            body = {"model": model, "messages": p["messages"], "temperature": 0, "reasoning_effort": "low", "max_tokens": 64}
            if p.get("tools"):
                body["tools"] = p["tools"]
            req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=900))
            m = r["choices"][0]["message"]
            content, reasoning = m.get("content") or "", m.get("reasoning_content") or m.get("reasoning") or ""
            rec = {"session": p["session"], "turn_line0": p["turn_line0"], "asked_depth": p["asked_depth"],
                   "expected": p["expected"], "prompt_tokens": r["usage"]["prompt_tokens"],
                   "finish": r["choices"][0]["finish_reason"], "content": content, "reasoning": reasoning,
                   "correct": p["expected"] in content, "anywhere": p["expected"] in content + reasoning}
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"{p['session'][:8]} depth {p['asked_depth']} prompt {rec['prompt_tokens']:6d} correct {rec['correct']} "
                  f"finish {rec['finish']} content {content[:40]!r}", flush=True)

elif mode == "score":
    recs = [json.loads(l) for l in open(sys.argv[2])]
    def acc(rs, k="correct"):
        return f"{sum(r[k] for r in rs)}/{len(rs)}" if rs else "-"
    bucket = lambda t: "20-32K" if t < 32000 else ("32-64K" if t < 64000 else "64-120K")
    res = {"overall": acc(recs), "overall_anywhere": acc(recs, "anywhere"),
           "finish_length": sum(r["finish"] == "length" for r in recs),
           "by_bucket": {b: acc([r for r in recs if bucket(r["prompt_tokens"]) == b]) for b in ("20-32K", "32-64K", "64-120K")},
           "by_depth": {str(d): acc([r for r in recs if r["asked_depth"] == d]) for d in (0.1, 0.5, 0.9)}}
    print(json.dumps(res))
