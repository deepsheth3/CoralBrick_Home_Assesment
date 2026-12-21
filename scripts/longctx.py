"""Long-context fidelity + decode speed. Two modes.
  pick:  longctx.py pick <sessions_dir> <out.tsv> <bytes_per_token>
         Seeded (20261221) pick of Workload A turns by ESTIMATED prompt tokens (payload bytes / bytes_per_token):
         15 in 20-32K, 15 in 32-60K, 10 in 64-120K; at most one turn per session. Real bucket = server prompt_tokens.
  run:   longctx.py run <port> <model> <turns.tsv> <out.jsonl>
         One request at a time: recorded history + tools, temperature 0, reasoning_effort low, max_tokens 128,
         streaming. Records prompt_tokens, completion_tokens, TTFT, decode tok/s = (completion-1)/(t_last - t_first),
         and the generated text (reasoning + content + tool calls).
  cmp:   longctx.py cmp <a.jsonl> <b.jsonl> <tokenizer_dir>   exact-match rate + first divergence (in tokens)."""
import glob, json, os, random, statistics as st, sys, time, urllib.request

mode = sys.argv[1]
if mode == "pick":
    sdir, out, bpt = sys.argv[2], sys.argv[3], float(sys.argv[4])
    want = {"20-32K": (20000, 32000, 15), "32-60K": (32000, 60000, 15), "64-120K": (64000, 120000, 10)}
    cands = {k: [] for k in want}
    for p in sorted(glob.glob(f"{sdir}/*.jsonl")):
        sid = os.path.basename(p)[:-6]
        for i, line in enumerate(open(p)):
            est = len(line) / bpt
            for k, (lo, hi, _) in want.items():
                # keep 10% margin inside the bucket so the estimate error doesn't push it out
                if lo * 1.1 <= est <= hi * 0.9:
                    cands[k].append((sid, i, round(est)))
    rng = random.Random(20261221)
    used, rows = set(), []
    for k, (_, _, n) in want.items():
        pool = cands[k][:]; rng.shuffle(pool)
        for sid, i, est in pool:
            if sid in used:
                continue
            used.add(sid); rows.append((k, sid, i, est))
            if sum(1 for r in rows if r[0] == k) == n:
                break
    with open(out, "w") as f:
        f.write("bucket_est\tsession\tturn_line0\test_tokens\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print({k: sum(1 for r in rows if r[0] == k) for k in want}, "candidates:", {k: len(v) for k, v in cands.items()})

elif mode == "run":
    port, model, tsv, out = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    rows = [l.rstrip("\n").split("\t") for l in open(tsv)][1:]
    sdir = "/workspace/data/workload_a/sessions"
    with open(out, "w") as f:
        for bucket, sid, i, est in rows:
            body = json.loads(open(f"{sdir}/{sid}.jsonl").readlines()[int(i)])
            body = {k: body[k] for k in ("messages", "tools") if k in body}
            body.update(model=model, temperature=0, reasoning_effort="low", max_tokens=128, stream=True,
                        stream_options={"include_usage": True})
            req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t0 = time.time(); t_first = t_last = t_any = t_end = None; parts, usage = [], None
            with urllib.request.urlopen(req, timeout=900) as resp:
                for raw in resp:
                    line = raw.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    obj = json.loads(line[5:])
                    t_end = time.time(); t_any = t_any or t_end  # first chunk of any kind (vLLM: role chunk after prefill)
                    usage = obj.get("usage") or usage
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "") + \
                                (json.dumps(d["tool_calls"]) if d.get("tool_calls") else "")
                        if piece:
                            t_last = time.time(); t_first = t_first or t_last; parts.append(piece)
            comp = usage["completion_tokens"]
            rec = {"session": sid, "turn_line0": int(i), "prompt_tokens": usage["prompt_tokens"], "completion_tokens": comp,
                   "ttft_s": round(t_first - t0, 3) if t_first else None,
                   # decode rate timed from the first chunk of any kind to the last chunk; visible-text timing is
                   # unusable because the tool-call parser emits a whole tool call at the end
                   "decode_tok_s": round(comp / (t_end - t_any), 1) if t_end and t_end > t_any else None,
                   "first_chunk_s": round(t_any - t0, 3) if t_any else None,
                   "text": "".join(parts)}
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"{sid[:8]} turn {i:>3} prompt {rec['prompt_tokens']:6d} out {comp:3d} ttft {rec['ttft_s']}s decode {rec['decode_tok_s']} tok/s", flush=True)
    recs = [json.loads(l) for l in open(out)]
    for lo, hi, name in ((20000, 32000, "20-32K"), (32000, 64000, "32-64K"), (64000, 120001, "64-120K")):
        d = [r["decode_tok_s"] for r in recs if lo <= r["prompt_tokens"] < hi and r["decode_tok_s"]]
        print(f"bucket {name}: n={len(d)} median decode {st.median(d) if d else None} tok/s")

elif mode == "cmp":
    from transformers import AutoTokenizer
    a = {(r["session"], r["turn_line0"]): r for r in map(json.loads, open(sys.argv[2]))}
    b = {(r["session"], r["turn_line0"]): r for r in map(json.loads, open(sys.argv[3]))}
    tok = AutoTokenizer.from_pretrained(sys.argv[4])
    keys = sorted(set(a) & set(b)); exact = 0; div = []
    for k in keys:
        ta, tb = tok.encode(a[k]["text"], add_special_tokens=False), tok.encode(b[k]["text"], add_special_tokens=False)
        if ta == tb:
            exact += 1
        else:  # first differing token index (or the shorter length if one is a prefix of the other)
            div.append(next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb))))
    print(json.dumps({"pairs": len(keys), "exact_match": exact, "exact_match_rate": round(exact / len(keys), 3),
                      "mismatches": len(div), "median_first_divergence_token_in_mismatches": st.median(div) if div else None,
                      "first_divergence_tokens": sorted(div)}))
