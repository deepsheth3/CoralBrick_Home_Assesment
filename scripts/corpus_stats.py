"""Corpus context-length statistics (CPU only).

A session is dropped if ANY of its requests (parent or subagent) has in+out > limit,
the same rule as aiperf --max-context-length. Usage:
  corpus_stats.py weka     <traces.jsonl>
  corpus_stats.py tracelab <syfi_coding_trace.jsonl.gz>   (uses aiperf's own TraceLab->Weka conversion)
  corpus_stats.py oswe     <n_sessions> <tokenizer_dir>   (streams nvidia/Open-SWE-Traces)
Weka/TraceLab lengths are the traces' recorded counts (source model's tokenizer).
Open-SWE lengths are counted with the gpt-oss tokenizer (see oswe_sessions for the method).
"""
import json, statistics as st, sys
LIMITS = [32768, 65536, 131072]


def walk(reqs):
    for r in reqs:
        if r.get("type") == "subagent":
            yield from walk(r.get("requests", []))
        else:
            yield r["in"] + r["out"]


def weka_sessions(path):
    for line in open(path):
        yield list(walk(json.loads(line)["requests"]))


def tracelab_sessions(path):
    # Mirrors TraceLabTraceLoader.load_dataset/_build_traces with its default settings.
    from collections import defaultdict
    from aiperf.common.environment import Environment as E
    from aiperf.common.utils import open_text_maybe_gzip
    from aiperf.dataset.loader._tracelab_convert import build_join_index, build_trace, group_children_by_parent
    sessions = defaultdict(list)
    with open_text_maybe_gzip(path) as fh:
        for line in fh:
            if line.strip() and (row := json.loads(line)).get("session_id"):
                sessions[row["session_id"]].append(row)
    kids = defaultdict(dict)
    if E.DATASET.TRACELAB_SUBAGENT_JOIN:
        links, stats = build_join_index(sessions, min_spawn_ms=E.DATASET.TRACELAB_MIN_SPAWN_MS,
                                        enable_codex=E.DATASET.TRACELAB_CODEX_SUBAGENT_JOIN)
        kids = group_children_by_parent(sessions, links, stats)
        print("subagent join:", stats.summary())
    nested = {c for k in kids.values() for c in k}
    placed = set()
    for sid, rows in sessions.items():
        if sid in nested:
            continue
        blob = build_trace(sid, rows, 64, kids.get(sid), placed_sids=placed)
        if blob and blob["requests"]:
            yield list(walk(blob["requests"]))
    for sid in nested - placed:  # failed-to-nest children become standalone traces, as in aiperf
        blob = build_trace(sid, sessions[sid], 64)
        if blob and blob["requests"]:
            yield list(walk(blob["requests"]))


def oswe_sessions(n, tok_dir):
    """Each assistant turn i = one request. Prompt = tools + messages[:i]; output = message i.
    Earlier assistant turns contribute content + tool_calls (their reasoning is not re-sent, as with
    gpt-oss's harmony format). Output = reasoning + content + tool_calls. +4 tokens per message for
    the role/turn markers. This approximates the chat template rather than rendering it exactly."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    REV = "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8"
    tok = AutoTokenizer.from_pretrained(tok_dir)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False)) if s else 0
    files = [s.rfilename for s in HfApi().dataset_info("nvidia/Open-SWE-Traces", revision=REV).siblings]
    for agent in ("openhands", "sweagent"):
        subsets = sorted({f.rsplit("/", 1)[0] for f in files if f.startswith(f"data/{agent}/") and f.endswith(".parquet")})
        per = -(-(n // 2) // len(subsets))  # ceil: spread the sample evenly over model/dataset subsets
        print(f"{agent}: {len(subsets)} subsets x {per} sessions", flush=True)
        for sub in subsets:
            for attempt in range(5):  # HF resets anonymous streams now and then; restart the subset
                try:
                    ds = load_dataset("nvidia/Open-SWE-Traces", data_files=f"{sub}/*.parquet", split="train",
                                      streaming=True, revision=REV)
                    rows = [r for _, r in zip(range(per), ds)]
                    break
                except Exception as e:
                    print(f"  retry {sub} ({attempt + 1}/5): {e!r}"[:200], flush=True)
                    import time; time.sleep(20 * (attempt + 1))
            else:
                raise RuntimeError(f"giving up on {sub}")
            for r in rows:
                ctx = ntok("\n".join(r["tools"] or [])) + 4
                reqs = []
                for m in r["messages"]:
                    calls = json.dumps(m["tool_calls"]) if m.get("tool_calls") else ""
                    vis = ntok(m.get("content") or "") + ntok(calls) + 4
                    if m["role"] == "assistant":
                        out = vis + ntok(m.get("reasoning_content") or "")
                        reqs.append(ctx + out)
                    ctx += vis
                if reqs:
                    yield reqs


def report(name, sessions):
    sessions = [s for s in sessions if s]
    allreq = sorted(x for s in sessions for x in s)
    q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))]
    turns = st.median(len(s) for s in sessions)
    print(f"== {name}: sessions={len(sessions)} requests={len(allreq)} median_turns_per_session={turns:.0f}")
    for L in LIMITS:
        kept = [s for s in sessions if max(s) <= L]
        kr = sorted(x for s in kept for x in s)
        line = f"  limit {L:>6}: sessions kept {len(kept)}/{len(sessions)} ({len(kept)/len(sessions):.1%}), " \
               f"requests kept {len(kr)}/{len(allreq)} ({len(kr)/len(allreq):.1%})"
        if kept:
            line += f"; kept req len median {st.median(kr):.0f} p90 {q(kr,.9)} max {kr[-1]}; " \
                    f"median turns {st.median(len(s) for s in kept):.0f}"
        print(line)
    print(f"  all requests: median {st.median(allreq):.0f} p90 {q(allreq,.9)} max {allreq[-1]}")
    peaks = sorted(max(s) for s in sessions)
    print(f"  per-session peak: median {st.median(peaks):.0f} p90 {q(peaks,.9)} max {peaks[-1]} min {peaks[0]}", flush=True)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "weka":
        report(f"weka {sys.argv[2]}", weka_sessions(sys.argv[2]))
    elif kind == "tracelab":
        report("tracelab", list(tracelab_sessions(sys.argv[2])))
    elif kind == "oswe":
        report(f"open-swe-traces sample", list(oswe_sessions(int(sys.argv[2]), sys.argv[3])))
