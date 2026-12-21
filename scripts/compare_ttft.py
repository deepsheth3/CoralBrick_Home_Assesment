"""Same-request TTFT comparison across two c=1 runs. Requests are matched by (conversation_id = session position,
turn_index). Per engine, new tokens for a turn = its prompt_tokens - the previous turn's prompt_tokens (same session,
same engine's rendering); with a warm prefix cache that is what must be prefilled. Turn 0 = cold prefill of the whole
prompt (except any shared system/tools prefix already cached from an earlier session).
Usage: compare_ttft.py <runA_dir> <runB_dir>"""
import glob, json, statistics as st, sys


def load(run):
    out = {}
    for l in open(glob.glob(f"{run}/aiperf/**/profile_export.jsonl", recursive=True)[0]):
        r = json.loads(l)
        md, m = r["metadata"], r.get("metrics", {})
        if md.get("benchmark_phase") != "profiling" or r.get("error"):
            continue
        out[(md["conversation_id"], md["turn_index"])] = (m["time_to_first_token"]["value"], m["usage_prompt_tokens"]["value"])
    return out


runs = sys.argv[1:3]
A, B = (load(r) for r in runs)
names = [r.rstrip("/").split("-")[-3] for r in runs]
keys = sorted(set(A) & set(B))
rows = {"first": [], "later": []}
for k in keys:
    if k[1] == 0:
        rows["first"].append((A[k][0], A[k][1], B[k][0], B[k][1]))
        continue
    prev = (k[0], k[1] - 1)
    if prev in A and prev in B:
        na, nb = A[k][1] - A[prev][1], B[k][1] - B[prev][1]
        rows["later"].append((A[k][0], na, B[k][0], nb))
print(f"matched requests: {len(keys)} (first turns {len(rows['first'])}, later turns with previous turn {len(rows['later'])})")
for kind, rs in rows.items():
    if not rs:
        continue
    ta, toka, tb, tokb = (sum(x[i] for x in rs) for i in range(4))
    print(f"\n{kind} turns (n={len(rs)}):")
    for name, t_list, tok_list, ttot, tktot in ((names[0], [x[0] for x in rs], [x[1] for x in rs], ta, toka),
                                                (names[1], [x[2] for x in rs], [x[3] for x in rs], tb, tokb)):
        print(f"  {name:7s} TTFT median {st.median(t_list):7.0f} ms  p90 {sorted(t_list)[int(.9*len(t_list))]:7.0f} ms  "
              f"tokens median {st.median(tok_list):6.0f}  aggregate {tktot/(ttot/1000):9,.0f} tok/s (sum tokens / sum TTFT)")
    big = [x for x in rs if x[1] >= 2000 and x[3] >= 2000]  # bigger prefills, where fixed per-request overhead matters less
    if big:
        ra = sum(x[1] for x in big) / (sum(x[0] for x in big) / 1000)
        rb = sum(x[3] for x in big) / (sum(x[2] for x in big) / 1000)
        print(f"  turns with >=2,000 new tokens on both (n={len(big)}): {names[0]} {ra:,.0f} tok/s vs {names[1]} {rb:,.0f} tok/s")
    ratio = [x[0] / x[2] for x in rs if x[2] > 0]
    print(f"  per-request TTFT ratio {names[0]}/{names[1]}: median {st.median(ratio):.2f}")
