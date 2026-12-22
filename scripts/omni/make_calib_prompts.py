"""4 calibration prompts for KV capture: Workload A turns with ~30-60K estimated prompt tokens from sessions NOT used by
the 40-turn long-context set or the recall set (both use configs/accuracy_longctx_turns.tsv). Seed 20261222.
Usage: make_calib_prompts.py <turns.tsv> <sessions_dir> <out.jsonl> <out_ids.tsv>"""
import glob, json, os, random, sys
tsv, sdir, out, ids = sys.argv[1:5]
excluded = {l.split("\t")[1] for l in open(tsv).readlines()[1:]}
BPT = 4.111  # bytes per token, calibrated on b77701ed (see LOG.md)
cands = []
for p in sorted(glob.glob(f"{sdir}/*.jsonl")):
    sid = os.path.basename(p)[:-6]
    if sid in excluded:
        continue
    for i, line in enumerate(open(p)):
        if 33000 <= len(line) / BPT <= 54000:
            cands.append((sid, i))
rng = random.Random(20261222); rng.shuffle(cands)
picked, used = [], set()
for sid, i in cands:
    if sid not in used:
        used.add(sid); picked.append((sid, i))
    if len(picked) == 4:
        break
with open(out, "w") as f, open(ids, "w") as g:
    g.write("session\tturn_line0\n")
    for sid, i in picked:
        b = json.loads(open(f"{sdir}/{sid}.jsonl").readlines()[i])
        body = {k: b[k] for k in ("messages", "tools") if k in b}
        body.update(model="/workspace/models/gpt-oss-120b", temperature=0, reasoning_effort="low", max_tokens=16)
        f.write(json.dumps(body) + "\n"); g.write(f"{sid}\t{i}\n")
print("picked", picked, "from", len(cands), "candidates; excluded sessions:", len(excluded))
