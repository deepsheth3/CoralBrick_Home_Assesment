"""Seeded 12-prompt subset of the long-context set for M4 single-request speed: 4 per bucket.
Bucket = real server prompt_tokens from a reference run (20-32K, 32-64K, 64-120K), random.Random(20261222).
Usage: pick_m4_subset.py <turns.tsv> <ref longctx.jsonl> <out.tsv>"""
import json, random, sys

bk = lambda t: "20-32K" if t < 32000 else ("32-64K" if t < 64000 else "64-120K")
lines = open(sys.argv[1]).read().splitlines()
ref = {(r["session"], r["turn_line0"]): r["prompt_tokens"] for r in map(json.loads, open(sys.argv[2]))}
rng = random.Random(20261222)
out = [lines[0]]
for b in ("20-32K", "32-64K", "64-120K"):
    rows = [l for l in lines[1:] if bk(ref[(l.split("\t")[1], int(l.split("\t")[2]))]) == b]
    out += rng.sample(rows, 4)
open(sys.argv[3], "w").write("\n".join(out) + "\n")
print("\n".join(out))
