"""Single-request speed on the M4 12-prompt subset: median cold TTFT = first streamed chunk of any kind (s, first_chunk_s) and decode tok/s per bucket, per run.
Usage: speed_table.py <subset.tsv> <label>=<longctx.jsonl> ...   (prints a markdown table)"""
import json, statistics as st, sys

bk = lambda t: "20-32K" if t < 32000 else ("32-64K" if t < 64000 else "64-120K")
keys = {(l.split("\t")[1], int(l.split("\t")[2])) for l in open(sys.argv[1]).read().splitlines()[1:]}
B = ("20-32K", "32-64K", "64-120K")
print("| run | " + " | ".join(f"TTFT {b} (s)" for b in B) + " | " + " | ".join(f"decode {b} (tok/s)" for b in B) + " | n |")
print("|---" * 8 + "|")
for arg in sys.argv[2:]:
    label, path = arg.split("=", 1)
    recs = [r for r in map(json.loads, open(path)) if (r["session"], r["turn_line0"]) in keys]
    cell = lambda b, f: st.median([r[f] for r in recs if bk(r["prompt_tokens"]) == b and r[f]])
    print(f"| {label} | " + " | ".join(f"{cell(b, 'first_chunk_s'):.2f}" for b in B) + " | "
          + " | ".join(f"{cell(b, 'decode_tok_s'):.0f}" for b in B) + f" | {len(recs)} |")
