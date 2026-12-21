"""Long-context agreement by prompt-length bucket. Usage: lc_by_bucket.py <ref.jsonl> <test.jsonl> <tokenizer_dir>
Exact-match rate and first-divergence tokens (mismatches only) per bucket (20-32K, 32-64K, 64-120K, by ref prompt_tokens)."""
import json, statistics as st, sys
from transformers import AutoTokenizer

a = {(r["session"], r["turn_line0"]): r for r in map(json.loads, open(sys.argv[1]))}
b = {(r["session"], r["turn_line0"]): r for r in map(json.loads, open(sys.argv[2]))}
tok = AutoTokenizer.from_pretrained(sys.argv[3])
bk = lambda t: "20-32K" if t < 32000 else ("32-64K" if t < 64000 else "64-120K")
res = {}
for k in sorted(set(a) & set(b)):
    ta, tb = tok.encode(a[k]["text"], add_special_tokens=False), tok.encode(b[k]["text"], add_special_tokens=False)
    g = res.setdefault(bk(a[k]["prompt_tokens"]), {"n": 0, "exact": 0, "div": []})
    g["n"] += 1
    if ta == tb:
        g["exact"] += 1
    else:
        g["div"].append(next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb))))
print(json.dumps({k: {"exact": f"{v['exact']}/{v['n']}", "median_first_div": st.median(v["div"]) if v["div"] else None,
                      "div": sorted(v["div"])} for k, v in sorted(res.items())}))
