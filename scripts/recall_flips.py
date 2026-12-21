"""Recall v2 per-prompt flips vs BF16. Usage: recall_flips.py <bf16_v2.jsonl> <test_v2.jsonl>"""
import json, sys
a = {(r["session"], r["turn_line0"]): r for r in map(json.loads, open(sys.argv[1]))}
b = {(r["session"], r["turn_line0"]): r for r in map(json.loads, open(sys.argv[2]))}
bk = lambda t: "20-32K" if t < 32000 else ("32-64K" if t < 64000 else "64-120K")
lost = [(k, a[k]) for k in a if k in b and a[k]["correct"] and not b[k]["correct"]]
gained = [(k, a[k]) for k in a if k in b and not a[k]["correct"] and b[k]["correct"]]
fmt = lambda xs: [f"{k[0][:8]}/t{k[1]} {bk(r['prompt_tokens'])} depth {r['asked_depth']}" for k, r in xs]
print(json.dumps({"bf16": f"{sum(r['correct'] for r in a.values())}/{len(a)}",
                  "test": f"{sum(r['correct'] for r in b.values())}/{len(b)}",
                  "lost_vs_bf16": fmt(lost), "gained_vs_bf16": fmt(gained)}, indent=1))
