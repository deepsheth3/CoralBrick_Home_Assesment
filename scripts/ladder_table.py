"""KV ladder table. Usage: ladder_table.py <results_dir>
Rows: BF16 (step-3 reference + cold run 3 + recall rung a), FP8 (accuracy run 21:03 + recall rung b), then every
*-vllm-kvladder-<label> rung with an accuracy summary."""
import glob, json, os, re, statistics as st, sys

R = sys.argv[1]
REF = f"{R}/20261221-2003-vllm-box2-step3/accuracy"
FLOOR = f"{R}/20261221-2053-vllm-box2-bf16cold/accuracy/cmp_run1_vs_run3.json"


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def he(p):
    if not os.path.exists(p):
        return "-"
    e = json.load(open(p))["eval"]
    b = sum(v[0]["base_status"] == "pass" for v in e.values())
    pl = sum(v[0]["base_status"] == "pass" and v[0]["plus_status"] == "pass" for v in e.values())
    return f"{b} / {pl}"


def decode(p):
    d = {}
    for r in jl(p):
        k = "20-32K" if r["prompt_tokens"] < 32000 else ("32-64K" if r["prompt_tokens"] < 64000 else "64-120K")
        d.setdefault(k, []).append(r["decode_tok_s"])
    return " / ".join(f"{st.median(d[k]):.0f}" if k in d else "-" for k in ("20-32K", "32-64K", "64-120K"))


def recall(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out.append(json.load(open(p))["overall"])
    return ", ".join(out) or "-"


def capacity(run_dir):
    p = f"{run_dir}/ladder_start.txt" if os.path.exists(f"{run_dir}/ladder_start.txt") else f"{run_dir}/server.log"
    m = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", open(p).read()) if os.path.exists(p) else []
    return m[-1] if m else "-"


def lc(p):
    if not os.path.exists(p):
        return "-", "-"
    c = json.load(open(p))
    return f"{c['exact_match']}/{c['pairs']}", c.get("median_first_divergence_token_in_mismatches", "-")


rows = []
lad = {os.path.basename(p).split("-kvladder-")[1]: p for p in sorted(glob.glob(f"{R}/*-vllm-kvladder-*"))}
fl_em, fl_div = lc(FLOOR)
bfa = lad.get("bf16")
rows.append(("bf16 (stock)", capacity(f"{R}/20261221-2003-vllm-box2-step3"),
             f"{he(f'{REF}/humaneval_bf16_run1-sanitized_eval_results.json')}; {he(f'{REF}/humaneval_bf16_run2-sanitized_eval_results.json')}",
             f"{fl_em} (floor: cold run 1 vs cold run 3)", fl_div,
             recall(f"{bfa}/accuracy/recall_bf16.json", f"{bfa}/accuracy/recall_bf16_run2.json") if bfa else "-",
             decode(f"{REF}/longctx_bf16_run1.jsonl")))
fa = sorted(glob.glob(f"{R}/*-vllm-fp8kv-accuracy"))[-1] + "/accuracy"
em, dv = lc(f"{fa}/longctx_bf16run1_vs_fp8kv.json")
rows.append(("fp8", capacity(os.path.dirname(fa)), he(f"{fa}/humaneval_fp8kv-sanitized_eval_results.json"), em, dv,
             recall(f"{lad['fp8']}/accuracy/recall_fp8.json") if "fp8" in lad else "-", decode(f"{fa}/longctx_fp8kv.jsonl")))
for label, p in lad.items():
    if label in ("bf16", "fp8"):
        continue
    a = f"{p}/accuracy"
    start = open(f"{p}/ladder_start.txt").read() if os.path.exists(f"{p}/ladder_start.txt") else ""
    if "RUNG FAILED" in start:
        rows.append((label, "FAILED", "-", "-", "-", "-", "-")); continue
    em, dv = lc(f"{a}/longctx_bf16run1_vs_{label}.json")
    rows.append((label, capacity(p), he(f"{a}/humaneval_{label}-sanitized_eval_results.json"), em, dv,
                 recall(f"{a}/recall_{label}.json"), decode(f"{a}/longctx_{label}.jsonl")))
print("| KV dtype | KV capacity (tokens) | HumanEval+ base / plus | Long-context exact match vs BF16 run 1 | Median first divergence "
      "(mismatches) | Recall (exact code) | Median decode tok/s 20-32K / 32-64K / 64-120K |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
