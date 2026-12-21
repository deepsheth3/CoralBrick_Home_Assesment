"""KV ladder table. Usage: ladder_table.py <results_dir>
Rows: BF16 stock (step-3 reference, cold floor, recall from rung bf16-r2), FP8 (accuracy run 21:03 + recall rung "fp8"),
then every *-vllm-kvladder-<label> rung. Recall = v2 wording. Decode % = median decode tok/s / BF16 run 1 per bucket."""
import glob, json, os, re, statistics as st, sys

R = sys.argv[1]
REF = f"{R}/20261221-2003-vllm-box2-step3/accuracy"
FLOOR = f"{R}/20261221-2053-vllm-box2-bf16cold/accuracy/cmp_run1_vs_run3.json"
BK = ("20-32K", "32-64K", "64-120K")


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def he(p):
    if not os.path.exists(p):
        return "-"
    e = json.load(open(p))["eval"]
    b = sum(v[0]["base_status"] == "pass" for v in e.values())
    pl = sum(v[0]["base_status"] == "pass" and v[0]["plus_status"] == "pass" for v in e.values())
    return f"{b} / {pl}"


def dec(p):
    d = {}
    for r in jl(p):
        k = BK[0] if r["prompt_tokens"] < 32000 else (BK[1] if r["prompt_tokens"] < 64000 else BK[2])
        d.setdefault(k, []).append(r["decode_tok_s"])
    return {k: st.median(v) for k, v in d.items()}


BASE_DEC = dec(f"{REF}/longctx_bf16_run1.jsonl")


def decs(p):
    d = dec(p)
    if not d:
        return "-", "-"
    return (" / ".join(f"{d[k]:.0f}" if k in d else "-" for k in BK),
            " / ".join(f"{100 * d[k] / BASE_DEC[k]:.0f}%" if k in d else "-" for k in BK))


def recall(p):
    if not os.path.exists(p):
        return "-"
    r = json.load(open(p))
    return f"{r['overall']} ({' / '.join(r['by_bucket'][k] for k in BK)})"


def capacity(run_dir):
    p = f"{run_dir}/ladder_start.txt" if os.path.exists(f"{run_dir}/ladder_start.txt") else f"{run_dir}/server.log"
    m = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", open(p).read()) if os.path.exists(p) else []
    if not m:
        return "-"
    t = int(m[-1].replace(",", ""))
    return f"{t:,} ({t / 256348:.2f}x)"


def lc(p):
    if not os.path.exists(p):
        return "-", "-"
    c = json.load(open(p))
    return f"{c['exact_match']}/{c['pairs']}", c.get("median_first_divergence_token_in_mismatches", "-")


lad = {os.path.basename(p).split("-kvladder-")[1]: p for p in sorted(glob.glob(f"{R}/*-vllm-kvladder-*"))}
rows = []
fe, fd = lc(FLOOR)
d1, d2 = decs(f"{REF}/longctx_bf16_run1.jsonl")
rows.append(("bf16 (stock, FLASH_ATTN)", capacity(f"{R}/20261221-2003-vllm-box2-step3"),
             f"{he(f'{REF}/humaneval_bf16_run1-sanitized_eval_results.json')}; {he(f'{REF}/humaneval_bf16_run2-sanitized_eval_results.json')}",
             f"{fe} (cold vs cold floor)", fd,
             recall(f"{lad['bf16-r2']}/accuracy/recall_bf16-r2_v2.json") if "bf16-r2" in lad else "-", d1, d2))
fa = sorted(glob.glob(f"{R}/*-vllm-fp8kv-accuracy"))[-1] + "/accuracy"
e, dv = lc(f"{fa}/longctx_bf16run1_vs_fp8kv.json")
d1, d2 = decs(f"{fa}/longctx_fp8kv.jsonl")
rows.append(("fp8", capacity(os.path.dirname(fa)), he(f"{fa}/humaneval_fp8kv-sanitized_eval_results.json"), e, dv,
             recall(f"{lad['fp8']}/accuracy/recall_fp8_v2.json") if "fp8" in lad else "-", d1, d2))
for label, p in lad.items():
    if label in ("bf16", "bf16-r2", "fp8"):
        continue
    a = f"{p}/accuracy"
    start = open(f"{p}/ladder_start.txt").read() if os.path.exists(f"{p}/ladder_start.txt") else ""
    if "RUNG FAILED" in start:
        rows.append((label, "FAILED to start (no attention backend: sinks / sliding window unsupported)", "-", "-", "-", "-", "-", "-"))
        continue
    e, dv = lc(f"{a}/longctx_bf16run1_vs_{label}.json")
    d1, d2 = decs(f"{a}/longctx_{label}.jsonl")
    rows.append((label, capacity(p), he(f"{a}/humaneval_{label}-sanitized_eval_results.json"), e, dv,
                 recall(f"{a}/recall_{label}_v2.json"), d1, d2))
print("| KV config | KV capacity, tokens (x BF16) | HumanEval+ base / plus | Long-context exact vs BF16 run 1 | Median first divergence "
      "(mismatches) | Recall v2 (20-32K / 32-64K / 64-120K) | Decode tok/s 20-32K / 32-64K / 64-120K | Decode % of BF16 |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
