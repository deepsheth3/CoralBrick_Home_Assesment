"""Codec-study report table (every simulated and real config). Usage: report_table.py <results_dir> > table.md
Verdict thresholds: PASS = HumanEval+ base >= 146 and recall v2 >= 28/40; FAIL = base <= 140 or recall <= 22; else PARTIAL.
Computed capacity = 16 / bits-per-element (KV storage only). Measured capacity (real configs) = KV tokens / 256,348."""
import glob, json, os, re, sys
R = sys.argv[1]
BK, DP = ("20-32K", "32-64K", "64-120K"), ("0.1", "0.5", "0.9")


def he(p):
    if not p or not os.path.exists(p):
        return None
    e = json.load(open(p))["eval"]
    return (sum(v[0]["base_status"] == "pass" for v in e.values()),
            sum(v[0]["base_status"] == "pass" and v[0]["plus_status"] == "pass" for v in e.values()))


def rec(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def cap(run):
    for f in (f"{run}/ladder_start.txt", f"{run}/server.log"):
        if os.path.exists(f):
            m = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", open(f).read())
            if m:
                return int(m[-1].replace(",", ""))
    return None


def one(pat):
    g = sorted(p for p in glob.glob(f"{R}/{pat}") if "FAILED" not in p and "ABORTED" not in p)
    return g[-1] if g else None


REF = f"{R}/20261221-2003-vllm-box2-step3/accuracy"
rows = []
def add(name, kind, bits, run, he_path, rec_path, note=""):
    rows.append((name, kind, bits, cap(run) if (run and kind == "real") else None, he(he_path), rec(rec_path), note))

bf = one("*-vllm-kvladder-bf16-r2")
add("BF16 (stock)", "real", 16.0, f"{R}/20261221-2003-vllm-box2-step3", f"{REF}/humaneval_bf16_run1-sanitized_eval_results.json",
    f"{bf}/accuracy/recall_bf16-r2_v2.json" if bf else None, "HumanEval run 2: see LOG (148 / 136)")
f8 = one("*-vllm-kvladder-fp8"); fa = one("*-vllm-fp8kv-accuracy")
add("FP8 KV", "real", 8.0, fa, f"{fa}/accuracy/humaneval_fp8kv-sanitized_eval_results.json", f"{f8}/accuracy/recall_fp8_v2.json" if f8 else None)
sw = one("*-vllm-kvladder-fp8-skipswa")
add("FP8 KV + skip sliding_window", "real", 12.0, sw, f"{sw}/accuracy/humaneval_fp8-skipswa-sanitized_eval_results.json",
    f"{sw}/accuracy/recall_fp8-skipswa_v2.json", "bits = 18 layers x 16 + 18 x 8; SWA layers hold only a 128-token window, so capacity is higher than 16/bits")
i4 = one("*-vllm-kvladder-int4_per_token_head")
add("int4_per_token_head", "real", 4.5, i4, f"{i4}/accuracy/humaneval_int4_per_token_head-sanitized_eval_results.json",
    f"{i4}/accuracy/recall_int4_per_token_head_v2.json", "4 bits + fp32 scale per 64-element vector")
f4 = one("*-vllm-kvladder-int4-skip4")
add("int4_per_token_head + BF16 layers 21/16/19/25 (run F)", "real", (32 * 4.5 + 4 * 16) / 36, f4,
    f"{f4}/accuracy/humaneval_int4-skip4-sanitized_eval_results.json" if f4 else None,
    f"{f4}/accuracy/recall_int4-skip4_v2.json" if f4 else None,
    "mixed int4/BF16 layers: measured capacity collapses (cause not determined)" if f4 else "not run")
for label, name, bits, note in (("omni-best", "omni_best (per-layer lm4, protect 16/19/21/35)", 5.333, ""),
                                ("omni-lm5-scale", "lm5 + scale (per-layer, run G)", 5.25, ""),
                                ("omni-lm6-scale", "lm6 + scale (per-layer, run H)", 6.25, ""),
                                ("omni-int4-uniform", "int4_uniform (vLLM-int4 mirror, run D)", 4.5, "simulation check vs real int4 (13/40)"),
                                ("omni-repo", "omni_repo (codec exactly as in the repo, run C)", 5.5, "")):
    p = one(f"*-vllm-kvladder-{label}")
    add(name, "simulated", bits, p, f"{p}/accuracy/humaneval_{label}-sanitized_eval_results.json" if p else None,
        f"{p}/accuracy/recall_{label}_v2.json" if p else None, note if p else "not run")
print("| Config | Real / simulated | Bits/elem | Capacity vs BF16: computed (measured) | HumanEval+ base / plus | Recall v2 "
      "| Recall by bucket 20-32K / 32-64K / 64-120K | Recall by depth 0.1 / 0.5 / 0.9 | Verdict | Note |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, kind, bits, kv, h, r, note in rows:
    capc = f"{16 / bits:.2f}x" + (f" ({kv / 256348:.2f}x measured)" if kv else "")
    hs = f"{h[0]} / {h[1]}" if h else "not run"
    rs = r["overall"] if r else "not run"
    rb = " / ".join(r["by_bucket"][k] for k in BK) if r else "-"
    rd = " / ".join(r["by_depth"][k] for k in DP) if r else "-"
    if h and r:
        rc = int(r["overall"].split("/")[0])
        v = "PASS" if h[0] >= 146 and rc >= 28 else ("FAIL" if h[0] <= 140 or rc <= 22 else "PARTIAL")
    elif r:
        rc = int(r["overall"].split("/")[0])
        v = "FAIL (recall)" if rc <= 22 else "incomplete (no HumanEval+)"
    else:
        v = "-"
    print(f"| {name} | {kind} | {bits:.2f} | {capc} | {hs} | {rs} | {rb} | {rd} | {v} | {note} |")
