#!/bin/bash
# Accuracy pair on a running server: HumanEval+ (164, temp 0, reasoning low, 16 concurrent) + long-context fidelity
# (40 turns, one at a time). Compares to the BF16 reference runs from box-2 step 3.
# Usage: accuracy_pair.sh <port> <out_dir> <label>
set -uo pipefail
PORT=$1; OUT=$2; L=$3; T=/workspace/takehome
REF=$T/results/20261221-2003-vllm-box2-step3/accuracy
M=/workspace/models/gpt-oss-120b; EP=/workspace/envs/evalplus/bin; BP=/workspace/envs/bench/bin/python
mkdir -p "$OUT"; cd /tmp
$EP/python -I $T/scripts/humaneval_gen.py "$PORT" $M "$OUT/humaneval_$L" 16 > "$OUT/humaneval_$L.log" 2>&1
cd "$OUT"
mv "humaneval_$L.jsonl" "humaneval_${L}_extract_v1.jsonl"   # first-block extraction (known bad); re-extract below
$EP/python -I $T/scripts/humaneval_extract.py "humaneval_${L}_raw.jsonl" "humaneval_$L.jsonl"
$EP/evalplus.sanitize --samples "humaneval_$L.jsonl" > "sanitize_$L.log" 2>&1
$EP/evalplus.evaluate humaneval --samples "humaneval_$L-sanitized.jsonl" --parallel 32 > "eval_$L.log" 2>&1
cd /tmp
if [ -z "${SKIP_LC:-}" ]; then   # SKIP_LC=1: HumanEval+ only (codec study G/H, user 2026-12-21)
$BP -I $T/scripts/longctx.py run "$PORT" $M $T/configs/accuracy_longctx_turns.tsv "$OUT/longctx_$L.jsonl" > "$OUT/longctx_$L.log" 2>&1
$BP -I $T/scripts/longctx.py cmp $REF/longctx_bf16_run1.jsonl "$OUT/longctx_$L.jsonl" $M 2>/dev/null > "$OUT/longctx_bf16run1_vs_$L.json"
fi
python3 - "$OUT" "$L" "$REF" <<'EOF'
import json, sys
out, L, ref = sys.argv[1:4]
def passes(p):
    e = json.load(open(p))["eval"]
    base = sum(v[0]["base_status"] == "pass" for v in e.values())
    plus = sum(v[0]["base_status"] == "pass" and v[0]["plus_status"] == "pass" for v in e.values())
    return base, plus
b1, p1 = passes(f"{ref}/humaneval_bf16_run1-sanitized_eval_results.json")
b2, p2 = passes(f"{ref}/humaneval_bf16_run2-sanitized_eval_results.json")
b, p = passes(f"{out}/humaneval_{L}-sanitized_eval_results.json")
import os
lc = json.load(open(f"{out}/longctx_bf16run1_vs_{L}.json")) if os.path.exists(f"{out}/longctx_bf16run1_vs_{L}.json") else None
dec = {}
for r in (map(json.loads, open(f"{out}/longctx_{L}.jsonl")) if os.path.exists(f"{out}/longctx_{L}.jsonl") else []):
    k = "20-32K" if r["prompt_tokens"] < 32000 else ("32-64K" if r["prompt_tokens"] < 64000 else "64-120K")
    dec.setdefault(k, []).append(r["decode_tok_s"])
import statistics as st
res = {"label": L, "humaneval_base": b, "humaneval_plus": p, "bf16_base_runs": [b1, b2], "bf16_plus_runs": [p1, p2],
       "humaneval_rule_fail": b < min(b1, b2) - 3 or p < min(p1, p2) - 3,
       "longctx_vs_bf16run1": lc, "bf16_noise_floor_exact_match": 32 / 40,
       "decode_median_tok_s": {k: st.median(v) for k, v in sorted(dec.items())}}
json.dump(res, open(f"{out}/accuracy_summary_{L}.json", "w"), indent=2)
print(json.dumps(res))
EOF
