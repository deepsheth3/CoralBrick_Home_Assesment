"""Estimate Workload A replay time from measured single-session latencies (CPU only, no GPU).
Model, per turn: latency = a*new_prefill_tokens + b*output_tokens + c, fitted (least squares) on each engine's
45-turn prefix-cache check. With perfect prefix caching a session prefills each history token once, so a session's
total prefill = its last-turn prompt (manifest peak - last max_tokens; HF-template tokens, ~10% above vLLM's).
Usage: estimate_runtime.py <manifest.tsv> <sessions_dir> <vllm_check.tsv> <sglang_check.tsv>"""
import csv, json, sys
import numpy as np

man, sdir, vtsv, stsv = sys.argv[1:5]


def fit(path):
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    X = np.array([[float(r["prompt_tokens"]) - float(r["cached_tokens_metric"]), float(r["completion_tokens"]), 1.0]
                  for r in rows])
    y = np.array([float(r["latency_s"]) for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    return coef, float(np.abs(pred - y).sum() / y.sum())


sess = []
for r in csv.DictReader(open(man), delimiter="\t"):
    if r["kept"] != "1":
        continue
    outs, ctx_w = [], 0.0
    lines = open(f"{sdir}/{r['trajectory_id']}.jsonl").readlines()
    sizes = [len(l) for l in lines]
    outs = [json.loads(l)["max_tokens"] for l in lines]
    last_prompt = int(r["peak_ctx_tokens"]) - outs[-1]
    # per-turn prompt approximated by payload size relative to the last turn (for KV-residency estimates)
    prompts = [last_prompt * s / sizes[-1] for s in sizes]
    sess.append({"turns": len(lines), "prefill": last_prompt, "out": sum(outs),
                 "ctx_time_weighted": sum(p * o for p, o in zip(prompts, outs)) / max(sum(outs), 1)})

T = {k: sum(s[k] for s in sess) for k in ("turns", "prefill", "out")}
print(f"sessions {len(sess)}  turns {T['turns']}  total prefill {T['prefill']/1e6:.1f}M tokens  "
      f"total output {T['out']/1e6:.2f}M tokens")
ctx = np.array([s["ctx_time_weighted"] for s in sess])
print(f"decode-time-weighted context per session: median {np.median(ctx):.0f}, mean {ctx.mean():.0f} tokens")
for name, path in (("vLLM", vtsv), ("SGLang", stsv)):
    (a, b, c), err = fit(path)
    per = [a * s["prefill"] + b * s["out"] + c * s["turns"] for s in sess]
    tot = sum(per)
    print(f"{name}: fit a={a*1e3:.3f} ms/prefill-token ({1/a:,.0f} tok/s), b={b*1e3:.2f} ms/output-token, "
          f"c={c*1e3:.0f} ms/turn, fit error {err:.1%}")
    print(f"  c=1 full replay: {tot/3600:.1f} h; per session median {np.median(per)/60:.1f} min; "
          f"sessions finished in 20 min at c=1 ~ {1200/np.mean(per):.1f}")
