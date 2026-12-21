"""Compare two single-session prefix-cache checks (per-turn TSVs). Usage: compare_session_check.py <a.tsv> <b.tsv> [names]"""
import csv, sys


def summ(path):
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    h = sum(float(r["cached_tokens_metric"]) for r in rows[1:])
    q = sum(float(r["queried_tokens_metric"]) for r in rows[1:])
    big = [r for r in rows if int(r["completion_tokens"]) >= 1000]  # decode-dominated turns
    ms = sum(float(r["latency_s"]) for r in big) / sum(int(r["completion_tokens"]) for r in big) * 1000
    gap = max(abs(float(r["hit_rate"]) - float(r["ideal"])) for r in rows[1:])
    return len(rows), h / q, ms, sum(float(r["latency_s"]) for r in rows), rows[-1]["prompt_tokens"], gap


names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["a", "b"]
for name, p in zip(names, sys.argv[1:3]):
    n, hit, ms, tot, last, gap = summ(p)
    print(f"{name}: turns {n}, hit turns 1-44 {hit:.1%}, max |hit-ideal| {gap:.3f}, ms/output token (turns >=1000 out) {ms:.2f}, "
          f"total {tot:.1f} s, turn-44 prompt {last}")
