"""Context-filter stats for the Weka/AgentX corpus.
Mirrors aiperf --max-context-length: a trace is dropped if the peak recorded (in + out)
over all its requests, parent and subagent, exceeds the limit."""
import json, sys, statistics as st
path, limits = sys.argv[1], [int(x) for x in sys.argv[2:]] or [32768]

def walk(reqs):
    for r in reqs:
        if r.get("type") == "subagent":
            yield from walk(r.get("requests", []))
        else:
            yield r["in"] + r["out"]

traces = [list(walk(json.loads(l)["requests"])) for l in open(path)]
allreq = sorted(x for t in traces for x in t)
peaks = sorted(max(t) for t in traces if t)
q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))]
print(f"traces={len(traces)} requests={len(allreq)}")
print(f"per-request in+out: median={st.median(allreq):.0f} p90={q(allreq,.9)} max={allreq[-1]}")
print(f"per-trace peak in+out: median={st.median(peaks):.0f} p90={q(peaks,.9)} max={peaks[-1]} min={peaks[0]}")
for L in limits:
    kt = sum(1 for t in traces if t and max(t) <= L)
    kr = sum(len(t) for t in traces if t and max(t) <= L)
    rr = sum(1 for x in allreq if x <= L)
    print(f"limit={L}: traces kept {kt}/{len(traces)} ({kt/len(traces):.1%}), requests in kept traces {kr}/{len(allreq)} ({kr/len(allreq):.1%}); "
          f"individual requests <= limit {rr} ({rr/len(allreq):.1%})")
