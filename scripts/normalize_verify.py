"""Make rebuilt Workload A files byte-identical to the original patched files, then verify sha256.
Original files had "reasoning_effort" appended LAST (patch_reasoning.py); the current builder inserts it after
ignore_eos. Same content, different key order. Usage: normalize_verify.py <sessions_dir> <sha256_manifest>"""
import hashlib, json, os, sys
d, man = sys.argv[1], sys.argv[2]
want = dict(reversed(l.split()) for l in open(man))  # filename -> sha
ok = bad = missing = 0
for name, sha in want.items():
    p = f"{d}/{name}"
    if not os.path.exists(p):
        missing += 1; continue
    bodies = [json.loads(l) for l in open(p)]
    out = ""
    for b in bodies:
        eff = b.pop("reasoning_effort", None)
        if eff is not None:
            b["reasoning_effort"] = eff
        out += json.dumps(b) + "\n"
    open(p, "w").write(out)
    if hashlib.sha256(out.encode()).hexdigest() == sha:
        ok += 1
    else:
        bad += 1
extra = len([f for f in os.listdir(d) if f.endswith(".jsonl")]) - (ok + bad)
print(f"sha256 match {ok}/{len(want)}, mismatch {bad}, missing {missing}, extra files {extra}")
