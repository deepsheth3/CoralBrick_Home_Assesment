"""Add "reasoning_effort": "low" to every Workload A request body, in place.
Usage: patch_reasoning.py <sessions_dir> <tokenizer_dir>"""
import glob, json, os, sys
from transformers import AutoTokenizer

d, tok_dir = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{d}/*.jsonl"))
n = 0
for p in files:
    bodies = [json.loads(l) for l in open(p)]
    for b in bodies:
        b["reasoning_effort"] = "low"
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        for b in bodies:
            f.write(json.dumps(b) + "\n")
    os.replace(tmp, p)
    n += len(bodies)
bad = sum(json.loads(l).get("reasoning_effort") != "low" for p in files for l in open(p))
print(f"patched {len(files)} sessions, {n} request bodies; bodies without reasoning_effort=low: {bad}")

# Offline render of one body, passing the request field the way the servers map it onto the template.
b = json.loads(open(files[0]).readline())
tok = AutoTokenizer.from_pretrained(tok_dir)
text = tok.apply_chat_template(b["messages"], tools=b.get("tools"), tokenize=False, add_generation_prompt=True,
                               reasoning_effort=b["reasoning_effort"])
print("offline render:", [l for l in text.splitlines() if l.startswith("Reasoning:")])
