"""HumanEval+ generation against an OpenAI-compatible server (temperature 0, reasoning_effort low).
Writes evalplus samples JSONL ({"task_id", "solution"}) + raw responses. Score with:
  evalplus.sanitize --samples <out>.jsonl  then  evalplus.evaluate --dataset humaneval --samples <out>-sanitized.jsonl
Usage: humaneval_gen.py <port> <model> <out_prefix> [concurrency]"""
import concurrent.futures as cf, json, re, sys, urllib.request
from evalplus.data import get_human_eval_plus

port, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
conc = int(sys.argv[4]) if len(sys.argv) > 4 else 16
# evalplus' standard chat instruction
INSTR = ("Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
         "```python\n{}\n```")


def ask(task):
    body = {"model": model, "temperature": 0, "reasoning_effort": "low", "max_tokens": 4096,
            "messages": [{"role": "user", "content": INSTR.format(task["prompt"].strip())}]}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    text = r["choices"][0]["message"].get("content") or ""
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return task["task_id"], (m[0] if m else text), r


tasks = list(get_human_eval_plus().values())
with cf.ThreadPoolExecutor(conc) as ex, open(f"{out}.jsonl", "w") as f, open(f"{out}_raw.jsonl", "w") as fr:
    for tid, sol, r in ex.map(ask, tasks):
        f.write(json.dumps({"task_id": tid, "solution": sol}) + "\n")
        fr.write(json.dumps({"task_id": tid, "finish": r["choices"][0]["finish_reason"], "usage": r["usage"],
                             "content": r["choices"][0]["message"].get("content")}) + "\n")
print(f"wrote {len(tasks)} samples to {out}.jsonl")
