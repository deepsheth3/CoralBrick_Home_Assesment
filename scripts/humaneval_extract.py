"""Re-extract HumanEval solutions from saved raw responses (no regeneration).
Pick the ```python block that defines the task's entry point; else all ```python blocks joined; else the full text.
(First version took the first fenced block, which was often pseudocode.) Usage: humaneval_extract.py <raw.jsonl> <out.jsonl>"""
import json, re, sys
from evalplus.data import get_human_eval_plus

ep = {t: v["entry_point"] for t, v in get_human_eval_plus().items()}
n_def = 0
with open(sys.argv[2], "w") as f:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        text = r["content"] or ""
        blocks = re.findall(r"```python\s*\n(.*?)```", text, re.S)
        hit = [b for b in blocks if re.search(rf"def\s+{re.escape(ep[r['task_id']])}\s*\(", b)]
        sol = max(hit, key=len) if hit else ("\n\n".join(blocks) if blocks else text)
        n_def += bool(hit)
        f.write(json.dumps({"task_id": r["task_id"], "solution": sol}) + "\n")
print(f"blocks defining the entry point: {n_def}/164")
