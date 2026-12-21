from datasets import load_dataset
import json
REV = "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8"
for f in ["data/openhands/qwen36_27b/scale-swe/*.parquet", "data/sweagent/qwen36_27b/scale-swe/*.parquet"]:
    ds = load_dataset("nvidia/Open-SWE-Traces", data_files=f, split="train", streaming=True, revision=REV)
    r = next(iter(ds))
    print("FILE", f)
    for k, v in r.items():
        s = json.dumps(v, default=str)
        print(f"  {k}: {type(v).__name__} len={len(v) if hasattr(v, '__len__') else ''} {s[:300]}")
    msgs = next((v for v in r.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "role" in v[0]), None)
    if msgs:
        print("  roles:", [m["role"] for m in msgs][:40], "n=", len(msgs))
        print("  msg keys:", sorted({k for m in msgs for k in m}))
