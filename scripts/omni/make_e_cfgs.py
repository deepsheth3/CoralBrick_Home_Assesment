"""Run-E configs. Usage: make_e_cfgs.py <sweep_dir> [fit_lm5]
 - cfg_omni_best_N8.json: omni_best switches (per-layer lm4, no QJL, no outlier) with the 8 worst layers (omni_best's per-layer
   score ranking from per_layer.md) protected.
 - fit_lm5: per-layer (layer, K/V, head) 32-centroid Lloyd-Max codebooks from capture.pt (repo algorithm, batched), no
   protection, no QJL, no outlier -> codebooks_lm5.pt + cfg_lm5_all.json. Needs the GPU."""
import json, math, sys
d = sys.argv[1]
rows = [l.split("|") for l in open(f"{d}/per_layer.md").read().splitlines()[2:]]
# columns: | layer | repo k | repo v | best k | best v | int4 k | int4 v | protected |
score = {int(r[1]): (float(r[4]) + math.sqrt(float(r[5]))) / 2 for r in rows}
n8 = sorted(score, key=lambda l: -score[l])[:8]
best = json.load(open(f"{d}/cfg_omni_best.json"))
json.dump(dict(best, protect=sorted(n8)), open(f"{d}/cfg_omni_best_N8.json", "w"))
bits = (28 * 4.0 + 8 * 16.0) / 36
print("N=8 protect", sorted(n8), f"avg bits {bits:.3f}", "(N=4 set was", best["protect"], ")")
if len(sys.argv) > 2 and sys.argv[2] == "fit_lm5":
    import torch
    sys.path.insert(0, "/workspace/omni"); sys.path.insert(0, d)
    import omni_kv as ok
    dev = torch.device("cuda")
    cap = torch.load("/workspace/omni/capture.pt")
    Hm = (ok.sylvester(64) / math.sqrt(64)).to(dev)
    sys.argv = sys.argv[:1]
    import importlib.util
    spec = importlib.util.spec_from_file_location("sweep_fns", "/workspace/omni/omni_sweep_fns.py")
    fns = importlib.util.module_from_spec(spec); spec.loader.exec_module(fns)
    per = torch.zeros(36, 2, 8, 32, device=dev)
    for l in range(36):
        X = torch.stack([(cap[l][r].to(dev) @ Hm)[:, h].reshape(-1) for r in ("k", "v") for h in range(8)])
        per[l] = fns.lloyd_batched(X, 32).view(2, 8, 32)
    thr = torch.load(f"{d}/codebooks_omni_best.pt")["thr"]
    torch.save({"cb": per.cpu(), "thr": thr}, f"{d}/codebooks_lm5.pt")
    json.dump({"codebooks": f"{d}/codebooks_lm5.pt", "qjl": "none", "outlier": False, "protect": []}, open(f"{d}/cfg_lm5_all.json", "w"))
    print("lm5 codebooks fitted; avg bits 5.0")
