"""Offline: per-layer (layer, K/V, head) Lloyd-Max codebooks with 32 (lm5) and 64 (lm6) levels, with and without the per-vector
RMS scale (fp16, +0.25 bits/elem; codebooks fitted on the normalized values). No QJL, no protection, no outlier exemption.
Metrics as omni_sweep.py: key IP rel err, value rel MSE, score = mean over layers of (key IP err + sqrt(value MSE)) / 2.
Usage: fit_lm56.py <sweep_dir>   (writes codebooks_<name>.pt, cfg_<name>.json, lm56_summary.md there)"""
import json, math, sys
import torch
sys.path.insert(0, "/workspace/omni")
import omni_kv as ok
from omni_sweep_fns import lloyd_batched

d = sys.argv[1]
dev = torch.device("cuda")
torch.manual_seed(20261222)
cap = torch.load("/workspace/omni/capture.pt")
Hm = (ok.sylvester(64) / math.sqrt(64)).to(dev)
G = torch.stack([ok.rademacher_G(h) for h in range(8)]).to(dev)
thr = torch.load(f"{d}/codebooks_omni_best.pt")["thr"]
rows = []
for C, bits in ((32, 5.0), (64, 6.0)):
    for scale in (False, True):
        name = f"lm{int(math.log2(C))}" + ("_scale" if scale else "")
        per = torch.zeros(36, 2, 8, C, device=dev)
        for l in range(36):
            Xs = []
            for r in ("k", "v"):
                y = cap[l][r].to(dev) @ Hm
                if scale:
                    y = y / y.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6).half().float()
                Xs += [y[:, h].reshape(-1) for h in range(8)]
            per[l] = lloyd_batched(torch.stack(Xs), C).view(2, 8, C)
        ke, vm = [], []
        for l in range(36):
            k, v, q = cap[l]["k"].to(dev), cap[l]["v"].to(dev), cap[l]["q"].to(dev)
            rec = lambda x, cb: ok.omni_codec(x, Hm, cb, ((cb[..., :-1] + cb[..., 1:]) / 2).contiguous(), G, False, scale)
            kh, vh = rec(k, per[l, 0]), rec(v, per[l, 1])
            ks = torch.randperm(k.shape[0], device=dev)[:1024]; num = den = 0.0
            for h in range(8):
                Q = q[:, h * 8:(h + 1) * 8].reshape(-1, 64)
                ip, iph = Q @ k[ks, h].T, Q @ kh[ks, h].T
                num += ((iph - ip) ** 2).sum().item(); den += (ip ** 2).sum().item()
            ke.append(math.sqrt(num / den)); vm.append((((vh - v) ** 2).sum() / (v ** 2).sum()).item())
        b = bits + (0.25 if scale else 0.0)
        score = sum((a + math.sqrt(m)) / 2 for a, m in zip(ke, vm)) / 36
        rows.append((name, b, sum(ke) / 36, sum(vm) / 36, score))
        torch.save({"cb": per.cpu(), "thr": thr}, f"{d}/codebooks_{name}.pt")
        json.dump({"codebooks": f"{d}/codebooks_{name}.pt", "qjl": "none", "outlier": False, "protect": [], "scale": scale},
                  open(f"{d}/cfg_{name}.json", "w"))
        print(f"{name:10s} bits {b:.2f} keyIP {sum(ke)/36:.4f} valMSE {sum(vm)/36:.4f} score {score:.4f}", flush=True)
# reference rows from the sweep
sw = json.load(open(f"{d}/sweep_rows.json"))
best = min((r for r in sw if r["N_protect"] == 4 and r["avg_bits"] < 5.5), key=lambda r: r["score"])
pl = [l.split("|") for l in open(f"{d}/per_layer.md").read().splitlines()[2:]]
i4k = sum(float(r[6]) for r in pl) / 36; i4v = sum(float(r[7]) for r in pl) / 36
i4s = sum((float(r[6]) + math.sqrt(float(r[7]))) / 2 for r in pl) / 36
with open(f"{d}/lm56_summary.md", "w") as f:
    f.write("| config | bits/elem | key IP rel err | value rel MSE | score |\n|---|---|---|---|---|\n")
    for n, b, k, v, s in rows:
        f.write(f"| {n} (per-layer, no QJL, no protection) | {b:.2f} | {k:.4f} | {v:.4f} | {s:.4f} |\n")
    f.write(f"| omni_best (per-layer lm4, protect {best['protected']}) | {best['avg_bits']:.2f} | {best['key_ip_rel_err']:.4f} | {best['value_rel_mse']:.4f} | {best['score']:.4f} |\n")
    f.write(f"| int4_uniform (vLLM mirror) | 4.50 | {i4k:.4f} | {i4v:.4f} | {i4s:.4f} |\n")
print(open(f"{d}/lm56_summary.md").read())
