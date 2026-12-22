"""K 6-bit + V 4-bit with the per-vector scale, for the simulation path of run G (omni_kv.py, OMNI_KV_MODE=omni):
normalized Sylvester WHT (no signs), rms stored in fp16, per-(layer, K/V, head) Lloyd-Max codebooks (same init / stop rule as
omni_sweep_fns.lloyd_batched; nearest centroid via midpoints). K 64 levels; V 16 levels padded to 64 by repeating each level
4 times (sorted), which the hook's midpoint bounds turn into exact 16-level nearest-centroid quantization.
Scores K6+V4, lm5_scale and lm6_scale (the files runs G and lm6+scale used) with omni_kv.omni_codec on CPU, metrics as
fit_lm56.py. Usage: fit_k6v4_sim.py <capture.pt> <omni_sweep dir>   (writes codebooks_k6v4_scale.pt, cfg_k6v4_scale.json)"""
import json, math, sys
import torch
sys.path.insert(0, __import__("os").path.dirname(__file__))
import omni_kv as ok

torch.manual_seed(20261222); torch.set_num_threads(8)
cap = torch.load(sys.argv[1]); d = sys.argv[2]
Hm = ok.sylvester(64) / math.sqrt(64)
G = torch.stack([ok.rademacher_G(h) for h in range(8)])


def lloyd_mid(X, C, max_iters=300, tol=1e-6):
    B, N = X.shape
    xs = X.sort(dim=1).values; bs = N // C
    cent = torch.stack([xs[:, i * bs:(i + 1) * bs].mean(1) for i in range(C)], 1)
    active = torch.ones(B, dtype=torch.bool); ones = torch.ones_like(X)
    for _ in range(max_iters):
        a = torch.searchsorted(((cent[:, :-1] + cent[:, 1:]) / 2).contiguous(), X)
        s = torch.zeros(B, C).scatter_add_(1, a, X); n = torch.zeros(B, C).scatter_add_(1, a, ones)
        new = torch.where(n > 0, s / n.clamp(min=1), cent)
        shift = (new - cent).abs().amax(1)
        cent = torch.where(active.unsqueeze(1), new, cent); active = active & (shift >= tol)
        if not active.any():
            break
    return cent.sort(1).values


cb = torch.zeros(36, 2, 8, 64)
for l in range(36):
    for r, C in ((0, 64), (1, 16)):
        y = cap[l]["kv"[r]] @ Hm
        y = y / y.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6).half().float()
        c = lloyd_mid(torch.stack([y[:, h].reshape(-1) for h in range(8)]).contiguous(), C)
        cb[l, r] = c if C == 64 else c.repeat_interleave(4, dim=1)
thr = torch.load(f"{d}/codebooks_lm5_scale.pt")["thr"]
torch.save({"cb": cb, "thr": thr, "note": "K 64 levels, V 16 levels repeated x4; simulation rotation (normalized WHT), fp16 rms"},
           f"{d}/codebooks_k6v4_scale.pt")
json.dump({"codebooks": "/workspace/takehome/results/omni_sweep/codebooks_k6v4_scale.pt", "qjl": "none", "outlier": False,
           "protect": [], "scale": True}, open(f"{d}/cfg_k6v4_scale.json", "w"))

rows = []
for name, path, bits in (("lm5_scale (run G)", f"{d}/codebooks_lm5_scale.pt", 5.25), ("lm6_scale", f"{d}/codebooks_lm6_scale.pt", 6.25),
                         ("k6v4_scale", f"{d}/codebooks_k6v4_scale.pt", 5.25)):
    CBk = torch.load(path)["cb"].float(); ke, vm = [], []
    for l in range(36):
        k, v, q = cap[l]["k"], cap[l]["v"], cap[l]["q"]
        rec = lambda x, c: ok.omni_codec(x, Hm, c, ((c[..., :-1] + c[..., 1:]) / 2).contiguous(), G, False, True)
        kh, vh = rec(k, CBk[l, 0]), rec(v, CBk[l, 1])
        ks = torch.randperm(k.shape[0])[:1024]; num = den = 0.0
        for h in range(8):
            Q = q[:, h * 8:(h + 1) * 8].reshape(-1, 64)
            ip, iph = Q @ k[ks, h].T, Q @ kh[ks, h].T
            num += ((iph - ip) ** 2).sum().item(); den += (ip ** 2).sum().item()
        ke.append(math.sqrt(num / den)); vm.append((((vh - v) ** 2).sum() / (v ** 2).sum()).item())
    score = sum((a + math.sqrt(m)) / 2 for a, m in zip(ke, vm)) / 36
    wk = sorted(range(36), key=lambda i: -ke[i])[:3]
    rows.append(f"| {name} | {bits:.2f} | {sum(ke) / 36:.4f} | {sum(vm) / 36:.5f} | {score:.4f} | {[(i, round(ke[i], 4)) for i in wk]} |")
out = "| config (simulation path, fp16 scale) | bits/value | key IP rel err | value rel MSE | score | worst key layers |\n|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
open(f"{d}/k6v4_sim_summary.md", "w").write(out); print(out)
