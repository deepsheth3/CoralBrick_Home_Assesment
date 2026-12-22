"""Step C (offline, CPU): K 6-bit + V 4-bit with the per-vector RMS scale (48 + 32 + 8 = 88 B per token and kv head, the same
entry as lm5) vs lm5_scale (5/5) and lm6_scale (6/6), all with vLLM's RHT (bf16 after rotation, as the write path) and
per-(layer, K/V, head) Lloyd-Max codebooks fitted here on capture.pt (same init / stop rule as fit_lm5_rht.py).
Metrics as fit_lm56.py: key inner-product rel error (real q of the layer vs 1024 sampled keys, per kv head's 8 q heads)
and value rel MSE; both are rotation-invariant, so computed in the rotated space. Score = (key err + sqrt(val MSE)) / 2.
Also checks that the refit 32-level codebooks reproduce the box file codebooks_lm5_rht.pt (same rotation and data).
Usage: fit_split_cpu.py <capture.pt> <codebooks_lm5_rht.pt> <out_dir>"""
import json, math, sys
import torch
from rht_ref import rht  # vLLM single_rht reimplemented (signs seed 0x9E3779B9, butterfly)

torch.manual_seed(20261222)
torch.set_num_threads(8)
cap = torch.load(sys.argv[1])
box = torch.load(sys.argv[2])["cb"].float()
out = sys.argv[3]


def lloyd_mid(X, C, max_iters=300, tol=1e-6):
    B, N = X.shape
    xs = X.sort(dim=1).values
    bs = N // C
    cent = torch.stack([xs[:, i * bs:(i + 1) * bs].mean(1) for i in range(C)], 1)
    active = torch.ones(B, dtype=torch.bool)
    ones = torch.ones_like(X)
    for _ in range(max_iters):
        a = torch.searchsorted(((cent[:, :-1] + cent[:, 1:]) / 2).contiguous(), X)
        s = torch.zeros(B, C).scatter_add_(1, a, X)
        n = torch.zeros(B, C).scatter_add_(1, a, ones)
        new = torch.where(n > 0, s / n.clamp(min=1), cent)
        shift = (new - cent).abs().amax(1)
        cent = torch.where(active.unsqueeze(1), new, cent)
        active = active & (shift >= tol)
        if not active.any():
            break
    return cent.sort(1).values


def norm(x):
    y = rht(x.float()).to(torch.bfloat16).float()
    rms = y.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    return y, rms


def recon(y, rms, cb):  # y [T, 8, 64] rotated; cb [8, C]
    mid = (cb[:, :-1] + cb[:, 1:]) / 2
    yn = y / rms
    idx = torch.stack([torch.searchsorted(mid[h].contiguous(), yn[:, h].contiguous()) for h in range(8)], 1)
    return torch.gather(cb.unsqueeze(0).expand(y.shape[0], -1, -1), 2, idx) * rms


configs = {"lm5_scale": (32, 32), "lm6_scale": (64, 64), "k6v4_scale": (64, 16)}
fits = {}
per_layer = {c: [] for c in configs}
for l in range(36):
    yk, rk = norm(cap[l]["k"]); yv, rv = norm(cap[l]["v"])
    nk = (yk / rk); nv = (yv / rv)
    rows = {}
    for C in (16, 32, 64):
        for side, n in (("k", nk), ("v", nv)):
            if (side == "k" and C == 16):
                continue
            rows[(side, C)] = lloyd_mid(torch.stack([n[:, h].reshape(-1) for h in range(8)]).contiguous(), C)
    fits[l] = rows
    q = rht(cap[l]["q"].float())  # [512, 64, 64] rotated the same way
    ks = torch.randperm(yk.shape[0])[:1024]
    for name, (ck, cv) in configs.items():
        kh = recon(yk, rk, rows[("k", ck)]); vh = recon(yv, rv, rows[("v", cv)])
        num = den = 0.0
        for h in range(8):
            Q = q[:, h * 8:(h + 1) * 8].reshape(-1, 64)
            ip, iph = Q @ yk[ks, h].T, Q @ kh[ks, h].T
            num += ((iph - ip) ** 2).sum().item(); den += (ip ** 2).sum().item()
        per_layer[name].append((math.sqrt(num / den), (((vh - yv) ** 2).sum() / (yv ** 2).sum()).item()))
    print(f"layer {l:2d} " + " | ".join(f"{n}: K {per_layer[n][-1][0]:.4f} V {per_layer[n][-1][1]:.5f}" for n in configs), flush=True)

cb5 = torch.stack([torch.stack([fits[l][("k", 32)], fits[l][("v", 32)]]) for l in range(36)])
print(f"refit lm5 vs box codebooks_lm5_rht.pt: max |diff| {(cb5 - box).abs().max().item():.2e}")
torch.save({"k_cb": torch.stack([fits[l][("k", 64)] for l in range(36)]),
            "v_cb": torch.stack([fits[l][("v", 16)] for l in range(36)]),
            "note": "K 64 levels + V 16 levels per (layer, head), vLLM RHT, rms-normalized; offline only"},
           f"{out}/codebooks_k6v4_rht.pt")
rows = []
for name, (ck, cv) in configs.items():
    pl = per_layer[name]
    bits = (math.log2(ck) + math.log2(cv)) / 2 + 0.5
    kerr = sum(a for a, _ in pl) / 36; vmse = sum(b for _, b in pl) / 36
    score = sum((a + math.sqrt(b)) / 2 for a, b in pl) / 36
    worst_k = sorted(range(36), key=lambda i: -pl[i][0])[:3]; worst_v = sorted(range(36), key=lambda i: -pl[i][1])[:3]
    rows.append({"config": name, "bits_per_value_incl_fp32_scale": bits, "key_ip_rel_err": kerr, "value_rel_mse": vmse,
                 "score": score, "worst_key_layers": [(i, round(pl[i][0], 4)) for i in worst_k],
                 "worst_value_layers": [(i, round(pl[i][1], 5)) for i in worst_v]})
json.dump({"rows": rows, "per_layer": per_layer}, open(f"{out}/split_k6v4.json", "w"), indent=1)
with open(f"{out}/split_k6v4.md", "w") as f:
    f.write("| config | bits/value (incl. fp32 scale) | key IP rel err | value rel MSE | score | worst key layers | worst value layers |\n|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['config']} | {r['bits_per_value_incl_fp32_scale']:.2f} | {r['key_ip_rel_err']:.4f} | {r['value_rel_mse']:.5f} | "
                f"{r['score']:.4f} | {r['worst_key_layers']} | {r['worst_value_layers']} |\n")
print(open(f"{out}/split_k6v4.md").read())
