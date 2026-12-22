"""Offline sweep on captured q/k/v (no server). Usage: omni_sweep.py <capture.pt> <repo_path> <out_dir>
Combos: granularity {repo: per-head codebooks pooled over layers and K/V (as the repo's calibrate_per_group),
         perlayer: per (layer, K/V, head)} x variant {lm4 + QJL none/keys/values/both, lm5 (5-bit LM, no QJL)}
         x outlier {off, on (||x|| > 4 x layer median stays BF16)} x protection N in {0, 4} (top-N layers by error).
Errors per (layer, role): keys = relative inner-product error ||<q,k_hat> - <q,k>||_F / ||<q,k>||_F over captured q
(GQA group of the kv head) x keys; values = relative MSE. Score = mean over layers of (key IP rel error + sqrt(value rel MSE)) / 2.
Bits/element per role: base 4 (lm4) or 5 (lm5); QJL +1.5 (64 sign bits + float32 norm per 64-element vector);
outlier: (1-f)*b + f*16 + 1/64 (exempt flag); protected layer: 16. Average over layers and K/V.
omni_best = lowest score with N=4 and average bits < 5.5. omni_repo = repo, lm4, QJL both, no outlier, N=0."""
import itertools, json, math, os, sys
import torch

cap_path, repo, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, "/workspace/omni"); sys.path.insert(0, repo)
os.environ.pop("OMNI_KV_MODE", None)
import omni_kv as ok
from omnistack_rs.quantization.codebook import LloydMaxCalibrator

dev = torch.device("cuda")
torch.manual_seed(20261222)
cap = torch.load(cap_path)
L = sorted(cap)
assert L == list(range(36)), f"captured layers {L}"
Hk, D, GRP = 8, 64, 8
Hm = (ok.sylvester(D) / math.sqrt(D)).to(dev)
G = torch.stack([ok.rademacher_G(h) for h in range(Hk)]).to(dev)


def lloyd_batched(X, C, max_iters=300, tol=1e-6):
    """Repo LloydMaxCalibrator.fit, batched over rows of X (B, N): equal-bin init on sorted data, nearest-centroid
    assignment (argmin |x-c|), centroid = mean of assigned (empty keeps old), stop per fit when max shift < tol."""
    B, N = X.shape
    xs = X.sort(dim=1).values
    bs = N // C
    cent = torch.stack([xs[:, i * bs:(i + 1) * bs].mean(1) for i in range(C)], 1)
    active = torch.ones(B, dtype=torch.bool, device=X.device)
    ones = torch.ones_like(X)
    for _ in range(max_iters):
        a = (X.unsqueeze(2) - cent.unsqueeze(1)).abs().argmin(2)
        s = torch.zeros(B, C, device=X.device).scatter_add_(1, a, X)
        n = torch.zeros(B, C, device=X.device).scatter_add_(1, a, ones)
        new = torch.where(n > 0, s / n.clamp(min=1), cent)
        shift = (new - cent).abs().amax(1)
        cent = torch.where(active.unsqueeze(1), new, cent)
        active = active & (shift >= tol)
        if not active.any():
            break
    return cent.sort(1).values


# check the batched fit against the repo's own class on one sample
chk = torch.randn(20000)
ref = LloydMaxCalibrator().fit(chk).codebook
mine = lloyd_batched(chk.unsqueeze(0).to(dev), 16)[0].cpu()
assert torch.allclose(ref, mine, atol=1e-4), (ref, mine)
print("batched Lloyd-Max == repo LloydMaxCalibrator (max diff %.1e)" % (ref - mine).abs().max())

rot = {l: {r: (cap[l][r].to(dev) @ Hm) for r in ("k", "v")} for l in L}          # (N, Hk, D) rotated
thr = torch.zeros(36, 2)
frac = torch.zeros(36, 2)
for l in L:
    for ri, r in enumerate(("k", "v")):
        nrm = cap[l][r].norm(dim=-1)
        thr[l, ri] = 4 * nrm.median()
        frac[l, ri] = (nrm > thr[l, ri]).float().mean()

cbs = {}
for C in (16, 32):
    # repo granularity: per head, pooled over all layers and K and V (subsample 2M values per head)
    pooled = torch.stack([torch.cat([rot[l][r][:, h].reshape(-1) for l in L for r in ("k", "v")]) for h in range(Hk)])
    pooled = pooled[:, torch.randperm(pooled.shape[1], device=dev)[:2_000_000]]
    cb_repo = lloyd_batched(pooled, C)                                            # (Hk, C)
    cbs[("repo", C)] = cb_repo.view(1, 1, Hk, C).expand(36, 2, Hk, C).contiguous()
    # per layer, separately for K and V (and per head, as the repo)
    per = torch.zeros(36, 2, Hk, C, device=dev)
    for l in L:
        X = torch.stack([rot[l][r][:, h].reshape(-1) for r in ("k", "v") for h in range(Hk)])   # (2*Hk, N)
        per[l] = lloyd_batched(X, C).view(2, Hk, C)
    cbs[("perlayer", C)] = per
    print(f"fitted codebooks C={C}")


def recon(x, cb, qjl):
    bounds = ((cb[..., :-1] + cb[..., 1:]) / 2).contiguous()
    return ok.omni_codec(x, Hm, cb, bounds, G, qjl)


def errors(gran, C, qjl_k, qjl_v, outlier):
    """per-layer (key IP rel error, value rel MSE, bits K, bits V)"""
    res = []
    for l in L:
        k, v, q = cap[l]["k"].to(dev), cap[l]["v"].to(dev), cap[l]["q"].to(dev)
        cb = cbs[(gran, C)][l]
        kh, vh = recon(k, cb[0], qjl_k), recon(v, cb[1], qjl_v)
        if outlier:
            kh = torch.where(k.norm(dim=-1, keepdim=True) > thr[l, 0], k, kh)
            vh = torch.where(v.norm(dim=-1, keepdim=True) > thr[l, 1], v, vh)
        num = den = 0.0
        ks = torch.randperm(k.shape[0], device=dev)[:1024]
        for h in range(Hk):
            Q = q[:, h * GRP:(h + 1) * GRP].reshape(-1, D)
            ip, iph = Q @ k[ks, h].T, Q @ kh[ks, h].T
            num += ((iph - ip) ** 2).sum().item(); den += (ip ** 2).sum().item()
        kerr = math.sqrt(num / den)
        vmse = (((vh - v) ** 2).sum() / (v ** 2).sum()).item()
        b = 4.0 if C == 16 else 5.0
        bk, bv = b + (1.5 if qjl_k else 0), b + (1.5 if qjl_v else 0)
        if outlier:
            bk = (1 - frac[l, 0].item()) * bk + frac[l, 0].item() * 16 + 1 / 64
            bv = (1 - frac[l, 1].item()) * bv + frac[l, 1].item() * 16 + 1 / 64
        res.append((kerr, vmse, bk, bv))
    return res


VARIANTS = {"lm4_qjl_none": (16, False, False), "lm4_qjl_keys": (16, True, False), "lm4_qjl_values": (16, False, True),
            "lm4_qjl_both": (16, True, True), "lm5": (32, False, False)}
rows, per_layer = [], {}
for gran, var, outl in itertools.product(("repo", "perlayer"), VARIANTS, (False, True)):
    C, qk, qv = VARIANTS[var]
    e = errors(gran, C, qk, qv, outl)
    per_layer[(gran, var, outl)] = e
    sc = [(ke + math.sqrt(vm)) / 2 for ke, vm, _, _ in e]
    for N in (0, 4):
        prot = sorted(range(36), key=lambda l: -sc[l])[:N]
        score = sum(0 if l in prot else sc[l] for l in L) / 36
        bits = sum((16 + 16) / 2 if l in prot else (e[l][2] + e[l][3]) / 2 for l in L) / 36
        kerr = sum(0 if l in prot else e[l][0] for l in L) / 36
        vmse = sum(0 if l in prot else e[l][1] for l in L) / 36
        rows.append({"granularity": gran, "variant": var, "outlier": outl, "N_protect": N, "protected": sorted(prot),
                     "score": score, "key_ip_rel_err": kerr, "value_rel_mse": vmse, "avg_bits": bits})

# int4_uniform reference (vLLM mirror)
c = {"Hu": ok.sylvester(D).to(dev), "d1": ok.vllm_rht_signs(D).to(dev)}
i4 = []
for l in L:
    k, v, q = cap[l]["k"].to(dev).bfloat16(), cap[l]["v"].to(dev).bfloat16(), cap[l]["q"].to(dev)
    kh, vh = ok.int4_uniform(k, c).float(), ok.int4_uniform(v, c).float()
    k, v = k.float(), v.float()
    ks = torch.randperm(k.shape[0], device=dev)[:1024]; num = den = 0.0
    for h in range(Hk):
        Q = q[:, h * GRP:(h + 1) * GRP].reshape(-1, D)
        ip, iph = Q @ k[ks, h].T, Q @ kh[ks, h].T
        num += ((iph - ip) ** 2).sum().item(); den += (ip ** 2).sum().item()
    i4.append((math.sqrt(num / den), (((vh - v) ** 2).sum() / (v ** 2).sum()).item()))

ok_rows = [r for r in rows if r["N_protect"] == 4 and r["avg_bits"] < 5.5]
best = min(ok_rows, key=lambda r: r["score"]) if ok_rows else None
repo_row = next(r for r in rows if r["granularity"] == "repo" and r["variant"] == "lm4_qjl_both" and not r["outlier"] and r["N_protect"] == 0)

with open(f"{out}/sweep_summary.md", "w") as f:
    f.write("| granularity | variant | outlier | N protect | avg bits/elem | key IP rel err | value rel MSE | score |\n|---|---|---|---|---|---|---|---|\n")
    for r in sorted(rows, key=lambda r: r["score"]):
        f.write(f"| {r['granularity']} | {r['variant']} | {r['outlier']} | {r['N_protect']} | {r['avg_bits']:.3f} | "
                f"{r['key_ip_rel_err']:.4f} | {r['value_rel_mse']:.4f} | {r['score']:.4f} |\n")
    f.write(f"\nOutlier fraction (||x|| > 4 x layer median): keys mean {frac[:,0].mean():.4%} (max {frac[:,0].max():.4%}), "
            f"values mean {frac[:,1].mean():.4%} (max {frac[:,1].max():.4%}).\n")
    f.write(f"\nomni_repo: {json.dumps(repo_row)}\nomni_best (N=4, avg bits < 5.5, lowest score): {json.dumps(best)}\n")
with open(f"{out}/per_layer.md", "w") as f:
    keys = [("omni_repo", ("repo", "lm4_qjl_both", False))] + ([("omni_best", (best["granularity"], best["variant"], best["outlier"]))] if best else [])
    f.write("| layer | " + " | ".join(f"{n} key IP err | {n} value MSE" for n, _ in keys) + " | int4_uniform key IP err | int4_uniform value MSE |"
            + (" omni_best protected |" if best else "") + "\n|" + "---|" * (1 + 2 * len(keys) + 2 + (1 if best else 0)) + "\n")
    for l in L:
        cells = " | ".join(f"{per_layer[k][l][0]:.4f} | {per_layer[k][l][1]:.4f}" for _, k in keys)
        f.write(f"| {l} | {cells} | {i4[l][0]:.4f} | {i4[l][1]:.4f} |" + (f" {'yes' if l in best['protected'] else ''} |" if best else "") + "\n")
torch.save({"cb": cbs[("repo", 16)].cpu(), "thr": thr}, f"{out}/codebooks_omni_repo.pt")
json.dump({"codebooks": f"{out}/codebooks_omni_repo.pt", "qjl": "both", "outlier": False, "protect": []}, open(f"{out}/cfg_omni_repo.json", "w"))
if best:
    C = VARIANTS[best["variant"]][0]
    torch.save({"cb": cbs[(best["granularity"], C)].cpu(), "thr": thr}, f"{out}/codebooks_omni_best.pt")
    qjl = {"lm4_qjl_none": "none", "lm4_qjl_keys": "keys", "lm4_qjl_values": "values", "lm4_qjl_both": "both", "lm5": "none"}[best["variant"]]
    json.dump({"codebooks": f"{out}/codebooks_omni_best.pt", "qjl": qjl, "outlier": best["outlier"], "protect": best["protected"]},
              open(f"{out}/cfg_omni_best.json", "w"))
json.dump(rows, open(f"{out}/sweep_rows.json", "w"), indent=1)
print(open(f"{out}/sweep_summary.md").read()[-1500:])
