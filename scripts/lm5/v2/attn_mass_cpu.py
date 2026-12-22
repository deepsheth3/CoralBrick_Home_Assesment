"""Offline sizing of "skip value reads for negligible tiles" (not built), from capture.pt, CPU.
For layers 1, 16, 21, 35 and each kv head: the layer's captured queries (8 q heads x 512 tokens) attend over the layer's
4,096 captured keys (full layers) or the last 128 (layer 16: sliding window 128), softmax(q.k / 8), exact fp32, original
K/V (no quantization). Keys are grouped into tiles of 64 in capture order. Per (query row, tile): the tile's maximum
probability. Reported: share of (query, tile) pairs with max p < 1e-4 and < 1e-3, and the output error if those tiles' value
contribution is skipped (scores still computed, so the softmax denominator is unchanged): per-row relative L2 error
(mean / p99 / max) and max abs error / max |output|.
LIMITS: capture.pt is not a contiguous context: each prefill step contributed 256 randomly sampled keys and 32 randomly
sampled queries, across prompts and positions. A "tile" here is 64 random keys, so this measures score concentration, not
real tile locality (recency, sinks, needles); no causal mask; attention sinks (model weights) not included (they would lower
every probability, so more tiles would fall under the thresholds).
Usage: attn_mass_cpu.py <capture.pt> <out.md>"""
import sys
import torch

cap = torch.load(sys.argv[1])
rows_out = []
for layer in (1, 16, 21, 35):
    window = 128 if layer % 2 == 0 else 0
    q, k, v = cap[layer]["q"], cap[layer]["k"], cap[layer]["v"]
    if window:
        k, v = k[-window:], v[-window:]
    T = k.shape[0]; nt = T // 64
    n_pairs = below4 = below3 = 0
    rel_errs = {1e-4: [], 1e-3: []}; maxabs = {1e-4: 0.0, 1e-3: 0.0}; outmax = 0.0
    for h in range(8):
        Q = q[:, h * 8:(h + 1) * 8].reshape(-1, 64)
        P = torch.softmax(Q @ k[:, h].T / 8.0, dim=-1)  # [rows, T]
        out = P @ v[:, h]
        tmax = P.view(P.shape[0], nt, 64).amax(-1)  # [rows, tiles]
        n_pairs += tmax.numel(); below4 += (tmax < 1e-4).sum().item(); below3 += (tmax < 1e-3).sum().item()
        outmax = max(outmax, out.abs().max().item())
        for thr in (1e-4, 1e-3):
            keep = (tmax >= thr).repeat_interleave(64, dim=1).float()
            out_s = (P * keep) @ v[:, h]
            d = out_s - out
            rel_errs[thr].append(d.norm(dim=-1) / out.norm(dim=-1).clamp(min=1e-12))
            maxabs[thr] = max(maxabs[thr], d.abs().max().item())
    row = {"layer": layer, "keys": T, "tiles": nt, "pairs": n_pairs,
           "share_lt_1e-4": below4 / n_pairs, "share_lt_1e-3": below3 / n_pairs}
    for thr in (1e-4, 1e-3):
        r = torch.cat(rel_errs[thr])
        row[f"err_{thr:g}"] = (r.mean().item(), r.quantile(0.99).item(), r.max().item(), maxabs[thr] / outmax)
    rows_out.append(row)
    print(row, flush=True)

with open(sys.argv[2], "w") as f:
    f.write("| layer | keys (tiles of 64) | (query, tile) pairs | max p < 1e-4 | max p < 1e-3 | skip < 1e-4: row rel err mean / p99 / max; max abs err / max|out| | skip < 1e-3: same |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for r in rows_out:
        e4, e3 = r["err_0.0001"], r["err_0.001"]
        f.write(f"| {r['layer']}{' (window 128)' if r['layer'] % 2 == 0 else ''} | {r['keys']} ({r['tiles']}) | {r['pairs']:,} | "
                f"{r['share_lt_1e-4']:.1%} | {r['share_lt_1e-3']:.1%} | {e4[0]:.2e} / {e4[1]:.2e} / {e4[2]:.2e}; {e4[3]:.2e} | "
                f"{e3[0]:.2e} / {e3[1]:.2e} / {e3[2]:.2e}; {e3[3]:.2e} |\n")
print(open(sys.argv[2]).read())
