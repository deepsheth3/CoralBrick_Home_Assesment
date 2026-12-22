"""Refit per-layer 5-bit Lloyd-Max codebooks for the packed KV mode (OMNI_KV_LM5), with vLLM's own RHT.
y = bf16(single_rht(x)) exactly as reshape_and_cache_int4 feeds the write kernel; y /= rms(y) per (token, head);
32 levels per (layer, K/V, head), same init / stop rule as omni_sweep_fns.lloyd_batched (nearest centroid via midpoints).
Usage: fit_lm5_rht.py <capture.pt> <out.pt>   (CPU)"""
import sys
import torch
import vllm.v1.attention.ops.int4_per_token_head as i4
from vllm.v1.attention.ops.int4_per_token_head import single_rht

i4._HADACORE_AVAILABLE = False  # CPU fit: the CUDA-only hadacore op is skipped; PyTorch butterfly = same H x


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


def normalized(x):  # x: [T, H, 64] float32 -> rotated, rms-normalized [T, H, 64]
    y = single_rht(x).to(torch.bfloat16).float()
    return y / y.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)


if __name__ == "__main__":
    cap = torch.load(sys.argv[1])
    cb = torch.zeros(36, 2, 8, 32)
    for l in range(36):
        rows = [normalized(cap[l][r])[:, h].reshape(-1) for r in ("k", "v") for h in range(8)]
        cb[l] = lloyd_mid(torch.stack(rows).contiguous(), 32).view(2, 8, 32)
        # reconstruction rel MSE in the normalized domain, K and V
        err = []
        for i, r in enumerate(("k", "v")):
            y = normalized(cap[l][r])
            c = cb[l, i]  # [8, 32]
            mid = ((c[:, :-1] + c[:, 1:]) / 2)
            idx = torch.stack([torch.searchsorted(mid[h].contiguous(), y[:, h].contiguous()) for h in range(8)], 1)
            yq = torch.gather(c.unsqueeze(0).expand(y.shape[0], -1, -1), 2, idx)
            err.append(((yq - y) ** 2).sum().item() / (y ** 2).sum().item())
        print(f"layer {l:2d} relMSE K {err[0]:.5f} V {err[1]:.5f}", flush=True)
    torch.save({"cb": cb, "rotation": "vllm single_rht (int4_per_token_head)", "scale": "rms fp32",
                "source": sys.argv[1]}, sys.argv[2])
    print("saved", sys.argv[2], tuple(cb.shape))
