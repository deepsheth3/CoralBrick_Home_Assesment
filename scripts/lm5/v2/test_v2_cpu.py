"""Offline (CPU) correctness of the v2 LM5 read path: Triton interpreter (TRITON_INTERPRET=1) vs a PyTorch reference of
the same math. Real K/V/Q of capture.pt, real per-layer codebooks; the cache is packed here in PyTorch (independent of the
Triton write kernel, which the M1 GPU test already checked bit-exact). Layers 0 (sliding window 128) and 1 (full),
sinks, 3 sequences in shuffled 16-token blocks, decode (3D, 4 segments) and a short prefill (2D).
Variants: LOAD 0/1 x TABLE 0/1/2 x DOT_BF16 0/1 (TABLE 2 = fp32 levels).
  - DOT_BF16=0: kernel vs reference with bf16 levels and fp32 math (the interpreter runs dots in fp32).
  - DOT_BF16=1: same, reference with q, levels and P*rms rounded to bf16 as the kernel feeds tl.dot.
Usage (in the container): TRITON_INTERPRET=1 python test_v2_cpu.py <capture.pt> <codebooks_lm5_rht.pt>"""
import math, sys
import torch
from lm5_decode_v2 import lm5_v2_tables, lm5_v2_attention
from rht_ref import rht

torch.manual_seed(0)
NKV, NQH, HS, BS, NB = 8, 64, 64, 16, 64
cap = torch.load(sys.argv[1])
CB = torch.load(sys.argv[2])["cb"].float()  # [36, 2, 8, 32]


def quant(x, cb):  # x [T, 8, 64] original space -> codes [T,8,64], rms [T,8]
    y = rht(x.float()).to(torch.bfloat16).float()
    rms = y.pow(2).mean(-1).sqrt().clamp(min=1e-6)
    mid = (cb[:, :-1] + cb[:, 1:]) / 2
    codes = torch.stack([torch.searchsorted(mid[h].contiguous(), (y[:, h] / rms[:, h, None]).contiguous())
                         for h in range(NKV)], 1)
    return codes, rms


def pack(codes):  # [T, 8, 64] -> [T, 8, 40] uint8, code e = bits [5e, 5e+5) little-endian
    bits = ((codes.unsqueeze(-1) >> torch.arange(5)) & 1).flatten(-2)  # [T, 8, 320]
    return (bits.view(*bits.shape[:-1], 40, 8) << torch.arange(8)).sum(-1).to(torch.uint8)


def bf(x):
    return x.to(torch.bfloat16).float()


worst = {}
for layer in (0, 1):
    window = 128 if layer % 2 == 0 else 0
    ctx = [70, 33, 129]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(torch.bfloat16); V = cap[layer]["v"][:T].to(torch.bfloat16)
    kv = torch.zeros(NB, NKV, BS, 88, dtype=torch.uint8)
    kc = kv.transpose(1, 2)[..., :44]; vc = kv.transpose(1, 2)[..., 44:]
    kvf = kv.view(torch.float32)  # [NB, NKV, BS, 22]
    ks = kvf[..., 10].transpose(1, 2); vs = kvf[..., 21].transpose(1, 2)  # [NB, BS, NKV]
    perm = torch.randperm(NB); bt = torch.zeros(3, NB, dtype=torch.int32); slots, o = [], 0
    for i, L in enumerate(ctx):
        n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
        p = torch.arange(L); slots.append(b[p // BS] * BS + p % BS)
    slots = torch.cat(slots)
    lv = {}
    for side, (X, cache, sc) in enumerate(((K, kc, ks), (V, vc, vs))):
        codes, rms = quant(X, CB[layer, side])
        cache[slots // BS, slots % BS, :, :40] = pack(codes)
        sc[slots // BS, slots % BS] = rms
        lv[side] = (torch.gather(CB[layer, side].unsqueeze(0).expand(T, -1, -1), 2, codes), rms)  # fp32 levels
    tables = lm5_v2_tables(CB[layer])
    sinks = torch.randn(NQH)
    scale = HS ** -0.5 / 64
    for q_lens in ([1, 1, 1], [ctx[0], 7, ctx[2]]):
        Q = bf(rht(cap[layer]["q"][torch.arange(sum(q_lens)) % 512].float())).to(torch.bfloat16).contiguous()
        cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32)
        segm = None
        if max(q_lens) == 1:
            segm = (torch.empty(sum(q_lens), NQH, 4, HS), torch.empty(sum(q_lens), NQH, 4), torch.empty(sum(q_lens), NQH, 4))
        for dot_bf16, table in [(d, t) for d in (0, 1) for t in (0, 1, 2)]:
            lvf = (lambda x: x) if table == 2 else bf  # TABLE 2 keeps fp32 levels
            # reference
            outs, qi, ti = [], 0, 0
            for L, ql in zip(ctx, q_lens):
                q = Q[qi:qi + ql].float(); qi += ql
                kl, kr = lv[0][0][ti:ti + L], lv[0][1][ti:ti + L]; vl, vr = lv[1][0][ti:ti + L], lv[1][1][ti:ti + L]; ti += L
                kl = lvf(kl).repeat_interleave(8, 1); vl = lvf(vl).repeat_interleave(8, 1)
                if dot_bf16:
                    kl, vl = bf(kl), bf(vl)
                kr = kr.repeat_interleave(8, 1); vr = vr.repeat_interleave(8, 1)
                s = torch.einsum("qhd,khd->hqk", q, kl) * scale * kr.T[:, None, :]
                qpos = torch.arange(L - ql, L)[:, None]; kpos = torch.arange(L)[None, :]
                mask = kpos <= qpos
                if window:
                    mask &= (qpos - kpos) < window
                s = torch.cat([s.masked_fill(~mask, float("-inf")), sinks[:, None, None].expand(-1, ql, 1)], -1)
                p = torch.softmax(s, -1)[..., :-1] * vr.T[:, None, :]
                if dot_bf16:
                    p = bf(p)
                outs.append(torch.einsum("hqk,khd->qhd", p, vl))
            ref = torch.cat(outs)
            for load in (0, 1):
                if True:
                    out = torch.zeros(sum(q_lens), NQH, HS, dtype=torch.float32)
                    lm5_v2_attention(Q, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=max(q_lens),
                                     seqused_k=torch.tensor(ctx, dtype=torch.int32), softmax_scale=scale,
                                     window_size=(window - 1, 0) if window else (-1, -1), block_table=bt, sinks=sinks,
                                     k_scale_cache=ks, v_scale_cache=vs, tables=tables, segm=segm,
                                     num_segments=4, LOAD=load, TABLE=table, DOT_BF16=dot_bf16)
                    err = ((out - ref).abs().max() / ref.abs().max()).item()
                    key = f"{'3D decode' if segm else '2D prefill'} DOT_BF16={dot_bf16}"
                    worst[key] = max(worst.get(key, 0.0), err)
                    print(f"layer {layer} {key} LOAD={load} TABLE={table}: max abs err / max|ref| = {err:.2e}", flush=True)
print("WORST:", {k: f"{v:.2e}" for k, v in worst.items()})
