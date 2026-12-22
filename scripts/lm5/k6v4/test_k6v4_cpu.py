"""B3: CPU (Triton interpreter) check of the K6V4 module (lm5_k6v4.py) on real K/V/Q from capture.pt.
Layers 0 (sliding window 128), 1 and 21 (full); cache in both physical layouts (HND, NHD) through k6v4_views(); sinks.
 (1) write kernel vs a PyTorch reference: codes (independent bit unpack in PyTorch, K 6-bit from bytes 0-47, V 4-bit from bytes
     52-83) and rms (fp32 views at bytes 48 and 84) exactly; a slot of -1 must not be written; nothing outside a written slot
     changes.
 (2) attention vs a PyTorch reference of the same math (rotated space, levels from the table, score x k_rms, P x v_rms):
     decode (3D, 4 segments), prefill (2D), mixed (decode rows next to a prefill row); TABLE 0 (bf16 levels) and 2 (fp32).
     fp32 dots (DOT_BF16=0) only: that path has no fp32 -> bf16 cast in the kernel, so the interpreter's truncating cast does not
     enter, and the interpreter's bf16 tl.dot is wrong (cpu_container/bf16dot.py), so DOT_BF16=1 is checked on GPU only.
Usage (container): TRITON_INTERPRET=1 python test_k6v4_cpu.py <capture.pt> <codebooks_k6v4_rht.pt>"""
import sys
import torch
from lm5_k6v4 import k6v4_views, k6v4_layer_tables, k6v4_write, k6v4_attention, K_BITS, V_BITS, K_BYTES, V_BYTES
from rht_ref import rht

torch.manual_seed(0)
NKV, NQH, HS, BS, NB = 8, 64, 64, 16, 64
cap = torch.load(sys.argv[1]); CBF = sys.argv[2]
bf = lambda x: x.to(torch.bfloat16).float()


def unpack(b, bits):  # [T, H, nbytes] uint8 -> [T, H, 64] codes
    bitv = ((b.long().unsqueeze(-1) >> torch.arange(8)) & 1).flatten(-2)
    return (bitv[..., :64 * bits].view(*b.shape[:-1], 64, bits) << torch.arange(bits)).sum(-1)


worst = {}
note = lambda k, v: worst.__setitem__(k, max(worst.get(k, 0.0), float(v)))
for layer in (0, 1, 21):
    tab = k6v4_layer_tables(CBF, layer, "cpu")
    window = 128 if layer % 2 == 0 else 0
    ctx = [70, 33, 129]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(torch.bfloat16); V = cap[layer]["v"][:T].to(torch.bfloat16)
    Kr = rht(K.float()).to(torch.bfloat16); Vr = rht(V.float()).to(torch.bfloat16)  # what reshape_and_cache_int4 feeds the writer
    for nhd in (False, True):
        kv = (torch.zeros(NB, BS, NKV, 88, dtype=torch.uint8).permute(0, 2, 1, 3) if nhd
              else torch.zeros(NB, NKV, BS, 88, dtype=torch.uint8))
        kc, vc, ks, vs = k6v4_views(kv)
        perm = torch.randperm(NB); bt = torch.zeros(3, NB, dtype=torch.int32); slots, o = [], 0
        for i, L in enumerate(ctx):
            n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
            p = torch.arange(L); slots.append(b[p // BS] * BS + p % BS)
        slots = torch.cat(slots)
        sm = slots.clone(); sm[5] = -1
        k6v4_write(Kr, Vr, kc, vc, ks, vs, sm, tab)
        assert kv.transpose(1, 2)[slots[5] // BS, slots[5] % BS].abs().sum() == 0, "slot -1 written"
        k6v4_write(Kr[5:6], Vr[5:6], kc, vc, ks, vs, slots[5:6], tab)
        written = torch.zeros(NB, BS, dtype=torch.bool); written[slots // BS, slots % BS] = True
        note("bytes changed outside written slots", kv.transpose(1, 2)[~written].abs().sum())
        lev = {}
        for side, (Xr, cache, sc, bits, nby) in enumerate(((Kr, kc, ks, K_BITS, K_BYTES), (Vr, vc, vs, V_BITS, V_BYTES))):
            s = "kv"[side]; lv = tab[f"{s}_lv32"]; thr = tab[f"{s}_thr"]
            y = Xr.float(); rms_ref = y.pow(2).mean(-1).sqrt().clamp(min=1e-6)
            codes_ref = torch.stack([torch.searchsorted(thr[h, :-1].contiguous(), (y[:, h] / rms_ref[:, h, None]).contiguous())
                                     for h in range(NKV)], 1)
            codes = unpack(cache[slots // BS, slots % BS, :, :nby], bits)
            rms = sc[slots // BS, slots % BS]
            note(f"{s.upper()} code mismatches", (codes != codes_ref).sum())
            note(f"{s.upper()} rms max rel diff", ((rms - rms_ref).abs() / rms_ref).max())
            lev[s] = (torch.gather(lv.unsqueeze(0).expand(T, -1, -1), 2, codes_ref), rms_ref)
        sinks = torch.randn(NQH); scale = HS ** -0.5 / 64
        for case, q_lens in (("decode", [1, 1, 1]), ("prefill", ctx), ("mixed", [1, ctx[1], 1])):
            Qr = bf(rht(cap[layer]["q"][torch.arange(sum(q_lens)) % 512].float())).to(torch.bfloat16).contiguous()
            cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32); n = sum(q_lens)
            segm = (torch.empty(n, NQH, 4, HS), torch.empty(n, NQH, 4), torch.empty(n, NQH, 4)) if case == "decode" else None
            for table in (0, 2):
                lvf = bf if table == 0 else (lambda x: x)
                outs, qi, ti = [], 0, 0
                for L, ql in zip(ctx, q_lens):
                    q = Qr[qi:qi + ql].float(); qi += ql
                    kl = lvf(lev["k"][0][ti:ti + L]).repeat_interleave(8, 1); vl = lvf(lev["v"][0][ti:ti + L]).repeat_interleave(8, 1)
                    kr = lev["k"][1][ti:ti + L].repeat_interleave(8, 1); vr = lev["v"][1][ti:ti + L].repeat_interleave(8, 1); ti += L
                    sc_ = torch.einsum("qhd,khd->hqk", q, kl) * scale * kr.T[:, None, :]
                    qpos = torch.arange(L - ql, L)[:, None]; kpos = torch.arange(L)[None, :]
                    mask = kpos <= qpos
                    if window:
                        mask &= (qpos - kpos) < window
                    sc_ = torch.cat([sc_.masked_fill(~mask, float("-inf")), sinks[:, None, None].expand(-1, ql, 1)], -1)
                    p = torch.softmax(sc_, -1)[..., :-1] * vr.T[:, None, :]
                    outs.append(torch.einsum("hqk,khd->qhd", p, vl))
                ref = torch.cat(outs)
                out = torch.zeros(n, NQH, HS)
                k6v4_attention(Qr, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=max(q_lens),
                               seqused_k=torch.tensor(ctx, dtype=torch.int32), softmax_scale=scale,
                               window_size=(window - 1, 0) if window else (-1, -1), block_table=bt, sinks=sinks,
                               k_scale_cache=ks, v_scale_cache=vs, tab=tab, segm=segm, num_segments=4,
                               DOT_BF16=0, TABLE=table)
                note(f"attention {case} TABLE={table} (max abs err / max |ref|)", (out - ref).abs().max() / ref.abs().max())
    print(f"layer {layer} done", flush=True)
for k, v in worst.items():
    print(f"{k}: {v:.3g}")
