"""Diagnose the attention gap in test_lm5.py: is it the harness or the kernel's tf32 dots?
For layer 1 (full attention) and layer 0 (window 128), 3D decode and 2D prefill:
 A: LM5 kernel vs exact fp32 reference (as in test_lm5)
 B: LM5 kernel vs reference with Q_rot, K levels, P*v_scale and V levels rounded to tf32 like tl.dot's default
 C: STOCK int4 kernel vs exact fp32 reference over the stock-dequantized K/V (same harness)
Usage: diag_lm5.py <patched int4 .py> <capture.pt> <codebooks.pt> [layers, default 1,0]"""
import sys
import torch
LAYERS = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1, 0]
import os
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[1], sys.argv[2], sys.argv[3], "cuda"] + (["fa"] if os.environ.get("DIAG_FA") else [])
src = open("/workspace/lm5/test_lm5.py").read().split("worst = {}")[0]  # helpers only
exec(src)


def tf32(x):
    i = x.float().contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)


def ref_rot(Qrot, kl, ks, vl, vs, ctx_lens, q_lens, scale, sinks, window, round_fn):
    """Reference in the rotated space, following the kernel's math (scores = dot(q, levels) * scale/64 * k_rms)."""
    outs, qi = [], 0
    for L, ql, kk, kr, vv, vr in zip(ctx_lens, q_lens, kl, ks, vl, vs):
        qq = round_fn(Qrot[qi:qi + ql].float()); qi += ql
        kk = round_fn(kk).repeat_interleave(8, 1); vv = round_fn(vv).repeat_interleave(8, 1)
        kr = kr.repeat_interleave(8, 1); vr = vr.repeat_interleave(8, 1)
        s = torch.einsum("qhd,khd->hqk", qq, kk) * (scale / 64) * kr.T[:, None, :]
        qpos = torch.arange(L - ql, L, device=dev)[:, None]; kpos = torch.arange(L, device=dev)[None, :]
        mask = kpos <= qpos
        if window > 0:
            mask &= (qpos - kpos) < window
        s = s.masked_fill(~mask, float("-inf"))
        s = torch.cat([s, sinks.float()[:, None, None].expand(-1, ql, 1)], -1)
        p = torch.softmax(s, -1)[..., :-1]
        pv = round_fn(p * vr.T[:, None, :])
        outs.append(torch.einsum("hqk,khd->qhd", pv, vv))
    o = torch.cat(outs)
    return new.single_rht(o, inverse=True) / 64


for layer in LAYERS:
    cb, thr = new.lm5_layer_tables(layer, dev)
    window = 128 if layer % 2 == 0 else 0
    ctx_lens = [300, 77, 513]; T = sum(ctx_lens)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    perm = torch.randperm(NB, device=dev)
    bt = torch.zeros(3, NB, dtype=torch.int32, device=dev); slots, o = [], 0
    for i, L in enumerate(ctx_lens):
        nblk = (L + BS - 1) // BS; blocks = perm[o:o + nblk]; o += nblk; bt[i, :nblk] = blocks
        pos = torch.arange(L, device=dev); slots.append(blocks[pos // BS] * BS + pos % BS)
    slots = torch.cat(slots)
    kc, vc, ks, vs = make_cache(88, False)
    new.reshape_and_cache_int4(K, V, kc, vc, slots, k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
    kcode, krms, dk = ref_quant(K, cb[0], thr[0]); vcode, vrms, dv = ref_quant(V, cb[1], thr[1])
    klev = torch.gather(cb[0].unsqueeze(0).expand(T, -1, -1), 2, kcode)
    vlev = torch.gather(cb[1].unsqueeze(0).expand(T, -1, -1), 2, vcode)
    sinks = torch.randn(64, device=dev); scale = 64 ** -0.5
    # stock cache + its own dequant (nibbles, scale with zp in low mantissa bits)
    kc2, vc2, ks2, vs2 = make_cache(72, False)
    new.reshape_and_cache_int4(K, V, kc2, vc2, slots, k_scale_cache=ks2, v_scale_cache=vs2)

    def stock_deq(cache, sc):
        b = cache[slots // BS, slots % BS, :, :32].long()
        q = torch.stack([b & 0xF, b >> 4], -1).flatten(-2).float()
        bits = sc[slots // BS, slots % BS].view(torch.int32)
        zp = (bits & 0xF).float(); s = (bits & -16).view(torch.float32)
        return new.single_rht((q - zp[..., None]) * s[..., None], inverse=True) / 64
    sk, sv = stock_deq(kc2, ks2), stock_deq(vc2, vs2)
    for use_3d, q_lens in ((True, [1, 1, 1]), (False, [ctx_lens[0], 7, ctx_lens[2]])):
        Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
        Qrot = new.single_rht(Q.float()).to(Q.dtype)
        out = run_attn(new, Q, kc, vc, ks, vs, bt, ctx_lens, q_lens, scale, sinks, window, (cb, thr), use_3d).float()
        A = ref_attn(Q, list((new.single_rht(dk, inverse=True) / 64).split(ctx_lens)),
                     list((new.single_rht(dv, inverse=True) / 64).split(ctx_lens)), ctx_lens, q_lens, scale, sinks, window)
        B = ref_rot(Qrot, klev.split(ctx_lens), krms.split(ctx_lens), vlev.split(ctx_lens), vrms.split(ctx_lens),
                    ctx_lens, q_lens, scale, sinks, window, tf32)
        B32 = ref_rot(Qrot, klev.split(ctx_lens), krms.split(ctx_lens), vlev.split(ctx_lens), vrms.split(ctx_lens),
                      ctx_lens, q_lens, scale, sinks, window, lambda x: x.float())
        out2 = run_attn(new, Q, kc2, vc2, ks2, vs2, bt, ctx_lens, q_lens, scale, sinks, window, None, use_3d).float()
        C = ref_attn(Q, list(sk.split(ctx_lens)), list(sv.split(ctx_lens)), ctx_lens, q_lens, scale, sinks, window)
        e = lambda a, b: f"max {((a - b).abs().max() / b.abs().max()).item():.4f} mean {((a - b).abs().mean() / b.abs().mean()).item():.5f}"
        tag = f"layer {layer} {'3D decode' if use_3d else '2D prefill'}"
        print(f"{tag}: A lm5 vs fp32 ref {e(out, A)} | B lm5 vs tf32-emulated ref {e(out, B)} | "
              f"B32 rotated fp32 ref vs A {e(B32, A)} | C stock vs fp32 ref {e(out2, C)}", flush=True)
