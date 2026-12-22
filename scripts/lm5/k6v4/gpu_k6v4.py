"""B4: K6V4 no-model GPU session. Installed build = K6V4 build (scripts/lm5/k6v4/k6v4_install.sh).
(1) exact checks:
    a. switch unset: the K6V4 build gives the same bytes / outputs as the v2 build for the 5-bit write, the measured 5-bit read
       (2-tuple lm5) and the v2 read (3-tuple), decode and prefill, layers 0 and 1: elements differing must be 0;
    b. K6V4 write through the real entry point (reshape_and_cache_int4 with ("k6v4", tables), vLLM's own RHT on GPU) vs a
       PyTorch reference (same single_rht call, fp32 rms, thresholds): code mismatches, rms rel diff, a -1 slot not written,
       no bytes changed outside written slots. GATE: any code mismatch -> stop.
(2) accuracy through the real entry point (unified_attention_int4 with ("k6v4", tables, info): bf16 levels, bf16 dots, decode
    tile 64 / 4 warps / 16 segments, prefill tile 64 / BLOCK_M 128), layers 0 / 1 / 21 / 35, decode / prefill / mixed:
    vs own math (PyTorch, same rounding points), vs the exact fp32 reference over the K6V4-dequantized K/V, vs the 5-bit v2
    output on the same K/V. GATE: own math > 1% -> stop.
(3) timing, ms (median): decode 1 x 64K and 16 x 40K (3D, 16 segments), prefill 8192 q x 64K, K6V4 vs 5-bit v2 (bf16 levels,
    tile 64 / 4 warps), same harness (rotated q in, rotated out; the rotations are the same for both and excluded).
Usage: gpu_k6v4.py <installed int4 .py> <v2-build int4 .py> <test_lm5.py> <capture.pt> <codebooks_lm5_rht.pt> <codebooks_k6v4_rht.pt>"""
import os, statistics as st, sys
import torch

INT4, INT4V2, TEST, CAP, CB5, CBK = sys.argv[1:7]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v2"))  # gpu_v2's header imports lm5_decode_v2 from its own directory
sys.argv = [sys.argv[0], INT4, TEST, CAP, CB5]
exec(open(os.path.join(HERE, "..", "v2", "gpu_v2.py")).read().split("# ---- end of helpers")[0])
from vllm.v1.attention.ops import lm5_k6v4 as K6  # installed copy
from vllm.v1.attention.ops import lm5_decode_v2 as V2I  # installed copy
v2b = load(INT4V2, "int4_v2build")
bf = lambda x: x.to(torch.bfloat16).float()
STOP = []


def make_cache_k6v4(nb):
    kv = torch.zeros(nb, NKV, BS, 88, dtype=torch.uint8, device=dev)
    return (kv,) + K6.k6v4_views(kv)


def place(ctx, nb):
    perm = torch.randperm(nb, device=dev); bt = torch.zeros(len(ctx), nb, dtype=torch.int32, device=dev); slots, o = [], 0
    for i, L in enumerate(ctx):
        n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
        p = torch.arange(L, device=dev); slots.append(b[p // BS] * BS + p % BS)
    return bt, torch.cat(slots)


def unpack(b, bits):
    bitv = ((b.long().unsqueeze(-1) >> torch.arange(8, device=dev)) & 1).flatten(-2)
    return (bitv[..., :64 * bits].view(*b.shape[:-1], 64, bits) << torch.arange(bits, device=dev)).sum(-1)


def k6v4_ref_codes(X, tab, side):
    y = new.single_rht(X.float()).to(X.dtype).float()
    rms = y.pow(2).mean(-1).sqrt().clamp(min=1e-6)
    thr = tab[f"{side}_thr"]
    codes = torch.stack([torch.searchsorted(thr[h, :-1].contiguous(), (y[:, h] / rms[:, h, None]).contiguous())
                         for h in range(NKV)], 1)
    return codes, rms


print("## (1a) switch unset: K6V4 build vs v2 build (elements differing)")
d1a = 0
for layer in (0, 1):
    cb, thr = new.lm5_layer_tables(layer, dev); window = 128 if layer % 2 == 0 else 0
    ctx = [300, 77, 513]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    bt, slots = place(ctx, NB)
    kca, vca, ksa, vsa = make_cache(88, False); kcb, vcb, ksb, vsb = make_cache(88, False)
    new.reshape_and_cache_int4(K, V, kca, vca, slots, k_scale_cache=ksa, v_scale_cache=vsa, lm5=(cb, thr))
    v2b.reshape_and_cache_int4(K, V, kcb, vcb, slots, k_scale_cache=ksb, v_scale_cache=vsb, lm5=(cb, thr))
    d1a += int((kca != kcb).sum() + (vca != vcb).sum() + (ksa != ksb).sum() + (vsa != vsb).sum())
    sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
    for use_3d, q_lens in ((True, [1, 1, 1]), (False, ctx)):
        Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
        for lm in ((cb, thr), (cb, thr, {"layer": "t", "unsupported": []})):
            a = run_attn(new, Q, kca, vca, ksa, vsa, bt, ctx, q_lens, scale, sinks, window, lm, use_3d)
            b = run_attn(v2b, Q, kca, vca, ksa, vsa, bt, ctx, q_lens, scale, sinks, window, lm, use_3d)
            d1a += int((a != b).sum())
print(f"elements differing: {d1a}")

print("\n## (1b) K6V4 write through the entry point vs PyTorch reference")
res = {"K code mismatches": 0, "V code mismatches": 0, "K rms max rel diff": 0.0, "V rms max rel diff": 0.0,
       "-1 slot bytes written": 0, "bytes changed outside written slots": 0}
for layer in (0, 1, 21, 35):
    tab = K6.k6v4_layer_tables(CBK, layer, dev)
    ctx = [300, 77, 513]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    kv, kc, vc, ks, vs = make_cache_k6v4(NB); bt, slots = place(ctx, NB)
    sm = slots.clone(); sm[5] = -1
    new.reshape_and_cache_int4(K, V, kc, vc, sm, k_scale_cache=ks, v_scale_cache=vs, lm5=("k6v4", tab))
    res["-1 slot bytes written"] += int(kv.transpose(1, 2)[slots[5] // BS, slots[5] % BS].abs().sum())
    new.reshape_and_cache_int4(K[5:6], V[5:6], kc, vc, slots[5:6], k_scale_cache=ks, v_scale_cache=vs, lm5=("k6v4", tab))
    written = torch.zeros(NB, BS, dtype=torch.bool, device=dev); written[slots // BS, slots % BS] = True
    res["bytes changed outside written slots"] += int(kv.transpose(1, 2)[~written].abs().sum())
    for side, X, cache, sc, bits, nby in (("k", K, kc, ks, 6, 48), ("v", V, vc, vs, 4, 32)):
        codes_ref, rms_ref = k6v4_ref_codes(X, tab, side)
        codes = unpack(cache[slots // BS, slots % BS, :, :nby], bits)
        res[f"{side.upper()} code mismatches"] += int((codes != codes_ref).sum())
        r = sc[slots // BS, slots % BS]
        res[f"{side.upper()} rms max rel diff"] = max(res[f"{side.upper()} rms max rel diff"], ((r - rms_ref).abs() / rms_ref).max().item())
for k, v in res.items():
    print(f"{k}: {v}")
if res["K code mismatches"] or res["V code mismatches"] or res["-1 slot bytes written"] or res["bytes changed outside written slots"]:
    STOP.append("packing not exact")

print("\n## (2) accuracy through the entry point, worst over layers 0 / 1 / 21 / 35 (max abs diff / max |reference|)")
acc = {}
for layer in (0, 1, 21, 35):
    tab = K6.k6v4_layer_tables(CBK, layer, dev); cb, thr = new.lm5_layer_tables(layer, dev)
    window = 128 if layer % 2 == 0 else 0
    ctx = [300, 77, 513, 129]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    kv, kc, vc, ks, vs = make_cache_k6v4(NB); bt, slots = place(ctx, NB)
    new.reshape_and_cache_int4(K, V, kc, vc, slots, k_scale_cache=ks, v_scale_cache=vs, lm5=("k6v4", tab))
    kc5, vc5, ks5, vs5 = make_cache(88, False)
    new.reshape_and_cache_int4(K, V, kc5, vc5, slots, k_scale_cache=ks5, v_scale_cache=vs5, lm5=(cb, thr))
    lev = {}
    for side, X in (("k", K), ("v", V)):
        codes, rms = k6v4_ref_codes(X, tab, side)
        lev[side] = (torch.gather(tab[f"{side}_lv32"].unsqueeze(0).expand(T, -1, -1), 2, codes), rms)
    # exact reference: K6V4-dequantized K / V back in the original space, fp32 attention on the original q
    dk = new.single_rht(lev["k"][0] * lev["k"][1][..., None], inverse=True) / 64
    dv = new.single_rht(lev["v"][0] * lev["v"][1][..., None], inverse=True) / 64
    sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
    for case, q_lens, use_3d in (("decode", [1, 1, 1, 1], True), ("prefill", ctx, False), ("mixed", [1, 77, 1, 64], False)):
        Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
        out = run_attn(new, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window,
                       ("k6v4", tab, {"layer": f"b4.{layer}", "unsupported": []}), use_3d)
        own = own_ref(Q, lev["k"][0], lev["k"][1], lev["v"][0], lev["v"][1], ctx, q_lens, scale, sinks, window, 1, 0)
        exact = ref_attn(Q, list(dk.split(ctx)), list(dv.split(ctx)), ctx, q_lens, scale, sinks, window)
        five = run_attn(new, Q, kc5, vc5, ks5, vs5, bt, ctx, q_lens, scale, sinks, window,
                        (cb, thr, {"layer": "b4", "unsupported": []}), use_3d)
        d = acc.setdefault(case, [0.0, 0.0, 0.0, 0.0])
        d[0] = max(d[0], rel(out, own)); d[1] = max(d[1], rel(out, exact)); d[2] = max(d[2], rel(five, exact)); d[3] = max(d[3], rel(out, five))
print("| case | K6V4 vs own math | K6V4 vs exact (its own dequantized K/V) | 5-bit v2 vs exact (same scale) | K6V4 vs 5-bit v2 output |")
print("|---|---|---|---|---|")
for case, d in acc.items():
    print(f"| {case} | {d[0]:.4f} | {d[1]:.4f} | {d[2]:.4f} | {d[3]:.4f} |")
if max(d[0] for d in acc.values()) > 0.01:
    STOP.append("own-math error above 1%")
if STOP:
    print("\nSTOP:", STOP); sys.exit(2)


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


print("\n## (3) timing, ms per call (median), rotated q in / rotated out, same harness")
sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5 / 64
tabk = K6.k6v4_layer_tables(CBK, 1, dev); cb, thr = new.lm5_layer_tables(1, dev); tab5 = V2I.lm5_v2_tables(cb)
print("| shape | 5-bit v2 (bf16 levels) | K6V4 | K6V4 / 5-bit |\n|---|---|---|---|")
for nseq, ctx_len, ql in ((1, 65536, 1), (16, 40960, 1), (1, 65536, 8192)):
    nb = nseq * ctx_len // BS + 8
    kv, kc, vc, ks, vs = make_cache_k6v4(nb)
    NB = nb; kc5, vc5, ks5, vs5 = make_cache(88, False)
    blocks = torch.randperm(nb, device=dev)[:nseq * ctx_len // BS].int().view(nseq, -1).contiguous()
    pos = torch.arange(ctx_len, device=dev)
    for sq in range(nseq):
        sl = blocks[sq][pos // BS].long() * BS + pos % BS
        for i in range(0, ctx_len, 8192):
            Kb = torch.randn(min(8192, ctx_len - i), NKV, HS, device=dev, dtype=torch.bfloat16); Vb = torch.randn_like(Kb)
            new.reshape_and_cache_int4(Kb, Vb, kc, vc, sl[i:i + 8192], k_scale_cache=ks, v_scale_cache=vs, lm5=("k6v4", tabk))
            new.reshape_and_cache_int4(Kb, Vb, kc5, vc5, sl[i:i + 8192], k_scale_cache=ks5, v_scale_cache=vs5, lm5=(cb, thr))
    n = nseq * ql
    q = torch.randn(n, NQH, HS, device=dev, dtype=torch.bfloat16); out = torch.empty_like(q)
    cu = torch.tensor([0] + [ql * (i + 1) for i in range(nseq)], dtype=torch.int32, device=dev)
    sk = torch.full((nseq,), ctx_len, dtype=torch.int32, device=dev)
    segm = (torch.empty(n, NQH, 16, HS, device=dev), torch.empty(n, NQH, 16, device=dev), torch.empty(n, NQH, 16, device=dev)) if ql == 1 else None
    common = dict(cu_seqlens_q=cu, max_seqlen_q=ql, seqused_k=sk, softmax_scale=scale, window_size=(-1, -1), block_table=blocks,
                  sinks=sinks, segm=segm, num_segments=16, tile_size=64, num_warps=4)
    t5 = timeit(lambda: V2I.lm5_v2_attention(q, kc5, vc5, out, k_scale_cache=ks5, v_scale_cache=vs5, tables=tab5,
                                             LOAD=1, TABLE=0, DOT_BF16=1, **common), 100 if ql == 1 else 5)
    t6 = timeit(lambda: K6.k6v4_attention(q, kc, vc, out, k_scale_cache=ks, v_scale_cache=vs, tab=tabk,
                                          DOT_BF16=1, TABLE=0, **common), 100 if ql == 1 else 5)
    name = f"{'decode' if ql == 1 else 'prefill 8192 q'} {nseq} x {ctx_len // 1024}K"
    print(f"| {name} | {t5:.3f} | {t6:.3f} | {t6 / t5:.2f} |", flush=True)
    del kv, kc, vc, ks, vs, kc5, vc5, ks5, vs5; torch.cuda.empty_cache()
