"""Session 2 (no model load): (1) fp32-levels variant (TABLE=2) vs the bf16-levels pick (TABLE=0), accuracy and speed;
(2) the load-test shape: 16 sequences x 40K context, decode (3D, 16 segments = what vLLM's metadata provides on H100:
max_seqs_64_segments is 0 below SM 12.0; seq_threshold_3D = 128 // 8 kv heads = 16), measured vs v2, tile 32/64, warps 1/4.
Usage: gpu_v2_s2.py <installed int4 .py> <test_lm5.py> <capture.pt> <codebooks_lm5_rht.pt>"""
import os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "gpu_v2.py")).read().split("# ---- end of helpers")[0]
sys.argv_saved = list(sys.argv)
exec(src)  # defines new, cap, make_cache, ref_quant, ref_attn, run_attn, v2_call, own_ref, rel, VARIANTS, dev, NKV, NQH, HS, BS

S2 = [(1, 0, 1), (1, 2, 0), (1, 2, 1)]  # (LOAD, TABLE, DOT_BF16): bf16-levels pick, fp32 levels + tf32 dot, fp32 levels + bf16 dot
name = lambda v: f"v2 LOAD={v[0]} TABLE={v[1]} ({'fp32' if v[1] == 2 else 'bf16'} levels) DOT_BF16={v[2]}"

print("## 1a. accuracy, worst over layers 0, 1, 21, 35 (max abs diff / max |reference|)")
acc = {}
for layer in (0, 1, 21, 35):
    cb, thr = new.lm5_layer_tables(layer, dev); tables = lm5_v2_tables(cb)
    window = 128 if layer % 2 == 0 else 0
    ctx = [300, 77, 513]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    kc, vc, ks, vs = make_cache(88, False)
    perm = torch.randperm(NB, device=dev); bt = torch.zeros(3, NB, dtype=torch.int32, device=dev); slots, o = [], 0
    for i, L in enumerate(ctx):
        n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
        p = torch.arange(L, device=dev); slots.append(b[p // BS] * BS + p % BS)
    new.reshape_and_cache_int4(K, V, kc, vc, torch.cat(slots), k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
    kcode, krms, dk = ref_quant(K, cb[0], thr[0]); vcode, vrms, dv = ref_quant(V, cb[1], thr[1])
    klev = torch.gather(cb[0].unsqueeze(0).expand(T, -1, -1), 2, kcode)
    vlev = torch.gather(cb[1].unsqueeze(0).expand(T, -1, -1), 2, vcode)
    kx = list((new.single_rht(dk, inverse=True) / 64).split(ctx)); vx = list((new.single_rht(dv, inverse=True) / 64).split(ctx))
    sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
    for use_3d, q_lens in ((True, [1, 1, 1]), (False, [ctx[0], 7, ctx[2]])):
        Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
        exact = ref_attn(Q, kx, vx, ctx, q_lens, scale, sinks, window)
        meas = run_attn(new, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window, (cb, thr), use_3d)
        path = "decode (3D)" if use_3d else "prefill (2D)"
        d = acc.setdefault((path, "measured"), {"m": 0.0, "x": 0.0, "o": float("nan")}); d["x"] = max(d["x"], rel(meas, exact))
        for var in S2:
            o2 = v2_call(Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window, tables, use_3d, var)
            own = own_ref(Q, klev, krms, vlev, vrms, ctx, q_lens, scale, sinks, window, var[2], var[1])
            d = acc.setdefault((path, name(var)), {"m": 0.0, "x": 0.0, "o": 0.0})
            d["m"] = max(d["m"], rel(o2, meas)); d["x"] = max(d["x"], rel(o2, exact)); d["o"] = max(d["o"], rel(o2, own))
print("| path | kernel | vs measured | vs exact fp32 ref | vs own-math ref |\n|---|---|---|---|---|")
for (path, k), d in acc.items():
    print(f"| {path} | {k} | {d['m']:.4f} | {d['x']:.4f} | {d['o']:.4f} |")


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


def fill(nseq, ctx_len):
    """Synthetic cache, nseq sequences of ctx_len tokens in shuffled blocks (random K/V through the measured writer)."""
    global NB
    nblk = ctx_len // BS
    NB = nseq * nblk + 8
    kc, vc, ks, vs = make_cache(88, False)
    blocks = torch.randperm(NB, device=dev)[:nseq * nblk].int().view(nseq, nblk)
    cb, thr = new.lm5_layer_tables(1, dev)
    pos = torch.arange(ctx_len, device=dev)
    for sq in range(nseq):
        slots = blocks[sq][pos // BS].long() * BS + pos % BS
        for i in range(0, ctx_len, 8192):
            Kb = torch.randn(min(8192, ctx_len - i), NKV, HS, device=dev, dtype=torch.bfloat16)
            new.reshape_and_cache_int4(Kb, torch.randn_like(Kb), kc, vc, slots[i:i + 8192], k_scale_cache=ks,
                                       v_scale_cache=vs, lm5=(cb, thr))
    return kc, vc, ks, vs, blocks.contiguous(), cb, thr


sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
print("\n## 1b. speed, one sequence x 64K (ms, median)")
kc, vc, ks, vs, bt, cb, thr = fill(1, 65536); tables = lm5_v2_tables(cb)
Q1 = torch.randn(1, NQH, HS, device=dev, dtype=torch.bfloat16)
QP = torch.randn(8192, NQH, HS, device=dev, dtype=torch.bfloat16)
print("| kernel | decode, 64 seg / tile 32 / 1 warp (best one-sequence setting) | decode, 16 seg / tile 64 / 4 warps | prefill 8192 q, tile 64 / 4 warps |\n|---|---|---|---|")
print(f"| measured LM5 (own defaults) | {timeit(lambda: run_attn(new, Q1, kc, vc, ks, vs, bt, [65536], [1], scale, sinks, 0, (cb, thr), True), 100):.3f} | - | "
      f"{timeit(lambda: run_attn(new, QP, kc, vc, ks, vs, bt, [65536], [8192], scale, sinks, 0, (cb, thr), False), 5):.1f} |")
for var in S2:
    a = timeit(lambda: v2_call(Q1, kc, vc, ks, vs, bt, [65536], [1], scale, sinks, 0, tables, True, var, 64, 32, 1), 100)
    b = timeit(lambda: v2_call(Q1, kc, vc, ks, vs, bt, [65536], [1], scale, sinks, 0, tables, True, var, 16, 64, 4), 100)
    c = timeit(lambda: v2_call(QP, kc, vc, ks, vs, bt, [65536], [8192], scale, sinks, 0, tables, False, var, 16, 64, 4), 5)
    print(f"| {name(var)} | {a:.3f} | {b:.3f} | {c:.1f} |", flush=True)
del kc, vc, ks, vs; torch.cuda.empty_cache()

print("\n## 2. load-test shape: 16 sequences x 40K context, decode (3D, 16 segments), ms per call (median)")
NS, CL = 16, 40960
kc, vc, ks, vs, bt, cb, thr = fill(NS, CL); tables = lm5_v2_tables(cb)
QD = torch.randn(NS, NQH, HS, device=dev, dtype=torch.bfloat16)
print(f"| kernel | tile | warps | ms |\n|---|---|---|---|")
print(f"| measured LM5 | 16 (default) | 4 | "
      f"{timeit(lambda: run_attn(new, QD, kc, vc, ks, vs, bt, [CL] * NS, [1] * NS, scale, sinks, 0, (cb, thr), True), 50):.3f} |")
for var in S2:
    for tile in (32, 64):
        for warps in (1, 4):
            t = timeit(lambda: v2_call(QD, kc, vc, ks, vs, bt, [CL] * NS, [1] * NS, scale, sinks, 0, tables, True, var, 16, tile, warps), 50)
            print(f"| {name(var)} | {tile} | {warps} | {t:.3f} |", flush=True)
