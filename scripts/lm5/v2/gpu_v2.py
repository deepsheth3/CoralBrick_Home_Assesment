"""Step D: one GPU session, no model load. Compares the measured LM5 read path (installed int4_per_token_head.py, BLOCK_M 128)
with the v2 read path (lm5_decode_v2.py) and sweeps the v2 decode knobs.
 1. accuracy on real layers (capture.pt; layers 0, 1, 21, 35; 3 sequences 300/77/513 tokens; shuffled blocks; sinks; window on
    even layers), decode (3D) and prefill (2D), every v2 variant (LOAD x TABLE x DOT_BF16):
      - vs the measured kernel's output (max abs diff / max |out|)
      - vs the exact fp32 reference over the reference-dequantized K/V in the original space (diag column A)
      - vs a PyTorch reference of v2's own math (bf16 levels; bf16 operands when DOT_BF16=1): kernel correctness on GPU
    The knob sweep and prefill rows use the fastest variant that passes accuracy: vs own-math <= 1% max on decode and prefill.
 2. micro-benchmark, synthetic cache, one sequence, 64K context (as bench_lm5.py): decode (3D) ms per call, measured vs every
    v2 variant at the measured kernel's defaults (16 segments, tile 16, 4 warps); then a knob sweep (segments 16/32/64 x
    tile 16/32/64 x warps 1/2/4/8) for the fastest variant; prefill (2D, 8192 q) for the fastest variant at tile 32/64.
Usage: gpu_v2.py <installed int4 .py> <test_lm5.py> <capture.pt> <codebooks_lm5_rht.pt>"""
import itertools, statistics as st, sys
import torch

INT4, TEST, CAP, CBF = sys.argv[1:5]
sys.argv = [sys.argv[0], INT4, INT4, CAP, CBF, "cuda"]
exec(open(TEST).read().split("worst = {}")[0])  # test_lm5 helpers: new (measured module), cap, make_cache, ref_quant, ref_attn, run_attn
sys.path.insert(0, __import__("os").path.dirname(__file__) or ".")
from lm5_decode_v2 import lm5_v2_tables, lm5_v2_attention

VARIANTS = list(itertools.product((0, 1), (0, 1), (0, 1)))  # LOAD, TABLE, DOT_BF16


def v2_call(Q, kc, vc, ks, vs, bt, ctx_lens, q_lens, scale, sinks, window, tables, use_3d, var, nseg=16, tile=None, warps=4):
    """Same contract as unified_attention_int4: original-space q in, original-space out (rotation done here, as there)."""
    load, table, dotbf = var
    q_rot = new.single_rht(Q.float()).to(Q.dtype)
    out = torch.empty_like(Q)
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=dev)
    segm = None
    if use_3d:
        n = Q.shape[0]
        segm = (torch.empty(n, NQH, nseg, HS, device=dev), torch.empty(n, NQH, nseg, device=dev),
                torch.empty(n, NQH, nseg, device=dev))
    lm5_v2_attention(q_rot, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=max(q_lens),
                     seqused_k=torch.tensor(ctx_lens, dtype=torch.int32, device=dev), softmax_scale=scale / 64,
                     window_size=(window - 1, 0) if window else (-1, -1), block_table=bt, sinks=sinks,
                     k_scale_cache=ks, v_scale_cache=vs, tables=tables, segm=segm, num_segments=nseg, tile_size=tile,
                     num_warps=warps, LOAD=load, TABLE=table, DOT_BF16=dotbf)
    return (new.single_rht(out.float(), inverse=True) / 64).to(Q.dtype)


def own_ref(Q, klev, krms, vlev, vrms, ctx_lens, q_lens, scale, sinks, window, dotbf, table=0):
    """v2's math in PyTorch: rotated bf16 q, levels in bf16 (TABLE 0/1) or fp32 (TABLE 2; rounded to bf16 when dotbf, as
    the kernel casts them for the bf16 dot), score x rms_k, P x rms_v (bf16 if dotbf), fp32 sums."""
    bf = lambda x: x.to(torch.bfloat16).float()
    lvf = bf if (table != 2 or dotbf) else (lambda x: x.float())
    q_rot = new.single_rht(Q.float()).to(Q.dtype).float()
    outs, qi, ti = [], 0, 0
    for L, ql in zip(ctx_lens, q_lens):
        q = q_rot[qi:qi + ql]; qi += ql
        kl = lvf(klev[ti:ti + L]).repeat_interleave(8, 1); vl = lvf(vlev[ti:ti + L]).repeat_interleave(8, 1)
        kr = krms[ti:ti + L].repeat_interleave(8, 1); vr = vrms[ti:ti + L].repeat_interleave(8, 1); ti += L
        s = torch.einsum("qhd,khd->hqk", q, kl) * (scale / 64) * kr.T[:, None, :]
        qpos = torch.arange(L - ql, L, device=dev)[:, None]; kpos = torch.arange(L, device=dev)[None, :]
        mask = kpos <= qpos
        if window:
            mask &= (qpos - kpos) < window
        s = torch.cat([s.masked_fill(~mask, float("-inf")), sinks.float()[:, None, None].expand(-1, ql, 1)], -1)
        p = torch.softmax(s, -1)[..., :-1] * vr.T[:, None, :]
        if dotbf:
            p = bf(p)
        outs.append(torch.einsum("hqk,khd->qhd", p, vl))
    return new.single_rht(torch.cat(outs), inverse=True) / 64


rel = lambda a, b: ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()
# ---- end of helpers (gpu_v2_s2.py execs the file up to here) ----
print("## 1. accuracy (max abs diff / max |reference|), worst over layers 0, 1, 21, 35")
acc = {}
for layer in (0, 1, 21, 35):
    cb, thr = new.lm5_layer_tables(layer, dev)
    tables = lm5_v2_tables(cb)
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
        path = "3D decode" if use_3d else "2D prefill"
        k = (path, "measured")
        acc[k] = {"vs measured": 0.0, "vs exact": max(acc.get(k, {}).get("vs exact", 0), rel(meas, exact)), "vs own math": float("nan")}
        for var in VARIANTS:
            k = (path, f"v2 LOAD={var[0]} TABLE={var[1]} DOT_BF16={var[2]}")
            try:
                o2 = v2_call(Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window, tables, use_3d, var)
            except Exception as e:  # record and go on: one failing variant must not end the session
                print(f"FAILED {k} layer {layer}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                acc[k] = {"vs measured": float("nan"), "vs exact": float("nan"), "vs own math": float("nan")}
                continue
            own = own_ref(Q, klev, krms, vlev, vrms, ctx, q_lens, scale, sinks, window, var[2], var[1])
            d = acc.setdefault(k, {"vs measured": 0.0, "vs exact": 0.0, "vs own math": 0.0})
            d["vs measured"] = max(d["vs measured"], rel(o2, meas)); d["vs exact"] = max(d["vs exact"], rel(o2, exact))
            d["vs own math"] = max(d["vs own math"], rel(o2, own))
print("| path | kernel | vs measured | vs exact fp32 ref | vs own-math ref |\n|---|---|---|---|---|")
for (path, name), d in acc.items():
    print(f"| {path} | {name} | {d['vs measured']:.4f} | {d['vs exact']:.4f} | {d['vs own math']:.4f} |")

print("\n## 2. micro-benchmark (synthetic, one sequence, 64K context, ms per call, median)")
CTX = 65536; NB2 = CTX // BS + 8


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


NB = NB2
kc, vc, ks, vs = make_cache(88, False)
cb, thr = new.lm5_layer_tables(1, dev); tables = lm5_v2_tables(cb)
Kb = torch.randn(CTX, NKV, HS, device=dev, dtype=torch.bfloat16); Vb = torch.randn_like(Kb)
blocks = torch.randperm(NB2, device=dev)[:CTX // BS].int(); bt = blocks[None, :].contiguous()
pos = torch.arange(CTX, device=dev); slots = blocks[pos // BS].long() * BS + pos % BS
for i in range(0, CTX, 8192):
    new.reshape_and_cache_int4(Kb[i:i + 8192], Vb[i:i + 8192], kc, vc, slots[i:i + 8192], k_scale_cache=ks,
                               v_scale_cache=vs, lm5=(cb, thr))
sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
Q1 = torch.randn(1, NQH, HS, device=dev, dtype=torch.bfloat16)
rows = [("measured LM5 (BLOCK_M 128 build), 16 segments, tile 16, 4 warps",
         timeit(lambda: run_attn(new, Q1, kc, vc, ks, vs, bt, [CTX], [1], scale, sinks, 0, (cb, thr), True), 100))]
for var in VARIANTS:
    try:
        t = timeit(lambda: v2_call(Q1, kc, vc, ks, vs, bt, [CTX], [1], scale, sinks, 0, tables, True, var), 100)
    except Exception as e:
        print(f"FAILED decode bench {var}: {type(e).__name__}: {str(e)[:200]}", flush=True); t = float("inf")
    rows.append((f"v2 LOAD={var[0]} TABLE={var[1]} DOT_BF16={var[2]}, 16 segments, tile 16, 4 warps", t))
# Only variants that pass accuracy may be chosen: vs own-math reference <= 1% max, on decode AND prefill (section 1).
ACC_LIMIT = 0.01
passing = [v for v in VARIANTS
           if all(acc.get((p, f"v2 LOAD={v[0]} TABLE={v[1]} DOT_BF16={v[2]}"), {}).get("vs own math", float("nan")) <= ACC_LIMIT
                  for p in ("3D decode", "2D prefill"))]  # nan (failed) compares False -> excluded
print("| decode read, 1 q x 64K | ms | passes accuracy (own-math <= 1%, decode and prefill) |\n|---|---|---|")
print(f"| {rows[0][0]} | {rows[0][1]:.3f} | (reference) |")
for v, r in zip(VARIANTS, rows[1:]):
    print(f"| {r[0]} | {r[1]:.3f} | {'yes' if v in passing else 'NO'} |")
cand = [(r[1], v) for v, r in zip(VARIANTS, rows[1:]) if v in passing and r[1] != float("inf")]
if not cand:
    print("\nNO v2 variant passes accuracy: knob sweep and prefill rows skipped.")
    sys.exit(0)
bvar = min(cand)[1]
print(f"\nknob sweep for v2 LOAD={bvar[0]} TABLE={bvar[1]} DOT_BF16={bvar[2]}:\n| segments | tile | warps | ms |\n|---|---|---|---|")
sweep = []
for nseg, tile, warps in itertools.product((16, 32, 64), (16, 32, 64), (1, 2, 4, 8)):
    try:
        t = timeit(lambda: v2_call(Q1, kc, vc, ks, vs, bt, [CTX], [1], scale, sinks, 0, tables, True, bvar, nseg, tile, warps), 50)
    except Exception as e:
        t = float("nan"); print(f"| {nseg} | {tile} | {warps} | failed: {type(e).__name__} |")
        continue
    sweep.append((t, nseg, tile, warps)); print(f"| {nseg} | {tile} | {warps} | {t:.3f} |", flush=True)
bt_, bseg, btile, bwarps = min(sweep)
print(f"\nBEST decode: v2 LOAD={bvar[0]} TABLE={bvar[1]} DOT_BF16={bvar[2]}, segments {bseg}, tile {btile}, warps {bwarps}: "
      f"{bt_:.3f} ms vs measured {rows[0][1]:.3f} ms ({rows[0][1] / bt_:.2f}x); target <= 0.55 ms")
QP = torch.randn(8192, NQH, HS, device=dev, dtype=torch.bfloat16)
print("\n| prefill read, 8192 q x 64K | ms |\n|---|---|")
print(f"| measured LM5 (BLOCK_M 128) | "
      f"{timeit(lambda: run_attn(new, QP, kc, vc, ks, vs, bt, [CTX], [8192], scale, sinks, 0, (cb, thr), False), 5):.1f} |")
for tile in (32, 64):
    print(f"| v2 best variant, tile {tile}, 4 warps | "
          f"{timeit(lambda: v2_call(QP, kc, vc, ks, vs, bt, [CTX], [8192], scale, sinks, 0, tables, False, bvar, 16, tile, 4), 5):.1f} |")
