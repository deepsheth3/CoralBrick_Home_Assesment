"""Session 3 (no model load): (A) where the v2 read call's time goes, (B) v2 with both rotations inside the kernel (ROT=1).
Server configuration throughout: bf16 levels (LOAD 1, TABLE 0, DOT_BF16 1), decode tile 64 / 4 warps, 16 segments (H100).
Shapes: 1 x 64K and 16 x 40K, decode. Timing as gpu_v2.py (CUDA events, median, 3 warm-ups).
(A) parts of unified_attention_int4's v2 path, each timed alone: q.float(), single_rht(q), .to(bf16), attention kernel,
    reduce_segments, out.float(), single_rht(out, inverse), / rht_norm, .to(bf16) + out.copy_(); plus the whole entry call
    (installed v2 build, OMNI_KV_LM5_V2 element) and the sum of parts.
(B) ROT=1 (original-space q in, original-space out, no separate rotation calls): accuracy on layers 0/1/21/35 (decode and
    prefill) vs the entry point (vLLM's own rotations) and vs own math; time at both shapes vs the entry call.
Usage: gpu_v2_s3.py <installed int4 .py> <test_lm5.py> <capture.pt> <codebooks_lm5_rht.pt>"""
import os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "gpu_v2.py")).read().split("# ---- end of helpers")[0])
import importlib
v2 = importlib.import_module("lm5_decode_v2")  # the repo copy (has ROT / parts); the installed one is the measured v2 build
VAR = dict(LOAD=1, TABLE=0, DOT_BF16=1); KN = dict(tile_size=64, num_warps=4)
D = new._get_rht_signs(64, 0, dev).float().contiguous()
Hm = new._get_hadamard_matrix(64, torch.float32, dev).contiguous()
assert torch.allclose(new.single_rht(torch.eye(64, device=dev)), (torch.eye(64, device=dev) * D) @ Hm, atol=0.05), "H/D"


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


def fill(nseq, ctx_len):
    global NB
    nblk = ctx_len // BS; NB = nseq * nblk + 8
    kc, vc, ks, vs = make_cache(88, False)
    blocks = torch.randperm(NB, device=dev)[:nseq * nblk].int().view(nseq, nblk)
    cb, thr = new.lm5_layer_tables(1, dev); pos = torch.arange(ctx_len, device=dev)
    for sq in range(nseq):
        slots = blocks[sq][pos // BS].long() * BS + pos % BS
        for i in range(0, ctx_len, 8192):
            Kb = torch.randn(min(8192, ctx_len - i), NKV, HS, device=dev, dtype=torch.bfloat16)
            new.reshape_and_cache_int4(Kb, torch.randn_like(Kb), kc, vc, slots[i:i + 8192], k_scale_cache=ks,
                                       v_scale_cache=vs, lm5=(cb, thr))
    return kc, vc, ks, vs, blocks.contiguous(), cb, thr


print("## (B1) ROT=1 accuracy, worst over layers 0, 1, 21, 35 (max abs diff / max |reference|)")
accb = {}
for layer in (0, 1, 21, 35):
    cb, thr = new.lm5_layer_tables(layer, dev); tables = v2.lm5_v2_tables(cb)
    window = 128 if layer % 2 == 0 else 0
    ctx = [300, 77, 513]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    kc, vc, ks, vs = make_cache(88, False)
    perm = torch.randperm(NB, device=dev); bt = torch.zeros(3, NB, dtype=torch.int32, device=dev); slots, o = [], 0
    for i, L in enumerate(ctx):
        n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
        p = torch.arange(L, device=dev); slots.append(b[p // BS] * BS + p % BS)
    new.reshape_and_cache_int4(K, V, kc, vc, torch.cat(slots), k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
    kcode, krms, _ = ref_quant(K, cb[0], thr[0]); vcode, vrms, _ = ref_quant(V, cb[1], thr[1])
    klev = torch.gather(cb[0].unsqueeze(0).expand(T, -1, -1), 2, kcode)
    vlev = torch.gather(cb[1].unsqueeze(0).expand(T, -1, -1), 2, vcode)
    sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
    for use_3d, q_lens in ((True, [1, 1, 1]), (False, [ctx[0], 7, ctx[2]])):
        Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
        entry = run_attn(new, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window,
                         (cb, thr, {"layer": f"s3.{layer}", "unsupported": []}), use_3d)
        own = own_ref(Q, klev, krms, vlev, vrms, ctx, q_lens, scale, sinks, window, 1, 0)
        cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=dev)
        n = sum(q_lens)
        segm = (torch.empty(n, NQH, 16, HS, device=dev), torch.empty(n, NQH, 16, device=dev),
                torch.empty(n, NQH, 16, device=dev)) if use_3d else None
        out = torch.empty_like(Q)
        v2.lm5_v2_attention(Q, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=max(q_lens),
                            seqused_k=torch.tensor(ctx, dtype=torch.int32, device=dev), softmax_scale=scale / 64,
                            window_size=(window - 1, 0) if window else (-1, -1), block_table=bt, sinks=sinks,
                            k_scale_cache=ks, v_scale_cache=vs, tables=tables, segm=segm, num_segments=16,
                            rot=(D, Hm), **KN, **VAR)
        k = "decode (3D)" if use_3d else "prefill (2D)"
        d = accb.setdefault(k, [0.0, 0.0]); d[0] = max(d[0], rel(out, entry)); d[1] = max(d[1], rel(out, own))
print("| path | ROT=1 vs entry point (vLLM rotations) | ROT=1 vs own math |\n|---|---|---|")
for k, (a, b) in accb.items():
    print(f"| {k} | {a:.4f} | {b:.4f} |")

sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
for nseq, ctx_len in ((1, 65536), (16, 40960)):
    kc, vc, ks, vs, bt, cb, thr = fill(nseq, ctx_len); tables = v2.lm5_v2_tables(cb)
    q = torch.randn(nseq, NQH, HS, device=dev, dtype=torch.bfloat16)
    cu = torch.arange(nseq + 1, dtype=torch.int32, device=dev); sk = torch.full((nseq,), ctx_len, dtype=torch.int32, device=dev)
    segm = (torch.empty(nseq, NQH, 16, HS, device=dev), torch.empty(nseq, NQH, 16, device=dev), torch.empty(nseq, NQH, 16, device=dev))
    qf = q.float(); qr = new.single_rht(qf); qrb = qr.to(q.dtype)
    out = torch.empty_like(q); of = out.float(); oi = new.single_rht(of, inverse=True); od = oi / 64
    call = lambda parts, qq=qrb, rot=None: v2.lm5_v2_attention(
        qq, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sk, softmax_scale=scale / 64, window_size=(-1, -1),
        block_table=bt, sinks=sinks, k_scale_cache=ks, v_scale_cache=vs, tables=tables, segm=segm, num_segments=16,
        rot=rot, parts=parts, **KN, **VAR)
    parts = [("q.float()", lambda: q.float()), ("single_rht(q) (hadacore)", lambda: new.single_rht(qf)),
             ("q_rot.to(bf16)", lambda: qr.to(q.dtype)), ("attention kernel", lambda: call(("kernel",))),
             ("reduce_segments", lambda: call(("reduce",))), ("out.float()", lambda: out.float()),
             ("single_rht(out, inverse)", lambda: new.single_rht(of, inverse=True)), ("/ rht_norm", lambda: oi / 64),
             ("out.copy_(.to(bf16))", lambda: out.copy_(od.to(q.dtype)))]
    print(f"\n## (A) breakdown, {nseq} x {ctx_len // 1024}K decode, ms per call (median of 100)\n| part | ms |\n|---|---|")
    tot = 0.0
    for name, fn in parts:
        t = timeit(fn, 100); tot += t; print(f"| {name} | {t:.4f} |")
    print(f"| sum of parts | {tot:.4f} |")
    entry = timeit(lambda: run_attn(new, q, kc, vc, ks, vs, bt, [ctx_len] * nseq, [1] * nseq, scale, sinks, 0,
                                    (cb, thr, {"layer": "s3.bench", "unsupported": []}), True), 100)
    print(f"| whole entry call (unified_attention_int4, v2 path, incl. segm buffer allocation in the test harness) | {entry:.4f} |")
    rot1 = timeit(lambda: call(("kernel", "reduce"), qq=q, rot=(D, Hm)), 100)
    print(f"| (B2) ROT=1: kernel + reduce, no separate rotation calls | {rot1:.4f} |")
    print(f"| ROT=0 kernel + reduce (for comparison) | {timeit(lambda: call(('kernel', 'reduce')), 100):.4f} |")
