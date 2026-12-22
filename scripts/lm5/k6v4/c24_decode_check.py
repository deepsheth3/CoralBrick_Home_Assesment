"""c=24 decode hypothesis check (no model): vLLM sends decode batches of more than seq_threshold_3D = 16 sequences to the 2D path
(no softmax segments). Times the installed v2 kernel (5-bit, bf16 levels, tile 64, 4 warps) on a synthetic cache:
16 x 40K 3D (16 segments; what c=16 decode uses), 24 x 40K 3D (16 segments; what it would cost if allowed), 24 x 40K 2D
(what c=24 decode uses). ms per call, median, same method as gpu_v2.py.
Usage: c24_decode_check.py <installed int4 .py> <test_lm5.py> <capture.pt> <codebooks_lm5_rht.pt>"""
import os, statistics as st, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v2"))
exec(open(os.path.join(HERE, "..", "v2", "gpu_v2.py")).read().split("# ---- end of helpers")[0])
from vllm.v1.attention.ops import lm5_decode_v2 as V2I


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


cb, thr = new.lm5_layer_tables(1, dev); tab = V2I.lm5_v2_tables(cb)
sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5 / 64; CL = 40960
print("| shape | path | ms per call |\n|---|---|---|")
for nseq, modes in ((16, ("3D",)), (24, ("3D", "2D"))):
    NB = nseq * CL // BS + 8
    kc, vc, ks, vs = make_cache(88, False)
    blocks = torch.randperm(NB, device=dev)[:nseq * CL // BS].int().view(nseq, -1).contiguous()
    pos = torch.arange(CL, device=dev)
    for sq in range(nseq):
        sl = blocks[sq][pos // BS].long() * BS + pos % BS
        for i in range(0, CL, 8192):
            Kb = torch.randn(8192, NKV, HS, device=dev, dtype=torch.bfloat16)
            new.reshape_and_cache_int4(Kb, torch.randn_like(Kb), kc, vc, sl[i:i + 8192], k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
    q = torch.randn(nseq, NQH, HS, device=dev, dtype=torch.bfloat16); out = torch.empty_like(q)
    cu = torch.arange(nseq + 1, dtype=torch.int32, device=dev); sk = torch.full((nseq,), CL, dtype=torch.int32, device=dev)
    for mode in modes:
        segm = (torch.empty(nseq, NQH, 16, HS, device=dev), torch.empty(nseq, NQH, 16, device=dev),
                torch.empty(nseq, NQH, 16, device=dev)) if mode == "3D" else None
        t = timeit(lambda: V2I.lm5_v2_attention(q, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sk,
                   softmax_scale=scale, window_size=(-1, -1), block_table=blocks, sinks=sinks, k_scale_cache=ks,
                   v_scale_cache=vs, tables=tab, segm=segm, num_segments=16, tile_size=64, num_warps=4,
                   LOAD=1, TABLE=0, DOT_BF16=1), 50)
        print(f"| {nseq} x 40K decode | {mode}{' (16 segments)' if mode == '3D' else ' (no segments)'} | {t:.3f} |", flush=True)
    del kc, vc, ks, vs; torch.cuda.empty_cache()
