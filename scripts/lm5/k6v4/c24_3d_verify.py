"""3D-threshold fix, kernel-level check (no model) at 24 x 40K decode: for 5-bit v2 (bf16 levels) and K6V4, the 3D path
(16 segments; what decode uses after the fix) vs the 2D path (what vLLM used above 16 sequences): output max abs diff / max |2D|
and ms per call (median). Usage: c24_3d_verify.py <installed int4 .py> <test_lm5.py> <capture.pt> <codebooks_lm5_rht.pt> <codebooks_k6v4_rht.pt>"""
import os, statistics as st, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v2"))
CBK = sys.argv.pop(5)
exec(open(os.path.join(HERE, "..", "v2", "gpu_v2.py")).read().split("# ---- end of helpers")[0])
from vllm.v1.attention.ops import lm5_decode_v2 as V2I
from vllm.v1.attention.ops import lm5_k6v4 as K6


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


NS, CL = 24, 40960; NB = NS * CL // BS + 8
cb, thr = new.lm5_layer_tables(1, dev); tab5 = V2I.lm5_v2_tables(cb); tabk = K6.k6v4_layer_tables(CBK, 1, dev)
kc5, vc5, ks5, vs5 = make_cache(88, False)
kv = torch.zeros(NB, NKV, BS, 88, dtype=torch.uint8, device=dev); kc6, vc6, ks6, vs6 = K6.k6v4_views(kv)
blocks = torch.randperm(NB, device=dev)[:NS * CL // BS].int().view(NS, -1).contiguous(); pos = torch.arange(CL, device=dev)
torch.manual_seed(1)
for sq in range(NS):
    sl = blocks[sq][pos // BS].long() * BS + pos % BS
    for i in range(0, CL, 8192):
        Kb = torch.randn(8192, NKV, HS, device=dev, dtype=torch.bfloat16); Vb = torch.randn_like(Kb)
        new.reshape_and_cache_int4(Kb, Vb, kc5, vc5, sl[i:i + 8192], k_scale_cache=ks5, v_scale_cache=vs5, lm5=(cb, thr))
        new.reshape_and_cache_int4(Kb, Vb, kc6, vc6, sl[i:i + 8192], k_scale_cache=ks6, v_scale_cache=vs6, lm5=("k6v4", tabk))
sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5 / 64
q = torch.randn(NS, NQH, HS, device=dev, dtype=torch.bfloat16)
cu = torch.arange(NS + 1, dtype=torch.int32, device=dev); sk = torch.full((NS,), CL, dtype=torch.int32, device=dev)
segm = (torch.empty(NS, NQH, 16, HS, device=dev), torch.empty(NS, NQH, 16, device=dev), torch.empty(NS, NQH, 16, device=dev))
common = dict(cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sk, softmax_scale=scale, window_size=(-1, -1), block_table=blocks,
              sinks=sinks, num_segments=16, tile_size=64, num_warps=4)
calls = {"5-bit v2": lambda o, s: V2I.lm5_v2_attention(q, kc5, vc5, o, k_scale_cache=ks5, v_scale_cache=vs5, tables=tab5,
                                                       segm=s, LOAD=1, TABLE=0, DOT_BF16=1, **common),
         "K6V4": lambda o, s: K6.k6v4_attention(q, kc6, vc6, o, k_scale_cache=ks6, v_scale_cache=vs6, tab=tabk, segm=s,
                                                DOT_BF16=1, TABLE=0, **common)}
print("| 24 x 40K decode | 3D vs 2D max abs diff / max |2D| | 2D ms | 3D ms | speed-up |\n|---|---|---|---|---|")
for name, f in calls.items():
    o2, o3 = torch.empty_like(q), torch.empty_like(q)
    f(o2, None); f(o3, segm); torch.cuda.synchronize()
    d = ((o3.float() - o2.float()).abs().max() / o2.float().abs().max()).item()
    t2 = timeit(lambda: f(o2, None), 50); t3 = timeit(lambda: f(o3, segm), 50)
    print(f"| {name} | {d:.2e} | {t2:.3f} | {t3:.3f} | {t2 / t3:.2f}x |", flush=True)
