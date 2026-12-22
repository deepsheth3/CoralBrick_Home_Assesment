"""Step 3 micro-benchmark (synthetic cache, one sequence, 64K context, gpt-oss shapes: 64 q heads, 8 kv heads, head 64,
block 16, full attention, sinks). ms per call (CUDA events, median of N after warm-up):
  write   : reshape_and_cache_int4 for one 8192-token chunk (incl. RHT) and the Triton write kernel alone
  prefill : 2D read, 8192 query tokens at the end of the 64K context (one chunked-prefill step), BLOCK_M sweep 16/32/64/128
  decode  : 3D read, 1 query token over 64K context (the CUDA-graph decode path)
for lm5 vs stock int4 (same patched module, lm5=None), plus BF16 references (Triton unified_attention, FlashAttention).
Usage: bench_lm5.py <patched int4 .py> <codebooks.pt>"""
import importlib.machinery, importlib.util, statistics as st, sys
import torch

spec = importlib.util.spec_from_file_location("int4_new", sys.argv[1],
                                              loader=importlib.machinery.SourceFileLoader("int4_new", sys.argv[1]))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.LM5_PATH = sys.argv[2]
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.kv_cache_interface import KVQuantMode
import types

dev = torch.device("cuda"); torch.manual_seed(0)
NKV, NQH, HS, BS, CTX, CHUNK = 8, 64, 64, 16, 65536, 8192
NB = CTX // BS + 8
scale = HS ** -0.5
sinks = torch.randn(NQH, device=dev)
tables = m.lm5_layer_tables(1, dev)


def timeit(fn, n):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return st.median(ts)


def make_cache(content):
    kv = torch.zeros(NB, NKV, BS, content, dtype=torch.uint8, device=dev)
    ns = types.SimpleNamespace(_k_scale_cache=None, _v_scale_cache=None, _set_kv_ptr_range=False,
                               _kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD, fp8_dtype=None)
    ns._ensure_scale_caches = lambda c: TritonAttentionImpl._ensure_scale_caches(ns, c)
    kc, vc = TritonAttentionImpl._pth_key_value_caches(ns, kv)
    return kc, vc, ns._k_scale_cache, ns._v_scale_cache


K = torch.randn(CTX, NKV, HS, device=dev, dtype=torch.bfloat16)
V = torch.randn(CTX, NKV, HS, device=dev, dtype=torch.bfloat16)
blocks = torch.randperm(NB, device=dev)[:CTX // BS].int()
bt = blocks[None, :].contiguous()
pos = torch.arange(CTX, device=dev)
slots = (blocks[pos // BS].long() * BS + pos % BS)
rows = []

caches = {}
for name, content, lm5 in (("lm5", 88, tables), ("int4", 72, None)):
    kc, vc, ks, vs = make_cache(content)
    for i in range(0, CTX, CHUNK):  # fill the cache
        m.reshape_and_cache_int4(K[i:i + CHUNK], V[i:i + CHUNK], kc, vc, slots[i:i + CHUNK],
                                 k_scale_cache=ks, v_scale_cache=vs, lm5=lm5)
    caches[name] = (kc, vc, ks, vs, lm5)
    kw = dict(lm5=lm5)
    rows.append((name, "write 8192 tok (RHT + kernel)", timeit(lambda: m.reshape_and_cache_int4(
        K[:CHUNK], V[:CHUNK], kc, vc, slots[:CHUNK], k_scale_cache=ks, v_scale_cache=vs, **kw), 20)))
    Kr, Vr = m.single_rht(K[:CHUNK].float()).bfloat16(), m.single_rht(V[:CHUNK].float()).bfloat16()
    if lm5 is not None:
        f = lambda: m._run_lm5_reshape_kernel(Kr, Vr, kc, vc, ks, vs, slots[:CHUNK], lm5[1])
    else:
        f = lambda: m._run_reshape_kernel(m._reshape_cache_int4_kernel, key=Kr, value=Vr, key_cache=kc, value_cache=vc,
                                          k_scale_cache=ks, v_scale_cache=vs, slot_mapping=slots[:CHUNK], packing_factor=2)
    rows.append((name, "write 8192 tok (kernel only)", timeit(f, 20)))


def attn(name, q_len, use_3d):
    kc, vc, ks, vs, lm5 = caches[name]
    q = torch.randn(q_len, NQH, HS, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
    extra = {}
    if use_3d:
        extra = dict(seq_threshold_3D=128, num_par_softmax_segments=16,
                     softmax_segm_output=torch.empty(q_len, NQH, 16, HS, device=dev),
                     softmax_segm_max=torch.empty(q_len, NQH, 16, device=dev),
                     softmax_segm_expsum=torch.empty(q_len, NQH, 16, device=dev))
    return lambda: m.unified_attention_int4(
        q, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=q_len, seqused_k=torch.tensor([CTX], dtype=torch.int32, device=dev),
        max_seqlen_k=CTX, softmax_scale=scale, window_size=(-1, -1), block_table=bt, softcap=0.0, sinks=sinks,
        alibi_slopes=None, use_alibi_sqrt=False, qq_bias=None, output_scale=None, mm_prefix_range=None,
        k_scale_cache=ks, v_scale_cache=vs, lm5=lm5, **extra)


for name in ("lm5", "int4"):
    for bm in (16, 32, 64, 128):
        m.PREFILL_BLOCK_M = bm
        try:
            rows.append((name, f"prefill read 8192 q x 64K ctx, BLOCK_M {bm}", timeit(attn(name, CHUNK, False), 5)))
        except Exception as e:  # e.g. out of shared memory / registers
            rows.append((name, f"prefill read 8192 q x 64K ctx, BLOCK_M {bm}", f"failed: {type(e).__name__}: {str(e)[:80]}"))
    m.PREFILL_BLOCK_M = None
    rows.append((name, "decode read 1 q x 64K ctx (3D)", timeit(attn(name, 1, True), 50)))

# BF16 references on the same shapes (paged BF16 cache)
kb = torch.zeros(NB, BS, NKV, HS, device=dev, dtype=torch.bfloat16); vb = torch.zeros_like(kb)
kb[blocks[pos // BS].long(), pos % BS] = K; vb[blocks[pos // BS].long(), pos % BS] = V
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
for label, q_len, use_3d in (("prefill read 8192 q x 64K ctx", CHUNK, False), ("decode read 1 q x 64K ctx", 1, True)):
    q = torch.randn(q_len, NQH, HS, device=dev, dtype=torch.bfloat16); out = torch.empty_like(q)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=dev); sk = torch.tensor([CTX], dtype=torch.int32, device=dev)
    extra = dict(seq_threshold_3D=128, num_par_softmax_segments=16,
                 softmax_segm_output=torch.empty(q_len, NQH, 16, HS, device=dev),
                 softmax_segm_max=torch.empty(q_len, NQH, 16, device=dev),
                 softmax_segm_expsum=torch.empty(q_len, NQH, 16, device=dev)) if use_3d else {}
    rows.append(("bf16 triton", label, timeit(lambda: unified_attention(
        q=q, k=kb, v=vb, out=out, cu_seqlens_q=cu, max_seqlen_q=q_len, seqused_k=sk, max_seqlen_k=CTX,
        softmax_scale=scale, causal=True, window_size=(-1, -1), block_table=bt, softcap=0.0,
        q_descale=None, k_descale=None, v_descale=None, sinks=sinks, **extra), 5 if q_len > 1 else 50)))
    try:
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        fv = get_flash_attn_version()
        rows.append((f"bf16 flash-attn v{fv}", label, timeit(lambda: flash_attn_varlen_func(
            q=q, k=kb, v=vb, out=out, cu_seqlens_q=cu, max_seqlen_q=q_len, seqused_k=sk, max_seqlen_k=CTX,
            softmax_scale=scale, causal=True, block_table=bt, fa_version=fv, s_aux=sinks), 5 if q_len > 1 else 50)))
    except Exception as e:
        rows.append(("bf16 flash-attn", label, f"failed: {type(e).__name__}: {str(e)[:100]}"))

print("| format | call | ms |\n|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2] if isinstance(r[2], str) else f'{r[2]:.3f}'} |")
