"""Step 3: the BF16 FlashAttention reference rows that failed in bench_lm5.py (fp32 sinks); same shapes, sinks in bf16.
Usage: fa_ref.py"""
import statistics as st
import torch
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.vllm_flash_attn import flash_attn_varlen_func

dev = torch.device("cuda"); torch.manual_seed(0)
NKV, NQH, HS, BS, CTX, CHUNK = 8, 64, 64, 16, 65536, 8192
NB = CTX // BS + 8
kb = torch.randn(NB, BS, NKV, HS, device=dev, dtype=torch.bfloat16); vb = torch.randn_like(kb)
bt = torch.randperm(NB, device=dev)[:CTX // BS].int()[None, :].contiguous()
sinks = torch.randn(NQH, device=dev, dtype=torch.bfloat16)
fv = get_flash_attn_version()
for label, ql, n in (("prefill read 8192 q x 64K ctx", CHUNK, 5), ("decode read 1 q x 64K ctx", 1, 50)):
    q = torch.randn(ql, NQH, HS, device=dev, dtype=torch.bfloat16); out = torch.empty_like(q)
    cu = torch.tensor([0, ql], dtype=torch.int32, device=dev); sk = torch.tensor([CTX], dtype=torch.int32, device=dev)
    f = lambda: flash_attn_varlen_func(q=q, k=kb, v=vb, out=out, cu_seqlens_q=cu, max_seqlen_q=ql, seqused_k=sk,
                                       max_seqlen_k=CTX, softmax_scale=HS ** -0.5, causal=True, block_table=bt,
                                       fa_version=fv, s_aux=sinks)
    for _ in range(3): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    print(f"| bf16 flash-attn v{fv} | {label} | {st.median(ts):.3f} |")
