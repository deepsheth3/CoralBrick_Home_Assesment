import torch, triton, triton.language as tl
@triton.jit
def k(a_ptr, b_ptr, c_ptr, CAST: tl.constexpr):
    i = tl.arange(0, 16)
    a = tl.load(a_ptr + i[:, None] * 16 + i[None, :])
    b = tl.load(b_ptr + i[:, None] * 16 + i[None, :])
    if CAST:  # fp32 inputs cast to bf16 inside the kernel (as the v2 kernel does for P)
        a = a.to(tl.bfloat16); b = b.to(tl.bfloat16)
    tl.store(c_ptr + i[:, None] * 16 + i[None, :], tl.dot(a, b))
torch.manual_seed(0)
a = torch.randn(16, 16); b = torch.randn(16, 16); ref = a.bfloat16().float() @ b.bfloat16().float()
for name, A, B, cast in (("bf16 tensors in", a.bfloat16(), b.bfloat16(), False), ("fp32 in, cast in kernel", a, b, True)):
    c = torch.zeros(16, 16); k[(1,)](A, B, c, CAST=cast)
    print(name, "max rel err", ((c - ref).abs().max() / ref.abs().max()).item())
