import torch, triton, triton.language as tl
@triton.jit
def k(x_ptr, o_ptr):
    i = tl.arange(0, 1024)
    tl.store(o_ptr + i, tl.load(x_ptr + i).to(tl.bfloat16))
torch.manual_seed(0); x = torch.randn(1024) * 10
o = torch.zeros(1024, dtype=torch.bfloat16); k[(1,)](x, o)
rne = x.to(torch.bfloat16)
trunc = (x.view(torch.int32) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
print("interpreter fp32->bf16 vs torch RNE: differ", (o != rne).float().mean().item(), "| vs truncation: differ", (o != trunc).float().mean().item())
