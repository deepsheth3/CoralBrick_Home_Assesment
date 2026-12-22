import sys, torch, triton, triton.language as tl
sys.path.insert(0, "/p/takehome/scripts/lm5/v2")
from rht_ref import rht
@triton.jit
def k(q_ptr, d_ptr, h_ptr, o_ptr, PREC: tl.constexpr):
    m = tl.arange(0, 16); e = tl.arange(0, 64)
    Q = tl.load(q_ptr + m[:, None] * 64 + e[None, :]).to(tl.float32)
    d = tl.load(d_ptr + e); H = tl.load(h_ptr + e[:, None] * 64 + e[None, :])
    if PREC == 0:
        R = tl.dot(Q * d[None, :], H, input_precision="ieee")
    else:
        R = tl.dot(Q * d[None, :], H)
    tl.store(o_ptr + m[:, None] * 64 + e[None, :], R)
cap = torch.load(sys.argv[1])
gen = torch.Generator(device="cpu"); gen.manual_seed(0x9E3779B9)
D = 2.0 * torch.bernoulli(torch.full((64,), 0.5), generator=gen) - 1.0
H = torch.ones(1, 1)
while H.shape[0] < 64:
    H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
Q = cap[1]["q"][:16, 0].to(torch.bfloat16).float().contiguous()  # [16, 64]
ref = rht(Q)
for prec in (0, 1):
    o = torch.zeros(16, 64); k[(1,)](Q, D, H.contiguous(), o, PREC=prec)
    print("prec", "ieee" if prec == 0 else "default", "fp32 max rel diff", ((o - ref).abs().max() / ref.abs().max()).item(),
          "bf16 flips", (o.bfloat16() != ref.bfloat16()).float().mean().item())
