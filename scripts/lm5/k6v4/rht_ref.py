"""vLLM single_rht (int4_per_token_head.py, head size 64) in plain PyTorch: H x (D x), D = +-1 signs from a CPU generator
seeded 0x9E3779B9 (bernoulli 0.5), H the unnormalized Walsh-Hadamard butterfly (vLLM's tier-3 path)."""
import torch


def rht(x):
    gen = torch.Generator(device="cpu"); gen.manual_seed(0x9E3779B9)
    d1 = 2.0 * torch.bernoulli(torch.full((64,), 0.5), generator=gen) - 1.0
    x = x * d1
    h = 1
    while h < 64:
        xv = x.view(*x.shape[:-1], 64 // (2 * h), 2, h)
        x = torch.stack([xv[..., 0, :] + xv[..., 1, :], xv[..., 0, :] - xv[..., 1, :]], dim=-2).reshape(x.shape)
        h <<= 1
    return x
