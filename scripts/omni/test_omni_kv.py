"""Unit test of the OmniStack-RS port (omni_kv.py) on random Gaussian vectors, dim 64.
Compares against the repo's own implementation (omnistack_rs, pure-PyTorch paths) with its HEAD_DIM constants set to 64.
Usage: python test_omni_kv.py <path to OmniStack-RS repo>"""
import math, os, sys, time

os.environ["OMNI_KV_MODE"] = "omni_full"
sys.path.insert(0, sys.argv[1])
import torch
import omni_kv as ok
import omnistack_rs.kernels.hadamard as rh
import omnistack_rs.kernels.quantize as rq
from omnistack_rs.quantization.codebook import calibrate_per_group

t0 = time.time()
torch.manual_seed(0)
D, H, T = 64, 8, 4096
# repo constants -> 64 (the repo hardcodes 128; algorithm unchanged)
rh.HEAD_DIM, rh._SCALE = D, 1.0 / math.sqrt(D)
rq.HEAD_DIM, rq._NBYTES_NIBBLE, rq._WORDS_PER_ROW = D, D // 2, D // 8
rq._HAS_TRITON = False

# 1) WHT: port (Sylvester matrix) == repo butterfly
x = torch.randn(T, H, D)
y_repo = rh._wht_torch(x)
y_port = x @ (ok.sylvester(D) / math.sqrt(D))
assert torch.allclose(y_repo, y_port, atol=1e-5), "WHT mismatch"

# 2) codebooks per head, fit with the repo's calibrator on rotated samples
cal = torch.randn(T, H, D) @ (ok.sylvester(D) / math.sqrt(D))
cbs = calibrate_per_group([cal[:, h, :].reshape(-1) for h in range(H)])        # (H, 16)
cb_full = cbs.unsqueeze(0).unsqueeze(0).repeat(1, 2, 1, 1)                     # (L=1, 2, H, 16)
ok._C.clear(); ok.MODE = "omni_full"
torch.save(cb_full, "/tmp/test_cb.pt"); os.environ["OMNI_KV_CODEBOOKS"] = "/tmp/test_cb.pt"
c = ok.consts(torch.device("cpu"), H)

# 3) port vs repo, rotated space (B=1, heads, T, D layout in the repo)
xr = y_port.transpose(0, 1).unsqueeze(0).contiguous()                          # (1, H, T, D) rotated
nib, qjl, nrm = rq.quantize_heads(xr, cbs, user_id=0)
for with_qjl in (False, True):
    repo_rot = rq.dequantize_heads(nib, qjl, nrm, cbs, user_id=0, with_qjl=with_qjl)[0].transpose(0, 1)   # (T, H, D)
    port = ok.omni(x, c, 0, 0, with_qjl)                                        # original space
    port_rot = port.float() @ (ok.sylvester(D) / math.sqrt(D))
    err = (port_rot - repo_rot).abs().max().item()
    print(f"port vs repo (with_qjl={with_qjl}): max abs diff {err:.2e}")
    assert err < 1e-4, "port does not match the repo"

# 4) metrics on fresh Gaussian vectors
xt = torch.randn(T, H, D); q = torch.randn(T, H, D)
def metrics(xh):
    mse = ((xh - xt) ** 2).sum() / (xt ** 2).sum()
    ip_t, ip_h = (q * xt).sum(-1), (q * xh).sum(-1)
    return mse.item(), ((ip_h - ip_t) ** 2).mean().sqrt().item() / ip_t.std().item(), (ip_h - ip_t).mean().item()
bits = {"omni_noqjl": 4.0, "omni_full": 4.0 + QJL if (QJL := ok.QJL_DIM / D) else 0, "int4_uniform": 4.0 + 32 / D}
bits["omni_full"] = 4.0 + ok.QJL_DIM / D + 32 / D                              # + float32 norm per vector (repo)
print(f"{'mode':14s} {'bits/elem':>9s} {'rel MSE':>9s} {'IP rel RMSE':>11s} {'IP bias':>9s}")
for mode, xh in (("omni_noqjl", ok.omni(xt, c, 0, 0, False).float()), ("omni_full", ok.omni(xt, c, 0, 0, True).float()),
                 ("int4_uniform", ok.int4_uniform(xt, c).float())):
    m = metrics(xh)
    print(f"{mode:14s} {bits[mode]:9.2f} {m[0]:9.4f} {m[1]:11.4f} {m[2]:9.4f}")
print("(int4_uniform bits: 4 + 32-bit scale per vector; vLLM stores a float32 scale with the zero-point in its low bits)")
print(f"elapsed {time.time() - t0:.1f}s")
