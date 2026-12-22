"""CPU (Triton interpreter) check of v2 ROT=1 (both rotations inside the kernel) against the existing v2 path with the
rotations done outside in PyTorch (q_rot = bf16(rht(q)), out = inverse rht of the rotated output), fp32-dot path.
Real K/V/Q of layers 0 (window 128) and 1, sinks, 3 sequences, decode (3D, 4 segments) and prefill (2D); LOAD 1, TABLE 0 and 2.
The interpreter truncates fp32->bf16 casts (GPU: round to nearest even), so the reference rounds q_rot by truncation too.
Usage (container): TRITON_INTERPRET=1 python test_v2_rot_cpu.py <capture.pt> <codebooks_lm5_rht.pt>"""
import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "test_v2_cpu.py")).read().split("worst = {}")[0])  # cap, CB, quant, pack, bf, rht, NKV ...

gen = torch.Generator(device="cpu"); gen.manual_seed(0x9E3779B9)
D = 2.0 * torch.bernoulli(torch.full((64,), 0.5), generator=gen) - 1.0
H = torch.ones(1, 1)
while H.shape[0] < 64:
    H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
x = torch.randn(5, 64)
assert (rht(x) - (x * D) @ H).abs().max() < 1e-4, "Sylvester H must equal vLLM's butterfly"
inv = lambda y: rht(y * D) * D / 64  # rht(y*D) = (y*D*D) @ H = y @ H; x = (y @ H) * D / 64

worst = {}
for layer in (0, 1):
    window = 128 if layer % 2 == 0 else 0
    ctx = [70, 33, 129]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(torch.bfloat16); V = cap[layer]["v"][:T].to(torch.bfloat16)
    kv = torch.zeros(NB, NKV, BS, 88, dtype=torch.uint8)
    kc = kv.transpose(1, 2)[..., :44]; vc = kv.transpose(1, 2)[..., 44:]
    kvf = kv.view(torch.float32); ks = kvf[..., 10].transpose(1, 2); vs = kvf[..., 21].transpose(1, 2)
    perm = torch.randperm(NB); bt = torch.zeros(3, NB, dtype=torch.int32); slots, o = [], 0
    for i, L in enumerate(ctx):
        n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
        p = torch.arange(L); slots.append(b[p // BS] * BS + p % BS)
    slots = torch.cat(slots)
    for side, (X, cache, sc) in enumerate(((K, kc, ks), (V, vc, vs))):
        codes, rms = quant(X, CB[layer, side])
        cache[slots // BS, slots % BS, :, :40] = pack(codes); sc[slots // BS, slots % BS] = rms
    tables = lm5_v2_tables(CB[layer]); sinks = torch.randn(NQH); scale = HS ** -0.5 / 64
    for (q_lens, qkind) in [(ql, qk) for ql in ([1, 1, 1], [ctx[0], 7, ctx[2]]) for qk in ("real", "exact")]:
        if qkind == "real":
            Qo = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(torch.bfloat16).contiguous()
        else:  # entries in {-1, 0, 1} / 8: every rotated value is an exact small multiple of 1/8 -> rotation exact in any order
            Qo = (torch.randint(-1, 2, (sum(q_lens), NQH, HS)).float() / 8).to(torch.bfloat16).contiguous()
        # The interpreter TRUNCATES fp32 -> bf16 (castcheck: 48% of values differ from round-to-nearest-even, 0% from
        # truncation); GPU Triton rounds to nearest even. So the reference q_rot is rounded the interpreter's way here.
        Qr = (rht(Qo.float()).contiguous().view(torch.int32) & ~0xFFFF).view(torch.float32).to(torch.bfloat16).contiguous()
        flips = (((Qo.float() * D) @ H).to(torch.bfloat16) != Qr).float().mean().item()
        cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32)
        n = sum(q_lens)
        mk = lambda: (torch.empty(n, NQH, 4, HS), torch.empty(n, NQH, 4), torch.empty(n, NQH, 4)) if max(q_lens) == 1 else None
        for table in (0, 2):
            kw = dict(cu_seqlens_q=cu, max_seqlen_q=max(q_lens), seqused_k=torch.tensor(ctx, dtype=torch.int32),
                      softmax_scale=scale, window_size=(window - 1, 0) if window else (-1, -1), block_table=bt,
                      sinks=sinks, k_scale_cache=ks, v_scale_cache=vs, tables=tables, num_segments=4,
                      LOAD=1, TABLE=table, DOT_BF16=0)
            o0 = torch.zeros(n, NQH, HS); lm5_v2_attention(Qr, kc, vc, o0, segm=mk(), **kw)
            ref = inv(o0)
            o1 = torch.zeros(n, NQH, HS); lm5_v2_attention(Qo, kc, vc, o1, segm=mk(), rot=(D, H), **kw)
            err = ((o1 - ref).abs().max() / ref.abs().max()).item()
            key = f"{'3D decode' if max(q_lens) == 1 else '2D prefill'} TABLE={table} q={qkind}"
            worst[key] = max(worst.get(key, 0.0), err)
            print(f"layer {layer} {key}: ROT=1 vs outside rotations, max abs err / max|ref| = {err:.2e}; "
                  f"bf16(q_rot) elements differing between matmul and butterfly order: {flips:.2%}", flush=True)
print("WORST:", {k: f"{v:.2e}" for k, v in worst.items()})
