"""Is LM5_PREFILL_BLOCK_M applied, and does it change any output bit? Same 2D call at 16 and 128 on a real-layer cache.
Usage: tile_check.py <patched int4 .py> <capture.pt> <codebooks.pt>"""
import sys, time, torch
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[1], sys.argv[2], sys.argv[3], "cuda"]
exec(open("/workspace/lm5/test_lm5.py").read().split("worst = {}")[0])
cb, thr = new.lm5_layer_tables(1, dev)
ctx = [300, 77, 513]; T = sum(ctx)
K = cap[1]["k"][:T].to(dev, torch.bfloat16); V = cap[1]["v"][:T].to(dev, torch.bfloat16)
kc, vc, ks, vs = make_cache(88, False)
perm = torch.randperm(NB, device=dev); bt = torch.zeros(3, NB, dtype=torch.int32, device=dev); slots, o = [], 0
for i, L in enumerate(ctx):
    n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b; p = torch.arange(L, device=dev); slots.append(b[p // BS] * BS + p % BS)
new.reshape_and_cache_int4(K, V, kc, vc, torch.cat(slots), k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
Q = cap[1]["q"][torch.arange(T) % 512].to(dev, torch.bfloat16).contiguous(); sinks = torch.randn(64, device=dev)
outs = {}
for bm in (16, 128):
    new.LM5_PREFILL_BLOCK_M = bm
    f = lambda: run_attn(new, Q, kc, vc, ks, vs, bt, ctx, ctx, 64 ** -0.5, sinks, 0, (cb, thr), False)
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(20): outs[bm] = f()
    torch.cuda.synchronize(); print(f"BLOCK_M {bm}: {(time.perf_counter() - t) / 20 * 1e3:.2f} ms/call")
print("elements differing 16 vs 128:", (outs[16] != outs[128]).sum().item(), "of", outs[16].numel())
