"""Step 4: v2 through the real entry point (unified_attention_int4 of the installed v2 build), layers 0, 1, 21, 35.
Sequences 300 / 77 / 513 / 129 tokens in shuffled blocks, sinks, window on even layers. Cases: decode (all rows 1 token, 3D),
prefill (all rows full length, 2D), mixed (decode rows interleaved with prefill rows: q_lens 1 / 77 / 1 / 64, 2D).
  (a) switch unset (lm5 = 2-tuple): v2 build output == measured module output, bitwise
  (b) switch on (3rd lm5 element): vs own-math reference (variant from the module's LM5_V2_VARIANT) and vs the measured kernel
  (c) unsupported feature flagged (R-SWA): falls back, == measured, bitwise
Usage: test_v2_entry.py <installed v2-build int4 .py> <measured int4 .py> <test_lm5.py> <capture.pt> <codebooks.pt>"""
import os, sys
import torch

INT4V2, INT4MEAS, TEST, CAP, CBF = sys.argv[1:6]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], INT4V2, TEST, CAP, CBF]
exec(open(os.path.join(HERE, "gpu_v2.py")).read().split("# ---- end of helpers")[0])  # new = v2 build; helpers
meas = load(INT4MEAS, "int4_measured")
var = new.LM5_V2_VARIANT
print(f"v2 build: levels {new.LM5_V2_LEVELS}, variant {var}, decode {new.LM5_V2_DECODE}, prefill {new.LM5_V2_PREFILL}")

res = {}
for layer in (0, 1, 21, 35):
    cb, thr = new.lm5_layer_tables(layer, dev)
    window = 128 if layer % 2 == 0 else 0
    ctx = [300, 77, 513, 129]; T = sum(ctx)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    kc, vc, ks, vs = make_cache(88, False)
    perm = torch.randperm(NB, device=dev); bt = torch.zeros(4, NB, dtype=torch.int32, device=dev); slots, o = [], 0
    for i, L in enumerate(ctx):
        n = (L + BS - 1) // BS; b = perm[o:o + n]; o += n; bt[i, :n] = b
        p = torch.arange(L, device=dev); slots.append(b[p // BS] * BS + p % BS)
    new.reshape_and_cache_int4(K, V, kc, vc, torch.cat(slots), k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
    kcode, krms, _ = ref_quant(K, cb[0], thr[0]); vcode, vrms, _ = ref_quant(V, cb[1], thr[1])
    klev = torch.gather(cb[0].unsqueeze(0).expand(T, -1, -1), 2, kcode)
    vlev = torch.gather(cb[1].unsqueeze(0).expand(T, -1, -1), 2, vcode)
    sinks = torch.randn(NQH, device=dev); scale = HS ** -0.5
    for case, q_lens, use_3d in (("decode", [1, 1, 1, 1], True), ("prefill", ctx, False), ("mixed", [1, 77, 1, 64], False)):
        Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
        m = run_attn(meas, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window, (cb, thr), use_3d)
        unset = run_attn(new, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window, (cb, thr), use_3d)
        on = run_attn(new, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window,
                      (cb, thr, {"layer": f"test.layers.{layer}", "unsupported": []}), use_3d)
        fb = run_attn(new, Q, kc, vc, ks, vs, bt, ctx, q_lens, scale, sinks, window,
                      (cb, thr, {"layer": f"test.layers.{layer}", "unsupported": ["R-SWA"]}), use_3d)
        own = own_ref(Q, klev, krms, vlev, vrms, ctx, q_lens, scale, sinks, window, var["DOT_BF16"], var["TABLE"])
        d = res.setdefault(case, {"unset_diff": 0, "fallback_diff": 0, "vs_own": 0.0, "vs_measured": 0.0})
        d["unset_diff"] += int((unset != m).sum()); d["fallback_diff"] += int((fb != m).sum())
        d["vs_own"] = max(d["vs_own"], rel(on, own)); d["vs_measured"] = max(d["vs_measured"], rel(on, m))
print("| case | (a) switch unset: elements != measured | (c) fallback: elements != measured | (b) v2 vs own math | (b) v2 vs measured |")
print("|---|---|---|---|---|")
for case, d in res.items():
    print(f"| {case} | {d['unset_diff']} | {d['fallback_diff']} | {d['vs_own']:.4f} | {d['vs_measured']:.4f} |")
