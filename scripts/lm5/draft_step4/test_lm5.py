"""Milestone 1 test for the OMNI_KV_LM5 packed cache (patched int4_per_token_head.py).
Real K/V/Q from capture.pt. Checks, per layer and per physical cache layout (HND, NHD):
 (1) pack/unpack: bytes written by the Triton write kernel, unpacked independently in PyTorch, equal the PyTorch reference
     (same codebooks, same vLLM RHT call, rms scale): codes, scales, dequantized values;
 (2) attention: unified_attention_int4(lm5=...) (2D prefill and 3D decode paths, sinks, sliding window) vs a PyTorch
     attention over the reference-dequantized K/V in the original space;
 (3) stock INT4 (lm5=None) through the patched module is bitwise equal to the original module.
Usage: test_lm5.py <patched int4 .py> <original int4 .py> <capture.pt> <codebooks.pt> <cpu|cuda> [fa]
(cpu: run with TRITON_INTERPRET=1)"""
import importlib.machinery, importlib.util, sys, types
import torch
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.kv_cache_interface import KVQuantMode


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path, loader=importlib.machinery.SourceFileLoader(name, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


new = load(sys.argv[1], "int4_new")
old = load(sys.argv[2], "int4_old")
cap = torch.load(sys.argv[3])
new.LM5_PATH = sys.argv[4]
dev = torch.device(sys.argv[5])
FA = len(sys.argv) > 6 and sys.argv[6] == "fa"  # step 4: pass CPU row info so prefill rows take the FlashAttention split
if dev.type == "cpu":
    for m in (new, old):
        m._HADACORE_AVAILABLE = False
torch.manual_seed(0)
NKV, HS, BS, NB, NQH = 8, 64, 16, 96, 64


def make_cache(content, nhd):
    """Logical (B, H, N, C) uint8 cache + the backend's own K/V and scale views."""
    if nhd:
        kv = torch.zeros(NB, BS, NKV, content, dtype=torch.uint8, device=dev).permute(0, 2, 1, 3)
    else:
        kv = torch.zeros(NB, NKV, BS, content, dtype=torch.uint8, device=dev)
    ns = types.SimpleNamespace(_k_scale_cache=None, _v_scale_cache=None, _set_kv_ptr_range=False,
                               _kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD, fp8_dtype=None)
    ns._ensure_scale_caches = lambda c: TritonAttentionImpl._ensure_scale_caches(ns, c)
    kc, vc = TritonAttentionImpl._pth_key_value_caches(ns, kv)
    return kc, vc, ns._k_scale_cache, ns._v_scale_cache


def unpack(cache, slots):  # cache view (B, N, H, 44) -> codes [T, H, 64] (independent of the Triton code)
    b = cache[slots // BS, slots % BS, :, :40].long()  # [T, H, 40]
    bits = ((b.unsqueeze(-1) >> torch.arange(8, device=dev)) & 1).flatten(-2)  # [T, H, 320], LSB first
    return (bits.view(*bits.shape[:-1], 64, 5) << torch.arange(5, device=dev)).sum(-1)


def ref_quant(x, cb, thr):  # x [T, H, 64] original space -> (codes, rms, dequantized rotated)
    y = new.single_rht(x.float()).to(x.dtype).float()  # exactly what reshape_and_cache_int4 feeds the kernel
    rms = y.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    codes = torch.stack([torch.searchsorted(thr[h, :31].contiguous(), (y[:, h] / rms[:, h]).contiguous())
                         for h in range(NKV)], 1)
    lv = torch.gather(cb.unsqueeze(0).expand(x.shape[0], -1, -1), 2, codes)
    return codes, rms.squeeze(-1), lv * rms


def ref_attn(q, k, v, ctx_lens, q_lens, scale, sinks, window):
    """q [Tq, 64 heads, 64], k/v per seq lists [L, 8, 64] (original space). Causal, GQA 8, sinks, sliding window."""
    outs, qi = [], 0
    for L, ql, kk, vv in zip(ctx_lens, q_lens, k, v):
        qq = q[qi:qi + ql].float(); qi += ql
        kk = kk.float().repeat_interleave(NQH // NKV, 1); vv = vv.float().repeat_interleave(NQH // NKV, 1)
        s = torch.einsum("qhd,khd->hqk", qq, kk) * scale
        qpos = torch.arange(L - ql, L, device=dev)[:, None]; kpos = torch.arange(L, device=dev)[None, :]
        mask = kpos <= qpos
        if window > 0:
            mask &= (qpos - kpos) < window
        s = s.masked_fill(~mask, float("-inf"))
        s = torch.cat([s, sinks.float()[:, None, None].expand(-1, ql, 1)], -1)
        p = torch.softmax(s, -1)[..., :-1]
        outs.append(torch.einsum("hqk,khd->qhd", p, vv))
    return torch.cat(outs)


def run_attn(mod, q, kc, vc, ks, vs, block_table, ctx_lens, q_lens, scale, sinks, window, lm5, use_3d):
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    extra = {}
    if use_3d:
        nseg = 16
        extra = dict(seq_threshold_3D=128, num_par_softmax_segments=nseg,
                     softmax_segm_output=torch.empty(q.shape[0], NQH, nseg, HS, device=dev),
                     softmax_segm_max=torch.empty(q.shape[0], NQH, nseg, device=dev),
                     softmax_segm_expsum=torch.empty(q.shape[0], NQH, nseg, device=dev))
    kw = dict(lm5=lm5) if lm5 is not None else {}
    if FA and lm5 is not None:
        kw = dict(lm5=tuple(lm5) + (cu.cpu(), torch.tensor(ctx_lens, dtype=torch.int32)))
    mod.unified_attention_int4(q, kc, vc, out, cu_seqlens_q=cu, max_seqlen_q=max(q_lens),
                               seqused_k=torch.tensor(ctx_lens, dtype=torch.int32, device=dev),
                               max_seqlen_k=max(ctx_lens), softmax_scale=scale, window_size=(window - 1, 0) if window else (-1, -1),
                               block_table=block_table, softcap=0.0, sinks=sinks, alibi_slopes=None, use_alibi_sqrt=False,
                               qq_bias=None, output_scale=None, mm_prefix_range=None, k_scale_cache=ks, v_scale_cache=vs,
                               **extra, **kw)
    return out


worst = {}
def note(key, val):
    worst[key] = max(worst.get(key, 0.0), float(val))


for layer in (0, 1, 21, 35):
    cb, thr = new.lm5_layer_tables(layer, dev)  # [2, 8, 32] each
    window = 128 if layer % 2 == 0 else 0  # gpt-oss: even layers sliding window 128
    ctx_lens = [300, 77, 513] if dev.type == "cuda" else [70, 33, 129]
    T = sum(ctx_lens)
    K = cap[layer]["k"][:T].to(dev, torch.bfloat16); V = cap[layer]["v"][:T].to(dev, torch.bfloat16)
    for nhd in (False, True):
        kc, vc, ks, vs = make_cache(88, nhd)
        perm = torch.randperm(NB, device=dev)
        bt = torch.zeros(len(ctx_lens), NB, dtype=torch.int32, device=dev)
        slots, kseq, vseq, o = [], [], [], 0
        for i, L in enumerate(ctx_lens):
            nblk = (L + BS - 1) // BS
            blocks = perm[o:o + nblk]; o += nblk
            bt[i, :nblk] = blocks
            pos = torch.arange(L, device=dev)
            slots.append(blocks[pos // BS] * BS + pos % BS)
        slots = torch.cat(slots)
        sm = slots.clone(); sm[5] = -1  # padded token: must not be written
        new.reshape_and_cache_int4(K, V, kc, vc, sm, k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
        ok = torch.ones(T, dtype=torch.bool, device=dev); ok[5] = False
        assert kc[slots[5] // BS, slots[5] % BS].abs().sum() == 0, "slot -1 was written"
        new.reshape_and_cache_int4(K[5:6], V[5:6], kc, vc, slots[5:6], k_scale_cache=ks, v_scale_cache=vs, lm5=(cb, thr))
        # (1) pack/unpack vs reference
        for r, (X, cache, sc) in enumerate(((K, kc, ks), (V, vc, vs))):
            codes_ref, rms_ref, dq_ref = ref_quant(X, cb[r], thr[r])
            codes = unpack(cache, slots)
            rms = sc[slots // BS, slots % BS]
            dq = torch.gather(cb[r].unsqueeze(0).expand(T, -1, -1), 2, codes) * rms.unsqueeze(-1)
            mism = (codes != codes_ref)
            note("code mismatches", mism.sum())
            note("code mismatch max |delta|", (codes - codes_ref).abs().max())
            note("scale max rel diff", ((rms - rms_ref).abs() / rms_ref).max())
            rel = ((dq - dq_ref).abs() / dq_ref.abs().clamp(min=1e-3))[~mism]
            note("dequant max rel diff (matching codes)", rel.max())
        # (2) attention vs PyTorch over reference-dequantized K/V (original space)
        _, _, dk = ref_quant(K, cb[0], thr[0]); _, _, dv = ref_quant(V, cb[1], thr[1])
        dk = new.single_rht(dk, inverse=True) / 64; dv = new.single_rht(dv, inverse=True) / 64
        kseq = list(dk.split(ctx_lens)); vseq = list(dv.split(ctx_lens))
        sinks = torch.randn(NQH, device=dev)
        scale = HS ** -0.5
        for use_3d, q_lens in ((True, [1, 1, 1]), (False, [1, 1, 1]), (False, [ctx_lens[0], 7, ctx_lens[2]])):
            Q = cap[layer]["q"][torch.arange(sum(q_lens)) % 512].to(dev, torch.bfloat16).contiguous()
            out = run_attn(new, Q, kc, vc, ks, vs, bt, ctx_lens, q_lens, scale, sinks, window, (cb, thr), use_3d)
            ref = ref_attn(Q, kseq, vseq, ctx_lens, q_lens, scale, sinks, window)
            err = (out.float() - ref).abs().max() / ref.abs().max()
            note(f"attention max abs err / max |out| ({'3D decode' if use_3d else '2D'})", err)
        # (3) stock INT4 regression: patched vs original module, bitwise
        kc2, vc2, ks2, vs2 = make_cache(72, nhd)
        kc3, vc3, ks3, vs3 = make_cache(72, nhd)
        new.reshape_and_cache_int4(K, V, kc2, vc2, slots, k_scale_cache=ks2, v_scale_cache=vs2)
        old.reshape_and_cache_int4(K, V, kc3, vc3, slots, k_scale_cache=ks3, v_scale_cache=vs3)
        note("stock write: bytes differing (patched vs original)", (kc2 != kc3).sum() + (vc2 != vc3).sum() + (ks2 != ks3).sum())
        Q = cap[layer]["q"][:3].to(dev, torch.bfloat16)
        o_new = run_attn(new, Q, kc2, vc2, ks2, vs2, bt, ctx_lens, [1, 1, 1], scale, sinks, window, None, True)
        o_old = run_attn(old, Q, kc3, vc3, ks3, vs3, bt, ctx_lens, [1, 1, 1], scale, sinks, window, None, True)
        note("stock attention: elements differing (patched vs original)", (o_new != o_old).sum())
    print(f"layer {layer} done", flush=True)

for k, v in worst.items():
    print(f"{k}: {v:.3g}")
