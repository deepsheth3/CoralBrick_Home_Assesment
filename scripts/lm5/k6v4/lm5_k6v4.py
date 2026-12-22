"""K 6-bit + V 4-bit packed KV cache (OMNI_KV_K6V4=1), a NEW module (installed as vllm/v1/attention/ops/lm5_k6v4.py).
Entry per token and kv head, 88 B (the 5-bit format's size): [K: 48 code bytes | K rms fp32 | V: 32 code bytes | V rms fp32].
Code e of a side = bits [b*e, b*e + b) of that side's little-endian byte string (b = 6 for K, 4 for V). Rotated space
(vLLM's single_rht before the write and on q; inverse on the output), as the 5-bit path. Read path = v2's (word loads, bf16
or fp32 level tables, scale out of the inner loop, bf16 or tf32 dots, same knobs), generalised to two code widths.
"""
from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    cdiv_fn,
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    init_softmax_M,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)
from vllm.v1.attention.ops.triton_unified_attention import reduce_segments

K_BITS, V_BITS, K_LEVELS, V_LEVELS = 6, 4, 64, 16
K_BYTES, V_BYTES = 64 * K_BITS // 8, 64 * V_BITS // 8  # 48, 32
K_SIDE, V_SIDE = K_BYTES + 4, V_BYTES + 4  # 52, 36 -> 88
_CB: dict = {}


def k6v4_views(kv_cache: torch.Tensor):
    """Logical (B, H, N, 88) uint8 cache -> K view (B, N, H, 52), V view (B, N, H, 36), K and V fp32 rms views (B, N, H).
    The asymmetric counterpart of TritonAttentionImpl._ensure_scale_caches / _pth_key_value_caches (which assume halves)."""
    nb, nkv, bs, content = kv_cache.shape
    assert content == K_SIDE + V_SIDE and kv_cache.element_size() == 1
    t = kv_cache.transpose(1, 2)
    kc, vc = t[..., :K_SIDE], t[..., K_SIDE:]
    st = kv_cache.stride()
    assert all(x % 4 == 0 for x in st[:3]) and kv_cache.storage_offset() % 4 == 0
    base = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(kv_cache.untyped_storage())
    off = kv_cache.storage_offset() // 4

    def view(byte):
        return torch.as_strided(base, (nb, bs, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), off + byte // 4)

    return kc, vc, view(K_BYTES), view(K_SIDE + V_BYTES)


def k6v4_layer_tables(path: str, layer_idx: int, device) -> dict:
    """Per-layer tables from {"k_cb": [36, H, 64], "v_cb": [36, H, 16]}: levels (fp32 and bf16) and thresholds
    (midpoints, then +inf, so a code = number of thresholds below the normalized value)."""
    if path not in _CB:
        _CB[path] = torch.load(path, map_location="cpu")
    out = {}
    for side, key in (("k", "k_cb"), ("v", "v_cb")):
        lv = _CB[path][key][layer_idx].float().contiguous()
        inf = torch.full_like(lv[:, :1], float("inf"))
        out[f"{side}_lv32"] = lv.to(device)
        out[f"{side}_lv16"] = lv.to(torch.bfloat16).contiguous().to(device)
        out[f"{side}_thr"] = torch.cat([(lv[:, :-1] + lv[:, 1:]) / 2, inf], 1).contiguous().to(device)
    return out


# ---------------------------------------------------------------- write ----
@triton.jit
def _k6v4_quant_pack(src, thr_ptr, LEVELS: tl.constexpr, BITS: tl.constexpr, HEAD_SIZE: tl.constexpr,
                     NBYTES: tl.constexpr, BYTES_PADDED: tl.constexpr):
    """One (token, head) vector -> (NBYTES packed bytes as uint8[BYTES_PADDED], rms)."""
    x = tl.load(src + tl.arange(0, HEAD_SIZE)).to(tl.float32)
    rms = tl.maximum(tl.sqrt_rn(tl.sum(x * x) / HEAD_SIZE), 1e-6)
    thr = tl.load(thr_ptr + tl.arange(0, LEVELS))
    j = tl.arange(0, BYTES_PADDED)
    e0 = (j * 8) // BITS  # first code overlapping byte j; a byte spans <= 2 codes for 4 and 6 bits
    acc = tl.zeros([BYTES_PADDED], dtype=tl.int32)
    for t in tl.static_range(3):
        e = e0 + t
        m = (e < HEAD_SIZE) & (j < NBYTES)
        y = tl.div_rn(tl.load(src + e, mask=m, other=0.0).to(tl.float32), rms)
        code = tl.sum((y[:, None] > thr[None, :]).to(tl.int32), axis=1)
        acc = acc | (tl.where(m, code, 0) << (BITS * t))
    return ((acc >> (j * 8 - e0 * BITS)) & 0xFF).to(tl.uint8), rms


@triton.jit
def _reshape_cache_k6v4_kernel(
    key_ptr, value_ptr, key_cache_ptr, value_cache_ptr, k_scale_ptr, v_scale_ptr, slot_mapping_ptr, k_thr_ptr, v_thr_ptr,
    stride_key_tok: tl.int64, stride_key_head: tl.int64, stride_val_tok: tl.int64, stride_val_head: tl.int64,
    stride_kc_blk: tl.int64, stride_kc_slot: tl.int64, stride_kc_head: tl.int64,
    stride_vc_blk: tl.int64, stride_vc_slot: tl.int64, stride_vc_head: tl.int64,
    stride_ks_blk: tl.int64, stride_ks_slot: tl.int64, stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64, stride_vs_slot: tl.int64, stride_vs_head: tl.int64,
    block_size: tl.constexpr, HEAD_SIZE: tl.constexpr,
    KB: tl.constexpr, VB: tl.constexpr, KL: tl.constexpr, VL: tl.constexpr,
    KN: tl.constexpr, VN: tl.constexpr, KPAD: tl.constexpr, VPAD: tl.constexpr,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    blk = slot // block_size
    sib = slot % block_size
    kb, ks = _k6v4_quant_pack(key_ptr + tok * stride_key_tok + head * stride_key_head, k_thr_ptr + head * KL,
                              KL, KB, HEAD_SIZE, KN, KPAD)
    jk = tl.arange(0, KPAD)
    tl.store(key_cache_ptr + blk * stride_kc_blk + sib * stride_kc_slot + head * stride_kc_head + jk, kb, mask=jk < KN)
    tl.store(k_scale_ptr + blk * stride_ks_blk + sib * stride_ks_slot + head * stride_ks_head, ks)
    vb, vs = _k6v4_quant_pack(value_ptr + tok * stride_val_tok + head * stride_val_head, v_thr_ptr + head * VL,
                              VL, VB, HEAD_SIZE, VN, VPAD)
    jv = tl.arange(0, VPAD)
    tl.store(value_cache_ptr + blk * stride_vc_blk + sib * stride_vc_slot + head * stride_vc_head + jv, vb, mask=jv < VN)
    tl.store(v_scale_ptr + blk * stride_vs_blk + sib * stride_vs_slot + head * stride_vs_head, vs)


def k6v4_write(key_rot, value_rot, key_cache, value_cache, k_scale, v_scale, slot_mapping, tab) -> None:
    """key_rot / value_rot: rotated (single_rht) [T, H, 64]; caches / scales: the k6v4_views() views."""
    T, H, D = key_rot.shape
    assert D == 64 and value_rot.shape[2] == 64
    _reshape_cache_k6v4_kernel[(T, H)](
        key_rot, value_rot, key_cache, value_cache, k_scale, v_scale, slot_mapping, tab["k_thr"], tab["v_thr"],
        key_rot.stride(0), key_rot.stride(1), value_rot.stride(0), value_rot.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        k_scale.stride(0), k_scale.stride(1), k_scale.stride(2), v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
        block_size=key_cache.shape[1], HEAD_SIZE=64, KB=K_BITS, VB=V_BITS, KL=K_LEVELS, VL=V_LEVELS,
        KN=K_BYTES, VN=V_BYTES, KPAD=triton.next_power_of_2(K_BYTES), VPAD=triton.next_power_of_2(V_BYTES), num_warps=1,
    )


# ----------------------------------------------------------------- read ----
@triton.jit
def _k6v4_group_words(cache_ptr, base, mask, TILE: tl.constexpr, BITS: tl.constexpr, NWORDS: tl.constexpr):
    """[TILE] byte offsets of a side's code bytes -> [TILE, 8] int64; group g = codes 8g..8g+7 (8 x BITS bits),
    funnel-shifted out of two aligned 32-bit words."""
    g = tl.arange(0, 8)
    w = tl.arange(0, 16)
    wptr = (cache_ptr + base).to(tl.pointer_type(tl.uint32), bitcast=True)
    words = tl.load(wptr[:, None] + w[None, :], mask=mask[:, None] & (w < NWORDS)[None, :], other=0).to(tl.int64)
    w0 = (g * (8 * BITS)) // 32
    sh = ((g * (8 * BITS)) % 32).to(tl.int64)
    lo = tl.gather(words, tl.broadcast_to(w0[None, :], [TILE, 8]), axis=1)
    hi = tl.gather(words, tl.broadcast_to(tl.minimum(w0 + 1, 15)[None, :], [TILE, 8]), axis=1)
    return (((hi << 32) | lo) >> sh[None, :]) & ((1 << (8 * BITS)) - 1)


@triton.jit
def _k6v4_levels(gw, tab_ptr, TILE: tl.constexpr, BITS: tl.constexpr):
    j = tl.arange(0, 8)
    codes = ((gw[:, :, None] >> (j * BITS).to(tl.int64)[None, None, :]) & ((1 << BITS) - 1)).to(tl.int32)
    return tl.load(tab_ptr + tl.reshape(codes, [TILE, 64]))


@triton.jit
def _attn_k6v4(
    output_ptr, segm_output_ptr, segm_max_ptr, segm_expsum_ptr, query_ptr, key_cache_ptr, value_cache_ptr,
    k_scale_cache_ptr, v_scale_cache_ptr, k_tab_ptr, v_tab_ptr, sink_ptr, block_tables_ptr, seq_lens_ptr,
    query_start_len_ptr, scale,
    num_query_heads: tl.constexpr, num_queries_per_kv: tl.constexpr, block_table_stride: tl.int64,
    query_stride_0: tl.int64, query_stride_1: tl.int64, output_stride_0: tl.int64, output_stride_1: tl.int64,
    stride_k_cache_0: tl.int64, stride_k_cache_1: tl.int64, stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64, stride_v_cache_1: tl.int64, stride_v_cache_2: tl.int64,
    stride_ks_blk: tl.int64, stride_ks_slot: tl.int64, stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64, stride_vs_slot: tl.int64, stride_vs_head: tl.int64,
    num_seqs: tl.int32, BLOCK_SIZE: tl.constexpr, TILE_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, USE_SINKS: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr, IS_3D: tl.constexpr, DOT_BF16: tl.constexpr,
    KB: tl.constexpr, VB: tl.constexpr, KL: tl.constexpr, VL: tl.constexpr, KW: tl.constexpr, VW: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0
    seq_idx, q_block_local_idx, cur_batch_in_all_start_index, cur_batch_query_len, seq_len = (
        resolve_seq_and_query_len(query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q))
    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return
    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)
    q_mask = query_mask_0[:, None] & query_mask_1[:, None]
    Q = tl.load(query_ptr + query_offset_0[:, None] * query_stride_0 + query_offset_1[:, None] * query_stride_1
                + offs_d[None, :], mask=q_mask, other=0.0)
    if DOT_BF16:
        Q = Q.to(tl.bfloat16)
    else:
        Q = Q.to(tl.float32)
    block_table_offset = seq_idx * block_table_stride
    M = init_softmax_M(sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32)
    context_len = seq_len - cur_batch_query_len
    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len, seq_len, cur_batch_query_len, q_block_local_idx, segm_idx, tiles_per_segment,
        TILE_SIZE, BLOCK_M, BLOCK_Q, num_queries_per_kv, SLIDING_WINDOW, False, IS_3D)
    k_tab = k_tab_ptr + kv_head_idx * KL
    v_tab = v_tab_ptr + kv_head_idx * VL
    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len
        physical_block_idx = tl.load(block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE,
                                     mask=tile_mask, other=0).to(tl.int64)
        slot_in_blk = seq_offset % BLOCK_SIZE
        k_base = physical_block_idx * stride_k_cache_0 + slot_in_blk * stride_k_cache_1 + kv_head_idx * stride_k_cache_2
        v_base = physical_block_idx * stride_v_cache_0 + slot_in_blk * stride_v_cache_1 + kv_head_idx * stride_v_cache_2
        K = _k6v4_levels(_k6v4_group_words(key_cache_ptr, k_base, tile_mask, TILE_SIZE, KB, KW), k_tab, TILE_SIZE, KB)
        V = _k6v4_levels(_k6v4_group_words(value_cache_ptr, v_base, tile_mask, TILE_SIZE, VB, VW), v_tab, TILE_SIZE, VB)
        k_rms = tl.load(k_scale_cache_ptr + physical_block_idx * stride_ks_blk + slot_in_blk * stride_ks_slot
                        + kv_head_idx * stride_ks_head, mask=tile_mask, other=0.0)
        v_rms = tl.load(v_scale_cache_ptr + physical_block_idx * stride_vs_blk + slot_in_blk * stride_vs_slot
                        + kv_head_idx * stride_vs_head, mask=tile_mask, other=0.0)
        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_kv_seq_mask(query_abs_pos, seq_offset, seq_idx, seq_len, 0, SLIDING_WINDOW, False, 1)
        if DOT_BF16:
            S = tl.dot(Q, tl.trans(K.to(tl.bfloat16)))
        else:
            S = tl.dot(Q, tl.trans(K.to(tl.float32)))
        S = S * (scale * k_rms[None, :])
        S = tl.where(query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf"))
        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]
        P_v = P * v_rms[None, :]
        if DOT_BF16:
            acc += tl.dot(P_v.to(tl.bfloat16), V.to(tl.bfloat16))
        else:
            acc += tl.dot(P_v, V.to(tl.float32))
    out_mask = query_mask_0[:, None] & query_mask_1[:, None]
    if IS_3D:
        segm_base = (query_offset_0[:, None].to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE)
                     + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE) + segm_idx * HEAD_SIZE)
        tl.store(segm_output_ptr + segm_base + offs_d[None, :], acc, mask=out_mask)
        store_segm_reduce_scalars(segm_max_ptr, segm_expsum_ptr, query_offset_0, query_offset_1, segm_idx,
                                  M, L, query_mask_0, query_mask_1, num_query_heads, NUM_SEGMENTS_PER_SEQ)
    else:
        acc = acc / L[:, None]
        tl.store(output_ptr + query_offset_0[:, None] * output_stride_0 + query_offset_1[:, None] * output_stride_1
                 + offs_d[None, :], acc, mask=out_mask)


def k6v4_attention(q_rot, k_cache, v_cache, out, *, cu_seqlens_q, max_seqlen_q, seqused_k, softmax_scale, window_size,
                   block_table, sinks, k_scale_cache, v_scale_cache, tab, segm=None, num_segments=16, tile_size=None,
                   num_warps=4, DOT_BF16=1, TABLE=0, block_m=None):
    """Rotated-space attention over the K6V4 cache (softmax_scale already / 64). segm buffers -> 3D decode path, else 2D.
    TABLE 0 = bf16 level tables, 2 = fp32."""
    num_seqs = seqused_k.shape[0]
    nqh, hs = q_rot.shape[1], q_rot.shape[2]
    nkv = k_cache.shape[2]
    qpk = nqh // nkv
    assert hs == 64
    BLOCK_M = 16 if qpk <= 16 else triton.next_power_of_2(qpk)
    if block_m is None and max_seqlen_q > 1:
        block_m = 128
    if block_m is not None:
        BLOCK_M = max(BLOCK_M, block_m)
    BLOCK_Q = BLOCK_M // qpk
    window = 1 + window_size[0] if window_size[0] >= 0 else 0
    use_3d = segm is not None and max_seqlen_q == 1
    if tile_size is None:
        tile_size = 64
    grid = (q_rot.shape[0] // BLOCK_Q + num_seqs, nkv, num_segments if use_3d else 1)
    so, sm, se = segm if use_3d else (out, out, out)
    kt, vt = (tab["k_lv16"], tab["v_lv16"]) if TABLE == 0 else (tab["k_lv32"], tab["v_lv32"])
    _attn_k6v4[grid](
        out, so, sm, se, q_rot, k_cache, v_cache, k_scale_cache, v_scale_cache, kt, vt,
        sinks if sinks is not None else out, block_table, seqused_k, cu_seqlens_q, softmax_scale,
        num_query_heads=nqh, num_queries_per_kv=qpk, block_table_stride=block_table.stride(0),
        query_stride_0=q_rot.stride(0), query_stride_1=q_rot.stride(1),
        output_stride_0=out.stride(0), output_stride_1=out.stride(1),
        stride_k_cache_0=k_cache.stride(0), stride_k_cache_1=k_cache.stride(1), stride_k_cache_2=k_cache.stride(2),
        stride_v_cache_0=v_cache.stride(0), stride_v_cache_1=v_cache.stride(1), stride_v_cache_2=v_cache.stride(2),
        stride_ks_blk=k_scale_cache.stride(0), stride_ks_slot=k_scale_cache.stride(1),
        stride_ks_head=k_scale_cache.stride(2),
        stride_vs_blk=v_scale_cache.stride(0), stride_vs_slot=v_scale_cache.stride(1),
        stride_vs_head=v_scale_cache.stride(2),
        num_seqs=num_seqs, BLOCK_SIZE=k_cache.shape[1], TILE_SIZE=tile_size, HEAD_SIZE=hs, BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M, USE_SINKS=sinks is not None, SLIDING_WINDOW=window,
        NUM_SEGMENTS_PER_SEQ=num_segments if use_3d else 1, IS_3D=use_3d, DOT_BF16=DOT_BF16,
        KB=K_BITS, VB=V_BITS, KL=K_LEVELS, VL=V_LEVELS, KW=K_BYTES // 4, VW=V_BYTES // 4, num_warps=num_warps,
    )
    if use_3d:
        reduce_segments[(q_rot.shape[0], nqh)](
            output_ptr=out, segm_output_ptr=so, segm_max_ptr=sm, segm_expsum_ptr=se, seq_lens_ptr=seqused_k,
            num_seqs=num_seqs, num_query_heads=nqh, out_scale_inv=1.0, output_stride_0=out.stride(0),
            output_stride_1=out.stride(1), block_table_stride=block_table.stride(0), TILE_SIZE=tile_size,
            HEAD_SIZE=hs, HEAD_SIZE_PADDED=hs, query_start_len_ptr=cu_seqlens_q, BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_segments, USE_FP8=False,
        )
