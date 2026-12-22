"""LM5 read path v2 (decode-first), a NEW copy: the measured int4_per_token_head.py (BLOCK_M 128) is untouched.

Same cache format as the measured LM5 path (88 B per token and kv head: K = 40 code bytes + fp32 rms, then V the same;
code e = bits [5e, 5e+5) of the little-endian 40-byte string). Works in the rotated space like the measured kernel:
the caller rotates q (single_rht), divides softmax_scale by 64 and inverse-rotates the output.

Changes vs the measured _attn_packed(LM5=True):
  A1 scale out of the inner loop: score = dot(q, unscaled levels) x (softmax_scale x k_rms[token]);
     V: P x v_rms[token], then dot with unscaled levels. (Already so in the measured kernel; here the zero-point terms,
     all zeros for LM5, are dropped.)
  A2 loads: LOAD=0: 5 single-byte loads per 8-code group (one group = 5 bytes = 8 codes);
            LOAD=1: the 40 code bytes as 10 aligned 32-bit words (K and V entries are 4-byte aligned in the 88-B layout),
                    each 8-code group funnel-shifted out of two words with tl.gather. No per-value byte gathers.
  A3 table: TABLE=0: bf16 levels, one gather per value from the 32-entry table;
            TABLE=1: pair table (10-bit index = two codes -> two bf16 levels in one 32-bit word), one gather per 2 values;
            TABLE=2: fp32 levels (as the measured kernel), one gather per value.
  A4 dots: DOT_BF16=1: bf16 operands into tl.dot (fp32 accumulate); DOT_BF16=0: fp32 operands (tf32), as the stock path.
  A5 knobs: num_segments (3D split), tile_size, num_warps.
  ROT=1: both rotations inside the kernel (vLLM single_rht = H x (D x), H the 64x64 Sylvester Hadamard): q tile ->
     bf16((q x d) @ H) as vLLM's rotate-then-cast, output accumulator -> (acc @ H) x d / 64 before it is stored (linear,
     so it also commutes with the 3D segment reduce). Exact fp32 dots (input_precision="ieee") for both. The caller then
     passes original-space q and gets original-space output (softmax_scale still divided by 64).
One full [TILE, 64] K and V tile per step (no even/odd split streams).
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


def lm5_v2_tables(levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """levels [2, H, 32] fp32 -> (single [2, H, 32] bf16, pair [2, H, 1024] int32, fp32 [2, H, 32]).
    pair[s, h, c0 | c1 << 5] = bf16 bits of level[c0] in the low half, of level[c1] in the high half."""
    single = levels.to(torch.bfloat16).contiguous()
    bits = single.view(torch.int16).to(torch.int32) & 0xFFFF  # [2, H, 32]
    lo = bits[..., None, :].expand(*bits.shape[:-1], 32, 32)   # [.., c1, c0] -> level[c0]
    hi = bits[..., :, None].expand(*bits.shape[:-1], 32, 32)   # level[c1]
    pair = (lo | (hi << 16)).reshape(*bits.shape[:-1], 1024).contiguous()  # index c1 * 32 + c0 = c0 | c1 << 5
    return single, pair, levels.float().contiguous()


@triton.jit
def _lm5v2_group_words(cache_ptr, base, mask, TILE: tl.constexpr, LOAD: tl.constexpr):
    """[TILE] byte offsets of the 40 code bytes -> [TILE, 8] int64; group g = bytes 5g..5g+4 (8 codes, 40 bits)."""
    g = tl.arange(0, 8)
    if LOAD == 0:
        i = tl.arange(0, 8)
        offs = base[:, None, None] + (g * 5)[None, :, None] + i[None, None, :]
        m = mask[:, None, None] & (i < 5)[None, None, :]
        b = tl.load(cache_ptr + offs, mask=m, other=0).to(tl.int64)
        gw = tl.sum(b << (i * 8).to(tl.int64)[None, None, :], axis=2)
    else:
        w = tl.arange(0, 16)
        wptr = (cache_ptr + base).to(tl.pointer_type(tl.uint32), bitcast=True)
        words = tl.load(
            wptr[:, None] + w[None, :], mask=mask[:, None] & (w < 10)[None, :], other=0
        ).to(tl.int64)
        w0 = (g * 40) // 32
        sh = ((g * 40) % 32).to(tl.int64)
        lo = tl.gather(words, tl.broadcast_to(w0[None, :], [TILE, 8]), axis=1)
        hi = tl.gather(words, tl.broadcast_to((w0 + 1)[None, :], [TILE, 8]), axis=1)
        gw = ((hi << 32) | lo) >> sh[None, :]
    return gw & 0xFFFFFFFFFF


@triton.jit
def _lm5v2_levels(gw, tab_ptr, pair_ptr, tab32_ptr, TILE: tl.constexpr, TABLE: tl.constexpr):
    """[TILE, 8] group words -> [TILE, 64] levels (unscaled; bf16, or fp32 for TABLE=2)."""
    if TABLE != 1:
        j = tl.arange(0, 8)
        codes = tl.reshape(((gw[:, :, None] >> (j * 5).to(tl.int64)[None, None, :]) & 31).to(tl.int32), [TILE, 64])
        if TABLE == 0:
            lv = tl.load(tab_ptr + codes)
        else:
            lv = tl.load(tab32_ptr + codes)
    else:
        jj = tl.arange(0, 4)
        pidx = ((gw[:, :, None] >> (jj * 10).to(tl.int64)[None, None, :]) & 1023).to(tl.int32)
        pw = tl.load(pair_ptr + pidx)  # [TILE, 8, 4] int32
        lo = (pw & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi = ((pw >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        lv = tl.reshape(tl.join(lo, hi), [TILE, 64])  # element 8g + 2jj + k
    return lv


@triton.jit
def _attn_lm5_v2(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,  # rotated q [num_tokens, num_query_heads, 64]
    key_cache_ptr,  # uint8, [num_blocks, block_size, num_kv_heads, 44] view (codes + rms)
    value_cache_ptr,
    k_scale_cache_ptr,  # fp32 [num_blocks, block_size, num_kv_heads]
    v_scale_cache_ptr,
    k_tab_ptr,  # bf16 [num_kv_heads, 32]
    v_tab_ptr,
    k_pair_ptr,  # int32 [num_kv_heads, 1024]
    v_pair_ptr,
    k_tab32_ptr,  # fp32 [num_kv_heads, 32]
    v_tab32_ptr,
    rot_d_ptr,  # fp32 [64] RHT signs (ROT=1)
    rot_h_ptr,  # fp32 [64, 64] Sylvester Hadamard (ROT=1)
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    query_start_len_ptr,
    scale,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    num_seqs: tl.int32,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,  # 64
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_SINKS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
    LOAD: tl.constexpr,
    TABLE: tl.constexpr,
    DOT_BF16: tl.constexpr,
    ROT: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    seq_idx, q_block_local_idx, cur_batch_in_all_start_index, cur_batch_query_len, seq_len = (
        resolve_seq_and_query_len(query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q)
    )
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
    Q = tl.load(
        query_ptr + query_offset_0[:, None] * query_stride_0 + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :],
        mask=q_mask, other=0.0,
    )
    if ROT:
        rot_d = tl.load(rot_d_ptr + offs_d)
        rot_h = tl.load(rot_h_ptr + offs_d[:, None] * HEAD_SIZE + offs_d[None, :])
        Q = tl.dot(Q.to(tl.float32) * rot_d[None, :], rot_h, input_precision="ieee").to(tl.bfloat16)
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
        TILE_SIZE, BLOCK_M, BLOCK_Q, num_queries_per_kv, SLIDING_WINDOW, False, IS_3D,
    )
    k_tab = k_tab_ptr + kv_head_idx * 32
    v_tab = v_tab_ptr + kv_head_idx * 32
    k_pair = k_pair_ptr + kv_head_idx * 1024
    v_pair = v_pair_ptr + kv_head_idx * 1024
    k_tab32 = k_tab32_ptr + kv_head_idx * 32
    v_tab32 = v_tab32_ptr + kv_head_idx * 32

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE, mask=tile_mask, other=0
        ).to(tl.int64)
        slot_in_blk = seq_offset % BLOCK_SIZE

        k_base = physical_block_idx * stride_k_cache_0 + slot_in_blk * stride_k_cache_1 + kv_head_idx * stride_k_cache_2
        v_base = physical_block_idx * stride_v_cache_0 + slot_in_blk * stride_v_cache_1 + kv_head_idx * stride_v_cache_2
        K = _lm5v2_levels(_lm5v2_group_words(key_cache_ptr, k_base, tile_mask, TILE_SIZE, LOAD),
                          k_tab, k_pair, k_tab32, TILE_SIZE, TABLE)  # [TILE, 64]
        V = _lm5v2_levels(_lm5v2_group_words(value_cache_ptr, v_base, tile_mask, TILE_SIZE, LOAD),
                          v_tab, v_pair, v_tab32, TILE_SIZE, TABLE)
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
    if ROT:
        acc = tl.dot(acc, rot_h, input_precision="ieee") * (rot_d[None, :] / HEAD_SIZE)
    if IS_3D:
        segm_base = (
            query_offset_0[:, None].to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE)
            + segm_idx * HEAD_SIZE
        )
        tl.store(segm_output_ptr + segm_base + offs_d[None, :], acc, mask=out_mask)
        store_segm_reduce_scalars(segm_max_ptr, segm_expsum_ptr, query_offset_0, query_offset_1, segm_idx,
                                  M, L, query_mask_0, query_mask_1, num_query_heads, NUM_SEGMENTS_PER_SEQ)
    else:
        acc = acc / L[:, None]
        tl.store(output_ptr + query_offset_0[:, None] * output_stride_0 + query_offset_1[:, None] * output_stride_1
                 + offs_d[None, :], acc, mask=out_mask)


def lm5_v2_attention(
    q_rot, k_cache, v_cache, out, *, cu_seqlens_q, max_seqlen_q, seqused_k, softmax_scale, window_size, block_table,
    sinks, k_scale_cache, v_scale_cache, tables, segm=None, num_segments=16, tile_size=None, num_warps=4,
    LOAD=1, TABLE=1, DOT_BF16=1, block_m=None, rot=None, parts=("kernel", "reduce"),
):
    """Rotated-space attention over the LM5 cache. softmax_scale must already be divided by 64 (rht_norm).
    tables = lm5_v2_tables(levels). segm = (output, max, expsum) buffers sized for num_segments -> 3D (decode) path;
    None -> 2D. Returns nothing; writes `out` (rotated space).
    rot = (signs fp32 [64], Hadamard fp32 [64, 64]): rotations in the kernel; q_rot and out are then in the original space.
    parts: which launches to run ("kernel", "reduce"); for timing breakdowns only."""
    single, pair, tab32 = tables
    num_seqs = seqused_k.shape[0]
    nqh, hs = q_rot.shape[1], q_rot.shape[2]
    nkv = k_cache.shape[2]
    qpk = nqh // nkv
    assert hs == 64
    BLOCK_M = 16 if qpk <= 16 else triton.next_power_of_2(qpk)
    if block_m is None and max_seqlen_q > 1:
        block_m = 128  # as the measured LM5 path (LM5_PREFILL_BLOCK_M) for multi-query batches
    if block_m is not None:
        BLOCK_M = max(BLOCK_M, block_m)
    BLOCK_Q = BLOCK_M // qpk
    window = 1 + window_size[0] if window_size[0] >= 0 else 0
    if tile_size is None:  # the measured kernel's defaults (_get_tile_size, bf16 q): decode 16, prefill 32
        tile_size = 16 if segm is not None else 32
    use_3d = segm is not None and max_seqlen_q == 1
    grid = (q_rot.shape[0] // BLOCK_Q + num_seqs, nkv, num_segments if use_3d else 1)
    so, sm, se = segm if use_3d else (out, out, out)
    rd, rh = rot if rot is not None else (out, out)
    if "kernel" in parts:
      _attn_lm5_v2[grid](
        out, so, sm, se, q_rot, k_cache, v_cache, k_scale_cache, v_scale_cache,
        single[0], single[1], pair[0], pair[1], tab32[0], tab32[1], rd, rh, sinks if sinks is not None else out, block_table, seqused_k,
        cu_seqlens_q, softmax_scale,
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
        NUM_SEGMENTS_PER_SEQ=num_segments if use_3d else 1, IS_3D=use_3d,
        LOAD=LOAD, TABLE=TABLE, DOT_BF16=DOT_BF16, ROT=rot is not None, num_warps=num_warps,
      )
    if use_3d and "reduce" in parts:
        reduce_segments[(q_rot.shape[0], nqh)](
            output_ptr=out, segm_output_ptr=so, segm_max_ptr=sm, segm_expsum_ptr=se, seq_lens_ptr=seqused_k,
            num_seqs=num_seqs, num_query_heads=nqh, out_scale_inv=1.0, output_stride_0=out.stride(0),
            output_stride_1=out.stride(1), block_table_stride=block_table.stride(0), TILE_SIZE=tile_size,
            HEAD_SIZE=hs, HEAD_SIZE_PADDED=hs, query_start_len_ptr=cu_seqlens_q, BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_segments, USE_FP8=False,
        )
