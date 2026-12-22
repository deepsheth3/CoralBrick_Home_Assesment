# Step 4 draft: NOT installed, NOT tested

Unpack-once prefill for OMNI_KV_LM5 (plan: LOG.md, "Step 4 PLAN", 2026-12-22 04:31 UTC). Written on 2026-12-22, then shelved
the same night by the user's change of plan (decode read 1.09 ms vs FlashAttention 0.10 ms: prefill alone cannot meet the
latency target). These files have never been run.

- int4_per_token_head.py / triton_attn.py: the patched files of the measured runs (BLOCK_M 128 for LM5 prefill)
  plus _lm5_unpack_kernel, _lm5_split_attention, and the CPU row info in TritonAttentionMetadata.
- test_lm5.py / diag_lm5.py: an optional `fa` switch (DIAG_FA=1 for diag) that sends prefill rows through the split.
