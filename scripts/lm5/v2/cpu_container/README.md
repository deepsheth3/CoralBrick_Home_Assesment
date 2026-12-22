# Offline CPU checks (Triton interpreter in a Linux arm64 container on the Mac)

    brew install colima docker && colima start --cpu 6 --memory 8 --arch aarch64
    docker build -t lm5cpu scripts/lm5/v2/cpu_container          # python 3.12, torch (CPU), triton 3.8.0
    docker run --rm -e TRITON_INTERPRET=1 -e PYTHONPATH=/p/takehome/scripts/lm5/v2/cpu_container/shim:/p/takehome/scripts/lm5/v2 \
      -v <CoralBrick dir>:/p -w /p/takehome/scripts/lm5/v2 lm5cpu \
      python test_v2_cpu.py /p/omni_capture/capture.pt /p/takehome/results/omni_sweep/codebooks_lm5_rht.pt

shim/vllm: only what the v2 kernel imports. triton_attention_helpers.py is vLLM v0.35.0's file (fetched from the GitHub tag;
the tag's int4_per_token_head.py and triton_unified_attention.py match the box's installed files by sha256);
triton_unified_attention.py holds only reduce_segments, copied verbatim from the tag. bf16dot.py shows the interpreter's
bf16 tl.dot is wrong (16x16 bf16 dot off by ~1.5e9), so DOT_BF16=1 cannot be checked here.
