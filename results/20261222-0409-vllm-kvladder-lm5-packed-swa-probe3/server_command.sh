/workspace/envs/vllm/bin/vllm serve /workspace/models/gpt-oss-120b --max-model-len 131072 --port 8000 --kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers sliding_window 
