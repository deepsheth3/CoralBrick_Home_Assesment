/workspace/envs/vllm/bin/vllm serve /workspace/models/gpt-oss-120b --max-model-len 131072 --port 8000 --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window 
