#!/bin/bash
# Run A: identity mode + calibration capture, one server start. Then the long-context set (no capture). Then stop.
set -uo pipefail
T=/workspace/takehome; M=/workspace/models/gpt-oss-120b; BP=/workspace/envs/bench/bin/python; O=/workspace/omni
rm -f $O/capture_on $O/capture_dump $O/capture.pt
cd $T && OMNI_KV_MODE=identity ./scripts/ladder_rung.sh omni-identity hold || exit 1
RUN=$(ls -d $T/results/*-vllm-kvladder-omni-identity | tail -1)
echo "run dir $RUN"; grep -c "OMNI_KV_MODE=identity" $RUN/omni_env.txt
send_file() { python3 - "$1" <<'EOF'
import json, sys, urllib.request
for line in open(sys.argv[1]):
    body = json.loads(line)
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8000/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    print("prompt_tokens", r["usage"]["prompt_tokens"], "completion", r["usage"]["completion_tokens"], flush=True)
EOF
}
touch $O/capture_on
send_file $O/calib_prompts.jsonl
touch $O/capture_dump
echo '{"model": "/workspace/models/gpt-oss-120b", "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 4}' > $O/dump_req.jsonl
send_file $O/dump_req.jsonl
sleep 2; rm -f $O/capture_on
ls -la $O/capture.pt && [ ! -f $O/capture_dump ] && echo "capture saved"
cp $T/configs/omni_calib_prompts.tsv $RUN/
cd /tmp
$BP -I $T/scripts/longctx.py run 8000 $M $T/configs/accuracy_longctx_turns.tsv "$RUN/accuracy/longctx_omni-identity.jsonl" > "$RUN/accuracy/longctx_omni-identity.log" 2>&1
$BP -I $T/scripts/longctx.py cmp $T/results/20261221-2003-vllm-box2-step3/accuracy/longctx_bf16_run1.jsonl "$RUN/accuracy/longctx_omni-identity.jsonl" $M 2>/dev/null | tee "$RUN/accuracy/longctx_bf16run1_vs_omni-identity.json"
tmux send-keys -t vllm C-c; for i in $(seq 1 30); do sleep 2; tmux has-session -t vllm 2>/dev/null || break; done
tmux kill-session -t vllm 2>/dev/null; sleep 3
echo "gpu_mem_after_MiB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
echo "RUN A DONE $RUN"
