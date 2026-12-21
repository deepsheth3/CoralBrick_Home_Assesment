#!/bin/bash
# Pull one run folder + LOG.md + configs/ from the Vast box into this folder (no session payload data).
# Usage: ./backup_run.sh <run_folder_name>
set -euo pipefail
cd "$(dirname "$0")"
REMOTE=root@80.188.223.202; SSH="ssh -p 19777"
rsync -az -e "$SSH" "$REMOTE:/workspace/takehome/results/$1" results/
rsync -az -e "$SSH" "$REMOTE:/workspace/takehome/LOG.md" "$REMOTE:/workspace/takehome/configs" .
du -sh "results/$1"
