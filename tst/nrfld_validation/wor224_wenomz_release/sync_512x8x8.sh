#!/usr/bin/env bash
# Copy only final/initial HDFs and validation receipts; skip large restarts.
set -euo pipefail
socket=/tmp/wor224_xd.sock
[[ -S $socket ]] || { echo "XD ControlMaster socket missing: $socket" >&2; exit 2; }
local_root=/home/kosuke/simulation/wor224_integration_runs_20261210/run512x8x8_xd
mkdir -p "$local_root"
rsync -a --prune-empty-dirs \
  -e "ssh -o ControlPath=$socket -o ControlMaster=no" \
  --include='*/' \
  --include='complete.txt' --include='all_complete.txt' \
  --include='*.athdf' --include='stdout.log' --include='stderr.log' \
  --include='input_binary.sha256' \
  --include='restart_input.sha256' --include='restart_output.sha256' \
  --include='resources_rank0.txt' --include='slurm_job.txt' \
  --include='start.txt' --include='end.txt' \
  --exclude='*' \
  mizutaniks@xd02.cfca.nao.ac.jp:/work/mizutaniks/wor224_wenomz_release_20261210/run512x8x8/ \
  "$local_root/"
echo "$local_root"
