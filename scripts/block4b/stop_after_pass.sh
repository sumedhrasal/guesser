#!/usr/bin/env bash
# stop_after_pass.sh - stop a running full.sh training cleanly once pass N is fully saved (for runs started without
# PASSES=1). Same rule as full.sh's own pass watcher: wait for ckpt/<N-1>/val_metrics.json + scheduler state, wait 60 s,
# then kill the trainer. full.sh then skips stage D (no TRAINING_DONE marker); resume later with PASSES=1 FROM=C ...
#   setsid nohup bash scripts/block4b/stop_after_pass.sh runs/block4b/b16 1 >> runs/block4b/b16.out 2>&1 < /dev/null &
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
W=$(cd "$1" && pwd); N=$2; E=$((N - 1))
echo "stop_after_pass: watching $W/ckpt/$E (pass $N) $(date)"
until [ -f "$W/ckpt/$E/val_metrics.json" ] && [ -f "$W/ckpt/$E/scheduler_state_dict.pt" ]; do sleep 30; done
sleep 60
P=$(pgrep -f "bin/speculators train .*--save-path $W/ckpt" || true)
if [ -n "$P" ]; then
  echo "pass $N saved, stopping training (pid $P) $(date). Resume: PASSES=1 FROM=C + the same BLOCK/ANCHORS/EXTRA/W/DATA"
  kill -KILL $P
else
  echo "pass $N saved, trainer already gone $(date)"
fi
