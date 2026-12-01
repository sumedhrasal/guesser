#!/usr/bin/env bash
# datacurve.sh - the data-size curve. Trains our block-7 guesser on 25% and 50% of the full
# training rows with the exact full-data recipe (scripts/block4b/full.sh: 3 passes, lr 3e-4, 512 anchors, same flags),
# same 2000 validation rows, then GGUF + llama.cpp GPU timing (p_min 0). 100% = the full run (runs/block4b/full).
# No new disk for data: subsets symlink the saved main-model layers in runs/block4b/full/hs.
# GPU free. ~2.5 h (25%) + ~5 h (50%). Run from the repo root (detached; see README.md):
#   bash scripts/paper/datacurve.sh 2>&1 | tee -a runs/paper/datacurve.out
# Resumable: re-running skips finished sizes; an interrupted size resumes from its last saved pass.
# FRACS="25" runs one size; SMOKE=1 makes a tiny 1% subset, 1 pass, no timing (pipeline check only).
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
PY=$R/third_party/speculators/.venv/bin/python
FRACS=${FRACS:-"25 50"}; [ "${SMOKE:-0}" = 1 ] && FRACS=1
for F in $FRACS; do
  W=$R/runs/paper/d$F; [ "${SMOKE:-0}" = 1 ] && W=$R/runs/paper/d_smoke
  if [ -f "$W/gpu_ours_block7_p0.json" ]; then echo "skip $F% (timed)"; continue; fi
  echo "=== data-size curve: $F% $(date)"
  [ -f "$W/subset.json" ] || "$PY" scripts/paper/subset.py --frac "$(echo "scale=4; $F/100" | bc)" --out "$W" | tail -2
  RATIO=$("$PY" -c "import json;print(json.load(open('$W/subset.json'))['train_data_ratio'])")
  if [ "${SMOKE:-0}" = 1 ]; then
    EPOCHS=1 PMINS=0 W=$W DATA=$W FROM=C EXTRA="--train-data-ratio $RATIO" bash scripts/block4b/full.sh
    echo "smoke: training ran; val metrics:"; grep -o -E "val/(eal|accept_len)_epoch=[0-9.]+" "$W/train.log" | tail -2
    exit 0
  fi
  PMINS=0 W=$W DATA=$W FROM=C EXTRA="--train-data-ratio $RATIO" bash scripts/block4b/full.sh
done
echo "=== data-size curve done $(date)"
uv run python scripts/paper/datacurve_table.py
