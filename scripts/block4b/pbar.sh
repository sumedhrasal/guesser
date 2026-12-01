#!/usr/bin/env bash
# pbar.sh - the real DSpark bar. Times DeepSeek's DSpark (block 7) and our block 7 in llama.cpp
# (GPU, 60 prompts, same frame as phase 0) with the confidence cutoff p_min in {0, 0.3, 0.5, 0.7}, plus a fresh
# no-speculation baseline. Phase 0 timed DSpark at p_min 0 only. ~20-25 min, GPU free. Run from the repo root:
#   bash scripts/block4b/pbar.sh 2>&1 | tee runs/block4b/pbar.out
# Results: runs/block4b/pbar/*.json; summary table at the end (again: uv run python scripts/block4b/pbar_table.py).
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
O=$R/runs/block4b/pbar; mkdir -p "$O"
M=${MODELS:-$HOME/Models/guesser}
PMINS=${PMINS:-"0 0.3 0.5 0.7"}
bench() { # name, server-args (empty = baseline). run_bench reads the baseline from runs/phase0/, so pbar_base stays there too
  [ -f "$O/$1.json" ] && { echo "skip $1 (exists)"; return; }
  local base=(); [ "$1" != pbar_base ] && base=(--baseline pbar_base)
  uv run python scripts/phase0/run_bench.py --name "$1" --model $M/qwen3-4b-f16.gguf --ngl 99 "${base[@]}" \
     --server-args "-fa on $2" 2>&1 | grep -v Loading | tail -1
  cp runs/phase0/"$1".* "$O/"; [ "$1" = pbar_base ] || rm runs/phase0/"$1".*
}
bench pbar_base ""   # fresh no-speculation baseline (phase 0's gpu_base is left untouched)
for pm in $PMINS; do
  bench dspark_p$pm  "-md $M/qwen3-4b-dspark-bf16.gguf -ngld 99 --spec-type draft-dspark --spec-draft-n-max 7 --spec-draft-p-min $pm"
  bench ours7_p$pm   "-md $R/runs/block4b/full/ours-block7-bf16.gguf -ngld 99 --spec-type draft-dspark --spec-draft-n-max 7 --spec-draft-p-min $pm"
done
rm -f runs/phase0/pbar_base.*
uv run python scripts/block4b/pbar_table.py
