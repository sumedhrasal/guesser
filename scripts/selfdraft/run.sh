#!/usr/bin/env bash
# run.sh - self-draft: Qwen3-4B Q4_0 guesses, Qwen3-4B f16 checks (llama.cpp draft-simple, GPU).
# Same frame as phase 0: 60 held-out prompts, greedy, 256 new tokens, flash attention, baseline runs/phase0/gpu_base.
# Sweep: draft length (n-max) and the draft's own confidence cutoff (p-min: stop drafting when the Q4 model's top
# token probability drops below it = adaptive length). Results: runs/phase0/selfdraft/*.json (speedup vs gpu_base).
# Needs the GPU free. ~25 min. Run from the repo root:
#   bash scripts/selfdraft/run.sh 2>&1 | tee runs/selfdraft/run.out
# Smoke (2 prompts per domain, one config): LIMIT=2 bash scripts/selfdraft/run.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"; M=${MODELS:-$HOME/Models/guesser}
T=$M/qwen3-4b-f16.gguf; D=$M/qwen3-4b-Q4_0.gguf
LIMIT=${LIMIT:-0}; mkdir -p runs/selfdraft runs/phase0/selfdraft
run() {  # name n_max p_min
  uv run python scripts/phase0/run_bench.py --name "selfdraft/$1" --model "$T" --ngl 99 --limit "$LIMIT" \
    --baseline gpu_base --server-args "-fa on -md $D -ngld 99 --spec-type draft-simple --spec-draft-n-max $2 --spec-draft-p-min $3" \
    2>&1 | grep -v Loading | tail -1
}
if [ "$LIMIT" != 0 ]; then run smoke_k8_p0 8 0; exit; fi
for cfg in "4 0" "8 0" "16 0" "8 0.6" "16 0.6" "16 0.8"; do
  set -- $cfg; run "q4_k$1_p$2" "$1" "$2"
done
