#!/usr/bin/env bash
# run_logs.sh - rerun the phase 0 GPU guesser configs with debug logs (-lv 5) so
# sibling_bound.py can read the guesser's top-3 per position. Logs land in runs/phase1/.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"; M=${MODELS:-$HOME/Models/guesser}
T=$M/qwen3-4b-f16.gguf; E=$M/qwen3-4b-eagle3-angelslim-bf16.gguf; D=$M/qwen3-4b-dspark-bf16.gguf
run() { n=$1; shift; uv run python scripts/phase0/run_bench.py --name p1_$n --model $T --ngl 99 --baseline gpu_base \
          --server-args "-fa on -lv 5 $*" 2>&1 | grep -v Loading | tail -1
        mv runs/phase0/p1_$n.json runs/phase1/$n.json; mv runs/phase0/p1_$n.server.log runs/phase1/$n.server.log; }
run gpu_eagle3_default -md $E -ngld 99 --spec-type draft-eagle3
run gpu_eagle3_k7_p0.3 -md $E -ngld 99 --spec-type draft-eagle3 --spec-draft-n-max 7 --spec-draft-p-min 0.3
run gpu_dspark -md $D -ngld 99 --spec-type draft-dspark --spec-draft-n-max 7
