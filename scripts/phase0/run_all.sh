#!/usr/bin/env bash
# run_all.sh - real llama.cpp speculative decoding on Qwen3-4B, 60 held-out prompts, greedy,
# 256 new tokens. GPU: f16 target, bf16 guessers. CPU: Q4_0 target and guessers, 16 threads, GPU hidden.
# Flash attention on for every config (DSpark docs ask for it; same for all = fair). Results: runs/phase0/*.json
# Models: $MODELS (default ~/Models/guesser); see README.md "Models".
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"; M=${MODELS:-$HOME/Models/guesser}
run() { uv run python scripts/phase0/run_bench.py "$@" 2>&1 | grep -v Loading | tail -1; }
for dev in gpu cpu; do
  if [ $dev = gpu ]; then T=$M/qwen3-4b-f16.gguf; E=$M/qwen3-4b-eagle3-angelslim-bf16.gguf; D=$M/qwen3-4b-dspark-bf16.gguf; NGL=99
  else T=$M/qwen3-4b-Q4_0.gguf; E=$M/qwen3-4b-eagle3-angelslim-Q4_0.gguf; D=$M/qwen3-4b-dspark-Q4_0.gguf; NGL=0; fi
  B=${dev}_base
  run --name $B --model $T --ngl $NGL --server-args "-fa on"
  run --name ${dev}_ngram --model $T --ngl $NGL --baseline $B --server-args "-fa on --spec-default"
  run --name ${dev}_eagle3_default --model $T --ngl $NGL --baseline $B \
      --server-args "-fa on -md $E -ngld $NGL --spec-type draft-eagle3"
  run --name ${dev}_eagle3_k7_p0.3 --model $T --ngl $NGL --baseline $B \
      --server-args "-fa on -md $E -ngld $NGL --spec-type draft-eagle3 --spec-draft-n-max 7 --spec-draft-p-min 0.3"
  run --name ${dev}_dspark --model $T --ngl $NGL --baseline $B \
      --server-args "-fa on -md $D -ngld $NGL --spec-type draft-dspark --spec-draft-n-max 7"
done
