#!/usr/bin/env bash
# timings.sh - the timings missing for our block-7 guesser (no training).
#   CPU, llama.cpp (9950X, 16 threads, Q4_0 target + Q4_0 guessers, GPU hidden), same session for fairness:
#     cpu_base, cpu_dspark (DeepSeek block 7), cpu_ours7 (ours, block 7)            ~40-50 min
#   GPU, vLLM (3090 Ti, bf16), vs existing runs/vllm/vllm_base + vllm_ds7:
#     vllm_ours7 (default attention backend)                                       ~5 min
#     TRITON_ATTN set: vllm_tr_base, vllm_tr_{ds7,ours7}[_adapt] (adaptive verification) ~25 min
# The GPU must be free (nothing else holding memory) for real numbers. Run from the repo root:
#   bash scripts/paper/timings.sh 2>&1 | tee runs/paper/timings.out
# Smoke (2 prompts per domain, results named *_smoke, kept apart): LIMIT=2 GPU_MEM=0.5 bash scripts/paper/timings.sh
# Results: runs/paper/*.json (llama.cpp CPU) and runs/vllm/*.json (vLLM). Re-running skips results that exist.
set -Eeuo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
M=${MODELS:-$HOME/Models/guesser}; O=$R/runs/paper; mkdir -p "$O"
LIMIT=${LIMIT:-0}; SFX=$([ "$LIMIT" = 0 ] || echo "_smoke")
OURS_BF16=$R/runs/block4b/full/ours-block7-bf16.gguf
OURS_Q4=$M/ours-block7-Q4_0.gguf
trap 'echo "FAILED (line $LINENO)"' ERR

# 1. our guesser as Q4_0 (DSpark's CPU guesser is Q4_0 too)
[ -f "$OURS_Q4" ] || .build-llamacpp/bin/llama-quantize "$OURS_BF16" "$OURS_Q4" Q4_0 > "$O/quantize.log" 2>&1

# 2. CPU, llama.cpp. run_bench writes runs/phase0/<name>.json; move to runs/paper/ (baseline must sit in runs/phase0/ while used)
cpu() { # name, server-args (empty = baseline)
  local n="paper_$1$SFX"
  [ -f "$O/$n.json" ] && { echo "skip $n (exists)"; return; }
  local base=(); [ -n "$2" ] && base=(--baseline "paper_cpu_base$SFX")
  uv run python scripts/phase0/run_bench.py --name "$n" --model $M/qwen3-4b-Q4_0.gguf --ngl 0 --limit "$LIMIT" "${base[@]}" \
     --server-args "-fa on $2" 2>&1 | grep -v Loading | tail -1
  cp runs/phase0/"$n".* "$O/"
}
[ -f "$O/paper_cpu_base$SFX.json" ] && cp "$O/paper_cpu_base$SFX.json" runs/phase0/
cpu cpu_base ""
cpu cpu_dspark "-md $M/qwen3-4b-dspark-Q4_0.gguf -ngld 0 --spec-type draft-dspark --spec-draft-n-max 7"
cpu cpu_ours7  "-md $OURS_Q4 -ngld 0 --spec-type draft-dspark --spec-draft-n-max 7"
rm -f runs/phase0/paper_cpu_*

# 3. GPU, vLLM. Default backend (FlashAttention 2): ours vs the existing vllm_base / vllm_ds7.
#    Adaptive verification needs an attention backend with variable-length decode graphs, so it runs as its own set on
#    TRITON_ATTN with its own baseline: base, DSpark and ours, each without and with adaptive verification.
PY=$R/third_party/speculators/.venv/bin/python; VM=$R/runs/vllm/models; mkdir -p "$VM"
ln -sfn "$R/runs/block4b/smoke/ds_spec" "$VM/dspark_ds7"                                   # vLLM picks DSpark by "dspark" in the path
ln -sfn "$(cd runs/block4b/full/ckpt/checkpoint_best && pwd -P)" "$VM/dspark_ours7"
vl() { # name, extra vbench.py args...
  local n="$1$SFX"; shift
  [ -f "runs/vllm/$n.json" ] && { echo "skip $n (exists)"; return; }
  "$PY" scripts/vllm/vbench.py --limit "$LIMIT" --gpu-mem "${GPU_MEM:-0.80}" --name "$n" "$@"
}
vl vllm_ours7 --draft "$VM/dspark_ours7" --k 7 --baseline "vllm_base$SFX"
T=(--attn-backend TRITON_ATTN)
vl vllm_tr_base "${T[@]}"
for g in ds7 ours7; do
  vl vllm_tr_$g       "${T[@]}" --draft "$VM/dspark_$g" --k 7 --baseline "vllm_tr_base$SFX"
  vl vllm_tr_${g}_adapt "${T[@]}" --draft "$VM/dspark_$g" --k 7 --baseline "vllm_tr_base$SFX" --adaptive
done

uv run python scripts/paper/table.py --suffix "$SFX"
