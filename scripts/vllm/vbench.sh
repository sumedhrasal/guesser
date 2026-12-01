#!/usr/bin/env bash
# vbench.sh - is the block-16 drafting cost a llama.cpp thing? Time in vLLM (GPU, same 60 prompts):
#   vllm_base  no speculation
#   vllm_ds7   DeepSeek DSpark, block 7      (llama.cpp: 2.28x chat / 3.51x code)
#   vllm_ds16  DeepSeek's weights as block 16, untrained (llama.cpp: 1.67x / 2.63x, ~30% more time per round)
# Key number: ms_per_round of ds16 vs ds7 (they accept about the same tokens per round).
# Needs the GPU free (stop training first). ~20-30 min. Run from the repo root:
#   bash scripts/vllm/vbench.sh 2>&1 | tee runs/vllm/vbench.out
# Smoke (2 prompts per domain): LIMIT=2 bash scripts/vllm/vbench.sh
# Later, trained checkpoints:  NAME=vllm_ours16 DRAFT=runs/block4b/b16/ckpt/checkpoint_best K=16 bash scripts/vllm/vbench.sh
set -Eeuo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
PY=$R/third_party/speculators/.venv/bin/python
M=$R/runs/vllm/models; mkdir -p "$M"
LIMIT=${LIMIT:-0}; SFX=$([ "$LIMIT" = 0 ] || echo "_smoke")
trap 'echo "FAILED (line $LINENO): see runs/vllm/*.server.log"' ERR
# vLLM picks the DSpark runtime by "dspark" in the draft path: link the Speculators-format checkpoints under such names
ln -sfn "$R/runs/block4b/smoke/ds_spec" "$M/dspark_ds7"      # DeepSeek's released weights, block 7
ln -sfn "$R/runs/block4b/smoke16/ds16" "$M/dspark_ds16"      # made by smoke16.sh stage A: same weights, config block_size 16
# GPU_MEM: vLLM memory share (default 0.80; lower it only for smokes while another job holds the GPU)
# ADAPTIVE=1: vLLM's enable_adaptive_verification (confidence head picks how many draft slots to verify)
run() { "$PY" scripts/vllm/vbench.py --limit "$LIMIT" --gpu-mem "${GPU_MEM:-0.80}" ${ADAPTIVE:+--adaptive} "$@"; }
if [ -n "${DRAFT:-}" ]; then
  ln -sfn "$(cd "$DRAFT" && pwd -P)" "$M/dspark_$NAME"
  run --name "$NAME$SFX" --draft "$M/dspark_$NAME" --k "$K" --baseline "vllm_base$SFX"; exit
fi
[ -f "runs/vllm/vllm_base$SFX.json" ] || run --name "vllm_base$SFX"
run --name "vllm_ds7$SFX" --draft "$M/dspark_ds7" --k 7 --baseline "vllm_base$SFX"
run --name "vllm_ds16$SFX" --draft "$M/dspark_ds16" --k 16 --baseline "vllm_base$SFX"
echo "=== compare ms_per_round: ds16 vs ds7 (llama.cpp: +30%)"
"$PY" - "$SFX" <<'EOF'
import json, sys
s = sys.argv[1]
d = {n: json.load(open(f"runs/vllm/{n}{s}.json"))["summary"] for n in ("vllm_ds7", "vllm_ds16")}
for dom in ("chat", "code"):
    a, b = d["vllm_ds7"][dom], d["vllm_ds16"][dom]
    print(f"{dom}: ds7 {a.get('speedup_vs_baseline')}x, {a.get('tokens_per_round')} tok/round, {a.get('ms_per_round')} ms/round | "
          f"ds16 {b.get('speedup_vs_baseline')}x, {b.get('tokens_per_round')} tok/round, {b.get('ms_per_round')} ms/round | "
          f"round cost {b['ms_per_round'] / a['ms_per_round'] - 1:+.0%}")
EOF
