#!/usr/bin/env bash
# smoke16.sh - block-16 smoke on the smoke.sh data (runs/block4b/smoke: 128 answers, saved
# target layers). ~10-15 min, GPU free. Run from the repo root:  bash scripts/block4b/smoke16.sh
#   A. DeepSeek's released block-7 weights loaded as block 16 (config edit only; no weight depends on block length),
#      scored at lr ~0: eal + per-position accuracy. Positions 0-6 should match the block-7 calibration
#      (runs/block4b/smoke/calib.log); positions 7-15 were never trained.
#   B. fine-tune A's model 1 epoch at lr 3e-5 -> runs, step time, peak GPU
#   C. block 16 from scratch, 1 epoch at lr 3e-4 (our block-7 recipe) -> runs, step time, peak GPU
#   D. B and C -> GGUF (block_size must read 16) -> llama-server, 1 chat + 1 code prompt, n_max 16, with and without
#      the confidence cutoff (p_min 0.5)
# Block 16 uses 224 anchors per sequence (same drafted positions per step as block 7 at 512; 512 OOMs on 24 GB).
# Output: runs/block4b/smoke16/. Start later with FROM=B/C/D.
set -Eeuo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
SP=$R/third_party/speculators; PY=$SP/.venv/bin/python; SPEC=$SP/.venv/bin/speculators
L=${LLAMA_CPP:-$R/third_party/llama.cpp}
Q=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/)
S=$R/runs/block4b/smoke; W=$R/runs/block4b/smoke16; FROM=${FROM:-A}; mkdir -p "$W"
run_stage() { [[ "$1" > "$FROM" || "$1" == "$FROM" ]]; }
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 512 anchors x 16 = 8192 drafted positions per sequence OOMs on 24 GB; 224 x 16 = 3584 = block 7's 512 x 7
ANCHORS=${ANCHORS:-224}
trap 'echo "FAILED (line $LINENO): see the newest log in $W"' ERR
LAYERS="2 10 18 26 34"
COMMON=(--verifier-name-or-path Qwen/Qwen3-4B --data-path "$S/prep" --hidden-states-path "$S/hs" --on-missing raise
        --block-size 16 --max-anchors "$ANCHORS" --target-layer-ids $LAYERS --total-seq-len 1024 --markov-rank 256
        --markov-head-type vanilla --enable-confidence-head --confidence-head-with-markov --loss-fn '{"ce": 0.1, "tv": 0.9}')
gpu_peak() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$1" & echo $!; }
metrics() { grep -o -E "val/(eal|accept_len|position_[0-9]+_acc)_epoch=[0-9.]+" "$1" | sed 's/_epoch//; s#val/##' | tr '\n' ' '; echo; }
train() { # name, log, extra args...
  local n=$1 log=$2; shift 2; rm -rf "$W/$n"
  local P; P=$(gpu_peak "$W/gpu_mem_$n.txt"); local t0; t0=$(date +%s)
  (cd "$SP" && $SPEC train "${COMMON[@]}" --save-path "$W/$n" --epochs 1 "$@" > "$log" 2>&1)
  kill "$P"; echo "$n: $(( $(date +%s) - t0 )) s, peak GPU $(sort -n "$W/gpu_mem_$n.txt" | tail -1) MiB"
  metrics "$log"
}

if run_stage A; then
echo "=== A. DeepSeek weights as block 16, scored at lr ~0"
rm -rf "$W/ds16"; cp -r "$S/ds_spec" "$W/ds16"
$PY - "$W/ds16/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["block_size"] = 16
for m in c["speculators_config"]["proposal_methods"]:
    m["speculative_tokens"] = 16
json.dump(c, open(p, "w"), indent=2)
EOF
train calib16 "$W/calib16.log" --speculator-type dspark --from-pretrained "$W/ds16" --optimizer adamw --lr 1e-12 --train-data-ratio 0.5
echo -n "block-7 calibration for comparison: "; metrics "$S/calib.log"
fi

if run_stage B; then
echo "=== B. fine-tune DeepSeek-as-16, 1 epoch, lr 3e-5"
train ft16 "$W/ft16.log" --speculator-type dspark --from-pretrained "$W/ds16" --lr 3e-5
fi

if run_stage C; then
echo "=== C. block 16 from scratch, 1 epoch, lr 3e-4"
train scratch16 "$W/scratch16.log" --speculator-type dspark --num-layers 5 --full-attention-indices 0 1 2 3 4 --lr 3e-4
echo "block-7 from-scratch smoke (smoke.sh) for step-time comparison: $(grep -o 'train: [0-9]* s' "$S"/*.txt 2>/dev/null || true)"
fi

if run_stage D; then
echo "=== D. GGUF + llama.cpp (block 16)"
for n in ft16 scratch16; do
  CK=$(dirname "$(find "$W/$n" -name model.safetensors -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)")
  uv run --with sentencepiece --with protobuf python $L/convert_hf_to_gguf.py "$CK" --target-model-dir "$Q" \
     --outtype bf16 --outfile "$W/$n.gguf" > "$W/convert_$n.log" 2>&1
  uv run python scripts/block4b/gguf_diff.py "$W/$n.gguf" ${MODELS:-$HOME/Models/guesser}/qwen3-4b-dspark-bf16.gguf | grep -i -E "block|diff|only"
  for pm in 0 0.5; do
    uv run python scripts/phase0/run_bench.py --name smoke16_${n}_p$pm --model ${MODELS:-$HOME/Models/guesser}/qwen3-4b-f16.gguf --ngl 99 \
       --limit 1 --baseline gpu_base --server-args "-fa on -md $W/$n.gguf -ngld 99 --spec-type draft-dspark --spec-draft-n-max 16 --spec-draft-p-min $pm" \
       2>&1 | grep -v Loading | tail -1
    mv runs/phase0/smoke16_${n}_p$pm.* "$W/"
  done
  grep -m2 -E "block_size|clamping" "$W/smoke16_${n}_p0.server.log" || true
done
fi
echo "=== SMOKE16 DONE"
