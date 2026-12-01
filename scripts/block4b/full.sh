#!/usr/bin/env bash
# full.sh - train our DSpark-format guesser (block 7, same settings as DeepSeek's) on all 20,000
# Qwen3-4B answers, convert to GGUF, time it in llama.cpp on the 60 held-out prompts (GPU). Run from the repo root:
#   bash scripts/block4b/full.sh 2>&1 | tee -a runs/block4b/full.out
# Stages (resume with FROM=B / C / D; training itself resumes from its last epoch checkpoint):
#   A. data -> Speculators format (all 20k)                          ~1 min
#   B. vLLM saves target layers per token to runs/block4b/full/hs    ~40 min, ~480 GB (delete after training)
#   C. train, EPOCHS (default 3) x ~4.6 h, checkpoint every epoch     ~14 h
#      Per pass: PASSES=1 FROM=C bash scripts/block4b/full.sh  -> runs one more pass of the EPOCHS planned, then stops.
#      Keep EPOCHS the same across sessions: the learning-rate schedule is laid out over all EPOCHS passes.
#   D. best checkpoint -> GGUF -> llama.cpp timing vs gpu_base (compare: DeepSeek GPU 2.28x chat / 3.51x code)
# Settings are the ones the smoke test validated (scripts/block4b/smoke.sh), only with --total-seq-len 1024 kept.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
SP=$R/third_party/speculators; PY=$SP/.venv/bin/python; SPEC=$SP/.venv/bin/speculators
L=${LLAMA_CPP:-$R/third_party/llama.cpp}
Q=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/)
W=${W:-$R/runs/block4b/full}; mkdir -p "$W/ckpt"; W=$(cd "$W" && pwd); FROM=${FROM:-A}; EPOCHS=${EPOCHS:-3}; PASSES=${PASSES:-0}
# Block 16 at equal training: BLOCK=16 W=runs/block4b/b16 DATA=runs/block4b/full FROM=C -> same data + saved layers, only the block
# changes. Anchors default to the same drafted positions per step as block 7 at 512 (16 -> 224; 512 OOMs on 24 GB).
BLOCK=${BLOCK:-7}; ANCHORS=${ANCHORS:-$(( 512 * 7 / BLOCK ))}; DATA=${DATA:-$W}; DATA=$(cd "$DATA" && pwd)
PMINS=${PMINS:-"0 0.3 0.5 0.7"}
# EXTRA: more train flags, e.g. EXTRA=--gradient-checkpointing for block 16 at 512 anchors (equal training per position)
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_stage() { [[ "$1" > "$FROM" || "$1" == "$FROM" ]]; }
export HF_HUB_OFFLINE=1
LAYERS="2 10 18 26 34"            # Speculators/vLLM numbering = DeepSeek's 1 9 17 25 33 plus one
DSPARK=(--speculator-type dspark --num-layers 5 --full-attention-indices 0 1 2 3 4 --block-size "$BLOCK" --max-anchors "$ANCHORS"
        --target-layer-ids $LAYERS --markov-rank 256 --markov-head-type vanilla --enable-confidence-head
        --confidence-head-with-markov --loss-fn '{"ce": 0.1, "tv": 0.9}' --total-seq-len 1024)

if run_stage A; then
echo "=== A. data $(date)"
uv run python scripts/block4b/to_speculators.py --out "$W/spec_data.jsonl"
(cd "$SP" && $SPEC prepare-data --model Qwen/Qwen3-4B --data "$W/spec_data.jsonl" --output "$W/prep" \
   --seq-length 1024 --overwrite > "$W/prepare.log" 2>&1)
fi

if run_stage B; then
echo "=== B. hidden states via vLLM $(date)"
(cd "$SP" && $PY scripts/launch_vllm.py train Qwen/Qwen3-4B --target-layer-ids $LAYERS --hidden-states-path "$W/hs_vllm" \
   -- --port 8000 --max-model-len 1024 --gpu-memory-utilization 0.85 > "$W/vllm.log" 2>&1) &
VLLM=$!
trap 'pkill -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true' EXIT
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null 2>&1 && break; sleep 2; done
curl -sf localhost:8000/health >/dev/null || { echo "vLLM did not start, see $W/vllm.log"; exit 1; }
# resumable: generate-offline-data skips hs_N files that already exist
(cd "$SP" && $SPEC generate-offline-data --preprocessed-data "$W/prep" --endpoint http://localhost:8000/v1 \
   --output "$W/hs" --concurrency 16 --validate-outputs > "$W/hs.log" 2>&1)
echo "hidden states: $(ls "$W/hs" | wc -l) files, $(du -sh "$W/hs" | cut -f1)"
pkill -f "vllm.entrypoints.cli.main serve" || true; wait $VLLM 2>/dev/null || true; sleep 5
fi

if run_stage C; then
# --save-best deletes every epoch dir but the best one, so count passes from the highest saved epoch, not dir count
passes_done() { local e; e=$(find "$W/ckpt" -mindepth 2 -maxdepth 2 -name scheduler_state_dict.pt -printf '%h\n' 2>/dev/null | xargs -rn1 basename | sort -n | tail -1); echo $(( ${e:--1} + 1 )); }
done_passes=$(passes_done)
echo "=== C. train block $BLOCK ($ANCHORS anchors): $done_passes of $EPOCHS passes done, running ${PASSES/#0/all remaining} $(date)"
if [ "$PASSES" -gt 0 ] && [ $((done_passes + PASSES)) -lt "$EPOCHS" ]; then
  # stop once epoch (done_passes + PASSES - 1) is fully saved; the next run resumes from it with the same schedule
  last=$((done_passes + PASSES - 1))
  ( until [ -f "$W/ckpt/$last/val_metrics.json" ] && [ -f "$W/ckpt/$last/scheduler_state_dict.pt" ]; do sleep 30; done
    sleep 60; echo "pass $((last + 1)) saved, stopping training (resume: PASSES=1 FROM=C ...)"
    pkill -KILL -f "bin/speculators train .*--save-path $W/ckpt" ) &
fi
(cd "$SP" && $SPEC train --verifier-name-or-path Qwen/Qwen3-4B --data-path "$DATA/prep" --hidden-states-path "$DATA/hs" \
   --on-missing raise --save-path "$W/ckpt" --epochs "$EPOCHS" --lr 3e-4 --save-best "${DSPARK[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
   >> "$W/train.log" 2>&1) && [ "$((done_passes + PASSES))" -ge "$EPOCHS" -o "$PASSES" -eq 0 ] && touch "$W/ckpt/TRAINING_DONE" || true
grep -o -E "val/(eal|accept_len)_epoch=[0-9.]+" "$W/train.log" | tail -6
fi

# training finished all EPOCHS on its own (not stopped by the pass watcher) -> TRAINING_DONE marker
if run_stage D && [ -f "$W/ckpt/TRAINING_DONE" ] || [ "$FROM" = D ]; then
echo "=== D. GGUF + llama.cpp timing $(date)"
CK=$(readlink -f "$W/ckpt/checkpoint_best" 2>/dev/null || dirname "$(find "$W/ckpt" -name model.safetensors -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)")
echo "checkpoint: $CK"
G=$W/ours-block$BLOCK-bf16.gguf
uv run --with sentencepiece --with protobuf python $L/convert_hf_to_gguf.py "$CK" --target-model-dir "$Q" \
   --outtype bf16 --outfile "$G" > "$W/convert.log" 2>&1
uv run python scripts/block4b/gguf_diff.py "$G" ${MODELS:-$HOME/Models/guesser}/qwen3-4b-dspark-bf16.gguf
for pm in $PMINS; do
  n=gpu_ours_block${BLOCK}_p$pm
  uv run python scripts/phase0/run_bench.py --name $n --model ${MODELS:-$HOME/Models/guesser}/qwen3-4b-f16.gguf --ngl 99 --baseline gpu_base \
     --server-args "-fa on -md $G -ngld 99 --spec-type draft-dspark --spec-draft-n-max $BLOCK --spec-draft-p-min $pm" \
     2>&1 | grep -v Loading | tail -1
  mv runs/phase0/$n.* "$W/"
done
echo "=== DONE $(date). Compare: DSpark block 7 GPU 2.28x / 3.51x; our block 7 (runs/block4b/pbar) best 1.56x / 2.70x at p_min 0"
fi
