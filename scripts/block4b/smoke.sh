#!/usr/bin/env bash
# smoke.sh - GPU smoke test of the whole block-guesser pipeline on 128 of our 4B answers
# (64 chat + 64 code), ~15-25 min. Run from the repo root with the GPU free:  bash scripts/block4b/smoke.sh
#   A. our data -> Speculators format -> prepare-data
#   B. vLLM serves Qwen3-4B and saves its layers 2 10 18 26 34 (+ final 36) per token to disk; then vLLM is stopped
#   C. CALIBRATION: DeepSeek's released weights scored by Speculators on our data (1 epoch at lr ~0).
#      PASS if greedy acceptance length "eal" is ~3.5-6 (llama.cpp measured ~3.7 chat / ~5.8 code for DeepSeek).
#   D. our guesser from scratch, 1 epoch: checks training runs, logs step time and peak GPU memory
#   E. convert D's checkpoint to GGUF, check settings equal DeepSeek's GGUF, run it in llama-server (1 chat + 1 code)
# Everything lands in runs/block4b/smoke/ (logs: *.log). Start at a later stage with FROM=C (or D, E): keeps A/B output.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
SP=$R/third_party/speculators; PY=$SP/.venv/bin/python; SPEC=$SP/.venv/bin/speculators
L=${LLAMA_CPP:-$R/third_party/llama.cpp}
Q=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/)
W=$R/runs/block4b/smoke; FROM=${FROM:-A}
[ "$FROM" = A ] && rm -rf "$W"; mkdir -p "$W"
run_stage() { [[ "$1" > "$FROM" || "$1" == "$FROM" ]]; }
export HF_HUB_OFFLINE=1
LAYERS="2 10 18 26 34"            # Speculators/vLLM numbering = DeepSeek's 1 9 17 25 33 plus one
DSPARK=(--speculator-type dspark --num-layers 5 --full-attention-indices 0 1 2 3 4 --block-size 7 --max-anchors 512
        --target-layer-ids $LAYERS --markov-rank 256 --markov-head-type vanilla --enable-confidence-head
        --confidence-head-with-markov --loss-fn '{"ce": 0.1, "tv": 0.9}' --total-seq-len 1024)
gpu_peak() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$1" & echo $!; }

if run_stage A; then
echo "=== A. data"
uv run python scripts/block4b/to_speculators.py --limit 64 --out "$W/spec_data.jsonl"
(cd "$SP" && $SPEC prepare-data --model Qwen/Qwen3-4B --data "$W/spec_data.jsonl" --output "$W/prep" \
   --seq-length 1024 --overwrite > "$W/prepare.log" 2>&1)

fi
if run_stage B; then
echo "=== B. hidden states via vLLM"
(cd "$SP" && $PY scripts/launch_vllm.py train Qwen/Qwen3-4B --target-layer-ids $LAYERS --hidden-states-path "$W/hs_vllm" \
   -- --port 8000 --max-model-len 1024 --gpu-memory-utilization 0.85 > "$W/vllm.log" 2>&1) &
VLLM=$!
trap 'pkill -P $VLLM 2>/dev/null; kill $VLLM 2>/dev/null; pkill -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true' EXIT
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null 2>&1 && break; sleep 2; done
curl -sf localhost:8000/health >/dev/null || { echo "vLLM did not start, see $W/vllm.log"; exit 1; }
t0=$(date +%s)
(cd "$SP" && $SPEC generate-offline-data --preprocessed-data "$W/prep" --endpoint http://localhost:8000/v1 \
   --output "$W/hs" --concurrency 16 --validate-outputs > "$W/hs.log" 2>&1)
echo "hidden states: $(ls "$W/hs" | wc -l) files, $(du -sh "$W/hs" | cut -f1), $(( $(date +%s) - t0 )) s"
pkill -f "vllm.entrypoints.cli.main serve" || true; wait $VLLM 2>/dev/null || true; sleep 5

fi
if run_stage C; then
echo "=== C. calibration: DeepSeek weights scored by Speculators"
(cd "$SP" && $SPEC train --dry-run --verifier-name-or-path Qwen/Qwen3-4B --data-path "$W/prep" --save-path "$W/dry" \
   "${DSPARK[@]}" > "$W/dry.log" 2>&1)
$PY scripts/block4b/deepseek_to_speculators.py --dry-run-dir "$W/dry" --out "$W/ds_spec"
rm -rf "$W/calib"
(cd "$SP" && $SPEC train --speculator-type dspark --from-pretrained "$W/ds_spec" --verifier-name-or-path Qwen/Qwen3-4B --data-path "$W/prep" \
   --hidden-states-path "$W/hs" --on-missing raise --save-path "$W/calib" --epochs 1 --optimizer adamw --lr 1e-12 \
   --train-data-ratio 0.5 --block-size 7 --max-anchors 512 --target-layer-ids $LAYERS --total-seq-len 1024 \
   --markov-rank 256 --markov-head-type vanilla --enable-confidence-head --confidence-head-with-markov \
   --loss-fn '{"ce": 0.1, "tv": 0.9}' > "$W/calib.log" 2>&1)
grep -o -E "val/(eal|accept_len)_epoch=[0-9.]+" "$W/calib.log" | tail -2
fi

if run_stage D; then
echo "=== D. our guesser, 1 epoch from scratch"
rm -rf "$W/ours"
P=$(gpu_peak "$W/gpu_mem_train.txt"); t0=$(date +%s)
(cd "$SP" && $SPEC train --verifier-name-or-path Qwen/Qwen3-4B --data-path "$W/prep" --hidden-states-path "$W/hs" \
   --on-missing raise --save-path "$W/ours" --epochs 1 --lr 3e-4 "${DSPARK[@]}" > "$W/train.log" 2>&1)
kill $P; echo "train: $(( $(date +%s) - t0 )) s for $(wc -l < "$W/spec_data.jsonl") rows, peak GPU $(sort -n "$W/gpu_mem_train.txt" | tail -1) MiB"
grep -o -E "val/(eal|accept_len)_epoch=[0-9.]+" "$W/train.log" | tail -2
fi

if run_stage E; then
echo "=== E. GGUF + llama.cpp"
CK=$(dirname "$(find "$W/ours" -name model.safetensors -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)")
uv run --with sentencepiece --with protobuf python $L/convert_hf_to_gguf.py "$CK" --target-model-dir "$Q" \
   --outtype bf16 --outfile "$W/ours.gguf" > "$W/convert.log" 2>&1
uv run python scripts/block4b/gguf_diff.py "$W/ours.gguf" ${MODELS:-$HOME/Models/guesser}/qwen3-4b-dspark-bf16.gguf
uv run python scripts/phase0/run_bench.py --name smoke_block4b --model ${MODELS:-$HOME/Models/guesser}/qwen3-4b-f16.gguf --ngl 99 \
   --limit 1 --baseline gpu_base --server-args "-fa on -md $W/ours.gguf -ngld 99 --spec-type draft-dspark --spec-draft-n-max 7" \
   2>&1 | grep -v Loading | tail -1
mv runs/phase0/smoke_block4b.* "$W/"
fi
echo "=== SMOKE DONE (C: eal should be ~3.5-6; D/E: ran without error; untrained guesser -> low acceptance is expected)"
