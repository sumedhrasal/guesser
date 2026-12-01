#!/usr/bin/env bash
# resume_test.sh - does a mid-pass stop + resume continue training exactly where it left off? (~25 min, GPU free)
# Block 7, full data (runs/block4b/full prep + hs), all runs capped at --max-steps $STEPS so the schedule is identical:
#   ref : uninterrupted, steps 0..STEPS
#   A   : same command, interrupted with SIGINT (= Ctrl-C) at step ~STOP -> Speculators saves ckpt/interrupted
#         (model, optimizer, schedule) but not the step position
#   fix : rename interrupted -> 0 and write ckpt/0/training_state.json {epoch 0, local_step, global_step} by hand
#   B   : same command again -> should resume at that step, skipping the batches already done (same data order)
# PASS if B's first logged step is ~STOP, and B's lr and loss match ref's on the same steps.
#   bash scripts/block4b/resume_test.sh 2>&1 | tee runs/block4b/resume_test.out
set -Eeuo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
SP=$R/third_party/speculators; SPEC=$SP/.venv/bin/speculators; PY=$SP/.venv/bin/python
F=$R/runs/block4b/full; T=$R/runs/block4b/resume_test; STEPS=${STEPS:-400}; STOP=${STOP:-200}
trap 'echo "FAILED (line $LINENO) $(date): see logs in $T"' ERR
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -rf "$T"; mkdir -p "$T"
train() { # save dir, log
  (cd "$SP" && $SPEC train --verifier-name-or-path Qwen/Qwen3-4B --data-path "$F/prep" --hidden-states-path "$F/hs" \
     --on-missing raise --save-path "$1" --epochs 1 --max-steps "$STEPS" --lr 3e-4 --speculator-type dspark --num-layers 5 \
     --full-attention-indices 0 1 2 3 4 --block-size 7 --max-anchors 512 --target-layer-ids 2 10 18 26 34 --markov-rank 256 \
     --markov-head-type vanilla --enable-confidence-head --confidence-head-with-markov --loss-fn '{"ce": 0.1, "tv": 0.9}' \
     --total-seq-len 1024 >> "$2" 2>&1)
}
last_step() { grep -o -E "global_step=[0-9]+" "$1" 2>/dev/null | tail -1 | cut -d= -f2; }

echo "=== ref: uninterrupted, $STEPS steps $(date)"
train "$T/ref" "$T/ref.log"

echo "=== A: interrupt at step ~$STOP $(date)"
train "$T/run" "$T/A.log" & A=$!
until [ "$(last_step "$T/A.log" || echo 0)" -ge "$STOP" ] 2>/dev/null; do
  kill -0 $A 2>/dev/null || { echo "FAIL: run A ended before step $STOP"; exit 1; }; sleep 2
done
P=$(pgrep -f "bin/speculators train .*--save-path $T/run" | head -1); kill -INT "$P"; wait || true
S=$(last_step "$T/A.log"); echo "A stopped; last logged global_step=$S"; ls "$T/run/ckpt" 2>/dev/null || ls "$T/run"
[ -d "$T/run/interrupted" ] || { echo "FAIL: no interrupted checkpoint"; exit 1; }

echo "=== fix: interrupted -> 0, training_state at step $((S + 1))"
mv "$T/run/interrupted" "$T/run/0"
echo "{\"epoch\": 0, \"local_step\": $((S + 1)), \"global_step\": $((S + 1))}" > "$T/run/0/training_state.json"

echo "=== B: resume $(date)"
train "$T/run" "$T/B.log"
grep -i -m2 "resum" "$T/B.log" || true

echo "=== compare B vs ref on the same steps"
"$PY" - "$T/ref.log" "$T/B.log" "$S" <<'EOF'
import re, sys
def load(p):
    t = open(p, errors="replace").read(); out = {}; last = 0
    for m in re.finditer(r"global_step=(\d+)", t):
        c = t[last:m.start()]; last = m.end()
        lr = re.findall(r"lr/Muon=([0-9.eE+-]+)", c); lo = re.findall(r"train/loss=([0-9.eE+-]+)", c)
        if lr and lo: out[int(m.group(1))] = (float(lr[-1]), float(lo[-1]))
    return out
ref, b, s = load(sys.argv[1]), load(sys.argv[2]), int(sys.argv[3])
first = min(b) if b else None
common = sorted(set(ref) & set(b))
print(f"B first logged step {first} (A stopped at {s}); {len(common)} common steps")
if not common:
    sys.exit("FAIL: no overlapping steps")
lr_diff = max(abs(ref[k][0] - b[k][0]) / max(ref[k][0], 1e-12) for k in common)
lo_ref = sum(ref[k][1] for k in common) / len(common); lo_b = sum(b[k][1] for k in common) / len(common)
print(f"lr max relative diff {lr_diff:.2e}; mean loss ref {lo_ref:.4f} vs B {lo_b:.4f} ({lo_b / lo_ref - 1:+.1%})")
ok = first is not None and abs(first - s) <= 3 and lr_diff < 1e-3 and abs(lo_b / lo_ref - 1) < 0.03
print("PASS" if ok else "CHECK BY HAND")
EOF
echo "=== DONE $(date)"
