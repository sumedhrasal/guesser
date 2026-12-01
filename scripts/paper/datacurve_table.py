#!/usr/bin/env python3
"""datacurve_table.py - data-size curve (25 / 50 / 100% of training rows): held-out eal after the last
pass, held-out eal of the timed checkpoint (checkpoint_best = lowest held-out loss) and llama.cpp GPU speedup
(p_min 0). Writes runs/paper/datacurve.json.
    uv run python scripts/paper/datacurve_table.py"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
pts = [(25, ROOT / "runs/paper/d25", None), (50, ROOT / "runs/paper/d50", None),
       (100, ROOT / "runs/block4b/full", ROOT / "runs/block4b/pbar/ours7_p0.json")]
out = []
print(f"{'data':>5} {'answer tok':>11} {'val eal':>8} {'timed eal':>10} {'chat':>7} {'code':>7}")
for f, w, timing in pts:
    timing = timing or w / "gpu_ours_block7_p0.json"
    log = (w / "train.log").read_text() if (w / "train.log").exists() else ""
    eal = re.findall(r"val/eal_epoch=([0-9.]+)", log)
    meta = json.loads((w / "subset.json").read_text()) if (w / "subset.json").exists() else {}
    vm = w / "ckpt/checkpoint_best/val_metrics.json"
    timed = json.loads(vm.read_text())["eal_epoch"] if vm.exists() else None
    s = json.loads(timing.read_text())["summary"] if timing.exists() else {}
    sp = {d: s.get(d, {}).get("speedup_vs_baseline") for d in ("chat", "code")}
    row = {"frac": f, "train_answer_tokens": meta.get("train_answer_tokens"), "val_eal": float(eal[-1]) if eal else None,
           "val_eal_per_pass": [float(x) for x in eal],
           "timed_ckpt": vm.resolve().parent.name if vm.exists() else None, "timed_ckpt_val_eal": timed, "speedup": sp}
    out.append(row)
    fm = lambda v, p="": f"{v:.2f}{p}" if v else "-"  # noqa: E731
    print(f"{f:>4}% {row['train_answer_tokens'] or '-':>11} {fm(row['val_eal']):>8} {fm(timed):>10} {fm(sp['chat'], 'x'):>7} {fm(sp['code'], 'x'):>7}")
(ROOT / "runs/paper").mkdir(parents=True, exist_ok=True)
(ROOT / "runs/paper/datacurve.json").write_text(json.dumps(out, indent=1))
