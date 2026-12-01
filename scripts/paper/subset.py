#!/usr/bin/env python3
"""
subset.py - data-size curve: build a training subset of the full training data without copying it.

The full run (runs/block4b/full) trained on rows 0..17999 of prep/ and validated on rows 18000..19999 (Speculators'
train_data_ratio 0.9 takes the tail). A subset keeps the SAME 2000 validation rows, so held-out scores compare across
sizes, and takes FRAC of the training rows, per domain (chat / code keep their share), seed 0.
Output dir: prep/ (Arrow, train rows then the val rows) and hs/ (symlinks hs_j -> full/hs/hs_<original index>, since
Speculators reads hs_<row index>). Prints the --train-data-ratio to pass to training.

    uv run python scripts/paper/subset.py --frac 0.25 --out runs/paper/d25
"""
import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "runs/block4b/full"
N_TRAIN = 18000          # int(20000 * 0.9): the full run's train/val boundary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    doms = [json.loads(line)["domain"] for line in open(ROOT / "runs/block4b/data.jsonl")]
    prep = load_from_disk(str(FULL / "prep"))
    assert len(doms) == len(prep) == 20000, (len(doms), len(prep))

    rng = random.Random(a.seed)
    train = []
    for d in ("chat", "code"):
        idx = [i for i in range(N_TRAIN) if doms[i] == d]
        train += rng.sample(idx, round(len(idx) * a.frac))
    train.sort()                       # keep the original interleaving of chat and code
    val = list(range(N_TRAIN, len(prep)))
    keep = train + val

    out.mkdir(parents=True, exist_ok=True)
    prep.select(keep).save_to_disk(str(out / "prep"))
    hs = out / "hs"
    hs.mkdir(exist_ok=True)
    for j, i in enumerate(keep):
        src = FULL / "hs" / f"hs_{i}.safetensors"
        assert src.exists(), src
        dst = hs / f"hs_{j}.safetensors"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src, dst)
    ratio = len(train) / len(keep)
    lm = prep.with_format(None).select(train)["loss_mask"]
    n_ans = int(sum(sum(m) for m in lm))
    meta = {"frac": a.frac, "train_rows": len(train), "val_rows": len(val), "train_data_ratio": ratio,
            "train_answer_tokens": n_ans, "chat": sum(doms[i] == "chat" for i in train),
            "code": sum(doms[i] == "code" for i in train), "seed": a.seed}
    (out / "subset.json").write_text(json.dumps(meta, indent=1))
    # the boundary Speculators computes must land exactly on the first val row
    assert int(len(keep) * ratio) == len(train), "train/val boundary mismatch"
    print(json.dumps(meta))
    print(f"TRAIN_DATA_RATIO={ratio!r}")


if __name__ == "__main__":
    main()
