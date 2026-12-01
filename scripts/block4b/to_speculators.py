#!/usr/bin/env python3
"""
to_speculators.py - our generated data (runs/block4b/data.jsonl: prompt_ids + the target's own
greedy answer_ids) -> Speculators' pretokenized format: one JSON row {"input_ids": prompt + answer,
"loss_mask": 0 on the prompt, 1 on the answer}. `speculators prepare-data` passes such rows straight through.

Usage: uv run python scripts/block4b/to_speculators.py [--limit N] [--out runs/block4b/spec_data.jsonl]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "runs/block4b/data.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "runs/block4b/spec_data.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="first N rows per domain (smoke)")
    args = ap.parse_args()
    seen = {"chat": 0, "code": 0}
    n_ans = 0
    with open(args.data) as f, open(args.out, "w") as g:
        for line in f:
            r = json.loads(line)
            if args.limit and seen[r["domain"]] >= args.limit:
                continue
            seen[r["domain"]] += 1
            p, a = r["prompt_ids"], r["answer_ids"]
            n_ans += len(a)
            g.write(json.dumps({"input_ids": p + a, "loss_mask": [0] * len(p) + [1] * len(a)}) + "\n")
    print(f"wrote {sum(seen.values())} rows ({seen}), {n_ans} answer tokens -> {args.out}")


if __name__ == "__main__":
    main()
