#!/usr/bin/env python3
"""
deepseek_to_speculators.py - put DeepSeek's released DSpark weights
(deepseek-ai/dspark_qwen3_4b_block7) into a Speculators checkpoint, so Speculators' validation can score them on OUR
data. If Speculators reads data and target layers the way DeepSeek's guesser expects, its greedy acceptance length
("eal") should land near what llama.cpp measured for DeepSeek (~3.7 tokens/round chat, ~5.8 code).

Tensor names are identical (checked 2026-11-23); Speculators borrows the target's embeddings and lm_head, so those
two are dropped. The config comes from a Speculators --dry-run with the same settings (block 7, 5 full-attention
layers, aux layers 2 10 18 26 34 = DeepSeek's 1 9 17 25 33, Markov rank 256, confidence head).

Usage: python deepseek_to_speculators.py --dry-run-dir DIR --out DIR   (run with the Speculators venv python)
"""
import argparse
import glob
import json
import os
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

HF = os.path.expanduser("~/.cache/huggingface/hub")
DROP = {"embed_tokens.weight", "lm_head.weight"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = glob.glob(f"{HF}/models--deepseek-ai--dspark_qwen3_4b_block7/snapshots/*/")[0]
    ds_cfg = json.loads(Path(src, "config.json").read_text())
    cfg = json.loads(Path(args.dry_run_dir, "config.json").read_text())
    # the settings that must agree between DeepSeek's guesser and the Speculators config
    assert [i + 1 for i in ds_cfg["target_layer_ids"]] == cfg["aux_hidden_state_layer_ids"], "layer ids"
    for k in ("block_size", "markov_rank", "mask_token_id", "markov_head_type"):
        assert ds_cfg[k] == cfg[k], k
    assert ds_cfg["num_hidden_layers"] == cfg["transformer_layer_config"]["num_hidden_layers"]

    ours = safe_open(str(Path(args.dry_run_dir, "model.safetensors")), "pt")
    theirs = safe_open(str(Path(src, "model.safetensors")), "pt")
    want = set(ours.keys())
    have = set(theirs.keys()) - DROP
    assert want == have, f"tensor names differ: only ours {want - have}, only theirs {have - want}"
    tensors = {}
    for k in sorted(want):
        t = theirs.get_tensor(k)
        assert tuple(t.shape) == tuple(ours.get_slice(k).get_shape()), k
        tensors[k] = t.contiguous()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "config.py"):
        if Path(args.dry_run_dir, f).exists():
            shutil.copy(Path(args.dry_run_dir, f), out / f)
    print(f"wrote {len(tensors)} DeepSeek tensors with the Speculators config -> {out}")


if __name__ == "__main__":
    main()
