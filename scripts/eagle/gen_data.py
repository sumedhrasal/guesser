#!/usr/bin/env python3
"""
gen_data.py - training data for the draft head: the target model's OWN greedy answers (--model, default Qwen3-0.6B) (thinking off) to public prompts.
  chat: HuggingFaceH4/ultrachat_200k (train_gen shard 0, first user turn)
  code: ise-uiuc/Magicoder-Evol-Instruct-110K (instruction)
Prompts identical to the held-out eval prompts (data/prompts.json) are dropped. Appends to --out as JSONL and resumes
(skips keys already written), so it can be stopped and restarted.

Usage:
    uv run python scripts/eagle/gen_data.py                       # GPU default: 10k chat + 10k code, 512 new tokens
    uv run python scripts/eagle/gen_data.py --n-chat 6 --n-code 6 --max-new 40 --device cpu --dtype float32 --out X
"""
import argparse
import gc
import glob
import json
import os
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
HF = os.path.expanduser("~/.cache/huggingface/hub")
DT = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_prompts(n_chat, n_code, seed):
    eval_prompts = json.loads((ROOT / "data" / "prompts.json").read_text())
    held_out = {p for d in ("chat", "code") for p in eval_prompts[d]}
    chat_f = glob.glob(f"{HF}/datasets--HuggingFaceH4--ultrachat_200k/snapshots/*/data/train_gen-00000-of-00003-*.parquet")[0]
    code_f = glob.glob(f"{HF}/datasets--ise-uiuc--Magicoder-Evol-Instruct-110K/snapshots/*/data-evol_instruct-decontaminated.jsonl")[0]
    chat = pq.read_table(chat_f, columns=["prompt"]).column("prompt").to_pylist()
    code = [json.loads(line)["instruction"] for line in open(code_f)]
    rng = random.Random(seed)
    out = []
    for dom, pool, n in (("chat", chat, n_chat), ("code", code, n_code)):
        order = list(range(len(pool)))
        rng.shuffle(order)
        picked = [(f"{dom}:{i}", dom, pool[i]) for i in order if pool[i] and pool[i].strip() not in held_out]
        out += picked[: n * 2]                                    # spare, some get dropped for length
    return out


def generate_split_on_oom(run, chunk):
    """run(chunk) -> one output row per item. On CUDA out-of-memory, retry the two halves separately (recursively).
    Each prompt is decoded the same way in any batch (left padding + attention mask), up to bf16 rounding."""
    try:
        return run(chunk)
    except torch.OutOfMemoryError:
        if len(chunk) == 1:
            raise
    # Retry OUTSIDE the except block: while it is being handled, the exception's traceback keeps the failed attempt's
    # tensors (KV cache, activations) alive, so retrying inside it OOMs again at every size (seen on Qwen3-4B).
    gc.collect()
    torch.cuda.empty_cache()
    half = len(chunk) // 2
    print(f"  out of memory at batch {len(chunk)}, retrying as {half} + {len(chunk) - half}", flush=True)
    return generate_split_on_oom(run, chunk[:half]) + generate_split_on_oom(run, chunk[half:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B", help="Qwen/<model> in the Hugging Face cache")
    ap.add_argument("--n-chat", type=int, default=10000)
    ap.add_argument("--n-code", type=int, default=10000)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--max-prompt", type=int, default=384, help="drop prompts longer than this many tokens")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs" / "eagle" / "data.jsonl"))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    snap = glob.glob(f"{HF}/models--Qwen--{args.model}/snapshots/*/")[0]
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=DT[args.dtype], local_files_only=True).to(args.device).eval()
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in open(out)}
    want = {"chat": args.n_chat, "code": args.n_code}
    have = {d: sum(1 for k in done if k.startswith(d + ":")) for d in want}

    todo = []
    for key, dom, p in load_prompts(args.n_chat, args.n_code, args.seed):
        if key in done:
            continue
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text).input_ids
        if len(ids) <= args.max_prompt:
            todo.append((key, dom, ids))
    queue = []
    for dom in want:                                              # take only what is still missing per domain
        queue += [t for t in todo if t[1] == dom][: max(0, want[dom] - have[dom])]
    queue.sort(key=lambda t: -len(t[2]))      # similar lengths per batch; LONGEST first so memory trouble shows early
    print(f"to generate: {len(queue)} (already have {have})", flush=True)

    t0, n_tok = time.time(), 0
    with open(out, "a") as f, torch.no_grad():
        for b in range(0, len(queue), args.batch):
            chunk = queue[b: b + args.batch]
            def run(sub):
                enc = tok.pad({"input_ids": [c[2] for c in sub]}, return_tensors="pt").to(args.device)
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
                return gen[:, enc.input_ids.shape[1]:].tolist()
            rows = generate_split_on_oom(run, chunk)
            for (key, dom, ids), row in zip(chunk, rows):
                ans = []
                for t in row:
                    ans.append(t)
                    if t in stop:
                        break
                n_tok += len(ans)
                f.write(json.dumps({"key": key, "domain": dom, "prompt_ids": ids, "answer_ids": ans}) + "\n")
            f.flush()
            el = time.time() - t0
            left = len(queue) - b - len(chunk)
            print(f"{b + len(chunk)}/{len(queue)}  {n_tok / el:.0f} answer tok/s  "
                  f"ETA {el / (b + len(chunk)) * left / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
