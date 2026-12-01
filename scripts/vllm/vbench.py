#!/usr/bin/env python3
"""
vbench.py - speculative decoding timing in vLLM, same frame as the llama.cpp runs
(scripts/phase0/run_bench.py): Qwen3-4B, the 60 held-out prompts (chat template, thinking off, exact token ids),
greedy, 256 new tokens, one request at a time.

Question it answers: does drafting a block of 16 cost much more per round than a block of 7 in vLLM, as it does in
llama.cpp (+30%)? Compare DeepSeek block 7 with DeepSeek's weights loaded as block 16: about the same tokens per round,
so the difference in ms per round is the engine's cost for the longer block.

Starts `vllm serve` (Speculators venv), sends the prompts, records per prompt: decode time (first to last streamed
token, so prefill is excluded like llama.cpp's predicted_ms), tokens, text; and per domain the server's
spec-decode counters (drafts, draft tokens, accepted). Writes runs/vllm/<name>.json and prints a summary line.

  python scripts/vllm/vbench.py --name vllm_base
  python scripts/vllm/vbench.py --name vllm_ds7 --draft runs/vllm/models/dspark_ds7 --k 7 --baseline vllm_base
Run it with the Speculators venv python (it has vLLM): third_party/speculators/.venv/bin/python. See vbench.sh.
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "vllm"
HF = os.path.expanduser("~/.cache/huggingface/hub")
VLLM = ROOT / "third_party" / "speculators" / ".venv" / "bin" / "vllm"
MODEL = "Qwen/Qwen3-4B"


def prompt_ids():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(glob.glob(f"{HF}/models--Qwen--Qwen3-4B/snapshots/*/")[0], local_files_only=True)
    P = json.loads((ROOT / "data" / "prompts.json").read_text())
    out = []
    for dom in ("chat", "code"):
        for i, p in enumerate(P[dom]):
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            out.append({"domain": dom, "i": i, "ids": tok(text).input_ids})
    return out


def wait_ready(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("vllm serve not ready")


SPEC_KEYS = {"drafts": "vllm:spec_decode_num_drafts_total", "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
             "accepted": "vllm:spec_decode_num_accepted_tokens_total"}


def spec_counters(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        text = r.read().decode()
    out = {}
    for k, name in SPEC_KEYS.items():
        vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.eE+-]+)$", text, re.M)]
        out[k] = sum(vals) if vals else 0.0
    return out


def generate(port, ids, max_tokens):
    """Streamed greedy completion. Returns (tokens, text, decode_s): decode_s = first to last token arrival."""
    body = {"model": MODEL, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    toks, text, t_first, t_last, n_usage = [], [], None, None, None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                n_usage = ev["usage"]["completion_tokens"]
            for ch in ev.get("choices", []):
                piece_ids = ch.get("token_ids") or []
                if ch.get("text") or piece_ids:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    text.append(ch.get("text", ""))
                    toks.extend(piece_ids)
    n = len(toks) or n_usage or 0
    dt = t_last - t_first if t_first is not None and t_last is not None else 0.0
    return toks, "".join(text), n, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--draft", default="", help="Speculators-format DSpark checkpoint dir (empty = no speculation)")
    ap.add_argument("--k", type=int, default=0, help="num_speculative_tokens (= block size)")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per domain (smoke)")
    ap.add_argument("--port", type=int, default=8301)
    ap.add_argument("--gpu-mem", default="0.80")
    ap.add_argument("--attn-backend", default="", help="vLLM --attention-backend (adaptive verification needs TRITON_ATTN on FA2 GPUs)")
    ap.add_argument("--adaptive", action="store_true", help="enable_adaptive_verification (confidence head picks how many slots to verify)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = [p for p in prompt_ids() if not a.limit or p["i"] < a.limit]

    cmd = [str(VLLM), "serve", MODEL, "--port", str(a.port), "--max-model-len", "4096", "--max-num-seqs", "1",
           "--gpu-memory-utilization", a.gpu_mem, "--seed", "0"]
    if a.attn_backend:
        cmd += ["--attention-backend", a.attn_backend]
    if a.draft:
        spec = {"method": "dspark", "model": str(Path(a.draft).resolve()), "num_speculative_tokens": a.k}
        if a.adaptive:
            spec["enable_adaptive_verification"] = True
        cmd += ["--speculative-config", json.dumps(spec)]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    log = open(OUT / f"{a.name}.server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    rows, spec_by_dom = [], {}
    try:
        wait_ready(a.port, proc)
        for p in prompts[:2]:                                   # warm-up
            generate(a.port, p["ids"], 32)
        for dom in ("chat", "code"):
            c0 = spec_counters(a.port)
            for p in [q for q in prompts if q["domain"] == dom]:
                toks, text, n, dt = generate(a.port, p["ids"], a.n_predict)
                rows.append({"domain": dom, "i": p["i"], "tokens": toks, "text": text, "n": n, "decode_s": dt})
            c1 = spec_counters(a.port)
            spec_by_dom[dom] = {k: c1[k] - c0[k] for k in c1}
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)

    base = None
    if a.baseline and (OUT / f"{a.baseline}.json").exists():
        base = {(r["domain"], r["i"]): r for r in json.loads((OUT / f"{a.baseline}.json").read_text())["rows"]}
    summ = {}
    for dom in ("chat", "code"):
        R = [r for r in rows if r["domain"] == dom]
        # decode time covers tokens 2..n (first token = prefill), so rate = (n - 1) / decode_s
        n, s = sum(r["n"] - 1 for r in R), sum(r["decode_s"] for r in R)
        d = {"tok_per_s": round(n / s, 2) if s else 0.0, "tokens": sum(r["n"] for r in R)}
        sp = spec_by_dom.get(dom, {})
        if sp.get("drafts"):
            rounds = sp["drafts"]
            d.update(drafts=int(rounds), accepted=int(sp["accepted"]), draft_tokens=int(sp["draft_tokens"]),
                     tokens_per_round=round(1 + sp["accepted"] / rounds, 3), ms_per_round=round(1000 * s / rounds, 2))
        if base:
            B = [base[(r["domain"], r["i"])] for r in R]
            bn, bs = sum(b["n"] - 1 for b in B), sum(b["decode_s"] for b in B)
            d["speedup_vs_baseline"] = round((n / s) / (bn / bs), 3)
            d["ms_per_token_base"] = round(1000 * bs / bn, 2)
            d["identical_outputs"] = sum(r["text"] == base[(r["domain"], r["i"])]["text"] for r in R)
            d["of"] = len(R)
        summ[dom] = d
    (OUT / f"{a.name}.json").write_text(json.dumps({"name": a.name, "cmd": cmd, "n_predict": a.n_predict,
                                                     "summary": summ, "rows": rows}))
    print(a.name, json.dumps(summ))


if __name__ == "__main__":
    sys.exit(main())
