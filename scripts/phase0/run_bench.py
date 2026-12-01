#!/usr/bin/env python3
"""
run_bench.py - REAL speculative decoding timing in llama.cpp (llama-server).

Starts llama-server with one configuration, sends the 60 held-out prompts (data/prompts.json, chat template, thinking
off, exact token ids), greedy, --n-predict new tokens each, one request at a time, and records per prompt: generated
token ids, generation time, draft tokens proposed / accepted (if the server reports them).
Writes runs/phase0/<name>.json. A summary compares against runs/phase0/<baseline>.json if present:
  speed = total generated tokens / total generation time; identical = generated ids equal the baseline's.

Usage:
    uv run python scripts/phase0/run_bench.py --name gpu_f16_base --model M.gguf --ngl 99
    uv run python scripts/phase0/run_bench.py --name gpu_f16_eagle3 --model M.gguf --ngl 99 \
        --server-args "-md D.gguf --spec-type draft-eagle3" --baseline gpu_f16_base
"""
import argparse
import glob
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / ".build-llamacpp" / "bin" / "llama-server"
HF = os.path.expanduser("~/.cache/huggingface/hub")
OUT = ROOT / "runs" / "phase0"


def post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server not ready")


def prompt_ids(model_name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(glob.glob(f"{HF}/models--Qwen--{model_name}/snapshots/*/")[0],
                                        local_files_only=True)
    P = json.loads((ROOT / "data" / "prompts.json").read_text())
    out = []
    for dom in ("chat", "code"):
        for i, p in enumerate(P[dom]):
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            out.append({"domain": dom, "i": i, "ids": tok(text).input_ids})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--hf-model", default="Qwen3-4B", help="tokenizer for the chat template")
    ap.add_argument("--ngl", default="0")
    ap.add_argument("--threads", default="16")
    ap.add_argument("--server-args", default="")
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per domain (smoke)")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--port", type=int, default=8193)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    prompts = prompt_ids(args.hf_model)
    if args.limit:
        prompts = [p for p in prompts if p["i"] < args.limit]
    cmd = [str(SERVER), "-m", args.model, "-ngl", args.ngl, "-t", args.threads, "-c", "4096", "-np", "1",
           "--port", str(args.port), "--no-webui", *shlex.split(args.server_args)]
    env = dict(os.environ)
    if args.ngl == "0":
        env["CUDA_VISIBLE_DEVICES"] = ""          # CPU-only: no hidden offload of big batches to the GPU
    log = open(OUT / f"{args.name}.server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(args.port, proc)
        body = {"n_predict": args.n_predict, "temperature": 0.0, "top_k": 1, "seed": 0, "cache_prompt": False,
                "return_tokens": True, "stream": False}
        post(args.port, "/completion", {**body, "prompt": prompts[0]["ids"], "n_predict": 16})   # warm-up
        rows = []
        for p in prompts:
            r = post(args.port, "/completion", {**body, "prompt": p["ids"]})
            t = r.get("timings", {})
            rows.append({"domain": p["domain"], "i": p["i"], "tokens": r.get("tokens", []),
                         "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
                         "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                         "stop_type": r.get("stop_type")})
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    res = {"name": args.name, "cmd": cmd, "n_predict": args.n_predict, "rows": rows}
    summ = {}
    base = None
    if args.baseline and (OUT / f"{args.baseline}.json").exists():
        base = {(r["domain"], r["i"]): r for r in json.loads((OUT / f"{args.baseline}.json").read_text())["rows"]}
    for dom in ("chat", "code"):
        R = [r for r in rows if r["domain"] == dom]
        n, ms = sum(r["predicted_n"] for r in R), sum(r["predicted_ms"] for r in R)
        d = {"tok_per_s": round(n / ms * 1000, 2), "tokens": n}
        dn = sum(r["draft_n"] or 0 for r in R)
        if dn:
            d["draft_n"] = dn
            d["accepted"] = sum(r["draft_n_accepted"] or 0 for r in R)
            d["acceptance"] = round(d["accepted"] / dn, 3)
        if base:
            B = [base[(r["domain"], r["i"])] for r in R if (r["domain"], r["i"]) in base]
            bn, bms = sum(b["predicted_n"] for b in B), sum(b["predicted_ms"] for b in B)
            d["speedup_vs_baseline"] = round((n / ms) / (bn / bms), 3)
            d["identical_outputs"] = sum(r["tokens"] == base[(r["domain"], r["i"])]["tokens"] for r in R)
            d["of"] = len(R)
            # where differing outputs first diverge (batched verification can flip near-ties: float rounding)
            firsts = []
            for r in R:
                x, y = base[(r["domain"], r["i"])]["tokens"], r["tokens"]
                if x != y:
                    firsts.append(next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))))
            d["first_difference_at"] = sorted(firsts)
        summ[dom] = d
    res["summary"] = summ
    (OUT / f"{args.name}.json").write_text(json.dumps(res))
    print(args.name, json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
