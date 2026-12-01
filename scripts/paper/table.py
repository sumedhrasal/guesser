#!/usr/bin/env python3
"""
table.py - one table of every timing the paper uses (speedup vs no speculation, chat / code).
Reads the result JSONs left by scripts/phase0/run_all.sh, scripts/block4b/pbar.sh, scripts/paper/timings.sh and scripts/vllm/vbench.sh;
missing files print as "-". Writes runs/paper/table<suffix>.json too (the paper's numbers come from it).

    uv run python scripts/paper/table.py              # full runs
    uv run python scripts/paper/table.py --suffix _smoke
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "runs"


def rows(sfx: str):
    # (engine/device, guesser, path). The smoke suffix applies only to the runs timings.sh makes.
    return [
        ("llama.cpp GPU", "DSpark (DeepSeek)", R / "block4b/pbar/dspark_p0.json"),
        ("llama.cpp GPU", "ours block 7", R / "block4b/pbar/ours7_p0.json"),
        ("llama.cpp CPU", "DSpark (DeepSeek)", R / f"paper/paper_cpu_dspark{sfx}.json"),
        ("llama.cpp CPU", "ours block 7", R / f"paper/paper_cpu_ours7{sfx}.json"),
        ("vLLM GPU", "DSpark (DeepSeek)", R / f"vllm/vllm_ds7{sfx}.json"),
        ("vLLM GPU", "ours block 7", R / f"vllm/vllm_ours7{sfx}.json"),
        ("vLLM GPU Triton", "DSpark (DeepSeek)", R / f"vllm/vllm_tr_ds7{sfx}.json"),
        ("vLLM GPU Triton", "ours block 7", R / f"vllm/vllm_tr_ours7{sfx}.json"),
        ("vLLM Triton adaptive", "DSpark (DeepSeek)", R / f"vllm/vllm_tr_ds7_adapt{sfx}.json"),
        ("vLLM Triton adaptive", "ours block 7", R / f"vllm/vllm_tr_ours7_adapt{sfx}.json"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    out = []
    print(f"{'engine':<22}{'guesser':<20}{'chat':>8}{'code':>8}   ours/DSpark")
    prev = {}
    for eng, g, p in rows(a.suffix):
        s = json.loads(p.read_text())["summary"] if p.exists() else {}
        sp = {d: s.get(d, {}).get("speedup_vs_baseline") for d in ("chat", "code")}
        tpr = {d: s.get(d, {}).get("tokens_per_round") for d in ("chat", "code")}
        rel = ""
        if g.startswith("ours") and eng in prev and all(sp.values()) and all(prev[eng].values()):
            rel = "  ".join(f"{sp[d] / prev[eng][d]:.0%}" for d in ("chat", "code"))
        if g.startswith("DSpark"):
            prev[eng] = sp
        fmt = lambda v: f"{v:.2f}x" if v else "-"  # noqa: E731
        print(f"{eng:<22}{g:<20}{fmt(sp['chat']):>8}{fmt(sp['code']):>8}   {rel}")
        out.append({"engine": eng, "guesser": g, "file": str(p.relative_to(ROOT)), "speedup": sp,
                    "tokens_per_round": tpr, "found": p.exists()})
    (R / "paper").mkdir(parents=True, exist_ok=True)
    (R / "paper" / f"table{a.suffix}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
