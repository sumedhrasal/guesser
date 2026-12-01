"""compare_live.py - early read on block 16 vs block 7 while block 16 trains.

Speculators logs every training step (train/eal, train/position_K_acc, ...). During pass 1 each batch is data the model
has not trained on yet, so these per-step numbers work as a held-out score (block 7: last 3k steps of pass 1 read eal
2.77, validation 2.86). From pass 2 on both runs see repeated data and read high (block 7: 4.15 vs validation 3.43), so
compare the two runs at the same step, not the absolute numbers.
Both runs see the same drafted positions per step (512 x 7 = 224 x 16 anchors x block), so the same global step = the
same amount of training. Averages over windows of steps.

  uv run python scripts/block4b/compare_live.py                   # default logs, windows of 1000 steps
  uv run python scripts/block4b/compare_live.py --window 500

Columns: eal (tokens per round, block-wide), p0..p6 = accuracy at block positions 1-7 (both runs), p7+ = block 16's
positions 8-16 (mean). acc7 = mean of p0..p6, comparable across both blocks.
"""
import argparse
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2]
REC = re.compile(r"global_step=(\d+)")
KV = re.compile(r"train/(eal|position_\d+_acc)=([0-9.eE+-]+)")


def load(path: Path) -> dict[int, dict[str, float]]:
    text = path.read_text(errors="replace")
    out, last = {}, 0
    for m in REC.finditer(text):
        chunk = text[last:m.start()]
        last = m.end()
        vals = {k: float(v) for k, v in KV.findall(chunk)}
        if "eal" in vals:
            out[int(m.group(1))] = vals
    return out


def window_means(d: dict[int, dict[str, float]], lo: int, hi: int) -> dict[str, float] | None:
    rows = [v for s, v in d.items() if lo <= s < hi]
    if not rows:
        return None
    keys = set().union(*rows)
    return {k: sum(r[k] for r in rows if k in r) / sum(1 for r in rows if k in r) for k in keys}


def fmt(m: dict[str, float] | None, block: int) -> str:
    if m is None:
        return "-"
    p = [m.get(f"position_{i}_acc", float("nan")) for i in range(block)]
    s = f"eal {m['eal']:.2f}  acc7 {sum(p[:7]) / 7:.3f}  " + " ".join(f"{x:.2f}" for x in p[:7])
    if block > 7:
        s += f"  p7+ {sum(p[7:]) / len(p[7:]):.2f}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b7", default=str(R / "runs/block4b/full/train.log"))
    ap.add_argument("--b16", default=str(R / "runs/block4b/b16/train.log"))
    ap.add_argument("--window", type=int, default=1000)
    a = ap.parse_args()
    b7, b16 = load(Path(a.b7)), load(Path(a.b16)) if Path(a.b16).exists() else {}
    top = max(b16) if b16 else max(b7)
    print(f"block 16 at step {max(b16) if b16 else 0}; block 7 log has {max(b7)} steps (pass = ~15k steps)")
    print(f"{'steps':>13}  block 7{'':55}block 16")
    for lo in range(0, top + 1, a.window):
        hi = lo + a.window
        if b16 and hi > max(b16) + 1:  # block 16's last window is partial: compare block 7 over the same steps
            hi = max(b16) + 1
        m7, m16 = window_means(b7, lo, hi), window_means(b16, lo, hi)
        print(f"{lo:>6}-{hi:<6}  {fmt(m7, 7):60}  {fmt(m16, 16)}")
    if b16:
        lo = max(0, max(b16) - a.window)
        m7, m16 = window_means(b7, lo, max(b16) + 1), window_means(b16, lo, max(b16) + 1)
        if m7 and m16:
            a7 = sum(m7[f"position_{i}_acc"] for i in range(7)) / 7
            a16 = sum(m16[f"position_{i}_acc"] for i in range(7)) / 7
            print(f"\nlatest window: eal {m16['eal']:.2f} (16) vs {m7['eal']:.2f} (7) = {m16['eal'] / m7['eal'] - 1:+.0%};"
                  f" first-7 accuracy {a16:.3f} vs {a7:.3f}")


if __name__ == "__main__":
    main()
