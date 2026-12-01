"""pbar_table.py - summary of runs/block4b/pbar/*.json: speedup vs the fresh baseline, chat / code."""
import json
from pathlib import Path

O = Path(__file__).resolve().parents[2] / "runs/block4b/pbar"
rows = []
for f in sorted(O.glob("*.json")):
    s = json.loads(f.read_text())["summary"]
    if f.stem == "pbar_base":
        print(f"baseline: chat {s['chat']['tok_per_s']} tok/s, code {s['code']['tok_per_s']} tok/s")
        continue
    rows.append((f.stem, s))
for name, s in rows:
    c, k = s["chat"], s["code"]
    print(f"{name:14s} chat {c.get('speedup_vs_baseline', 0):.2f}x  code {k.get('speedup_vs_baseline', 0):.2f}x   "
          f"identical {c['identical_outputs']}/{c['of']} + {k['identical_outputs']}/{k['of']}")
for who in ("dspark", "ours7"):
    best = [(n, s) for n, s in rows if n.startswith(who + "_")]
    if best:
        bc = max(best, key=lambda r: r[1]["chat"].get("speedup_vs_baseline", 0))
        bk = max(best, key=lambda r: r[1]["code"].get("speedup_vs_baseline", 0))
        print(f"best {who}: chat {bc[1]['chat']['speedup_vs_baseline']:.2f}x ({bc[0]}), "
              f"code {bk[1]['code']['speedup_vs_baseline']:.2f}x ({bk[0]})")
