#!/usr/bin/env python3
"""
sibling_bound.py - upper bound on the top-2/3 ("sibling") idea from real llama.cpp logs.

Reads a llama-server log made with `-lv 5` (run_bench.py with --server-args "... -lv 5"). Per check round it pairs the
guesser's logged top-3 candidates per position ("draft candidate k, pos i: id (p)") with the server's
"add accepted tokens: sampled=S, ids.size=N, n_draft=D" line: accepted a = N-1, S = the main model's correct token at
position a.
  - a < D, S is the guesser's #2/#3 at position a   -> "sibling hit": one sibling leaf there would accept one more token
    (plus the main model's next token from that leaf, so +1 token per round).
  - a == D and the guesser logged position D (it stopped there on p_min) and S is in its top-3 -> "extension hit".
Bound: tokens per round would go from (a+1) to (a+1)+hit, ignoring the cost of checking the extra leaves.
Also reports how hits split by the guesser's top-1 probability at that position (siblings only where p1 is low).

Cost-aware estimate (GPU, runs/costs/gpu_4b_f16.json): policy "check the #2 and #3 at every guessed position whose
top-1 p < cutoff" adds x = 2 * (such positions) leaves to the check pass. Per round
  ms = pass_ms(D + 1 + x) + head_ms(D),  tokens = a + 1 + hit (hit only counted where p1 < cutoff),
compared with the same rounds at x = 0. Ignores tree-mask overhead and extension hits.

Usage: uv run python scripts/phase1/sibling_bound.py runs/phase1/gpu_eagle3_default.server.log [...]
"""
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

CAND = re.compile(r"draft candidate\s+(\d+), pos\s+(\d+):\s+(-?\d+) \(\s*([\d.]+)\)")
ACC = re.compile(r"add accepted tokens: sampled=(-?\d+), ids.size=(\d+), n_draft=(\d+)")


def analyse(path):
    rounds = []                  # (request, accepted, n_draft, correct, {pos: [(id, p), ...]})
    cands = defaultdict(list)
    req = 0                      # request index in send order: 0 warm-up, 1-30 chat, 31-60 code
    for line in open(path, errors="replace"):
        if "prompt eval time" in line:           # printed once, at the end of each request
            req += 1
            continue
        m = CAND.search(line)
        if m:
            k, pos, tid, p = int(m[1]), int(m[2]), int(m[3]), float(m[4])
            if k == 0 and pos in cands:          # new draft call without a check in between: start over
                cands = defaultdict(list)
            cands[pos].append((tid, p))
            continue
        m = ACC.search(line)
        if m:
            S, N, D = int(m[1]), int(m[2]), int(m[3])
            if D > 0 and cands:
                base = min(cands)                # DSpark without anchor sampling logs from pos 1
                rounds.append((req, N - 1, D, S,
                               {p - base: c for p, c in cands.items()}))
            cands = defaultdict(list)
    return rounds


COST = json.loads((Path(__file__).resolve().parents[2] / "runs/costs/gpu_4b_f16.json").read_text())


def pass_ms(n):
    curve = {int(k): v for k, v in COST["pass_ms"].items()}
    ks = sorted(curve)
    n = min(max(n, 1), ks[-1])
    lo, hi = max(k for k in ks if k <= n), min(k for k in ks if k >= n)
    return curve[lo] if hi == lo else curve[lo] + (curve[hi] - curve[lo]) * (n - lo) / (hi - lo)


def head_ms(d):
    return COST["base_ms"] * (COST["head_first_frac"] + COST["head_next_frac"] * max(0, d - 1)) if d else 0.0


def cost_aware(R, cutoff):
    tok0 = tok1 = ms0 = ms1 = 0.0
    for _, a, D, S, C in R:
        low = [i for i in range(D) if i in C and C[i][0][1] < cutoff]
        x = sum(min(2, len(C[i]) - 1) for i in low)
        hit = a < D and a in low and any(t == S for t, _ in C[a][1:3])
        tok0 += a + 1
        tok1 += a + 1 + hit
        ms0 += pass_ms(D + 1) + head_ms(D)
        ms1 += pass_ms(D + 1 + x) + head_ms(D)
    return (tok1 / ms1) / (tok0 / ms0), (tok1 - tok0) / len(R)


def report(path):
    R = [r for r in analyse(path) if r[0] != 0]  # task 0 is the warm-up
    toks = sum(a + 1 for _, a, _, _, _ in R)
    sib = ext = top1_bad = 0
    by_p1 = defaultdict(lambda: [0, 0])         # p1 bucket -> [rejections, sibling hits]
    for _, a, D, S, C in R:
        if a < D:
            c = C.get(a, [])
            if c and c[0][0] == S:
                top1_bad += 1                    # log/round mismatch: top-1 was right but counted as rejected
            b = min(int(c[0][1] * 10), 9) if c else -1
            by_p1[b][0] += 1
            if any(t == S for t, _ in c[1:3]):
                sib += 1
                by_p1[b][1] += 1
        elif a in C and any(t == S for t, _ in C[a][:3]):
            ext += 1
    rej = sum(1 for _, a, D, _, _ in R if a < D)
    print(f"{path}\n  rounds {len(R)}, tokens {toks}, tokens/round {toks / len(R):.3f}, rejections {rej}"
          f" (top-1 mismatches {top1_bad})")
    print(f"  sibling hits {sib} ({sib / max(rej, 1):.1%} of rejections), extension hits {ext}")
    print(f"  bound: tokens/round {(toks + sib + ext) / len(R):.3f}  -> x{(toks + sib + ext) / toks:.3f}"
          f" (siblings only x{(toks + sib) / toks:.3f})")
    print("  guesser top-1 p at the rejected position: rejections / sibling hits")
    print("   " + "  ".join(f"{b / 10:.1f}+: {v[0]}/{v[1]}" for b, v in sorted(by_p1.items()) if b >= 0))
    for dom, lo, hi in (("chat", 1, 30), ("code", 31, 60)):   # requests 1-30 chat, 31-60 code
        Rd = [r for r in R if lo <= r[0] <= hi]
        if Rd:
            print(f"  GPU cost-aware {dom}: " + "  ".join(
                f"p1<{c:g}: x{v[0]:.3f}" for c in (1.01, 0.8, 0.6, 0.4) for v in [cost_aware(Rd, c)]))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
