#!/usr/bin/env python3
"""gguf_diff.py - compare the settings (non-tokenizer metadata) and tensor shapes of two GGUF files.
Usage: uv run python scripts/block4b/gguf_diff.py OURS.gguf DEEPSEEK.gguf"""
import sys; import os; sys.path.insert(0, os.path.join(os.environ.get('LLAMA_CPP', os.path.join(os.path.dirname(__file__), '../../third_party/llama.cpp')), 'gguf-py'))
from gguf import GGUFReader
def meta(p):
    r = GGUFReader(p); out = {}
    for k, f in r.fields.items():
        if k.startswith(("tokenizer.", "general.")): continue
        try: v = f.contents()
        except Exception: v = '?'
        out[k] = v
    return out, {t.name: tuple(t.shape) for t in r.tensors}
a, ta = meta(sys.argv[1]); b, tb = meta(sys.argv[2])
for k in sorted(set(a) | set(b)):
    if a.get(k) != b.get(k): print(f"DIFF {k}: ours={a.get(k)} deepseek={b.get(k)}")
print("same keys/values:", sum(a.get(k) == b.get(k) for k in a))
print("tensors only in ours:", sorted(set(ta) - set(tb))[:8]); print("tensors only in deepseek:", sorted(set(tb) - set(ta))[:8])
print("shape diffs:", [(n, ta[n], tb[n]) for n in set(ta) & set(tb) if ta[n] != tb[n]][:8])
