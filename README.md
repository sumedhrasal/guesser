# Block Drafting on a Budget

Code for the paper *Block Drafting on a Budget: A DSpark-Format Speculative Guesser for Qwen3-4B Trained on One
Consumer GPU*.

We train a DSpark-format block guesser (block 7, same architecture as DeepSeek's released `dspark_qwen3_4b_block7`)
for Qwen3-4B on one RTX 3090 Ti: 20k prompts (10k UltraChat + 10k Magicoder), the model's own greedy answers
(8.9M answer tokens), 3 passes, ~15 GPU-hours end to end. Then we time it against DeepSeek's guesser in llama.cpp
(GPU and CPU) and vLLM.

Fixed frame for every timing: 60 held-out prompts (`data/prompts.json`, 30 chat + 30 code), greedy, 256 new tokens,
one request at a time, speedup = tokens/s over no speculation, chat and code reported separately.

## Layout

The paths are the ones the paper's numbers were produced with:

| path | what |
|---|---|
| `scripts/eagle/gen_data.py` | training data: Qwen3-4B's own greedy answers to UltraChat + Magicoder prompts |
| `scripts/block4b/` | Speculators pipeline: `smoke.sh` (pipeline check + calibration on DeepSeek's weights), `full.sh` (data → saved layers → train → GGUF → llama.cpp timing), `pbar.sh` (p_min sweep), `smoke16.sh` (block 16) |
| `scripts/phase0/` | llama.cpp timing harness (`run_bench.py`) and the baselines / DSpark / EAGLE-3 runs (`run_all.sh`) |
| `scripts/vllm/` | vLLM timing harness |
| `scripts/paper/` | `timings.sh` (CPU + vLLM timings of our guesser), `datacurve.sh` (25% / 50% data-size curve), `table.py`, `datacurve_table.py` |
| `scripts/phase1/` | sibling (top-2/3) upper bound from llama.cpp debug logs |
| `scripts/selfdraft/` | self-drafting comparison (Qwen3-4B Q4_0 guesses, f16 checks) |

Everything writes to `runs/` (git-ignored). The result JSONs behind the paper's tables are committed there:
`uv run python scripts/paper/table.py` rebuilds the main table from them. Each file holds per-prompt token ids,
timings and draft counts plus a `summary`. In the copies kept here, absolute paths in the recorded command lines have
been made repo-relative (models as `$MODELS/`); nothing else has changed.

The data-size curve's results are in `runs/paper/datacurve.json`, with each subset's `subset.json` and timing JSON
in `runs/paper/d25` and `d50`. `datacurve_table.py` rebuilds it from the training logs and checkpoints that
`datacurve.sh` writes. Every curve point times the checkpoint with the lowest held-out loss.

## Setup

- Python env for data generation and the table scripts: `uv sync` (Python 3.13, torch, transformers).
- [Speculators](https://github.com/vllm-project/speculators) at commit `41d60a29`, with its own venv (it includes
  vLLM), in `third_party/speculators`:
  `git clone https://github.com/vllm-project/speculators third_party/speculators && git -C third_party/speculators checkout 41d60a29`,
  then create `third_party/speculators/.venv` following its README.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) source at commit `a0e6dc7` (build b11639). Put it in
  `third_party/llama.cpp`, or point `LLAMA_CPP` at it. Build it out of tree into `.build-llamacpp/`:
  `cmake -S third_party/llama.cpp -B .build-llamacpp -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_NUMBER=11639 && cmake --build .build-llamacpp -j`.
- Hugging Face models: `Qwen/Qwen3-4B`, `deepseek-ai/dspark_qwen3_4b_block7`, `AngelSlim/Qwen3-4B_eagle3`. The scripts
  run with `HF_HUB_OFFLINE=1`, so download them first.

## Models

The llama.cpp runs read GGUF files from `$MODELS` (default `~/Models/guesser`):
`qwen3-4b-f16.gguf`, `qwen3-4b-Q4_0.gguf`, `qwen3-4b-dspark-{bf16,Q4_0}.gguf`, `qwen3-4b-eagle3-angelslim-{bf16,Q4_0}.gguf`.
Make them with llama.cpp's `convert_hf_to_gguf.py` (the guessers with `--target-model-dir` pointing at the Qwen3-4B
snapshot) and `llama-quantize ... Q4_0`. `full.sh` stage D shows the exact conversion command for a guesser.

## Reproduce

Hardware used: RTX 3090 Ti (24 GB), Ryzen 9 9950X. The GPU must be free for timings and training (512 anchors need
~22 GB).

    uv run python scripts/eagle/gen_data.py --model Qwen3-4B --out runs/block4b/data.jsonl   # ~3.5 h
    bash scripts/phase0/run_all.sh                       # baselines, DSpark, EAGLE-3 in llama.cpp (GPU + CPU)
    bash scripts/block4b/smoke.sh                        # pipeline check, ~20 min
    bash scripts/block4b/full.sh                         # train our block 7 (~10.5 h) + GGUF + llama.cpp GPU timing
    bash scripts/block4b/pbar.sh                         # p_min sweep
    bash scripts/vllm/vbench.sh                          # vLLM baseline + DSpark
    bash scripts/paper/timings.sh                        # CPU + vLLM timings of ours (+ adaptive verification)
    bash scripts/paper/datacurve.sh                      # 25% / 50% data-size curve (~7.5 h)
    uv run python scripts/paper/table.py                 # -> runs/paper/table.json
    uv run python scripts/paper/datacurve_table.py       # -> runs/paper/datacurve.json

Long stages resume when re-run (see each script's header). Outputs are compared with no speculation per prompt.
Batched verification rounding at near-ties makes some outputs differ, so we never claim bit-identical results.

## License

MIT, see `LICENSE`.
