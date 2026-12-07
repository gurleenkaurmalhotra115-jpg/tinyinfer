# tinyinfer

[![tinyinfer CI](https://github.com/gurleenkaurmalhotra115-jpg/tinyinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/gurleenkaurmalhotra115-jpg/tinyinfer/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A GPT-2 (124M) inference engine written in pure NumPy on CPU—no PyTorch, TensorFlow, or HuggingFace in the forward pass.

![tinyinfer Web UI Demo](demo_web.gif)

## Why I built this

I wanted to see what actually happens inside an LLM forward pass without a framework hiding the math, and then measure how KV-caching, INT8 quantization, and speculative decoding behave on a regular CPU.

## Benchmarks (`13th Gen Intel Core i5-1334U`, CPU-only)

Measured on the same machine after a 2-token warm-up (`python -m tinyinfer --bench --max-tokens 10 --prompt "Artificial intelligence is"`):

| Execution Mode | Before (`tok/s`) | After (`tok/s`) | Latency (10 tok) | RAM | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vanilla (No-Cache)** | 0.25 | **1.19** | 40.54s → **8.38s** | 622 MB | MATCH |
| **KV-Cache (FP32)** | 0.40 | **5.93** | 24.77s → **1.69s** | 625 MB | MATCH |
| **INT8 Quantized** | 0.36 | **1.20** | 27.55s → **8.31s** | 159 MB | MATCH |
| **Speculative (`g=4`)** | 0.27 | **0.99** | 37.59s → **10.12s** | 625 MB | MATCH |

- **KV-Cache scaling (`bench_kv_cache.py`, 16 / 32 / 64 tokens):** 13.07 / 13.99 / 11.00 tok/s with cache vs 4.92 / 6.90 / 4.70 tok/s without cache (2.03x–2.66x speedup; peak cache RAM 1.55–4.92 MB).
- **INT8 quality (`bench_quantize.py --eval-tokens 256`):** Over 256 evaluation tokens, weight size drops from 621.94 MB to 158.73 MB (3.92x smaller) with perplexity moving from 23.1728 to 23.2575 (+0.37%).
- **Speculative decoding (`g=4`):** 100% greedy token parity (8/8 accepted) and 70% fewer target forward passes (3 vs 10).

## Bugs I hit & what I learned

- **The silent `float64` upcast (0.40 → 5.93–12.76 tok/s combined with layout fixes):** Initially KV-cache decoding ran at 0.40 tok/s. `cProfile` showed `gpt2_forward` and `linear` taking ~98% of runtime. Checking dtypes across the forward pass revealed that `1.0 / np.sqrt(head_dim)` in `attention.py` returned a `float64` scalar, promoting the entire residual stream to `float64` at Layer 0. Every layer was casting ~500 MB of `float32` weights to `float64` on every token. Fixing that to `np.float32`, pre-transposing `lm_head_w` into a contiguous buffer (`lm_head_T`), and replacing per-token `np.concatenate` in `KVCache` with pre-allocated buffers brought decoding from 0.40 tok/s up to 5.9–13.9 tok/s depending on sequence length and CPU load.
- **Test tolerance (`1e-4` → `5e-4`):** Once activations stayed in `float32`, OpenBLAS `sgemv` (single-token decode) vs `sgemm` (full-sequence prefill) introduced ~1–3e-4 rounding differences across the 50,257 logits. I relaxed `test_stage2_kv.py` logit tolerance to `5e-4`; next-token `argmax` parity remained identical.
- **Why INT8 wasn't faster than FP32:** NumPy/OpenBLAS has no native `int8` matmul kernel, so `uint8` weights still get cast to `float32` per layer during factored affine matmul ($xW \approx \text{scale} \odot (xQ - (\sum x) \cdot z)$). In pure NumPy, INT8 is a memory optimization (159 MB vs 622 MB), not a CPU speed win.
- **Why speculative decoding was slower on CPU:** My draft was a 12-layer INT8 model running serially on the same CPU as the 12-layer FP32 target. Speculative decoding only wins on wall-clock time when the draft costs ~10–15% of the target (7–10x cheaper), not with a same-depth draft.

## Code Layout

- `weights.py` / `tokenizer.py`: Loads `model.safetensors` and offline BPE vocab/merges directly.
- `tensor_ops.py` / `attention.py` / `model.py`: Pure NumPy LayerNorm, GELU, Softmax, FP32/INT8 linear layers, and 12-layer GPT-2 decoder.
- `kv_cache.py`: Pre-allocated K/V buffers with zero-copy slicing and `truncate()` rollback.
- `quantize.py` / `speculative.py`: Per-channel affine INT8 quantization and greedy draft-verify decoding.
- `sampling.py` / `generate.py`: Greedy, temperature, top-k, top-p (nucleus), and repetition penalty.
- `cli.py` / `web.py`: Terminal REPL, 4-mode benchmark runner, and stdlib `http.server` SSE web UI.
- `tests/`: Automated parity, KV-cache, quantization, speculative, and CLI tests (`pytest tests/ -v`).

## Quickstart

```bash
pip install -e .
python download_weights.py

# Web UI playground (http://localhost:8080)
python -m tinyinfer --web

# Interactive terminal REPL
python -m tinyinfer --temperature 0.7 --top-p 0.9 --rep-penalty 1.15

# One-shot generation & 4-mode benchmark
python -m tinyinfer --prompt "The theory of relativity explains that" --max-tokens 20 --temperature 0.7 --top-p 0.9 --rep-penalty 1.15
python -m tinyinfer --bench --max-tokens 10 --prompt "Artificial intelligence is"

# Run tests
pytest tests/ -v
```

## Limitations & next steps

- **Real INT8 kernel:** A C/Numba `int8` matmul kernel instead of casting `uint8 → float32` per layer.
- **Smaller draft model:** A 10–15% cost draft model (or parallel draft execution) so speculative decoding beats FP32 KV-cache on wall-clock latency.
- **Modern architectures:** Extending beyond GPT-2 to Llama-style models (RoPE, RMSNorm, GQA).
