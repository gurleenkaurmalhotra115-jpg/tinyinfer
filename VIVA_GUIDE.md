# tinyinfer — Viva & Technical Interview Defense Guide

Quick-reference spoken answers for viva defense and systems/ML engineering interviews, grounded in exact measured numbers from `tinyinfer` on `13th Gen Intel Core i5-1334U` (CPU-only).

---

### Q1. How did you catch and fix the `float64` upcast bug?
> *"Generation was at 0.4 tok/s, which was way too slow for a 124M model. I ran `cProfile` on 10 tokens and saw `linear` and `gpt2_forward` taking about 98% of the time, not any single weird function. That meant the matmuls were slow, so I checked dtypes through the whole forward pass. The attention scale `1.0 / np.sqrt(head_dim)` produced a `float64` scalar, which silently promoted the residual stream to `float64`. So every layer was casting about 500 MB of `float32` weights to `float64` on every token. Fixing that, plus pre-transposing `lm_head` and removing per-token concatenation, took KV-cache decoding from **0.40 to 12.76 tok/s** (**31.9×** on the 10-token benchmark)."*

---

### Q2. Why does KV-Cache reduce complexity from $O(N^2)$ to $O(N)$?
> *"Without a cache, every new token re-runs all previous tokens through all 12 layers, recomputing their keys and values, so the matmul work grows quadratically over the whole generation. With a cache, each step only processes one new token and reads the stored K and V. The projections and MLP cost becomes constant per token, so total cost is linear. Attention still reads all past keys each step, but that part is cheap compared to the matmuls. Prefill runs once on the prompt, and decode runs one token at a time."*

---

### Q3. Why didn't INT8 make inference faster, and why was speculative decoding slower?
> *"NumPy and OpenBLAS have no native `int8` matmul kernel, so INT8 weights still get cast to `float32` per layer. Because of that, INT8 here is a memory optimization, not a speed one: weights drop from **622 MB to 159 MB** (**3.92× smaller**) with only **+0.37% perplexity increase** (23.1728 → 23.2575). Speculative decoding gave **100% token parity** and **3 target calls instead of 10** (70% reduction), but my draft was a 12-layer INT8 model, which isn't actually cheaper than the target on CPU. It only wins on wall-clock when the draft costs roughly **10 to 15%** of the target (~7–10× cheaper), so you'd need a much smaller draft model."*

---

### Q4. What would you improve next?
> *"Four things: a real `int8` kernel in C or Numba instead of casting to `float32`, multithreading/parallel draft execution, a much smaller draft model (10–15% of target cost) for speculative decoding, and modern Llama-style architecture support (RoPE and Grouped-Query Attention)."*

---

### Nuance Tip on Benchmark Length
- Current benchmarks cover **10 to 64 generated tokens** (`10` for the 4-mode comparison, `16/32/64` for KV-cache scaling).
- If asked, state clearly that these are short runs and that **the KV-cache speedup grows further on longer sequences** as $O(N^2)$ full recomputation diverges from $O(N)$ cached decoding.
