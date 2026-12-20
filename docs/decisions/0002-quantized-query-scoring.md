# 0002: Score packed keys with a per-block INT8 query

Status: accepted as an option alongside the FP32-query path (issue #8).

## Context

The [first kernel benchmark](../results/2026-12-20-kernel-bench.md) found that FP32-query scoring of packed INT8 keys took about 7.3 ns per token, against 5.3 ns for FP16 keys. Widening and converting each element costs more than the bytes it saves.

## Decision

- Once per decode step, the zero-padded FP32 query is quantized into 32-element blocks: `d = amax / 127` stored as an FP32 scale, codes `round_half_away_from_zero(x / d)` clipped to ±127, and `d = 0` with zero codes for an all-zero block.
- For each token and block, the integer dot product of key and query codes is computed exactly in INT32. Its magnitude is at most 32·127·127, so it cannot overflow. Then `sum = fmaf(key_scale, query_scale * (float)dot, sum)` is accumulated in block order.
- The portable reference, NEON (`vdotq_s32`) and handwritten AArch64 (`SDOT`) kernels perform identical operations and are tested for bit-identical output. The FP16 recent window still uses the FP32 query.
- SDOT requires Armv8.2 dot-product support. It is enabled by default on Apple Silicon and requested explicitly with `-march=armv8.2-a+dotprod` elsewhere.

This mirrors the idea of stock llama.cpp's `q8_0`-by-`q8_0` dot product, but uses an FP32 query scale.

## Consequences

- Speed: about 2.05–2.10 ns per token at head_dim 128, against 5.2–5.5 ns for dense FP16 keys, across 4K–1M tokens on the M5 Pro. That is roughly 2.5× faster on this kernel alone. Quantizing the query added at most about 2% (measured 0.4–2.2%). See the [raw CSV](../results/2026-12-20-sdot-bench.csv).
- Accuracy: on 24 seeded synthetic configurations, the attention output's maximum absolute error against FP32 was 4.7e-4 to 3.6e-3, against 4.7e-4 to 3.4e-3 for the FP32-query packed path. The maximum relative L2 error was 1.37e-3 versus 1.34e-3. See the [CSV](../results/2026-12-20-error-report.csv). These figures are synthetic Gaussian data, not model recall.
- The handwritten kernel is not faster than the compiler: Apple Clang auto-vectorizes the portable reference to SDOT at the same speed. A four-token interleaved assembly variant was tried and was slower (about 2.58 ns per token) because of per-lane scale loads, so it was not kept.
- None of this establishes full-attention or model decode speed, which also include value accumulation, softmax, other layers and threading.
