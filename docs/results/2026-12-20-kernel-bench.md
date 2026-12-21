# Packed-key scoring microbenchmark — 2026-12-20

This compares single-threaded, decode-style scoring of one FP32 query against `n` keys with head_dim 128. Each kernel produces one dot product per token, with no softmax or values. The kernels are portable C on packed INT8 (`packed_ref`), NEON intrinsics (`packed_neon`), handwritten AArch64 (`packed_asm`), and the dense FP16-key NEON baseline (`fp16_neon`). Raw output is in [the CSV](2026-12-20-kernel-bench.csv).

Setup: Apple M5 Pro on AC power, Apple clang 21.0.0, CMake Release (`-O3`), `tools/bench_score.c`, 3 warm-up and 15–31 timed trials, repetitions sized to about 2 million token scores per trial. Swap was zero, and no other benchmark was running.

| tokens | key bytes INT8 / FP16 | packed_ref | packed_neon | packed_asm | fp16_neon |
|---|---|---|---|---|---|
| 4,096 | 0.53 / 1.0 MiB | 29.96 | 7.28 | 7.28 | 5.26 |
| 262,144 | 34 / 64 MiB | 29.96 | 7.32 | 7.32 | 5.40 |
| 1,048,576 | 136 / 256 MiB | 29.96 | 7.33 | 7.32 | 5.39 |

Median ns per token. Minimums are within 0.5% of the medians.

## Finding: this design is slower than FP16

Scoring packed INT8 keys with an FP32 query is **about 35% slower** than scoring FP16 keys, even though it reads 47% fewer key bytes. The gap persists at 256 MiB of FP16 keys, well beyond the on-chip caches, so the INT8 path is limited by computation, not memory bandwidth. Per eight elements it needs three widening instructions and two integer-to-float conversions in addition to the two FMAs; the FP16 path needs two FP16-to-FP32 conversions and two FMAs. The handwritten assembly matches the NEON intrinsics, so the compiler already schedules this instruction sequence well.

This does not say anything about full attention or model decode speed, which also include value accumulation, softmax, other layers and multiple threads. The memory saving still stands. The speed problem points to scoring without per-element conversion: integer dot products with a quantized query (as stock `q8_0` does), which change the numerics and must be evaluated separately.
