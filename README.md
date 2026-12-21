# CacheFit

A handwritten ARM64 attention-scoring kernel for packed INT8 keys on Apple Silicon.

**~2.5× faster attention-key scoring** than the tested FP16 path in a standalone microbenchmark on an Apple M5 Pro. The benchmark excludes full-model inference and llama.cpp Q8.

[See the benchmark](#benchmark) · [Reproduce locally](#reproduce-locally) · [Read the report](docs/report.md)

## Benchmark

One query against **1,048,576 keys** · head dimension 128 · one CPU thread · 15 trials

![Median nanoseconds per token, lower is better. FP16 keys with NEON took 5.555. Packed INT8 keys with handwritten SDOT took 2.191 with the query quantized before timing.](docs/images/scoring.svg)

The FP16 path uses an FP32 query. The SDOT assembly path uses an INT8 query **quantized before timing**. The 2.54× ratio reflects both precision changes and the kernel change. The table lists NEON SDOT with query conversion separately.

[Full benchmark table](docs/report.md#standalone-kernel) · [Source CSV](docs/results/2026-12-20-reproduce/kernel-bench.csv) · [Benchmark code](tools/bench_score.c)

## How it works

CacheFit keeps recent keys in an FP16 ring buffer. When a key ages out, CacheFit packs it once into blocks of 32 INT8 elements with an FP16 scale. The ARM64 `SDOT` instruction scores those blocks directly, without reconstructing the older keys in FP16.

![Older packed INT8 keys and an INT8 query feed SDOT. Recent FP16 keys use the original FP32 query. Both paths produce attention scores.](docs/images/key-paths.svg)

[ARM64 assembly](src/score_q8q_aarch64.S) · [C scoring reference](src/score.c#L38) · [Cache implementation](src/cachefit.c) · [Correctness tests](tests/test_score.c)

## Reproduce locally

On Apple Silicon, install the Xcode Command Line Tools and CMake 3.20 or newer. From the repository root, run this **4,096-key smoke test**. It uses synthetic data and requires no model weights.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/cachefit_bench 128 4096 15
```

For the chart workload, use `./build/cachefit_bench 128 1048576 15`. Stop if swapping begins or memory pressure persists. The [reproduction script](scripts/reproduce.sh) also records the environment and numerical errors.

## What we learned

- **Standalone scoring.** The handwritten SDOT kernel and the compiler-vectorized C reference ran at similar speeds. Keeping the query in FP32 made the packed path slower than FP16. [Kernel results](docs/report.md#standalone-kernel)
- **Stock llama.cpp.** In a separate experiment, Q8 keys with FP16 values reduced reserved KV memory by **23.4%**, from 224 to 171.5 MiB at 8,192 cells. [Stock measurements](docs/report.md#stock-baseline-exact)
- **Limits.** The [linked-fact diagnostic](docs/report.md#linked-fact-diagnostic) was inconclusive. A rule based on position predicted 10 of 12 answers. The experiments demonstrated no benefit from the recent FP16 window. CacheFit was never integrated into llama.cpp, so its effect on model inference remains unmeasured.

[Open locally](replay/index.html) to explore the recorded results · [Roadmap](docs/roadmap.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)
