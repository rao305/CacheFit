# CacheFit

CacheFit is a standalone Apple Silicon experiment: score attention keys directly from packed INT8 data instead of unpacking them first.

![Preview that crossfades from the scoring chart (median ns/key: FP16 NEON 5.555 ns/key, INT8 SDOT 2.191 ns/key, 2.54× speedup vs. tested FP16) to the packed INT8 / FP16 key-paths diagram.](docs/figures/hero.gif)

**2.54× faster key scoring on an M5 Pro: 5.555 → 2.191 ns/key** for the tested FP16 NEON and INT8 SDOT paths. This measures one kernel, not full-model inference. The INT8 query was quantized before timing.

[Benchmark](docs/report.md#standalone-kernel) · [Run it locally](#run-it-locally) · [Read the technical report](docs/report.md)

![Median nanoseconds per key on Apple M5 Pro, 1,048,576 keys, head dimension 128, one thread. FP16 NEON 5.555 ns/key. INT8 SDOT 2.191 ns/key, a 2.54× speedup vs. tested FP16.](docs/images/scoring.svg)

Headline configuration: 1,048,576 keys, head dimension 128, one thread, median of 15 trials. The [full table](docs/report.md#standalone-kernel) also covers 4,096 and 262,144 keys.

## What I built

![Older packed INT8 keys and an INT8 query feed SDOT. Recent FP16 keys use the original FP32 query. Both paths produce attention scores.](docs/images/key-paths.svg)

Recent keys stay in an FP16 ring buffer. Older keys are packed once into blocks of 32 INT8 values with an FP16 scale. The ARM64 `SDOT` instruction multiplies and sums groups of INT8 values directly, so the packed keys never have to be unpacked.

[Handwritten assembly](src/score_q8q_aarch64.S) · [C reference](src/score.c#L38) · [Scoring tests](tests/test_score.c) · [Cache tests](tests/test_cachefit.c)

## Run it locally

Apple Silicon, no model download. Needs the Xcode Command Line Tools and CMake 3.20 or newer. This **smoke test** builds, runs the correctness tests and runs a small 4,096-key benchmark:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/cachefit_bench 128 4096 15
```

**Headline benchmark** (1,048,576 keys: 256 MiB of FP16 keys plus 136 MiB of packed INT8 keys). Stop if the Mac starts swapping:

```sh
./build/cachefit_bench 128 1048576 15
```

The [reproduction script](scripts/reproduce.sh) also records the environment and numerical errors.

## What the results mean

- **The assembly matched the optimized C path; it didn't beat it.** The compiler-vectorized C reference ran at 2.217 ns/key against 2.191 for the assembly.
- **The 2.54× comes from switching** from the tested FP16 path to INT8 SDOT, not from writing assembly by itself.
- **Not shown:** no demonstrated benefit from the recent FP16 window, and no llama.cpp integration. [Details](docs/report.md#what-the-fp16-recent-window-did-not-demonstrate)

## Explore the project

[Technical report](docs/report.md) · [Raw benchmark CSV](docs/results/2026-12-20-reproduce/kernel-bench.csv) · [Recorded replay (download and open locally)](replay/index.html)
