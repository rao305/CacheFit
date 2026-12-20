# CacheFit

CacheFit is a CPU-only research project investigating whether an age-based, mixed-precision key cache and an inspectable ARM64 attention-score kernel can offer a useful tradeoff on Apple Silicon. It is not yet an inference implementation.

The proposed cache retains recent keys in FP16, stores older keys in INT8, and keeps values in FP16. The kernel must read compressed keys without reconstructing the whole old cache. KV quantization and recent full-precision windows are established ideas; the project's contribution is its implementation and evaluation.

The current decision is to investigate stock llama.cpp first. A small initial screen found no recall difference between its FP16 and Q8 key caches; see [the feasibility note](docs/feasibility.md). It does not establish that their quality is equivalent. A portable C reference for the packed cache, with NEON and handwritten AArch64 scoring kernels, exists as a standalone library (see below). No integrated model or portfolio replay exists yet.

## Standalone reference

`src/cachefit.c` implements a single-head cache: an FP16 recent window, older keys packed once into INT8 blocks with FP16 scales, FP16 values, scoring directly on packed keys, and an FP32 dense reference. The format is defined in [decision 0001](docs/decisions/0001-int8-key-format.md). Build and test with CMake:

```sh
cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure
./build/cachefit_error_report   # attention-output error on seeded synthetic fixtures
```

The error report uses synthetic Gaussian data. It measures numerical error, not model recall or speed.

On Apple Silicon, `./build/cachefit_bench [head_dim] [tokens] [trials]` times the scoring kernels. Two scoring modes exist: FP32 query (exact to the packed keys; slower than FP16 keys, see [results](docs/results/2026-12-20-kernel-bench.md)) and per-block INT8 query with SDOT ([decision 0002](docs/decisions/0002-quantized-query-scoring.md); about 2.5× faster than FP16-key scoring in this kernel-only benchmark).

- [Roadmap and gates](docs/roadmap.md)
- [Architecture and measurement principles](docs/architecture.md)
- [Contributing](CONTRIBUTING.md)
- [Engineering policy](AGENTS.md)

Model files, private data, credentials, and unreviewed generated artifacts do not belong in the repository. Reviewed, non-sensitive benchmark records may be published with their inputs, environment, and limitations; results must never be fabricated.
