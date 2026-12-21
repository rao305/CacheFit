# CacheFit

CacheFit is a CPU-only research project investigating whether an age-based, mixed-precision key cache and an inspectable ARM64 attention-score kernel can offer a useful tradeoff on Apple Silicon. It is not an inference implementation.

The proposed cache retains recent keys in FP16, stores older keys in INT8, and keeps values in FP16. The kernel must read compressed keys without reconstructing the whole old cache. KV quantization and recent full-precision windows are established ideas; the project's contribution is its implementation and evaluation.

**Result:** the project is published as a standalone result; see **[the report](docs/report.md)**. By maintainer decision, llama.cpp integration was not pursued. In short:

- The packed INT8 key cache and its NEON and handwritten AArch64 scoring kernels work, and they are tested against a portable reference. The SDOT kernel scores keys about 2.5× faster than FP16 keys in an isolated microbenchmark. That says nothing about model inference speed.
- In stock llama.cpp, Q8 keys reserve 23.4% less KV memory than FP16 and showed no recall penalty on the original development and held-out synthetic screens.
- The FP16 recent window, the part that distinguishes CacheFit from stock `q8_0`, showed no demonstrated benefit.

**[Stock follow-up · 2026-12-21 UTC](docs/report.md#stock-follow-up)**

- [Controlled CPU timing](docs/report.md#controlled-cpu-timing) found lower prefill and higher decode throughput with Q8 keys. These stock runs demonstrate neither a CacheFit inference speedup nor a recent-window benefit.
- [Held-out shift notes](docs/report.md#held-out-shift-notes) exposed a weak baseline. FP16 failed the reliability gate, so matching Q8 answers cannot establish equivalence.
- [Candidate scoring](docs/report.md#candidate-scoring) found a larger Q8 margin on one development prompt. The result does not establish a general quality improvement.
- The [window-distance screen](docs/report.md#window-distance-screen) scored FP16 24/24 and Q8 24/24 at rendered distances of 51–55 to 6,149–6,166 tokens. This ceiling result shows no distance-dependent Q8 error at this difficulty and is not evidence for or against an FP16 window, which stock llama.cpp lacks.

No integrated model exists. Open [the static replay](replay/index.html) locally to explore recorded results; it does not run a model or benchmark. `scripts/reproduce.sh` reproduces the standalone measurements.

The replay is generated from committed records with `python3 replay/generate.py`; run `python3 replay/generate.py --check` to verify it is up to date.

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
