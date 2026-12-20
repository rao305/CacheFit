# CacheFit

CacheFit is a CPU-only research project investigating whether an age-based, mixed-precision key cache and an inspectable ARM64 attention-score kernel can offer a useful tradeoff on Apple Silicon. It is not yet an inference implementation.

The proposed cache retains recent keys in FP16, stores older keys in INT8, and keeps values in FP16. The kernel must read compressed keys without reconstructing the whole old cache. KV quantization and recent full-precision windows are established ideas; the project's contribution is its implementation and evaluation.

The current decision is to investigate stock llama.cpp first. A small initial screen found no recall difference between its FP16 and Q8 key caches; see [the feasibility note](docs/feasibility.md). It does not establish that their quality is equivalent. No CacheFit kernel, integrated model, or portfolio replay exists yet.

- [Roadmap and gates](docs/roadmap.md)
- [Architecture and measurement principles](docs/architecture.md)
- [Contributing](CONTRIBUTING.md)
- [Engineering policy](AGENTS.md)

Model files, private data, credentials, and unreviewed generated artifacts do not belong in the repository. Reviewed, non-sensitive benchmark records may be published with their inputs, environment, and limitations; results must never be fabricated.
