# Stock CPU timing on 2026-12-21 UTC

Apple M5 Pro, Mac17,8, 48 GiB, macOS 26.7.3 (25G342).
Use the [stock model pin](../../README.md) and [source build](../2026-12-21-pinned-build.json)
with Accelerate, BLAS and native CPU enabled. The additional static llama-bench
target uses the same build directory. SHA-256 values for model and executable
are enforced by [the runner](../../../../scripts/stock_timing.py).

After checking for competing workloads with `ps -Aco %cpu,comm | sort -rn | head`, run

```sh
cmake --build "$BUILD" --target llama-bench
python3 scripts/stock_timing.py "$BUILD" "$MODEL" /tmp/new-timing
```

Four fresh processes in ABBA order balance first position across adjacent pairs.
Each tests 512-token prefill then 64-token autoregressive evaluation separately
after 1024 tokens of untimed context. Built-in warm-ups process a full prompt
or one generation token before three repetitions. Synthetic tokens use C rand
without a user-selectable seed. Six threads, batch and microbatch 512,
flash attention on, zero GPU layers and FP16 values throughout.
Each file preserves stdout, stderr and count of guard checks before, every
0.5 s during and after execution. No swapouts, abnormal pressure samples
or errors observed. Monitoring overhead, background activity and thermal
drift remain possible. No heavy competing process appeared at preflight.

Median tokens/s (range), six observations per cell, calculated as phase
tokens × 1e9 / samples_ns before pooling across the two processes.

| Keys | Prefill | Decode |
|---|---:|---:|
| FP16 | 402.5 (388.6–421.0) | 108.8 (105.6–109.5) |
| Q8_0 | 301.0 (297.7–301.7) | 115.1 (115.0–115.7) |

Q8 had 25.2% lower median prefill throughput and 5.8% higher decode
throughput here. FP16 slowed on the final run. Repetitions within processes
are correlated, so these are descriptive results for this workload only.
No accuracy, peak memory or integrated CacheFit performance was tested.
