# CacheFit standalone result — 2026-12-20

CacheFit set out to test whether a mixed-precision key cache with recent keys in FP16 and older keys in INT8, read by a handwritten ARM64 kernel, offers a useful tradeoff for on-device LLM inference on Apple Silicon. This report publishes the **standalone** result. **No llama.cpp integration was built**, by maintainer decision. Nothing below measures CacheFit inside a model.

The original findings through **Status** describe the December 20 experiments. See the [December 21 stock follow-up](#stock-follow-up) for subsequent measurements.

## Summary

1. **Kernel, demonstrated in isolation:** packed INT8 keys can be scored directly, without rebuilding an FP16 copy. Portable C, NEON and handwritten AArch64 implementations agree with a reference, and the integer-dot-product (SDOT) path scores keys about 2.5× faster than dense FP16 keys in a single-thread microbenchmark. The FP32-query variant is about 35% *slower* than FP16.
2. **Stock baseline:** in stock llama.cpp, Q8 keys reserve 23.4% less KV-cache memory than FP16. Q8 showed no recall penalty on development or held-out synthetic retrieval screens. Stock Q8 already uses the same 32-element INT8 block format with FP16 scales.
3. **FP16 recent window, not demonstrated:** no experiment showed that keeping recent keys in FP16 improves accuracy, because there was no Q8 error for it to fix. Its value is unproven.

## Environment

| Item | Value |
|---|---|
| Machine | Apple M5 Pro, 48 GiB (51,539,607,552 bytes), AC power |
| OS | macOS 26.7.3 (build 25G342) |
| Compiler and build | Apple clang 21.0.0 (clang-2100.1.1.101), CMake 4.5.2, Release |
| Python | 3.14.8 |
| Swap | 0 at every recorded check in the stock screens; the stock runner monitors swap and memory pressure during inference |

The environment captured by the reproduce run is in [`results/2026-12-20-reproduce/environment.txt`](results/2026-12-20-reproduce/environment.txt). That run used commit `839e181` plus the then-uncommitted `scripts/reproduce.sh`; this is the "dirty: 1 files" entry. The script was committed with the report and its comments were subsequently clarified; its commands are unchanged.

## Stock baseline (exact)

- **Model:** official [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), Q4_K_M weights, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. The runner verifies the checksum. The model is not committed.
- **Runtime:** Homebrew-installed llama.cpp `llama-cli`, version 1.1.1, build 12977, commit `1579b0254`, binary SHA-256 `454f7ad2ba72283577d537eebf1fbb5b97970891f0df0fd66e67d8d9617b05bb`. The runner requires that commit string. **This is not a pinned source build**: its dynamic libraries were not archived, so a matching commit does not guarantee identical binaries.
- **Exact command** (per case; `-ctk` is `f16` or `q8_0`, values always FP16):

  ```
  llama-cli -m qwen.gguf --offline --device none -ngl 0 --no-op-offload -fit off -c 8192 -b 128 -ub 128 \
    -t 4 -tb 4 -ctk f16 -ctv f16 -fa off --no-context-shift --temp 0 -s 42 -n 32 --perf -st \
    --simple-io --no-display-prompt -f PROMPT.txt
  ```

  The command ran under `/usr/bin/time -l` to record peak RSS. Probes confirmed CPU KV buffers, 0 GPU layers and Flash Attention disabled.
- **Reserved KV cache at 8,192 cells:** FP16 224 MiB (keys 112, values 112). Q8 keys 171.5 MiB (keys 59.5, values 112). That is 23.4% less, below the ~25% upper bound for an old-keys-only change because of block scales. Peak process RSS was about 2,230 MiB versus 2,180 MiB: the cache is a small part of process memory for this model.

## Recall screens

Each screen is a set of synthetic documents with a question. Every case was run once per cache mode with greedy decoding and scored by strict exact match. The decision rules were committed in `dbbd6d7` before the balanced and held-out runs: a set is informative only if FP16 scores 4–14 of 16, discordant pairs are reported, and no significance is claimed at this size.

The archived screens used the runner versions identified by the checksums in their records. The current runner includes subsequent swap-monitoring and scoring fixes; its optional stock reproduction path has not been rerun end to end with those changes.

| Screen (raw record) | Role | Cases | Prompt tokens | FP16 | Q8 | FP16-only correct | Q8-only correct |
|---|---|---|---|---|---|---|---|
| [Direct retrieval with near-miss codes](../experiments/stock/results/2026-12-20-direct-distractors.md) | development | 12 | ~2.6K / 4.4K | 12 | 12 | 0 | 0 |
| [Linked facts, compact decoys](../experiments/stock/results/2026-12-20-linked-facts.md) | development (confounded) | 6 | ~2.6K / 4.5K | 0 | 0 | 0 | 0 |
| [Balanced linked facts](../experiments/stock/results/2026-12-20-balanced-linked.md) | development | 16 | ~2.6K / 4.6K | 7 | 8 | 0 | 1 |
| [**Held-out linked facts**](../experiments/stock/results/2026-12-20-heldout-linked.md) | **held out** | 16 | ~2.5K / 4.3K | **10** | **11** | **0** | **1** |

**Held-out setup:** generated by [`make_heldout_cases.py`](../experiments/stock/make_heldout_cases.py) (seed 77031) and committed in `7d1f41c` before running. The cases use names, identifiers, question wording and filler that do not appear in the development cases, which a unit test enforces. There are four target and decoy layouts × two lengths, two cases per cell. Decoys are split into two sentences like the target, and decoy codes swap two adjacent characters of the target code.

**Reading:** the direct screen was too easy and the compact-decoy screen too hard (and confounded) to separate the modes. On the two informative screens, Q8 never got a case wrong that FP16 got right. Answers were identical in 30 of 32 pairs. Layout dominated: in both sets, targets placed before or interleaved with decoys were nearly always answered correctly, while targets placed after them often failed in both modes. A [logit-divergence pilot](../experiments/stock/results/2026-12-20-kl-pilot.md) found a small but nonzero Q8 distribution shift (mean KL 3.2e-4) on one 1,024-token chunk.

Throughput figures reported by llama-cli for these screens are single runs and are not used as speed results.

## Standalone kernel

The code lives in `src/`, with the format in [decision 0001](decisions/0001-int8-key-format.md) and the SDOT path in [decision 0002](decisions/0002-quantized-query-scoring.md). It is a single-head cache: a recent window of FP16 keys in a ring buffer, older keys packed **once** into 32-element INT8 blocks with an FP16 scale, and FP16 values. Scores are computed directly from the packed data.

**Correctness** ([ctest log](results/2026-12-20-reproduce/ctest.log)): both test suites pass on macOS (Apple Clang, plus ASan and UBSan locally), on x86-64 Linux CI (portable code only) and on arm64 Linux CI (NEON and assembly).
- The FP32-query NEON and assembly kernels match the reference within 1e-5 of the sum of absolute terms.
- The SDOT NEON and assembly kernels match their reference **bit for bit**.
- Coverage includes partial blocks, 0 to 300 tokens, extreme FP16 scales, packing exactly once at window boundaries, order preservation and byte accounting.
- Deliberately broken assembly kernels failed 6,792 and 85 checks respectively, so the tests do detect kernel errors.

**Speed** ([raw CSV](results/2026-12-20-reproduce/kernel-bench.csv)): one FP32 query scored against `n` keys, head_dim 128, single thread, median ns per token over 15 trials.

| tokens | INT8 / FP16 key bytes | fp16_neon | packed_neon (FP32 query) | packed_asm | q8q_neon (SDOT) | q8q_asm (SDOT) | q8q incl. query quantization |
|---|---|---|---|---|---|---|---|
| 4,096 | 0.53 / 1.0 MiB | 5.31 | 7.30 | 7.29 | 2.06 | 2.05 | 2.10 |
| 262,144 | 34 / 64 MiB | 5.52 | 7.40 | 7.40 | 2.16 | 2.15 | 2.17 |
| 1,048,576 | 136 / 256 MiB | 5.56 | 7.39 | 7.38 | 2.19 | 2.19 | 2.20 |

The portable C reference took about 30 ns per token for the FP32 query and 2.06–2.22 ns for SDOT, because Apple Clang auto-vectorizes it into SDOT. An earlier run of the same kernels gave values within about 5%; see [first benchmark](results/2026-12-20-kernel-bench.md) and [SDOT benchmark](results/2026-12-20-sdot-bench.csv).

**Numerical error** ([raw CSV](results/2026-12-20-reproduce/error-report.csv); 24 seeded synthetic Gaussian configurations: head_dim 64/128, 512/4,096 tokens, window 1/64, 3 seeds): attention-output maximum absolute error against FP32 was 4.7e-4 to 3.4e-3 for the packed FP32-query path and 4.7e-4 to 3.6e-3 for the SDOT path, against 4.7e-4 to 9.4e-4 for all-FP16 keys. Relative L2 error was at most 1.34e-3 and 1.37e-3.

**Memory, by calculation:** with head_dim 128, capacity 4,096 and a 64-token window, keys occupy 573,440 bytes against 1,048,576 for FP16 keys. Key plus value bytes fall by 22.7%. This is computed from the format and checked by unit tests; it is not a measured model allocation.

## What the kernel demonstrated

- Old keys can be stored once as INT8 blocks and scored without materializing a decompressed copy, with tested boundary behavior and explicit byte accounting.
- A handwritten AArch64 kernel can be made correct and verifiable against a portable reference, bit for bit in the SDOT design.
- In a scoring-only microbenchmark, SDOT on INT8 keys is about 2.5× faster than NEON on FP16 keys, and FP32-query scoring of INT8 keys is about 35% slower. Converting each element costs more than the bandwidth saved, even at 256 MiB.
- The handwritten assembly ties, but does not beat, compiler-generated code. A four-token interleaved variant was slower (about 2.58 ns per token) and was discarded.

## What the FP16 recent window did not demonstrate

- **No quality benefit was shown.** Stock Q8 keys, with no FP16 window, made no error that FP16 avoided on either informative screen. With no Q8-specific error to fix, these experiments could not show the window helping.
- **No memory benefit over stock.** The window adds FP16 bytes on top of a format that otherwise matches stock `q8_0` (same block size and scale type). Its only possible benefit is accuracy, which is unshown.
- In the synthetic error report, the 64-token window changed the error very little, because the query targets an early, packed token. That run was not designed to test the window.

## Not claimed

- **No faster llama.cpp inference.** The speedup covers one score function in isolation. Model decode also includes value accumulation, softmax, other layers, threading, and the stock path's own SDOT `q8_0` kernels, which were not compared.
- **No longer usable context.** Contexts tested stayed below 4,700 prompt tokens in an 8,192-cell cache, and no run filled the cache or compared maximum context at a fixed memory budget.
- **No general accuracy result.** Recall was tested on 57 synthetic cases (7 in an earlier exploratory run, 50 in the screens above) from one model with single greedy runs. Small Q8 effects, longer contexts and other tasks remain untested.

## Reproduce

```sh
# Standalone: build, unit tests, error report, kernel benchmark (~2 minutes)
scripts/reproduce.sh /tmp/cachefit-repro

# Also rerun the stock held-out and balanced screens (~25 minutes each) with the pinned model;
# llama-cli must report commit 1579b0254
scripts/reproduce.sh /tmp/cachefit-repro --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --cli "$(command -v llama-cli)"
```

The script refuses an existing output directory, records the environment, and writes CSVs and logs. Its standalone measurements do not automatically monitor swap or memory pressure: monitor the machine and stop the run if swapping begins or memory pressure is sustained. The stock runner checks the model checksum and runtime commit, alternates cache order, and monitors swapouts and memory pressure during inference; it also stops a case after ten minutes. Individual screens can be rerun with `python3 experiments/stock/run.py --cases ...`; see [`experiments/stock/README.md`](../experiments/stock/README.md).

## Status

The roadmap's integration step (step 3) was not started. A future integration would have to show that the FP16 window improves accuracy over stock `q8_0` at equal memory, or that a CacheFit kernel beats stock's own `q8_0` path inside llama.cpp. Neither has been shown.

## Stock follow-up

These 2026-12-21 UTC experiments compared stock llama.cpp key caches with FP16 values. Neither mode used CacheFit or a recent FP16 window.

### Controlled CPU timing

On the [Apple M5 Pro workload](../experiments/stock/results/timing/README.md), Q8 reduced median prefill throughput by **25.2%** and increased median decode throughput by **5.8%** relative to FP16. Both phases started at a depth of 1,024 tokens. The benchmark timed 512 prefill tokens and 64 decode tokens separately.

| Stock keys | Median prefill (tokens/s) | Median decode (tokens/s) | Raw runs in execution order |
|---|---:|---:|---|
| FP16 | 402.5 | 108.8 | [First](../experiments/stock/results/timing/0-f16.json), [fourth](../experiments/stock/results/timing/3-f16.json) |
| Q8_0 | 301.0 | 115.1 | [Second](../experiments/stock/results/timing/1-q8_0.json), [third](../experiments/stock/results/timing/2-q8_0.json) |

Each process ran three timed repetitions after warm-up. Percentages use unrounded medians. Repetitions within a process are correlated, and FP16 slowed in the last run. These rates describe this workload only. They demonstrate neither a CacheFit inference speedup nor a window benefit.

### Held-out shift notes

**FP16 failed the reliability gate.** The [frozen protocol](../experiments/stock/operations/README.md) required at least three correct FP16 answers across four short fictional notes. [Both modes scored 1/4](../experiments/stock/operations/results.json) under normalized exact matching with [identical settings](../experiments/stock/operations/metadata.json) apart from key precision. Both chose the wrong dock and ferry time and added a prohibited unit to the correct bakery quantity. Identical answers on this weak baseline cannot establish equivalence.

### Candidate scoring

On the single repetitive development prompt `direct-alder`, the [collector](../experiments/stock/margins/README.md) summed full-vocabulary token log-probabilities for each candidate and subtracted the strongest distractor score from the target score. Both modes favored `3148` over the closest rival, `3184`. The [measured margins](../experiments/stock/margins/scores.json) were **4.778 nats for FP16** and **5.273 nats for Q8**. The [raw token record](../experiments/stock/margins/raw.json) covers one run per candidate and mode using custom chat formatting. This difference cannot establish repeatability or a general accuracy improvement.

### Window-distance screen

The [window-distance screen](../experiments/stock/results/2026-12-21-distance-screen.md) asked whether stock Q8 key errors depend on how far the target fact sits from the question. Its 24 development cases placed one target code and two near-miss decoys in 7,470–7,474-token rendered prompts. The [screening rules](../experiments/stock/README.md#window-distance-cases) were frozen before any run, and each case ran once per mode with greedy decoding.

| Rendered distance (tokens) | 51–55 | 101–104 | 268–273 | 1,037–1,043 | 4,104–4,109 | 6,149–6,166 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 exact | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | **24/24** |
| Q8 exact | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | **24/24** |

**FP16 and Q8 each scored 24/24** in the [archived record](../experiments/stock/results/2026-12-21-distance-screen.json), with no discordant pairs. This is a ceiling result. It shows no distance-dependent Q8 error at this difficulty and cannot rule out smaller Q8 effects that never changed an answer. It is not evidence for or against an FP16 window, which stock llama.cpp lacks. Testing a window would require an integration.

The screen reported per-run CLI throughput in which Q8 prefill was faster than FP16. Those rates are single observations taken while guard polling and prompt logging ran. They contradict the controlled timing study above, which found Q8 prefill 25.2% slower. The controlled timing remains the timing evidence.

The screen ran from 04:32:34Z to 06:21:37Z with the runner after the [guard fix](https://github.com/rao305/CacheFit/pull/37) for #35. That runner keeps one swapout baseline and one memory-pressure history across probes, prompt counting and timed runs, rejects inconsistent CPU placement and cache-size evidence, and confirms that every child process group is empty. The swapout counter stayed at 0. An earlier attempt starting at 04:12Z is excluded: it was stopped after 2 of 48 runs because the guards then had the gaps fixed in #35, and it is marked aborted.

### Linked-fact diagnostic

In the [round-5 development archive](../experiments/stock/results/2026-12-21-linked-distance-diagnostic-5.json), FP16 answered 8 of 12 prompts correctly. Its answers matched the queried project's position in the code list on 10 of 12 prompts. None of the three matched groups passed all four variants, so the [shortcut check](../experiments/stock/README.md#round-5-proposal-for-40--development-diagnostic-only) failed. The result is inconclusive about distance. No held-out screen ran for this task.
