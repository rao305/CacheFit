# Window-distance screen: stock FP16 vs Q8 keys, 2026-12-21

**Stock llama.cpp has no FP16 recent window, so this screen cannot show any benefit from such a window.** It asks only whether stock Q8 key errors depend on how far the target fact is from the question. The [record](2026-12-21-distance-screen.json) contains settings, provenance, per-run answers, rendered distances, error types, raw stderr, stdout checksums with answer tails, and commands.

## Setup

- **Cases:** the 24 cases of [`distance-cases.json`](../distance-cases.json), from #26 / PR #29. The screening rules were frozen there before any run and were not changed. Each case is a direct-retrieval question with two near-miss decoys, two and four filler sentences before the target, whose codes swap two adjacent digits of the target code. All prompts are the same length; only the target's position varies. These are development cases.
- **Runtime:** Homebrew `llama-cli` and `llama-tokenize` at commit 1579b0254. The pinned Qwen2.5-1.5B-Instruct Q4_K_M model was checked by SHA-256.
- **Machine:** Apple M5 Pro, CPU only, zero GPU layers.
- **Settings:** 8,192 cells, batch and microbatch 128, 4 threads, Flash Attention off, FP16 values, temperature 0, seed 42, at most 32 generated tokens.
- **Run:** one greedy run per case and mode, with cache order alternating by case. It used `run.py` after the guard fix in #37 (ead4d13).
- **Probes:** strict probes reported CPU KV buffers of 224 MiB for FP16 (112 MiB keys) and 171.5 MiB for Q8 (59.5 MiB keys). The same probes had passed in a probe-only check against real logs before the screen started.
- **Guards:** the run went from 04:32:34Z to 06:21:37Z with status `complete`. The swapout counter was 0 at start and 0 at finish, and no runtime processes or unconfirmed process groups were left. No other inference ran on the Mac.
- **Excluded attempt:** an earlier attempt (04:12:46–04:17:47Z) was stopped after 2 of 48 runs because the guards then had gaps (#35). It is marked aborted and is not used.

## Rendered distances

Rendered distance is measured on the captured chat-templated prompt, from the target fact's first token to the end of the prompt. In every case it is the raw distance plus 5 tokens. Rendered prompts were 7,470–7,474 tokens.

| Bin | Rendered distance (tokens) | Inside 64 tokens for the first 8 generated tokens |
|---|---|---|
| inside | 51–55 | yes |
| outside-1.5w | 101–104 | no |
| outside-4w | 268–273 | no |
| far-1k | 1,037–1,043 | no |
| far-4k | 4,104–4,109 | no |
| far-6k | 6,149–6,166 | no |

## Result

| Bin | FP16 exact | Q8 exact |
|---|---:|---:|
| inside | 4/4 | 4/4 |
| outside-1.5w | 4/4 | 4/4 |
| outside-4w | 4/4 | 4/4 |
| far-1k | 4/4 | 4/4 |
| far-4k | 4/4 | 4/4 |
| far-6k | 4/4 | 4/4 |
| **Total** | **24/24** | **24/24** |

All 48 answers were the bare target code, so `contains_expected` is also 24/24 in each mode. Every answer is error type `exact`. There are no discordant pairs and no failures in either mode.

Under the frozen rules, both modes scored at least 23/24. The screen therefore shows **no distance-dependent Q8 error at this task difficulty**. That is a ceiling result. It is not evidence for or against an FP16 window, and it cannot rule out small Q8 effects that never flip an answer. The task was easy enough that neither mode failed, as the [direct-distractor screen](2026-12-20-direct-distractors.md) predicted.

## Resources (observations, not timing results)

- **Peak RSS:** at most 2,251 MiB for FP16 and 2,200 MiB for Q8.
- **Throughput (median, as reported by llama-cli):** prefill 48.0 tokens/s for FP16 and 69.2 for Q8; decode 23.1 and 31.4.
- **Why these are not timing results:** each was measured once, with guard polling and prompt logging running. The CLI also reports throughput differently from the [controlled timing](timing/README.md). The difference also contradicts that timing study, which found Q8 prefill slower in its workload.

## Limitations

- One model, one task type and one decoy layout, with single greedy runs.
- The filler is repetitive synthetic text.
- Four cases per bin, and only distances up to about 6.2K tokens.
- Distance bins were tuned with raw-prompt tokens. Rendered distances were checked afterwards.
- A harder task would be needed to see whether Q8 errors depend on distance.
- Testing whether a window helps would require an integration, which the maintainer has not approved.
