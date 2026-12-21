# Balanced linked-fact screen — 2026-12-20

Sixteen synthetic documents each require joining two facts: a project's registry key, then that key's storage code. Unlike the [earlier linked-fact screen](2026-12-20-linked-facts.md), each document has two decoy chains split into two sentences, just like the target, and their codes are adjacent-digit swaps of the target code. Target and decoy link positions follow four rotating layouts. Eight raw prompts contain about 2,615 tokens and eight about 4,625, excluding chat-template tokens. Each case ran once with FP16 keys and once with Q8 keys, both with FP16 values, alternating cache order. The cases come from `make_balanced_cases.py` (seed 20261220). The record's fixture and runner checksums match commit `dbbd6d7`, where the [screening rules](../README.md#balanced-linked-fact-screen-rules-fixed-before-running) were committed before running. See the [raw record](2026-12-20-balanced-linked.json).

## Result

| | Exact | Notes |
|---|---|---|
| FP16 keys | 7/16 | |
| Q8 keys | 8/16 | |
| Discordant pairs | 1 | `balanced-glacier`: Q8 correct; FP16 returned decoy 2637 |
| FP16 correct, Q8 wrong | 0 | |

FP16 lies inside the predeclared informative range of 4–14 correct. Under the predeclared rules, this screen shows **no sign of a Q8 recall penalty**. The single discordant pair favors Q8 and is not evidence that Q8 is better. Fifteen of 16 pairs gave identical answers, including identical wrong answers.

## Failure pattern (observed after the run, not predeclared)

| Layout (target links; decoy chains) | FP16 | Q8 |
|---|---|---|
| target 0.05/0.40, before both decoys | 4/4 | 4/4 |
| target 0.10/0.55, interleaved | 3/4 | 3/4 |
| target 0.30/0.85, decoys earlier and interleaved | 0/4 | 1/4 |
| target 0.50/0.90, after both decoys | 0/4 | 0/4 |

Six of the nine FP16 failures copied a decoy code (corrected from "seven" by the [error-type classification](2026-12-21-error-types.md); the parts listed here sum to nine). Two returned the target's registry key instead of a code, and one, `balanced-harbor`, returned 1403, which does not appear in the document. Recall here depends strongly on where the target chain sits relative to the decoys. That layout effect is larger than any cache-format effect observed.

## Resources

The startup probes reported CPU KV allocations of 224 MiB for FP16 and 171.5 MiB for Q8 at 8,192 reserved cells, with zero GPU layers and Flash Attention disabled. Peak process RSS was at most 2,233 MiB for FP16 and 2,181 MiB for Q8. Swap was zero throughout. Median throughput reported by llama-cli was 73.2 prefill and 35.3 decode tokens/s for FP16, and 94.5 and 44.5 for Q8. These are single, unrepeated runs, so they are observations, not speed results. During the second half of this run, a C unit-test build and the kernel CI work ran on the same Mac, which may have perturbed throughput.

## Limitations

Development data, single runs, synthetic templates, 16 cases, and layout confounded with document length cycling. Not held out. A held-out set should use different templates and vocabulary, balance layouts by design, and keep the same decision rules.
