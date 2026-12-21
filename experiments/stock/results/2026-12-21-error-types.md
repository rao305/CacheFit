# Error types in archived stock screens: offline reclassification, 2026-12-21

This reclassifies answers that were already recorded. **No model was run.** It adds no new observations and no statistical power. Each FP16/Q8 pair is still a single greedy run on synthetic, repetitive documents. Only the held-out linked screen is held out; the other screens are development data. The [record](2026-12-21-error-types.json) is generated deterministically by `python3 experiments/stock/sensitivity.py` from the archived result files and case files. The generator checks each case file's SHA-256 against the run metadata and refuses to classify on a mismatch, and a unit test fails if the committed record goes stale.

## Method

`classify_answer` compares normalized whole tokens (the same normalization as `contains_expected`) against three sets of candidate values taken from each case:

- target: the expected answers;
- intermediate: fact values that are not final answers, such as a linked chain's registry key;
- distractor: identifiers containing a digit in each distractor sentence, or a distractor's explicit `values` list.

| Type | Meaning |
|---|---|
| `exact` | strict normalized exact match (the runner's `correct`) |
| `verbose_correct` | contains every target, in order, and no intermediate or distractor value |
| `partial` | contains some but not all of several targets, and nothing else listed |
| `mixed` | contains a target and also an intermediate or distractor value |
| `distractor` | contains a distractor value and no target |
| `intermediate` | contains the target chain's bridge value, with no target and no distractor value |
| `transposed_target` | same characters as a single target in a different order, but not a listed value |
| `other` | none of the above |
| `empty` | no letters or digits |

The rules were written by reading the archived answers, so they are fitted to these screens and were not fixed in advance. `transposed_target` describes what an answer looks like; it does not identify a cause. The matcher is not a semantic judge.

## Result

Counts for each cache mode (FP16 keys / Q8 keys). Types that never occurred are omitted.

| Screen | Pairs | exact | verbose_correct | distractor | intermediate | other |
|---|---:|---:|---:|---:|---:|---:|
| exploratory | 7 | 5 / 3 | 2 / 4 | | | |
| repeat | 7 | 5 / 3 | 2 / 4 | | | |
| direct-distractors | 12 | 12 / 12 | | | | |
| linked-facts | 6 | | | 6 / 6 | | |
| balanced-linked | 16 | 7 / 8 | | 6 / 5 | 2 / 2 | 1 / 1 |
| heldout-linked | 16 | 10 / 11 | | 5 / 4 | | 1 / 1 |

Pairs where the answers or types differ:

- exploratory and repeat, `short-end` and `long-start`: FP16 gave the bare answer, while Q8 gave a full sentence that contains the correct answer (`verbose_correct`). Under strict exact match these count as Q8 failures; they are not recall failures.
- balanced-linked `balanced-glacier`: FP16 gave decoy 2637, Q8 the target 2367.
- heldout-linked `heldout-iqbal`: FP16 gave decoy WC042, Q8 the target WC024.

Every other pair produced the same answer in both modes. No wrong answer was `mixed` or `transposed_target`, and none was empty. The two `other` answers, `balanced-harbor` 1403 and `heldout-okafor` MV048, were identical in both modes and appear nowhere in their documents.

The classifier found one counting error in the [balanced screen write-up](2026-12-20-balanced-linked.md). It said seven of nine FP16 failures copied a decoy code. The record shows six; the other three were the two registry keys and 1403. That document is corrected.

## Interpretation and limits

In these screens, linked-fact failures are mostly decoy copies or stopping at the bridge value. In the exploratory screens, every strict-match "error" in either mode was a verbose correct answer. None of this shows a Q8 recall penalty, and the sample cannot rule out small effects. Error types are categorical. Log-probability margins, which could reveal effects that do not flip an answer, have **not** been measured; see the [README](../README.md#continuous-sensitivity-metrics).
