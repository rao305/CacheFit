# Operational recall protocol

Development only: the [direct screen](../results/2026-12-20-direct-distractors.md)
gave both modes 12/12 while the linked screen gave both 0/6. To probe the
middle, require resolving revisions, scope or conditional instructions
within a single document. Use four new fictional shift notes written for
this study, without repeated padding. Keep both target halves and cache
orders represented equally. This tests short-document selection only.

Freeze before execution: one greedy seed-42 run per case and mode using
the stock runner, pinned CPU build and model from the parent README.
Use run.matches normalized exact answer only. Report every answer and
both directions of paired changes. Flag any FP16 success lost under Q8
even if another case improves. Treat fewer than three FP16 successes as
insufficient baseline reliability and perfect scores in both as ceiling.
No equivalence claims, tuning, replacement cases or selective retries.
Reject incomplete pairs, different rendered prompt hashes, context overflow,
swapouts, sustained memory pressure or runtime failure. Preserve failures.

## Held-out run, 2026-12-21 UTC

Protocol and cases frozen in 4b79fd8. From experiments/stock, with BIN
pointing at the verified build's bin directory, reproduce with

```sh
python3 run.py --cli "$BIN/llama-cli" --tokenizer "$BIN/llama-tokenize" \
  --model "$MODEL" --cases operations/cases.json --output /tmp/new-screen
```

| Document | Rendered tokens | Expected | FP16 and Q8 answers |
|---|---:|---|---|
| Freight | 219 | Birch | East approach |
| Gallery | 226 | amber | amber |
| Ferry | 232 | 18:35 | 19:10 |
| Bakery | 251 | 240 | 240 grams |

Both scored 1/4. Zero paired gains and zero losses. **The FP16 baseline
failed the reliability threshold**, so this cannot establish Q8 safety.
Both confused a route with a dock and selected the passenger-only sailing.
Both supplied the correct quantity with a prohibited unit. No rescoring.
These short synthetic cases provide no long-context evidence.

[Metadata](metadata.json) records the pinned runtime, CPU allocation probes
and zero swapouts. [Results](results.json) includes commands, peak RSS,
throughput and matching rendered prompt hashes per pair. Temporary log
paths describe local execution only. Very short completions and monitoring
make these rates unsuitable for comparing speed.
