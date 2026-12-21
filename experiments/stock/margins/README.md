# Full-vocabulary development pilot

Freeze before running. Use only direct-alder, the first existing
[development case](../direct-distractor-cases.json). Score the four ASCII
digits of 3148 against the two printed alternatives 3184 and 1348. Use
the same [model](../README.md) for FP16 and Q8_0 keys with FP16 values.
No held-out case, sampling, seed, stop token, length normalization or
generated-answer accuracy. A positive margin means the reference gets
more probability than either listed rival. Report Q8 minus FP16 in nats
without a decision threshold or generalization to other prompts.

Use a minimal explicit ChatML user turn around run.make_prompt followed
by an assistant header ending in a newline. No system message, extra
space or automatic special tokens. Parse embedded special markers.
Reject a candidate if tokenizing the concatenation changes the prefix.
This custom rendering can differ from prior CLI runs.

Each candidate gets a fresh process. Feed the prompt in batches of up
to 128. Score the first digit from the final prompt position, then feed
each preceding gold digit at its absolute position to predict the next.
For every token retain its logit z, maximum logit m and the sum S of
exp(logit − m) over the entire vocabulary. Sum z − m − ln(S) over digits,
then subtract the largest distractor sum from the target sum. Here
“exact” means uncensored, subject to floating point and quantization.

## Reproduce on the designated idle Mac

Use a clean llama.cpp checkout and a new external build as described in
[the pinned build record](../results/2026-12-21-pinned-build.json).
From repository root run

```sh
python3 scripts/build_pinned_llama.py "$SOURCE" "$BUILD"
python3 scripts/collect_margins.py "$SOURCE" "$BUILD" "$MODEL" /tmp/new-margins
```

The collector checks source, CMake flags, model SHA-256 and machine,
links a standalone client against local static libraries and records
their hashes. It trusts the local build directory. No llama.cpp patch.
Context 8192, four threads, CPU only, flash attention disabled. The
stock timing guard rejects nonzero swapouts or abnormal memory pressure
before, every half second during and after each child. Inspect local
stderr logs before publishing. No model or executable belongs in Git.

## Measured 2026-12-21 UTC

Protocol and collector frozen in d92da41. Six independent guarded
executions on Apple M5 Pro, FP16 first. The [raw record](raw.json)
includes model, source and build provenance. Each stdout starts with
vocabulary size (151936), then 2593 prompt IDs, then one row per
digit (ID, z, m, S). [Scores](scores.json) retain the token contributions.

| Keys | 3148 | 3184 | 1348 | Margin (nats) |
|---|---:|---:|---:|---:|
| FP16 | −0.024305 | −4.802275 | −11.688089 | 4.777970 |
| Q8_0 | −0.008055 | −5.281346 | −12.273523 | 5.273291 |

Both favored 3148. The Q8 margin was 0.495321 nats larger against
the same closest competitor, 3184. This is one repetitive development
prompt with a single observation per configuration. It cannot establish
a quality improvement, stability across runs or a recent-window effect.

The pinned llama-tokenize tool with --offline --no-bos --stdin --ids
matched all 2597 IDs for each concatenation. The loader reclassified
control-like token 128247, absent from the scored sequences. The
vocabulary-only tokenizer warned of a zero training context. Actual
inference reported 32768 training positions, 8192 configured cells,
flash attention disabled and CPU KV buffers of 224 and 171.5 MiB
respectively. Zero swapouts and no pressure guard trips. These are
conditional scores with no latency or peak RSS claims.
