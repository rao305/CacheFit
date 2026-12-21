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
