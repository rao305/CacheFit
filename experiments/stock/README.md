# Exploratory stock cache evaluation

This compares stock llama.cpp with FP16 keys/FP16 values and Q8_0 keys/FP16 values. It is not a CacheFit kernel and does not establish statistical equivalence or a speed advantage. Cases use synthetic, repetitive filler; their purpose is to exercise the paired workflow and expose obvious regressions, not to serve as a final held-out evaluation.

Prerequisites: macOS on Apple Silicon, Python 3, an installed `llama-cli`, sufficient free memory and disk, and the official [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) Q4_K_M file at revision `91cad51170dc346986eccefdc2dd33a9da36ead9`. Its expected SHA-256 is checked by the runner. Do not commit the model. The runner requires llama.cpp commit `1579b0254` because its output parser depends on that build's CLI format. A commit string is not a complete build pin: binary and library versions can still differ.

```sh
python3 -m unittest discover -s experiments/stock -p 'test_*.py' -v
python3 experiments/stock/run.py --model /path/to/qwen.gguf --output /path/to/new-results-directory
```

For the linked-fact development cases with similar-looking distractors, add `--cases experiments/stock/challenging-cases.json`; for direct retrieval with near-miss distractors, use `--cases experiments/stock/direct-distractor-cases.json`. For balanced linked-fact cases, where every decoy chain is split into two sentences like the target, use `--cases experiments/stock/balanced-linked-cases.json`; `make_balanced_cases.py` regenerates that file deterministically. The runner uses the same allocation and generation settings. These cases are synthetic, not a held-out benchmark.

The output directory must not already exist. The runner takes one `vm_stat` swapout baseline and one memory-pressure sampling history for the whole screen, then probes both cache modes inside that guard. A probe passes only with consistent evidence for the pinned 28-layer model: every offload line reads `0/29`, any per-layer assignment covers all 29 layers on CPU, exactly one `flash_attn = disabled` line, and exactly one CPU KV buffer whose size equals the K and V sizes for the requested types (224 MiB for f16, 171.5 MiB for q8_0 keys); contradictory or duplicate lines are rejected. The runner then saves generated prompts, full CLI stdout and stderr, commands, system metadata, exact answers, strict normalized exact-match scores, a secondary `contains_expected` score (every expected answer appears in order as whole normalized tokens, tolerating explanatory wording but not a semantic judge), reported prompt and decode throughput, and peak process RSS. It alternates cache order across cases. It records swap already allocated at start and stops if the cumulative `vm_stat` swapout count increases, three consecutive two-second pressure samples show under 10% free memory (the count carries across child processes), a timed run exceeds ten minutes, or a probe or prompt-counting `llama-tokenize` call exceeds two minutes; the swapout counter is checked again after every child and once more before the run is marked complete. Every child runs in its own process group. Cleanup sends TERM to the whole group, waits up to two seconds, escalates to KILL, and requires the group to be confirmed empty within five more seconds; `/usr/bin/time` leads the timed group and dies on TERM without forwarding it, so waiting on it alone would miss a prefilling `llama-cli`. A child that exits while leaving processes in its group fails the run. Before each child and at the end, the runner refuses to continue if any process named like the `llama-cli` or `llama-tokenize` binary is already running; it never signals processes outside its own groups. If a run stops early, metadata is marked `aborted` with the reason, `runtime_processes_at_finish`, and `unconfirmed_process_groups` (group IDs whose emptiness could not be confirmed); a hard kill can still leave it marked `running`. Limits: swapouts and pressure are sampled, not continuous, so a short excursion between samples can be missed; process checks match names rather than full paths. Do not publish local paths, private prompts, or other sensitive data without reviewing the artifacts.

The cases contain a short and longer document with facts at three positions and one longer multi-fact question; its second fact is placed at approximately 80% of the document. They are development cases: no final guardrails or held-out accuracy claims are established. Strict exact match may mark a factually correct explanatory answer wrong; inspect full answers as well. Memory monitoring runs during inference and may affect timing. Prompt throughput includes the runtime's reported prompt processing; generation throughput is based on very short answers and should not be treated as a robust decode benchmark. Full tokenized lengths, per-run kernel dispatch, repeated timing, realistic documents, positive controls and evaluation sensitivity require further work.

An earlier exploratory run and its raw record are [available here](results/2026-12-20-exploratory.md). It used the previous runner version, as identified in the record.

A separate [small logit-divergence pilot](results/2026-12-20-kl-pilot.md) explores sensitivity beyond exact answers. It is not a held-out evaluation.

A [Q4 follow-up](results/2026-12-21-q4-repeat.md) repeated the reported divergence and tried a different requested microbatch; it did not establish a cause.

The [linked-fact distractor screen](results/2026-12-20-linked-facts.md) documents where both stock configurations failed. The [direct-retrieval distractor screen](results/2026-12-20-direct-distractors.md) documents where both succeeded.

## Balanced linked-fact screen: rules fixed before running

These rules were committed before the balanced cases were run. The 16 cases are development data, not held out.

- The set is informative only if FP16 scores between 4/16 and 14/16. Otherwise it is too hard or too easy and is used only to recalibrate case design.
- Results report discordant pairs: cases FP16 answered exactly and Q8 did not, and the reverse.
- With 16 single-run pairs, no difference is treated as statistically established. Even 3 FP16-only wins and 0 reverse gives a two-sided sign-test p of 0.25. A pattern of FP16-only wins would only justify a larger, held-out test.

Results: the [balanced linked-fact screen](results/2026-12-20-balanced-linked.md) gave FP16 7/16 and Q8 8/16, with no FP16-correct, Q8-wrong pair.

## Held-out linked-fact set

`heldout-linked-cases.json`, produced by `make_heldout_cases.py` (seed 77031), was generated and committed before any held-out run. It uses names, locker and badge identifiers, question wording and filler sentences that do not occur in the development cases. It keeps the four link layouts and the two lengths, each layout appearing twice at each length. The same rules as the balanced screen apply: the set is informative only if FP16 scores 4–14 of 16, and discordant pairs are reported without claiming significance. The cases have not been tuned on any held-out output.

Result: the [held-out screen](results/2026-12-20-heldout-linked.md) gave FP16 10/16 and Q8 11/16, with no FP16-correct, Q8-wrong pair.

## Counting captured chat prompts

The raw prompt lengths in the archived reports exclude chat templating. For a new run, pass `--tokenizer /path/to/llama-tokenize` to the runner. It captures each rendered prompt in a separate case/mode directory and records its token count, checksum and relative path in each result, along with tokenizer version and checksum in metadata. Both binaries must report the pinned commit. The logs contain full prompt text; review them before sharing. Logging and tokenization add overhead, so do not use this mode to make latency claims. A [two-mode smoke run](results/2026-12-21-token-count-smoke.json) recorded 144 tokens in each mode for one synthetic case.

To count already captured prompt files separately:

```sh
python3 experiments/stock/count_logged_prompts.py \
  --model /path/to/qwen.gguf --tokenizer /path/to/llama-tokenize \
  --output /path/to/new-counts.json /path/to/logged-prompt.txt
```

The tool requires the pinned model checksum and tokenizer commit, records the tokenizer binary checksum and each prompt checksum, and rejects an existing output file. It accepts multiple prompt files with distinct filenames. Associate standalone log filenames with cases in the experiment record: the standalone tool does not infer that mapping. A matching commit is not a complete dynamic-library build pin. Archived runs did not capture rendered prompt logs; do not relabel their raw prompt counts as actual inference counts.

A short local CPU probe with the pinned model and build captured the CLI's rendered Qwen prompt for `Return the word blue.`. Tokenizing the captured bytes with the matching tool gave 34 tokens. A separate server request with the same system and user messages produced a byte-identical logged prompt and reported 34 input tokens in its response. The [probe record](results/2026-12-21-token-count-probe.json) preserves the rendered bytes, token IDs, server usage, settings and environment. This checks one simple prompt, not every case or configuration; special-token handling and byte-level differences matter. No timing or accuracy conclusion is drawn from this probe.

## Source-pinned CPU build

The archived experiments used a Homebrew build; the following creates a separate research build and does not reproduce or replace those archived binaries. On the designated Apple Silicon Mac, with Git, CMake and the Apple command-line tools installed:

```sh
git clone https://github.com/ggml-org/llama.cpp.git /path/to/llama-source
git -C /path/to/llama-source checkout --detach 1579b02545274244eb159d204218d8dfab37baf0
python3 scripts/build_pinned_llama.py /path/to/llama-source /path/to/new-build
```

The helper requires an exact, clean checkout and a new build directory outside it. It builds `llama-cli`, `llama-tokenize` and `llama-perplexity`, explicitly disabling Metal, CUDA, Vulkan, OpenMP fetching and the prebuilt UI. Project libraries are static; system frameworks remain dynamically linked. It records the revision, requested CMake options, local `cc` and CMake versions, and executable hashes in `cachefit-build-provenance.json`; retain `CMakeCache.txt` for effective options and compiler paths. Native CPU tuning, the SDK, compiler environment and system frameworks are not pinned, so identical binaries are not guaranteed. The helper does not download source; it configures and compiles the supplied checkout and runs each built binary to record its version.

A [local build and CPU smoke record](results/2026-12-21-pinned-build.json) documents the tested revision, effective options, linked system libraries, and a single paired FP16/Q8 case. Its CLI and tokenizer can be supplied to the runner with `--cli` and `--tokenizer`; the runner verifies either the original zero-offload message or complete CPU layer assignments. The smoke check is functional validation, not a timing comparison or a re-run of the archived evaluation.

## Continuous sensitivity metrics

`sensitivity.py` adds two metrics that go beyond binary exact-match scoring. The script works offline. A separate collector runs the model to obtain token scores.

**Error types.** `classify_answer` labels a recorded answer `exact`, `verbose_correct`, `partial`, `mixed`, `distractor`, `intermediate`, `transposed_target`, `other` or `empty`. It does this by matching whole normalized tokens against the case's target values, its intermediate (bridge) fact values, and its distractor values. By default the distractor values are the identifiers in each distractor sentence that contain a digit. A distractor can list explicit `values` instead, and natural-language decoys need such a list. To regenerate the [offline classification of the archived screens](results/2026-12-21-error-types.md), or to check that the committed record is current:

```sh
python3 experiments/stock/sensitivity.py           # rewrites results/2026-12-21-error-types.json
python3 experiments/stock/sensitivity.py --check   # exits non-zero if the record is stale
```

**Log-probability margins.** The [CPU collector](../../scripts/collect_margins.py) uses a [standalone llama.cpp client](margins/score.cpp) to score each candidate token given the prompt and the preceding candidate tokens. It uses the full vocabulary, so no top-N bounds are needed. We sum the token log-probabilities without length normalization and subtract the highest distractor sum from the target sum. A positive margin favors the target.

On `direct-alder`, both cache modes favored `3148` over `3184` and `1348`. The [measured margins](margins/scores.json) were **4.778 nats for FP16 keys** and **5.273 nats for Q8_0 keys**, with FP16 values in both modes. The [pilot](margins/README.md) used one repetitive development prompt with custom chat formatting and one run per candidate and mode. It cannot establish a general quality difference, repeatability or a benefit from a recent FP16 window.

## Window-distance cases

CacheFit's only feature beyond stock `q8_0` is the FP16 recent window. [Decision 0001](../../docs/decisions/0001-int8-key-format.md) uses 64 tokens as its worked example. `distance-cases.json` places the target fact at a measured token distance from the end of the prompt, so a screen can ask whether any Q8 key error depends on that distance. Stock llama.cpp has no FP16 window: these cases can show whether stock Q8 errors depend on distance, but **they cannot show that a window helps**. That would require an integration, which the maintainer has not approved.

- **Placement.** A case with `fact_tail_sentences` (and `tail_sentences` on every distractor) puts exactly that many filler sentences between each item and the question. This mode cannot be mixed with fractional `position` values. Existing case files are unaffected, and their prompts are unchanged.
- **Distance.** Distance is the number of tokens from the first token of the target fact to the end of the raw prompt (the `make_prompt` output, before chat templating). It is measured by tokenizing the prompt and the text before the fact, then subtracting. The generator fails if the prefix tokens are not a prefix of the full tokenization. Chat templating adds 4 or 5 tokens after the raw prompt with the pinned Qwen template, depending on whether the trailing newline survives. Pass `--tokenizer` to the runner to record the rendered prompt.
- **Design.** There are 24 direct-retrieval cases, four in each of six bins: `inside` (raw distance ≤ 51, so the whole fact stays inside a 64-token window for the first eight generated tokens even after the template suffix), `outside-1.5w` (≥ 96), `outside-4w` (≥ 256), `far-1k`, `far-4k` and `far-6k`. Every case has 440 filler sentences, which gave 7,441–7,445 raw prompt tokens, inside the 8,192-cell context. Two near-miss decoys, whose codes swap two adjacent digits of the target code, sit two and four filler sentences before the target in every bin, so the target's layout relative to its decoys stays the same. In the `inside` bin the target is inside a 64-token window and both decoys are outside it.
- **Provenance.** `distance-cases-provenance.json` records the seed, bins, tokenizer version and checksum, model checksum and case-file checksum. To regenerate (about one CPU-minute of tokenization, no inference):

```sh
python3 experiments/stock/make_distance_cases.py --tokenizer /path/to/llama-tokenize --model /path/to/qwen.gguf
```

**Screening rules, fixed before any run.** These are development cases, not held out.

- Run `run.py --cases experiments/stock/distance-cases.json --tokenizer /path/to/llama-tokenize` on the designated Mac with the existing guards. Report exact and `contains_expected` scores and the error types from `sensitivity.py` for each bin and mode, plus every discordant pair.
- The [direct-distractor screen](results/2026-12-20-direct-distractors.md) was 12/12 in both modes at shorter lengths, so a ceiling result is likely. If both modes score at least 23/24, the result is reported as no distance-dependent Q8 error at this task difficulty. It must not be called evidence for or against a window.
- With four cases per bin, no difference is treated as established. Q8-only failures (FP16 correct, Q8 wrong) concentrated in one bin would justify only a larger, held-out test. If they appear only beyond the window, a 64-token window could not address them for this task. If they appear inside it, a window remains plausible but untested.
- At the archived roughly 90 prefill tokens/s, the 48 runs would take more than an hour. That is an estimate, not a measurement.

Result: the [guarded screen](results/2026-12-21-distance-screen.md) gave FP16 24/24 and Q8 24/24 exact, with rendered distances of 51–55 to 6,149–6,166 tokens. It reached the ceiling, so it shows no distance-dependent Q8 error at this difficulty and says nothing about a window. The analysis tool is `analyze_distance_screen.py`. Its per-run CLI throughput (Q8 prefill faster) is single observations taken with guard polling and contradicts the [controlled timing](results/timing/README.md), which found Q8 prefill 25.2% slower; the controlled timing remains the timing evidence. An earlier attempt starting at 04:12Z was stopped after 2 of 48 runs because the guards then had the gaps fixed in #35; it is marked aborted and excluded.

Limitations: the filler is the same repetitive synthetic text as the earlier screens (realistic documents are tracked separately in #24); there is one model, one task type and one decoy layout; and the bins were tuned on raw-prompt distances, with rendered distances (raw plus 5 tokens in every case) checked only afterwards.

## Harder linked-fact distance screen (rules frozen before any model run)

The [window-distance screen](results/2026-12-21-distance-screen.md) hit the ceiling. This screen (#40) asks the same question with a task that previously left FP16 in the mid-range: does a stock Q8 key error depend on how far the answer is from the question? **Stock llama.cpp has no FP16 recent window, so no result here can show a window benefit.**

**Design.** `make_linked_distance_cases.py` builds balanced linked-fact cases: Project → registry key (T1) → storage code (T2). Two decoy chains (A and B) have their own keys, and their codes swap two adjacent digits of the target code. The fixed order is `T1 A1 B1 A2 T2 B2`, with 12 filler sentences between neighbours. All round-4 documents contain 126 filler sentences. Move the block as a unit, measuring from the start of T2 to the end of the raw prompt with the pinned tokenizer. The analyzer re-measures both links on the captured chat-templated prompt.

- `near` puts the final block item directly before the question (zero trailing filler).
- `mid` and `far` use the smallest trailing filler count reaching 750 and 1,250 raw T2 tokens respectively.
- The generator checks raw length plus a 37-token template allowance against a 2,280-token rendered planning ceiling. Preserve room for 32 answer tokens in the 8,192-cell context.

**Offline lengths.** Across the 84 cases the pinned tokenizer measured 2,214–2,222 raw tokens and raw T2 distances of 244–249, 750–768 and 1,251–1,252. To check the chat overhead without inference, take the prefix and suffix around the round-2 Selfir prompt (strip the raw prompt’s final newline) from its hash-verified FP16 prompt log. Apply the same wrapper to each new prompt and count again. This yields 2,243–2,251 tokens (+29), with T2 distances of 249–254, 755–773 and 1,256–1,257. The live pilot must still check its own logs.

**Splits.** Development cases (`linked-distance-dev-cases.json`, seed 4001, 4 per bin) and held-out cases (`linked-distance-heldout-cases.json`, seed 4002, 24 per bin) use disjoint project names, registry keys, storage codes and seeds, including names, keys and codes in the decoy chains. Neither split reuses project names from earlier case files. Both share the template, filler and generator, so that pilot calibration carries over. `linked-distance-provenance.json` records the tokenizer, model and case checksums.

**Frozen procedure.**

1. **Development pilot (FP16 only).** Run `run.py --cases experiments/stock/linked-distance-dev-cases.json --tokenizer ... --key-types f16`, then `analyze_linked_distance.py --mode pilot`. The calibration gate passes if FP16 scores 3–9 of 12. If it does not, only the development difficulty may change (block gap, filler count or bin limits), and that change is regenerated for both splits and re-frozen in a merged PR before another pilot. Held-out cases are never run before the gate passes.
2. **Time budget.** Keep the original limit of 144 times the median FP16 case wall time from `/usr/bin/time -l` at or below 9,900 seconds (2.75 hours, 68.75 seconds per case). Also require the round-4 sustained projection below to pass. Failure of either budget check blocks the screen and requires reduction and re-freezing.
3. **Held-out screen.** Run `run.py --cases experiments/stock/linked-distance-heldout-cases.json --tokenizer ...` (both modes, alternating order), then `analyze_linked_distance.py --mode screen`. Only one screen is run; a partial directory is never resumed.
4. **FP16 reliability gate.** The held-out FP16 score must be 18–54 of 72, and 3–21 of 24 in every bin. If it is not, no conclusion about distance dependence is drawn.
5. **Analysis.** For each bin, compute an exact two-sided sign test on discordant pairs (FP16 correct and Q8 wrong, versus the reverse), significant at the Bonferroni threshold of 0.05/3. Also report an overall sign test.
   - A distance-dependent Q8 deficit is reported only if at least one bin, but not every bin, shows significantly more FP16-only-correct pairs.
   - A significant deficit in every bin is reported as distance-independent.
   - Otherwise the result is "not detected".
   - Exact and `contains_expected` scores, error types, every discordant pair and the rendered T1/T2 distances are archived.

These bin labels describe screening evidence only. Each sign test asks whether the two discordant directions balance within one bin. A significant result in one bin and a nonsignificant result elsewhere can reflect different discordance counts or sampling noise. Establishing a cache-mode × distance interaction would require a direct comparison of effects across bins. Significance in every bin likewise does not establish equal effects.

**Round-4 sustained budget.** Let `L` be the larger of the maximum rendered pilot length and the offline maximum of 2,251 across both splits, `F` the smaller of 45 and the median prefill tokens/s of the final five FP16 cases in execution order, and `Q = F × 33/45`. Require `L ≤ 2280` and `72 × (L/F + L/Q + 6) ≤ 9900` seconds, without rounding. Allow three seconds per invocation for startup, decoding and other overhead. At 2,280 tokens and 45/33 tokens/s this estimates 9,055 seconds (2.52 h) for the screen. The 45 cap is below round 3's slowest 47.7 tokens/s. Q8 throughput is an assumption for budgeting. The [controlled benchmark](results/timing/README.md) used different settings and measured a 25.2% Q8 prefill reduction there. Neither rate nor the overhead is guaranteed for a full screen.

**One development pilot after merge.** Verify the clean freeze revision, both case hashes, pinned GGUF and tokenizer, and the CLI and runner hashes against the round-3 record on the idle M5 Pro. Use stable power, record power/charge, background load and thermal warnings at the endpoints, and keep the existing low-overhead guards. Use a fresh output directory. From the repository root with the verified paths in the environment, run

```sh
stock=experiments/stock
cases="$stock/linked-distance-dev-cases.json"
caffeinate -i python3 "$stock/run.py" --cases "$cases" --model "$MODEL" --cli "$CLI" \
  --tokenizer "$TOKENIZER" --key-types f16 --output "$RUN" &&
python3 "$stock/analyze_linked_distance.py" "$RUN" --mode pilot --cases "$cases" \
  --model "$MODEL" --tokenizer "$TOKENIZER" --output "$RECORD"
```

The analyzer archives the exact-score verdict (`gate_passed`), both budget verdicts (`budget.median_passed`, `budget.sustained_passed`) and their conjunction (`all_passed`). Archive the redacted result and report all three before any held-out decision. Stop and escalate on an abort, missing evidence or any failed check. Preserve aborted runs and cleanup status. Never resume a partial run. This pilot does not authorize a held-out run.

**Calibration log.**

- **Round 1** (frozen in #41): order T1 A1 B1 T2 A2 B2. The FP16 development pilot ([record](results/2026-12-21-linked-distance-pilot-1.json), status complete, swapouts 0 to 0) scored **12/12**, which is the ceiling, so the gate failed. No held-out case was run.
- **Round 2:** order A1 T1 B1 A2 T2 B2. The target code now sits between the two decoy codes.
  - **Why the order changed:** earlier development data justified it. The round-1 interleaved layout had scored 7/8 for FP16 across the balanced and held-out linked screens, so lengthening the gap or the document would probably have stayed at the ceiling. The two layouts that end with the target code had scored 0/4 each, which is the floor.
  - **Deviation from the rule above:** the round-1 rule named only gap, filler count and bin limits as adjustable. Block order is recorded here as a development-only change, made before any held-out run.
  - **Unchanged:** gap, filler count, bins, gates, analysis and splits. Both splits were regenerated with the same seeds.
  - **Runs before the held-out screen:** a new FP16 development pilot must pass the 3–9/12 gate first.
  - **Split correction for #40:** review found 29 registry-key values shared by the two splits. The generator now replaces conflicting held-out keys using a separate deterministic random stream, preserving the development case file and the held-out project names and storage codes. Both case files were regenerated with the pinned tokenizer before the held-out screen.
  - **Round-2 pilot** (frozen in #42 and #43, `c0fb84d`): the FP16 development pilot ([record](results/2026-12-21-linked-distance-pilot-2.json), status complete, swapouts 0 to 0) scored **12/12** again, 4/4 in every bin, with rendered T2 distances of 250–253, 1,507–1,510 and 3,013–3,015 tokens. That is the ceiling, so the gate failed. The time budget passed: the median `/usr/bin/time` real time was 56.23 s (55.35–57.00 s), or 2.25 h for 144 runs. The Mac ran on battery (66% to 57%) under `caffeinate -i`. No held-out case was run. Moving the target code between the decoys did not make the task harder, so another development-only change and re-freeze is needed before any held-out screen.
- **Round 3:** both 230-sentence development pilots scored 12/12, including all three distance bins in round 2. Raise the filler count from 230 to 260 to test whether a longer document makes it harder to retrieve the two linked facts. Round 2's 56.23 s median left 12.52 s under the 68.75 s/run budget. The new pilot must measure whether the extra filler lowers the score and still fits the time budget.
  - Filler count is a permitted calibration change. Round 3 keeps the block order, gap, bin rules, names, keys, codes, seeds, score and time gates, and analysis from round 2. The prior pilot records remain archived above.
  - **Round-3 pilot** (`c3b7397`): the FP16 development pilot ([record](results/2026-12-21-linked-distance-pilot-3.json), status complete, swapouts 0 to 0) failed both gates. **Score:** 11/12 (near 3/4, mid 4/4, far 4/4), outside 3–9. The one miss, `linked-dev-selfir` (near), answered the intermediate registry key `R39` instead of the storage code. Rendered T2 distances were 249–253, 1,506–1,508 and 3,013–3,015 tokens, with rendered prompts of 4,488–4,494 tokens. **Time:** the median `/usr/bin/time` real time was 85.19 s (67.16–95.02 s), or 3.41 h for 144 runs, over the 2.75 h limit. Runs slowed steadily in execution order (67.16 s first, about 92–95 s for the last five). User CPU time rose with them (265 s to 375 s), and prefill throughput fell from 67.5 to 47.7 tokens/s. Lower per-core speed is plausible. The cause was not measured, and background activity cannot be excluded. The Mac was on AC power (84% to 95%) under `caffeinate -i`, with no thermal or performance warning recorded afterwards. Even the fastest run was close to the 68.75 s/run budget. No held-out case was run.

- **Round 4 (development-only decision).** Rounds 1–3 scored 12, 12 and 11 of 12. The extra filler in round 3 barely changed T2 distances. The only miss returned an intermediate key on the first, near case. The slowdown occurred later, with a final-five median of 49.0 prefill tokens/s. Lower effective CPU speed is plausible, but the cause is unknown.
  - **Approved layout deviation.** All three pilots so far listed project and code associations in matching order. Round 4 moves T1 ahead of A1, so the first project corresponds to the second code. This breaks a possible positional shortcut and increases the T1–T2 gap from 36 to 48 filler sentences. We do not know whether the model used that shortcut. Block order goes beyond the original gap, filler and bin adjustments.
  - **Budget reduction.** Shorten 260 sentences to 126 and reduce the mid/far limits from 1,500/3,000 to 750/1,250. This preserves 24 pairs per bin and the existing gates and power calculation at the cost of narrower distance coverage. Results cannot address the former 3,000-token range. Shortening might also make retrieval easier. Reusing development identities and changing length alongside order limits causal interpretation. The earlier three pilot records remain unchanged.
  - **Round-4 pilot** (`0a43117`): the FP16 development pilot ([record](results/2026-12-21-linked-distance-pilot-4.json), status complete, swapouts 0 to 0) scored **0/12** (0/4 in every bin), so the score gate failed (`gate_passed` false). Both budgets passed: the median `/usr/bin/time` real time was 25.79 s, a 3,714 s (1.03 h) projection (`budget.median_passed` true), and the sustained projection was 8,945 s at 2,251 planning tokens, with the measured final-five median of 86.2 prefill tokens/s capped at 45 (`budget.sustained_passed` true). `all_passed` is false. Every answer was the A2 decoy code, the first code in the block, which pairs by position with the first-listed project (T1). This fits the model using block position rather than the registry key. It does not prove that the earlier 12/12 scores came from the same shortcut. Rendered T2 distances were 250–253, 756–772 and 1,256 tokens, with rendered prompts of 2,243–2,249 tokens. The Mac was on AC power with no thermal or performance warning. No held-out case was run.

**Power note** (`analyze_linked_distance.py --power`, exact enumeration). The calculation assumes FP16 is correct on half the pairs and that Q8 recovers 5% of the FP16 failures. Detecting a per-bin deficit at α = 0.05/3 with 24 pairs needs, for example, at least 7 discordant pairs all going against Q8. The probability of detection, given the fraction of FP16-correct answers that Q8 loses in that bin, is:

| Q8 loses this share of FP16-correct answers in a bin | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| Probability the bin is flagged | 0.015 | 0.25 | 0.62 | 0.87 |

**The design can detect only large, concentrated effects.** Losing roughly three quarters of the FP16-correct answers in one bin is detected about 60% of the time. It cannot detect Q8 effects of the size suggested by earlier screens, where Q8 was never worse on any pair; a "not detected" result is therefore weak evidence of absence. The overall test across 72 pairs at α = 0.05 has a power of 0.31 for a uniform 20% loss.

### Round 5 proposal for #40 — development diagnostic only

**Decision to make before any new screen.** Does the answer change correctly when either link is changed while the three code strings stay fixed? The round-4 screen inputs and the four pilot records remain unchanged. This separate fixture cannot qualify a held-out screen.

**Development evidence.** Read the stored answers against the code sentences in document order, with positions numbered from one.

| Pilot | Queried project position | Correct code position | Observed FP16 choices | Exact |
|---|---:|---:|---|---:|
| 1 | 1 | 1 | first × 12 | 12/12 |
| 2 | 2 | 2 | middle × 12 | 12/12 |
| 3 | 2 | 2 | middle × 11, key R39 × 1 | 11/12 |
| 4 | 1 | 2 | first × 12 | 0/12 |

Choosing the code at the queried project's rank predicts 47/48 answers. Choosing the fact three slots later is equivalent in all four layouts. Even “first if queried first, otherwise middle” fits equally well because the target was never third. Always first, middle and last predict 24, 23 and zero answers respectively. Correctly joining the two facts predicts 35. These are descriptive agreements over repeated identities. Length and order changed together in round 4, and the records cannot identify the internal mechanism.

**Matched changes.** Take the first development case in each bin in the pinned round-4 order (Selfir, Valgor, Lumpel). Each yields four separately run prompts. Cross the queried project's position (first or second) with its correct code position (first or second). The two independent edits are:

1. Exchange only the first two project **names** while leaving the project lines' keys fixed.
2. Exchange only the first two code lines' **keys** while leaving all three code strings in place.

Each edit alone flips the answer. The question, filler, absolute slots and third chain stay fixed within a quartet. The generator compensates for the runner's ID-based filler rotation. Each bin gets the same four combinations, interleaved in execution order. Each original round-4 prompt occurs once. This intentionally departs from a single fixed target order, two adjacent-swap decoys relative to every new answer, and four distinct identities per bin. The original central code (one adjacent swap from both others) is now correct only half the time. All names, keys and codes come from seed 4001 development inputs, with no new draws or changes to the disjoint seed 4002 split.

**Distances and cost.** Keep 126 filler sentences and gap 12. Anchor the block by the original second code's tail. The first code lies farther from the question, so applying the minimum-tail search separately to each target would move the whole block and reveal the intervention. Both code positions meet the original bin minima. Under the pinned tokenizer and the round-2 chat wrapper described above, the offline lengths and distances are:

| Bin | Raw / wrapped length | Wrapped T1 distances | Raw T2 distances | Wrapped T2 distances |
|---|---|---|---|---|
| Near | 2,219 / 2,248 | 888, 1,099 | 245, 461 | 250, 466 |
| Mid | 2,217 / 2,246 | 1,407, 1,620 | 767, 980 | 772, 985 |
| Far | 2,214 / 2,243 | 1,891, 2,104 | 1,251, 1,464 | 1,256, 1,469 |

These are vocabulary-only checks. A future pilot must still measure captured logs. Compare layouts within bins. The distance ranges do not overlap, but identity and distance are confounded with just one source per bin. No distance inference or twelve-independent-trial significance test is justified.

**Prespecified decision.** Archive the selected slot or null on every row, agreements with first, middle, last and ordinal rules, and the fully correct quartets. Within each bin, each project position appears with two different correct codes. Any deterministic function of bin and queried position gets at most two of four, even if it chooses a different mapping in each bin. A rule that ignores either intervention also gets at most two. The ordinal rule alone gets 6/12 and passes the original score gate. It would also pass the old FP16 reliability limits if reproduced at half accuracy in each held-out bin.

Require **all four strict matches in at least two of three bins** to replicate correct responses to both edits on two source documents. Keep this check distinct from the unchanged 3–9/12 calibration gate and the median and sustained budget checks above. Their conjunction can pass only at 8 or 9 correct. Even 9 with a 4/3/2 split fails the diagnostic. A ceiling with three perfect quartets passes the diagnostic but fails calibration. Record both outcomes. This is a conservative falsification check for fixed position rules. Guessing, run-order effects or other content shortcuts can still mimic success. Prior exposure and repeated tuning on these identities limit generalization.

**Reproduction.** From `experiments/stock`, regenerate with `python3 linked_distance_diagnostic.py` and compare stdout byte-for-byte with `linked-distance-diagnostic-cases.json` (SHA-256 `b23c618cd091323dd1cbfd92e37aef6f3352a814ead9f49315b8d1e214ad696d`). The source file hash is checked by the generator. Use the model and tokenizer pins in `linked-distance-provenance.json` and the unchanged round-4 CLI and runner pins. After separate approval and a merged freeze only, use the guarded FP16 command above with the diagnostic file and analyzer `--mode diagnostic`. Abort and archive under the existing guards. Stop for review for **every** outcome.

If the shortcut check fails, retire this task for distance claims unless independent evidence supports a different design. If it passes, review a fresh, independently sampled screen with balanced layouts in every bin and its own shortcut check, power calculation and freeze. Do not reuse these correlated quartets as independent pairs or run the fixed round-4 held-out file.

**Round-5 result** (`b5690f6`, [record](results/2026-12-21-linked-distance-diagnostic-5.json), status complete, swapouts 0 to 0). The shortcut check **failed**: no quartet was fully correct (near 3/4, mid 2/4, far 3/4), against the required two. The strict score was 8/12, which passes the 3–9 calibration gate, and both budgets passed (median 25.11 s, 3,616 s projection; sustained 8,945 s). `all_passed` and `screen_authorized` are false. Every quartet missed the variant whose first-listed project maps to the second code (`p1c2`), answering the first code each time. The mid quartet also missed `p2c1`, answering the second code. The selected code slot agreed with the ordinal rule on 10/12 rows, with always-first on 8, always-middle on 4 and always-last on 0. These are three matched development sources, not independent trials, and say nothing about distance. Per the prespecified rule, this task is retired for distance claims unless independent evidence supports a different design. No held-out case was run.
