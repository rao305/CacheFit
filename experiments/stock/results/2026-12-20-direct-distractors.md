# Direct-retrieval distractor screen — 2026-12-20

Twelve synthetic documents each state one target code and several near-miss distractor codes for other entities; the question asks for the target directly, with no linking step. Six raw prompts contain about 2,585 tokens and six about 4,430, excluding chat-template tokens. Each case was run once with FP16 keys and once with Q8 keys, both with FP16 values, alternating cache order across cases. See the [raw record](2026-12-20-direct-distractors.json) for exact prompts, expected codes, outputs, commands and metadata. The fixture and runner checksums in the record match `direct-distractor-cases.json` and `run.py` at commit `9dd4819`.

Both configurations scored **12/12** strict exact matches. Together with the [linked-fact screen](2026-12-20-linked-facts.md), where both scored 0/6, this brackets the baseline: direct lookup is too easy and the linked-fact prompts too hard to reveal a Q8-specific recall difference. Neither screen detected one.

Startup probes reported CPU KV allocations of 224 MiB for FP16 (112 MiB keys) and 171.5 MiB for Q8 (59.5 MiB keys) at 8,192 reserved cells, with zero GPU layers and Flash Attention disabled. Peak process RSS was at most 2,231 MiB for FP16 and 2,181 MiB for Q8. Swap stayed at zero throughout.

Reported llama-cli throughput medians were 74.3 prefill / 36.3 decode tokens/s for FP16 and 96.2 / 45.0 for Q8. Each figure comes from one unrepeated run per case on a shared desktop session, so it is an observation, not a speed result.

Limitations: the documents reuse filler and distractor templates, target position and distractor order are entangled, cases were run once, and none are held out. A useful Q8 comparison still needs balanced cases between these two difficulty levels that FP16 solves reliably but not trivially, and a separate held-out set.
