# Linked-fact distractor screen — 2026-12-20

Six synthetic documents each require joining two facts to find a four-digit code. They contain similar codes associated with other entities. Three raw prompts contain about 2,620 tokens and three about 4,460, excluding chat-template tokens. Each case was run once with FP16 keys and once with Q8 keys, both with FP16 values. See the [raw record](2026-12-20-linked-facts.json) for exact prompts, expected codes, outputs, commands and metadata.

Both configurations scored **0/6** strict exact matches and returned the same wrong code in every pair. Each wrong code matched a distractor in its document. This is a failure of the FP16 baseline as well as Q8 for these prompts and settings; it cannot quantify a Q8-specific recall loss. It does not establish that the model cannot solve differently worded linked-fact questions.

The runner's separate startup probes reported CPU KV allocations of 224 MiB for FP16 and 171.5 MiB for Q8 at 8,192 reserved cells, with zero GPU layers and Flash Attention disabled. The inputs occupied fewer cells. The harness stopped if swap appeared or memory pressure was sustained; the run completed, and swap was zero after it finished.

These development cases are a small, deliberately difficult synthetic screen. They were not held out, were run once each, and do not establish a general model accuracy or latency result. Future evaluation needs more distinct tasks that the FP16 baseline solves reliably, predeclared guardrails, and independent held-out cases. A recent FP16 window is still an unproven quality hypothesis.
