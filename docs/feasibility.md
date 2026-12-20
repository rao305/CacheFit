# Initial stock feasibility screen

This was a preliminary local screen, not a final benchmark or evidence of equivalent model quality.

- Hardware: Apple M5 Pro, 48 GiB, macOS 26.7.3. Swap was zero at recorded checks.
- Model: official Qwen2.5-1.5B-Instruct GGUF Q4_K_M, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
- Runtime: locally installed llama.cpp build 12977, commit `1579b0254`. This was not a pinned source build; its exact binary and dependencies were not archived.
- Settings: 8,192 cache cells, four CPU threads, batch and microbatch 128, no GPU layers or operation offload, Flash Attention off, context shifting off, greedy decoding. The inspection run reported CPU cache buffers and zero model layers offloaded.
- Test: three synthetic, repetitive documents of approximately 4,371 raw prompt tokens each, with the same fact at start, middle or end. Both configurations returned the correct answer in all three cases. This is not a held-out quality evaluation.
- Reported KV allocations: FP16 keys and values 224 MiB; Q8 keys and FP16 values 171.5 MiB, 23.4% less. Separate inspection runs reported those allocations; they do not represent total process memory.
- Peak process resident memory was approximately 2,229–2,231 MiB for FP16 and 2,178–2,179 MiB for Q8. Generation speed ranged 28.5–33.0 and 41.0–41.9 tokens/s, respectively. Each case ran once, FP16 cases first; short outputs and ordering prevent a reliable speed claim.

The raw local runs were originally placed in a temporary directory and are not preserved in this repository. Consequently this note records a finding but is not a fully reproducible benchmark. The next pass must archive fixtures, commands, raw outputs and environment metadata without including model weights or private documents.
