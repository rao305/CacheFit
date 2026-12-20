# Architecture and measurement principles

This is a proposed architecture, not implemented functionality.

1. A standalone cache stores recent FP16 keys and older block-quantized INT8 keys, with FP16 values. Its layout, scale, rounding, padding, allocations, transitions, and supported shapes must be explicit.
2. Portable C, NEON intrinsics, and AArch64 assembly score identical packed inputs. The optimized implementation must match the compressed reference; a separate FP16 comparison measures quantization error. Do not materialize a full decompressed old-key cache.
3. Only after a decision gate, an opt-in integration may target one pinned llama.cpp CPU attention path. It must preserve positional transforms, masks, grouped-query mapping, cache positions and fallbacks, and prove dispatch and real allocated savings.
4. A static portfolio replay may present recorded results. It does not run the kernel in the browser.

Measure allocated KV buffers, metadata, reserved capacity, scratch and peak process memory separately. Distinguish prefill and decode; exclude swapping from performance claims. Compare stock FP16, stock Q8 keys with FP16 values, and equivalent CacheFit implementations at fixed context and, where practical, fixed cache budget. A score microbenchmark does not prove a faster model or longer useful context. Freeze evaluation criteria on development data before final held-out runs.
