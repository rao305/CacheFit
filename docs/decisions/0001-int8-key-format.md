# 0001: Packed INT8 key format for the standalone reference

Status: accepted for the standalone milestone (issue #4). This is not an integration commitment.

## Decision

- **Scope:** one attention head. Multiple heads and grouped-query mapping use one cache per head and are deferred to integration.
- **Blocks:** 32 key elements per block along the head dimension. A partial last block is zero-padded to 32 bytes, so each token's INT8 row is `ceil(head_dim/32) * 32` bytes and 16-byte aligned for NEON loads.
- **Scale:** one FP16 scale per block, `d = fp16(max|x| / 127)`, stored separately from the codes. Quantization divides by the stored FP16 scale, not the FP32 one, so the packed data decode exactly as stored.
- **Rounding and clipping:** codes are `round_half_away_from_zero(x / d)`, clipped to [-127, 127]; -128 is never used. Clipping is needed because FP16 rounding can make `d` slightly smaller than `max|x| / 127`. An all-zero block has `d = 0` and zero codes.
- **Recent window:** the newest `window` keys are kept in an FP16 ring buffer. When token `t` arrives and `t >= window`, token `t - window` is quantized once into its INT8 row and its ring slot is reused. Tokens are never re-quantized. Token index equals position, so order is preserved.
- **Values:** stored FP16 for every token.
- **Reservation:** INT8 rows and scales are reserved for the full capacity, including rows that the window currently covers. Byte accounting reports payload, padding, scales, the FP16 window, values and the struct separately, so reserved capacity is never hidden.
- **Scoring:** for packed tokens, `score = sum_b d_b * sum_i q_i * query_i`, accumulated in FP32 without materializing FP16 or FP32 keys. Softmax is max-subtracted and computed in FP32.

## Consequences

For head_dim 128, capacity 4,096 and a 64-token window, keys take 573,440 bytes (INT8 rows, scales and the FP16 window), against 1,048,576 bytes for FP16 keys. Including FP16 values, the combined key-and-value bytes fall by about 22.7%. That is below the roughly 25% upper bound because of scales and the window. Stock llama.cpp `q8_0` uses the same block size and scale type, so a gain over stock must come from the recent FP16 window or from the kernel, not from the format. Whether the window helps is unmeasured.

The FP32 reference is portable C11 with `_Float16`, which Apple Clang and current GCC/Clang support on arm64 and x86-64. NEON and handwritten AArch64 kernels must match this reference on identical packed data.
