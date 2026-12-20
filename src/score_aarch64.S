// cf_score_packed_asm(const int8_t *q, const _Float16 *scale, size_t blocks,
//                     size_t n_tokens, const float *query, float *scores)
// x0 = q, x1 = scale, x2 = blocks, x3 = n_tokens, x4 = query, x5 = scores.
// Per 32-code block: widen int8 -> int16 -> int32, convert to FP32, multiply by
// the FP32 query, reduce to four lanes, then accumulate scale * block into v31.
// Uses only caller-saved registers (v0-v7, v16-v31) and no stack.

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text
    .p2align 4
    .globl SYM(cf_score_packed_asm)
SYM(cf_score_packed_asm):
    cbz     x3, 3f
    cbz     x2, 4f
1:  // token loop
    movi    v31.4s, #0
    mov     x6, x4
    mov     x7, x2
2:  // block loop
    ld1     {v0.16b, v1.16b}, [x0], #32
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x6], #64
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x6], #64
    ldr     h28, [x1], #2
    sxtl    v2.8h, v0.8b
    sxtl2   v3.8h, v0.16b
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    // codes 0-15
    sxtl    v24.4s, v2.4h
    sxtl2   v25.4s, v2.8h
    sxtl    v26.4s, v3.4h
    sxtl2   v27.4s, v3.8h
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v6.4s, v24.4s, v16.4s
    fmul    v7.4s, v25.4s, v17.4s
    fmla    v6.4s, v26.4s, v18.4s
    fmla    v7.4s, v27.4s, v19.4s
    // codes 16-31
    sxtl    v24.4s, v4.4h
    sxtl2   v25.4s, v4.8h
    sxtl    v26.4s, v5.4h
    sxtl2   v27.4s, v5.8h
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmla    v6.4s, v24.4s, v20.4s
    fmla    v7.4s, v25.4s, v21.4s
    fmla    v6.4s, v26.4s, v22.4s
    fmla    v7.4s, v27.4s, v23.4s
    fadd    v6.4s, v6.4s, v7.4s
    fcvt    s28, h28
    fmla    v31.4s, v6.4s, v28.s[0]
    subs    x7, x7, #1
    b.ne    2b
    faddp   v31.4s, v31.4s, v31.4s
    faddp   s31, v31.2s
    str     s31, [x5], #4
    subs    x3, x3, #1
    b.ne    1b
3:
    ret
4:  // blocks == 0: every score is zero
    str     wzr, [x5], #4
    subs    x3, x3, #1
    b.ne    4b
    ret

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",%progbits
#endif
