// cf_score_q8q_asm(const int8_t *q, const _Float16 *scale, size_t blocks, size_t n_tokens,
//                  const int8_t *qq, const float *qscale, float *scores)
// x0 = key codes, x1 = key scales, x2 = blocks, x3 = n_tokens, x4 = query codes,
// x5 = query scales, x6 = scores. Per block: exact INT32 dot via two SDOTs,
// then sum = fma(key_scale, qscale * (float)dot, sum), matching cf_score_q8q_ref.
// Caller-saved registers only; no stack.

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .arch armv8.2-a+dotprod
    .text
    .p2align 4
    .globl SYM(cf_score_q8q_asm)
SYM(cf_score_q8q_asm):
    cbz     x3, 3f
1:  // token loop
    movi    v5.2s, #0           // s5 = running sum
    mov     x7, x4              // query codes
    mov     x8, x5              // query scales
    mov     x9, x2              // blocks remaining
    cbz     x9, 4f
2:  // block loop
    ld1     {v0.16b, v1.16b}, [x0], #32
    ld1     {v16.16b, v17.16b}, [x7], #32
    movi    v2.4s, #0
    sdot    v2.4s, v0.16b, v16.16b
    sdot    v2.4s, v1.16b, v17.16b
    addv    s2, v2.4s
    scvtf   s2, s2
    ldr     s3, [x8], #4
    fmul    s2, s3, s2          // qscale * (float)dot
    ldr     h4, [x1], #2
    fcvt    s4, h4
    fmadd   s5, s4, s2, s5      // sum = key_scale * (...) + sum
    subs    x9, x9, #1
    b.ne    2b
4:
    str     s5, [x6], #4
    subs    x3, x3, #1
    b.ne    1b
3:
    ret

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",%progbits
#endif
