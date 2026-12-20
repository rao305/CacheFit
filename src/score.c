#include "cachefit_score.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

void cf_score_packed_ref(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                         const float *query, float *scores) {
    for (size_t t = 0; t < n_tokens; t++) {
        float sum = 0.0f;
        for (size_t b = 0; b < blocks; b++) {
            const int8_t *codes = q + (t * blocks + b) * CF_BLOCK;
            const float *x = query + b * CF_BLOCK;
            float block = 0.0f;
            for (size_t i = 0; i < CF_BLOCK; i++) block += (float)codes[i] * x[i];
            sum += (float)scale[t * blocks + b] * block;
        }
        scores[t] = sum;
    }
}

#if defined(__aarch64__)
static inline float32x4_t widen_fma(float32x4_t acc, int16x8_t h, const float *x) {
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), vld1q_f32(x));
    return vfmaq_f32(acc, vcvtq_f32_s32(vmovl_high_s16(h)), vld1q_f32(x + 4));
}

void cf_score_packed_neon(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                          const float *query, float *scores) {
    for (size_t t = 0; t < n_tokens; t++) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < blocks; b++) {
            const int8_t *codes = q + (t * blocks + b) * CF_BLOCK;
            const float *x = query + b * CF_BLOCK;
            int8x16_t c0 = vld1q_s8(codes), c1 = vld1q_s8(codes + 16);
            float32x4_t lo = vdupq_n_f32(0.0f), hi = vdupq_n_f32(0.0f);
            lo = widen_fma(lo, vmovl_s8(vget_low_s8(c0)), x);
            hi = widen_fma(hi, vmovl_high_s8(c0), x + 8);
            lo = widen_fma(lo, vmovl_s8(vget_low_s8(c1)), x + 16);
            hi = widen_fma(hi, vmovl_high_s8(c1), x + 24);
            acc = vfmaq_n_f32(acc, vaddq_f32(lo, hi), (float)scale[t * blocks + b]);
        }
        scores[t] = vaddvq_f32(acc);
    }
}

void cf_score_fp16_neon(const cf_f16 *keys, size_t dim, size_t n_tokens, const float *query,
                        float *scores) {
    for (size_t t = 0; t < n_tokens; t++) {
        const float16_t *k = (const float16_t *)(keys + t * dim);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (size_t i = 0; i < dim; i += 8) {
            float16x8_t h = vld1q_f16(k + i);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(query + i));
            a1 = vfmaq_f32(a1, vcvt_high_f32_f16(h), vld1q_f32(query + i + 4));
        }
        scores[t] = vaddvq_f32(vaddq_f32(a0, a1));
    }
}
#endif
