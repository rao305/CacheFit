#include "cachefit_score.h"

#include <math.h>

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

void cf_quantize_query(const float *query, size_t blocks, int8_t *qq, float *qscale) {
    for (size_t b = 0; b < blocks; b++) {
        const float *x = query + b * CF_BLOCK;
        float amax = 0.0f;
        for (size_t i = 0; i < CF_BLOCK; i++) amax = fmaxf(amax, fabsf(x[i]));
        float d = amax / 127.0f;
        qscale[b] = d;
        for (size_t i = 0; i < CF_BLOCK; i++) {
            long v = d > 0.0f ? lroundf(x[i] / d) : 0;
            qq[b * CF_BLOCK + i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        }
    }
}

void cf_score_q8q_ref(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                      const int8_t *qq, const float *qscale, float *scores) {
    for (size_t t = 0; t < n_tokens; t++) {
        float sum = 0.0f;
        for (size_t b = 0; b < blocks; b++) {
            const int8_t *codes = q + (t * blocks + b) * CF_BLOCK;
            int32_t dot = 0; /* exact: |dot| <= 32 * 127 * 127 */
            for (size_t i = 0; i < CF_BLOCK; i++) dot += (int32_t)codes[i] * qq[b * CF_BLOCK + i];
            sum = fmaf((float)scale[t * blocks + b], qscale[b] * (float)dot, sum);
        }
        scores[t] = sum;
    }
}

#if defined(__aarch64__)
void cf_score_q8q_neon(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                       const int8_t *qq, const float *qscale, float *scores) {
    for (size_t t = 0; t < n_tokens; t++) {
        float sum = 0.0f;
        for (size_t b = 0; b < blocks; b++) {
            const int8_t *codes = q + (t * blocks + b) * CF_BLOCK;
            int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(codes), vld1q_s8(qq + b * CF_BLOCK));
            acc = vdotq_s32(acc, vld1q_s8(codes + 16), vld1q_s8(qq + b * CF_BLOCK + 16));
            sum = fmaf((float)scale[t * blocks + b], qscale[b] * (float)vaddvq_s32(acc), sum);
        }
        scores[t] = sum;
    }
}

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
