/* Attention-score kernels over packed INT8 key rows (see decision 0001).
 * q: n_tokens rows of blocks*CF_BLOCK codes. scale: n_tokens*blocks FP16 scales.
 * query: blocks*CF_BLOCK floats, zero beyond head_dim. scores[t] = sum_b scale*dot(codes, query),
 * unscaled by 1/sqrt(head_dim). Implementations differ only by FP32 summation order. */
#ifndef CACHEFIT_SCORE_H
#define CACHEFIT_SCORE_H

#include "cachefit.h"

void cf_score_packed_ref(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                         const float *query, float *scores);
/* Quantized-query path (decision 0002). query: blocks*CF_BLOCK floats, zero-padded.
 * qq: blocks*CF_BLOCK codes; qscale: blocks FP32 scales (amax/127, round half away, clip). */
void cf_quantize_query(const float *query, size_t blocks, int8_t *qq, float *qscale);
/* scores[t] = sum_b fmaf(key_scale, qscale * (float)int_dot, acc), in block order. */
void cf_score_q8q_ref(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                      const int8_t *qq, const float *qscale, float *scores);

#if defined(__aarch64__)
void cf_score_q8q_neon(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                       const int8_t *qq, const float *qscale, float *scores);
void cf_score_q8q_asm(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                      const int8_t *qq, const float *qscale, float *scores);
void cf_score_packed_neon(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                          const float *query, float *scores);
/* Handwritten AArch64 kernel in src/score_aarch64.S. */
void cf_score_packed_asm(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                         const float *query, float *scores);
/* Baseline: dense FP16 keys (n_tokens rows of dim halves, dim % 8 == 0). */
void cf_score_fp16_neon(const cf_f16 *keys, size_t dim, size_t n_tokens, const float *query,
                        float *scores);
#endif

#endif
