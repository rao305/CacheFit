/* CacheFit standalone mixed-precision key cache (single attention head).
 * Recent keys: FP16 ring buffer. Older keys: signed INT8 blocks with an FP16
 * scale per block. Values: FP16. See docs/decisions/0001-int8-key-format.md. */
#ifndef CACHEFIT_H
#define CACHEFIT_H

#include <stddef.h>
#include <stdint.h>

#define CF_BLOCK 32 /* key elements per quantization block */

typedef _Float16 cf_f16;

typedef struct {
    size_t head_dim;   /* elements per key/value vector, >= 1 */
    size_t capacity;   /* maximum tokens, reserved up front */
    size_t window;     /* recent tokens kept in FP16, >= 1 */
    size_t blocks;     /* ceil(head_dim / CF_BLOCK) */
    size_t n_tokens;   /* tokens appended so far */
    size_t n_packed;   /* tokens packed to INT8 (== max(0, n_tokens - window)) */
    size_t pack_calls; /* number of pack operations performed (test hook) */
    int8_t *q;         /* capacity * blocks * CF_BLOCK, row per token, zero padded */
    cf_f16 *scale;     /* capacity * blocks */
    cf_f16 *recent;    /* window * head_dim, slot = token % window */
    cf_f16 *values;    /* capacity * head_dim */
    float *query_pad;  /* blocks * CF_BLOCK scratch, zero beyond head_dim */
    int8_t *query_q;   /* blocks * CF_BLOCK quantized query scratch */
    float *query_qscale; /* blocks FP32 query scales */
} cf_cache;

typedef struct {
    size_t int8_payload;  /* reserved INT8 rows, excluding padding */
    size_t int8_padding;  /* zero padding to whole blocks */
    size_t scales;        /* FP16 block scales */
    size_t recent_keys;   /* FP16 window */
    size_t values;        /* FP16 values */
    size_t scratch;       /* padded and quantized query buffers */
    size_t metadata;      /* sizeof(cf_cache) */
    size_t total;         /* sum of the above */
    size_t fp16_keys_equivalent; /* capacity * head_dim * 2, for comparison */
} cf_bytes;

/* Returns 0 on success, -1 on invalid arguments or allocation failure. */
int cf_cache_init(cf_cache *c, size_t head_dim, size_t capacity, size_t window);
void cf_cache_free(cf_cache *c);
/* Append one token's key and value (FP32 input). Returns -1 when full or invalid. */
int cf_cache_append(cf_cache *c, const float *key, const float *value);
cf_bytes cf_cache_bytes(const cf_cache *c);

/* Quantize one key into blocks; exposed for tests. q: blocks*CF_BLOCK, scale: blocks. */
void cf_quantize_key(const cf_f16 *key, size_t head_dim, int8_t *q, cf_f16 *scale);
/* Dequantize a single element; for tests only (scoring never materializes keys). */
float cf_packed_element(const cf_cache *c, size_t token, size_t i);

/* Attention for one query over all cached tokens, scaled by 1/sqrt(head_dim).
 * scratch: n_tokens floats. out: head_dim floats. Returns -1 when the cache is empty. */
int cf_attend(cf_cache *c, const float *query, float *scratch, float *out);

/* Packed-key scoring kernel signature (see cachefit_score.h). */
typedef void (*cf_score_fn)(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                            const float *query, float *scores);
/* Quantized-query kernel signature: qq/qscale from cf_quantize_query. */
typedef void (*cf_score_q8q_fn)(const int8_t *q, const cf_f16 *scale, size_t blocks, size_t n_tokens,
                                const int8_t *qq, const float *qscale, float *scores);
/* Attention with the query quantized per block (decision 0002). */
int cf_attend_q8q(cf_cache *c, const float *query, float *scratch, float *out, cf_score_q8q_fn score);
/* cf_attend with a chosen packed-key kernel; cf_attend uses the portable reference. */
int cf_attend_with(cf_cache *c, const float *query, float *scratch, float *out, cf_score_fn score);

/* Dense FP32 reference attention over n tokens (keys/values row-major). */
void cf_attend_dense(const float *keys, const float *values, size_t n, size_t head_dim,
                     const float *query, float *scratch, float *out);

#endif
