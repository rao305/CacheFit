#include "cachefit.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int cf_cache_init(cf_cache *c, size_t head_dim, size_t capacity, size_t window) {
    memset(c, 0, sizeof *c);
    if (head_dim == 0 || capacity == 0 || window == 0) return -1;
    c->head_dim = head_dim;
    c->capacity = capacity;
    c->window = window < capacity ? window : capacity;
    c->blocks = (head_dim + CF_BLOCK - 1) / CF_BLOCK;
    if (head_dim > SIZE_MAX - CF_BLOCK || capacity > SIZE_MAX / (c->blocks * CF_BLOCK)) {
        memset(c, 0, sizeof *c);
        return -1;
    }
    c->q = calloc(capacity * c->blocks, CF_BLOCK);
    c->scale = calloc(capacity * c->blocks, sizeof(cf_f16));
    c->recent = calloc(c->window * head_dim, sizeof(cf_f16));
    c->values = calloc(capacity * head_dim, sizeof(cf_f16));
    if (!c->q || !c->scale || !c->recent || !c->values) {
        cf_cache_free(c);
        return -1;
    }
    return 0;
}

void cf_cache_free(cf_cache *c) {
    free(c->q);
    free(c->scale);
    free(c->recent);
    free(c->values);
    memset(c, 0, sizeof *c);
}

void cf_quantize_key(const cf_f16 *key, size_t head_dim, int8_t *q, cf_f16 *scale) {
    size_t blocks = (head_dim + CF_BLOCK - 1) / CF_BLOCK;
    for (size_t b = 0; b < blocks; b++) {
        size_t start = b * CF_BLOCK;
        size_t len = head_dim - start < CF_BLOCK ? head_dim - start : CF_BLOCK;
        float amax = 0.0f;
        for (size_t i = 0; i < len; i++) {
            float a = fabsf((float)key[start + i]);
            if (a > amax) amax = a;
        }
        /* The stored FP16 scale is the one used to quantize, so decoding is exact
         * to the stored data. FP16 rounding can shrink the scale, hence clipping. */
        cf_f16 d = (cf_f16)(amax / 127.0f);
        float df = (float)d;
        scale[b] = d;
        for (size_t i = 0; i < CF_BLOCK; i++) {
            long v = 0;
            if (i < len && df > 0.0f) {
                v = lroundf((float)key[start + i] / df); /* half away from zero */
                if (v > 127) v = 127;
                if (v < -127) v = -127;
            }
            q[start + i] = (int8_t)v; /* padding stays zero */
        }
    }
}

int cf_cache_append(cf_cache *c, const float *key, const float *value) {
    if (!c->q || !key || !value || c->n_tokens >= c->capacity) return -1;
    size_t t = c->n_tokens, d = c->head_dim;
    cf_f16 *slot = c->recent + (t % c->window) * d;
    if (t >= c->window) {
        /* Token t - window leaves the window: pack it once, then reuse its slot. */
        size_t old = t - c->window;
        cf_quantize_key(slot, d, c->q + old * c->blocks * CF_BLOCK, c->scale + old * c->blocks);
        c->n_packed++;
        c->pack_calls++;
    }
    for (size_t i = 0; i < d; i++) {
        slot[i] = (cf_f16)key[i];
        c->values[t * d + i] = (cf_f16)value[i];
    }
    c->n_tokens++;
    return 0;
}

cf_bytes cf_cache_bytes(const cf_cache *c) {
    cf_bytes b = {0};
    b.int8_payload = c->capacity * c->head_dim;
    b.int8_padding = c->capacity * (c->blocks * CF_BLOCK - c->head_dim);
    b.scales = c->capacity * c->blocks * sizeof(cf_f16);
    b.recent_keys = c->window * c->head_dim * sizeof(cf_f16);
    b.values = c->capacity * c->head_dim * sizeof(cf_f16);
    b.metadata = sizeof *c;
    b.total = b.int8_payload + b.int8_padding + b.scales + b.recent_keys + b.values + b.metadata;
    b.fp16_keys_equivalent = c->capacity * c->head_dim * sizeof(cf_f16);
    return b;
}

float cf_packed_element(const cf_cache *c, size_t token, size_t i) {
    return (float)c->scale[token * c->blocks + i / CF_BLOCK] * c->q[token * c->blocks * CF_BLOCK + i];
}

static float packed_dot(const cf_cache *c, size_t token, const float *query) {
    const int8_t *q = c->q + token * c->blocks * CF_BLOCK;
    const cf_f16 *s = c->scale + token * c->blocks;
    float sum = 0.0f;
    for (size_t b = 0; b < c->blocks; b++) {
        size_t start = b * CF_BLOCK;
        size_t len = c->head_dim - start < CF_BLOCK ? c->head_dim - start : CF_BLOCK;
        float block = 0.0f;
        for (size_t i = 0; i < len; i++) block += (float)q[start + i] * query[start + i];
        sum += (float)s[b] * block;
    }
    return sum;
}

static void softmax_combine(float *scores, size_t n, size_t d, const float *scale_values,
                            const cf_f16 *values16, float *out) {
    float mx = -INFINITY;
    for (size_t t = 0; t < n; t++) if (scores[t] > mx) mx = scores[t];
    float total = 0.0f;
    for (size_t t = 0; t < n; t++) {
        scores[t] = expf(scores[t] - mx);
        total += scores[t];
    }
    memset(out, 0, d * sizeof *out);
    for (size_t t = 0; t < n; t++) {
        float p = scores[t] / total;
        for (size_t i = 0; i < d; i++)
            out[i] += p * (values16 ? (float)values16[t * d + i] : scale_values[t * d + i]);
    }
}

int cf_attend(const cf_cache *c, const float *query, float *scratch, float *out) {
    if (!c->q || c->n_tokens == 0) return -1;
    size_t d = c->head_dim;
    float inv = 1.0f / sqrtf((float)d);
    for (size_t t = 0; t < c->n_tokens; t++) {
        float s;
        if (t < c->n_packed) {
            s = packed_dot(c, t, query);
        } else {
            const cf_f16 *k = c->recent + (t % c->window) * d;
            s = 0.0f;
            for (size_t i = 0; i < d; i++) s += (float)k[i] * query[i];
        }
        scratch[t] = s * inv;
    }
    softmax_combine(scratch, c->n_tokens, d, NULL, c->values, out);
    return 0;
}

void cf_attend_dense(const float *keys, const float *values, size_t n, size_t head_dim,
                     const float *query, float *scratch, float *out) {
    float inv = 1.0f / sqrtf((float)head_dim);
    for (size_t t = 0; t < n; t++) {
        float s = 0.0f;
        for (size_t i = 0; i < head_dim; i++) s += keys[t * head_dim + i] * query[i];
        scratch[t] = s * inv;
    }
    softmax_combine(scratch, n, head_dim, values, NULL, out);
}
