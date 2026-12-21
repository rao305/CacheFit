#include "cachefit.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(cond) do { if (!(cond)) { failures++; fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); } } while (0)

static unsigned long long rng = 1;
static float uniform(void) { /* deterministic, in [-1, 1) */
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((rng >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

static void test_invalid_and_empty(void) {
    cf_cache c;
    CHECK(cf_cache_init(&c, 0, 4, 1) == -1);
    CHECK(cf_cache_init(&c, 4, 0, 1) == -1);
    CHECK(cf_cache_init(&c, 64, SIZE_MAX / 8, 1) == -1); /* size overflow */
    CHECK(cf_cache_init(&c, 4, 4, 0) == -1);
    CHECK(cf_cache_init(&c, 4, 2, 1) == 0);
    float q[4] = {1, 0, 0, 0}, out[4], scratch[2];
    CHECK(cf_attend(&c, q, scratch, out) == -1);
    CHECK(cf_cache_append(&c, q, q) == 0);
    CHECK(cf_cache_append(&c, q, q) == 0);
    CHECK(cf_cache_append(&c, q, q) == -1); /* full */
    cf_cache_free(&c);
}

static void test_single_token_returns_its_value(void) {
    cf_cache c;
    CHECK(cf_cache_init(&c, 3, 1, 1) == 0);
    float k[3] = {0.5f, -1, 2}, v[3] = {1.5f, -2, 0.25f}, out[3], scratch[1];
    cf_cache_append(&c, k, v);
    CHECK(cf_attend(&c, k, scratch, out) == 0);
    for (int i = 0; i < 3; i++) CHECK(out[i] == v[i]);
    cf_cache_free(&c);
}

static void test_quantize_rounding_clipping_padding(void) {
    /* head_dim 33: one full block and one partial block of a single element. */
    cf_f16 key[33];
    for (int i = 0; i < 33; i++) key[i] = (cf_f16)0;
    key[0] = (cf_f16)127; key[1] = (cf_f16)-127; key[2] = (cf_f16)0.5f; key[3] = (cf_f16)-0.5f;
    key[4] = (cf_f16)1.49f; key[32] = (cf_f16)-3;
    int8_t q[64]; cf_f16 s[2];
    memset(q, 0x55, sizeof q);
    cf_quantize_key(key, 33, q, s);
    CHECK((float)s[0] == 1.0f);
    CHECK(q[0] == 127 && q[1] == -127);
    CHECK(q[2] == 1 && q[3] == -1); /* half away from zero */
    CHECK(q[4] == 1);
    CHECK(q[32] == -127);
    for (int i = 33; i < 64; i++) CHECK(q[i] == 0); /* padding */
    /* All-zero block: zero scale and zero codes. */
    for (int i = 0; i < 33; i++) key[i] = (cf_f16)0;
    cf_quantize_key(key, 33, q, s);
    CHECK((float)s[0] == 0.0f && q[0] == 0);
    /* Extreme FP16 magnitudes stay finite and in range. */
    key[0] = (cf_f16)65504.0f; key[1] = (cf_f16)-65504.0f; key[2] = (cf_f16)1e-7f;
    cf_quantize_key(key, 33, q, s);
    CHECK(isfinite((float)s[0]) && q[0] == 127 && q[1] == -127);
    /* Scale rounding below amax/127 must clip, not wrap. */
    for (int i = 0; i < 33; i++) key[i] = (cf_f16)(uniform() * 3.0f);
    cf_quantize_key(key, 33, q, s);
    for (int i = 0; i < 33; i++) {
        CHECK(q[i] >= -127 && q[i] <= 127);
        CHECK(fabsf((float)s[i / 32] * q[i] - (float)key[i]) <= (float)s[i / 32] * 0.5f + 1e-6f
              || q[i] == 127 || q[i] == -127);
    }
}

static void test_window_transitions_pack_once_and_preserve_order(void) {
    const size_t d = 40, cap = 9, w = 3;
    cf_cache c;
    CHECK(cf_cache_init(&c, d, cap, w) == 0);
    float key[40], val[40];
    for (size_t t = 0; t < cap; t++) {
        for (size_t i = 0; i < d; i++) { key[i] = (float)(t + 1) * (i % 2 ? 1 : -1); val[i] = (float)t; }
        CHECK(cf_cache_append(&c, key, val) == 0);
        size_t expect = t + 1 > w ? t + 1 - w : 0;
        CHECK(c.n_packed == expect && c.pack_calls == expect); /* exactly one pack per departing token */
    }
    /* Packed tokens decode to their own key; recent ones remain exact FP16. */
    for (size_t t = 0; t < c.n_packed; t++)
        for (size_t i = 0; i < d; i++)
            CHECK(fabsf(cf_packed_element(&c, t, i) - (float)(t + 1) * (i % 2 ? 1 : -1)) < 0.05f * (t + 1));
    for (size_t t = c.n_packed; t < cap; t++)
        CHECK((float)c.recent[(t % w) * d] == -(float)(t + 1));
    /* Re-scoring does not re-pack. */
    float q[40], out[40], scratch[9];
    for (size_t i = 0; i < d; i++) q[i] = 0.01f;
    cf_attend(&c, q, scratch, out);
    cf_attend(&c, q, scratch, out);
    CHECK(c.pack_calls == cap - w);
    cf_cache_free(&c);
}

static void test_window_equal_capacity_never_packs(void) {
    cf_cache c;
    CHECK(cf_cache_init(&c, 8, 4, 10) == 0); /* window clamped to capacity */
    CHECK(c.window == 4);
    float k[8] = {1}, v[8] = {2};
    for (int t = 0; t < 4; t++) cf_cache_append(&c, k, v);
    CHECK(c.n_packed == 0);
    cf_cache_free(&c);
}

static void test_matches_dense_reference(void) {
    const size_t d = 72, n = 200, w = 16; /* 72 = 2 full blocks + 8 */
    float *k = malloc(n * d * sizeof *k), *v = malloc(n * d * sizeof *v);
    float q[72], out[72], ref[72], scratch[200];
    cf_cache c;
    CHECK(cf_cache_init(&c, d, n, w) == 0);
    for (size_t t = 0; t < n; t++) {
        for (size_t i = 0; i < d; i++) { k[t * d + i] = uniform(); v[t * d + i] = uniform(); }
        cf_cache_append(&c, k + t * d, v + t * d);
    }
    for (size_t i = 0; i < d; i++) q[i] = 4.0f * uniform();
    cf_attend(&c, q, scratch, out);
    cf_attend_dense(k, v, n, d, q, scratch, ref);
    for (size_t i = 0; i < d; i++) CHECK(fabsf(out[i] - ref[i]) < 1e-2f);
    cf_cache_free(&c);
    free(k); free(v);
}

static void test_byte_accounting(void) {
    cf_cache c;
    CHECK(cf_cache_init(&c, 72, 100, 8) == 0); /* 3 blocks, 96 bytes per row */
    cf_bytes b = cf_cache_bytes(&c);
    CHECK(b.int8_payload == 7200);
    CHECK(b.int8_padding == 2400);
    CHECK(b.scales == 600);
    CHECK(b.recent_keys == 1152);
    CHECK(b.values == 14400);
    CHECK(b.fp16_keys_equivalent == 14400);
    CHECK(b.scratch == 3 * (128 + 32 + 4)); /* FP32 padded query, INT8 query, FP32 scales */
    CHECK(b.total == 7200 + 2400 + 600 + 1152 + 14400 + 492 + sizeof(cf_cache));
    cf_cache_free(&c);
    CHECK(cf_cache_init(&c, 128, 4096, 64) == 0);
    b = cf_cache_bytes(&c);
    CHECK(b.int8_payload + b.int8_padding + b.scales + b.recent_keys == 524288 + 32768 + 16384);
    cf_cache_free(&c);
}

int main(void) {
    test_invalid_and_empty();
    test_single_token_returns_its_value();
    test_quantize_rounding_clipping_padding();
    test_window_transitions_pack_once_and_preserve_order();
    test_window_equal_capacity_never_packs();
    test_matches_dense_reference();
    test_byte_accounting();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    puts("all tests passed");
    return 0;
}
