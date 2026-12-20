#include "cachefit_score.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(cond) do { if (!(cond)) { failures++; fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); } } while (0)

static unsigned long long rng = 7;
static float uniform(void) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((rng >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

/* Relative tolerance against the sum of absolute terms, which bounds reassociation error. */
static int close_enough(float got, float want, double abs_terms) {
    return fabs((double)got - want) <= 1e-5 * abs_terms + 1e-30;
}

static void check_kernels(size_t head_dim, size_t n, float key_scale) {
    size_t blocks = (head_dim + CF_BLOCK - 1) / CF_BLOCK, row = blocks * CF_BLOCK;
    int8_t *q = calloc(n * row + 1, 1);
    cf_f16 *scale = calloc(n * blocks + 1, sizeof *scale), *key = malloc(head_dim * sizeof *key);
    float *query = calloc(row, sizeof *query), *ref = malloc((n + 1) * 4), *got = malloc((n + 1) * 4);
    double *terms = calloc(n + 1, sizeof *terms);
    for (size_t i = 0; i < head_dim; i++) query[i] = uniform() * 3.0f;
    for (size_t t = 0; t < n; t++) {
        for (size_t i = 0; i < head_dim; i++) key[i] = (cf_f16)(uniform() * key_scale);
        cf_quantize_key(key, head_dim, q + t * row, scale + t * blocks);
        for (size_t i = 0; i < row; i++)
            terms[t] += fabs((double)scale[t * blocks + i / CF_BLOCK] * q[t * row + i] * query[i]);
    }
    cf_score_packed_ref(q, scale, blocks, n, query, ref);
#if defined(__aarch64__)
    cf_score_fn kernels[] = {cf_score_packed_neon, cf_score_packed_asm};
    for (size_t k = 0; k < 2; k++) {
        got[n] = 12345.0f; /* sentinel: kernels must not write past n scores */
        kernels[k](q, scale, blocks, n, query, got);
        CHECK(got[n] == 12345.0f);
        for (size_t t = 0; t < n; t++) {
            CHECK(isfinite(got[t]));
            CHECK(close_enough(got[t], ref[t], terms[t]));
        }
    }
#endif
    /* Reference agrees with an independent double-precision dequantized dot. */
    for (size_t t = 0; t < n; t++) {
        double want = 0;
        for (size_t i = 0; i < head_dim; i++)
            want += (double)scale[t * blocks + i / CF_BLOCK] * q[t * row + i] * query[i];
        CHECK(fabs(want - ref[t]) <= 1e-5 * terms[t] + 1e-30);
    }
    free(q); free(scale); free(key); free(query); free(ref); free(got); free(terms);
}

static void test_fp16_baseline(void) {
#if defined(__aarch64__)
    cf_f16 keys[2 * 16];
    float query[16], scores[2];
    for (int i = 0; i < 32; i++) keys[i] = (cf_f16)(i % 5 - 2);
    for (int i = 0; i < 16; i++) query[i] = (float)i;
    cf_score_fp16_neon(keys, 16, 2, query, scores);
    for (int t = 0; t < 2; t++) {
        float want = 0;
        for (int i = 0; i < 16; i++) want += (float)keys[t * 16 + i] * query[i];
        CHECK(scores[t] == want); /* small integers: exact */
    }
#endif
}

static void test_attend_with_kernels_matches_reference(void) {
#if defined(__aarch64__)
    const size_t d = 72, n = 150;
    cf_cache c;
    CHECK(cf_cache_init(&c, d, n, 8) == 0);
    float k[72], v[72], q[72], ref[72], out[72], scratch[150];
    for (size_t t = 0; t < n; t++) {
        for (size_t i = 0; i < d; i++) { k[i] = uniform(); v[i] = uniform(); }
        cf_cache_append(&c, k, v);
    }
    for (size_t i = 0; i < d; i++) q[i] = 3.0f * uniform();
    cf_attend(&c, q, scratch, ref);
    cf_attend_with(&c, q, scratch, out, cf_score_packed_asm);
    for (size_t i = 0; i < d; i++) CHECK(fabsf(out[i] - ref[i]) < 1e-5f);
    cf_attend_with(&c, q, scratch, out, cf_score_packed_neon);
    for (size_t i = 0; i < d; i++) CHECK(fabsf(out[i] - ref[i]) < 1e-5f);
    CHECK(cf_attend_with(&c, q, scratch, out, NULL) == -1);
    cf_cache_free(&c);
#endif
}

int main(void) {
    const size_t dims[] = {1, 31, 32, 33, 64, 72, 128, 256};
    const size_t lens[] = {0, 1, 2, 17, 300};
    for (size_t a = 0; a < sizeof dims / sizeof *dims; a++)
        for (size_t b = 0; b < sizeof lens / sizeof *lens; b++) {
            check_kernels(dims[a], lens[b], 1.0f);
            check_kernels(dims[a], lens[b], 60000.0f); /* near FP16 max */
            check_kernels(dims[a], lens[b], 1e-4f);    /* subnormal-range scales */
        }
    test_fp16_baseline();
    test_attend_with_kernels_matches_reference();
#if !defined(__aarch64__)
    puts("note: NEON and assembly kernels not built on this architecture");
#endif
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    puts("all score tests passed");
    return 0;
}
