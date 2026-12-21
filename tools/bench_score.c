/* Kernel-level microbenchmark: time to score one query against n packed keys.
 * Reports the median of repeated trials in ns per token. Not a model speed result. */
#include "cachefit_score.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static volatile float sink;

int main(int argc, char **argv) {
    size_t dim = argc > 1 ? strtoul(argv[1], NULL, 10) : 128;
    size_t n = argc > 2 ? strtoul(argv[2], NULL, 10) : 4096;
    int trials = argc > 3 ? atoi(argv[3]) : 31;
    if (dim == 0 || dim % CF_BLOCK || n == 0 || trials < 1) {
        fprintf(stderr, "usage: %s [head_dim multiple of 32] [tokens] [trials]\n", argv[0]);
        return 2;
    }
    size_t blocks = dim / CF_BLOCK;
    int8_t *q = malloc(n * dim);
    cf_f16 *scale = malloc(n * blocks * sizeof *scale), *keys = malloc(n * dim * sizeof *keys);
    float *query = malloc(dim * 4), *scores = malloc(n * 4);
    double *samples = malloc(trials * sizeof *samples);
    if (!q || !scale || !keys || !query || !scores || !samples) return 1;
    unsigned long long r = 42;
    for (size_t t = 0; t < n; t++) {
        for (size_t i = 0; i < dim; i++) {
            r = r * 6364136223846793005ULL + 1442695040888963407ULL;
            keys[t * dim + i] = (cf_f16)((float)((r >> 40) & 0xFFFF) / 32768.0f - 1.0f);
        }
        cf_quantize_key(keys + t * dim, dim, q + t * dim, scale + t * blocks);
    }
    for (size_t i = 0; i < dim; i++) query[i] = (float)(i % 7) - 3.0f;
    int8_t *qq = malloc(dim);
    float *qscale = malloc(blocks * sizeof *qscale);
    if (!qq || !qscale) return 1;
    cf_quantize_query(query, blocks, qq, qscale);
    const char *names[] = {"packed_ref", "packed_neon", "packed_asm", "fp16_neon",
                           "q8q_ref", "q8q_neon", "q8q_asm", "q8q_neon_with_query_quant"};
    printf("kernel,head_dim,tokens,trials,median_ns_per_token,min_ns_per_token,key_bytes\n");
    for (int k = 0; k < 8; k++) {
        int reps = (int)(2000000 / n) + 1;
        for (int s = -3; s < trials; s++) { /* 3 warm-up trials */
            double t0 = now_ns();
            for (int rep = 0; rep < reps; rep++) {
                if (k == 0) cf_score_packed_ref(q, scale, blocks, n, query, scores);
                else if (k == 1) cf_score_packed_neon(q, scale, blocks, n, query, scores);
                else if (k == 2) cf_score_packed_asm(q, scale, blocks, n, query, scores);
                else if (k == 3) cf_score_fp16_neon(keys, dim, n, query, scores);
                else if (k == 4) cf_score_q8q_ref(q, scale, blocks, n, qq, qscale, scores);
                else if (k == 5) cf_score_q8q_neon(q, scale, blocks, n, qq, qscale, scores);
                else if (k == 6) cf_score_q8q_asm(q, scale, blocks, n, qq, qscale, scores);
                else { /* includes the once-per-query quantization cost */
                    cf_quantize_query(query, blocks, qq, qscale);
                    cf_score_q8q_neon(q, scale, blocks, n, qq, qscale, scores);
                }
                sink = scores[n - 1];
            }
            if (s >= 0) samples[s] = (now_ns() - t0) / ((double)reps * n);
        }
        qsort(samples, trials, sizeof *samples, cmp);
        size_t bytes = k == 3 ? n * dim * 2 : n * (dim + blocks * 2);
        printf("%s,%zu,%zu,%d,%.3f,%.3f,%zu\n", names[k], dim, n, trials, samples[trials / 2], samples[0], bytes);
    }
    free(q); free(scale); free(keys); free(query); free(scores); free(samples); free(qq); free(qscale);
    return 0;
}
