/* Prints attention output error of the packed cache versus dense FP32 and an
 * all-FP16-keys baseline on seeded Gaussian fixtures. Offline, synthetic data. */
#include "cachefit_score.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned long long rng;
static float gauss(void) {
    float u[2];
    for (int j = 0; j < 2; j++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        u[j] = ((float)((rng >> 40) & 0xFFFFFF) + 0.5f) / 16777216.0f;
    }
    return sqrtf(-2.0f * logf(u[0])) * cosf(6.28318531f * u[1]);
}

int main(void) {
    const size_t dims[] = {64, 128}, lens[] = {512, 4096}, windows[] = {0, 64};
    printf("seed,head_dim,tokens,window,max_abs_err_vs_fp32,rel_l2_vs_fp32,max_abs_err_fp16_keys_vs_fp32,max_abs_err_q8q_vs_fp32,rel_l2_q8q_vs_fp32\n");
    for (unsigned seed = 1; seed <= 3; seed++)
    for (size_t a = 0; a < 2; a++) for (size_t b = 0; b < 2; b++) for (size_t e = 0; e < 2; e++) {
        size_t d = dims[a], n = lens[b], w = windows[e] ? windows[e] : 1;
        rng = seed;
        float *k = malloc(n * d * 4), *v = malloc(n * d * 4), *k16 = malloc(n * d * 4);
        float *q = malloc(d * 4), *out = malloc(d * 4), *ref = malloc(d * 4), *base = malloc(d * 4), *s = malloc(n * 4);
        cf_cache c;
        if (!k || !v || !k16 || !q || !out || !ref || !base || !s || cf_cache_init(&c, d, n, w)) return 1;
        for (size_t i = 0; i < n * d; i++) { k[i] = gauss(); v[i] = gauss(); k16[i] = (float)(cf_f16)k[i]; }
        for (size_t t = 0; t < n; t++) cf_cache_append(&c, k + t * d, v + t * d);
        /* A query correlated with one early key gives a peaked, retrieval-like distribution. */
        for (size_t i = 0; i < d; i++) q[i] = 2.0f * k[(n / 10) * d + i] + gauss();
        cf_attend(&c, q, s, out);
        float *oq = malloc(d * 4);
        if (!oq) return 1;
        cf_attend_q8q(&c, q, s, oq, cf_score_q8q_ref);
        cf_attend_dense(k, v, n, d, q, s, ref);
        /* Stock-like baseline: FP16 keys and values, dense. */
        float *v16 = malloc(n * d * 4);
        if (!v16) return 1;
        for (size_t i = 0; i < n * d; i++) v16[i] = (float)(cf_f16)v[i];
        cf_attend_dense(k16, v16, n, d, q, s, base);
        double mx = 0, mb = 0, num = 0, den = 0, mq = 0, numq = 0;
        for (size_t i = 0; i < d; i++) {
            double e1 = fabs(out[i] - ref[i]), e2 = fabs(base[i] - ref[i]);
            if (e1 > mx) mx = e1;
            if (e2 > mb) mb = e2;
            num += e1 * e1; den += (double)ref[i] * ref[i];
            double e3 = fabs(oq[i] - ref[i]);
            if (e3 > mq) mq = e3;
            numq += e3 * e3;
        }
        printf("%u,%zu,%zu,%zu,%.3g,%.3g,%.3g,%.3g,%.3g\n", seed, d, n, w, mx, sqrt(num / den), mb, mq,
               sqrt(numq / den));
        free(oq);
        cf_cache_free(&c);
        free(k); free(v); free(k16); free(v16); free(q); free(out); free(ref); free(base); free(s);
    }
    return 0;
}
