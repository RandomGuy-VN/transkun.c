/* GEMM regressions: double reference, strides/tails, split K and fallbacks. */
#include "tkc.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 1;
static float random_f32(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(int)(rng >> 8) * (2.f / 16777216.f) - 1.f;
}
static float *alloc_f32(size_t n) {
    float *p = malloc(n * sizeof(float));
    if (!p) { perror("malloc"); exit(2); }
    return p;
}
/* Build gemm_f32.c with -Drealloc=gemm_fail_realloc to exercise its fallback. */
void *gemm_fail_realloc(void *p, size_t n) { (void)p; (void)n; return NULL; }

static int check_case(int m, int n, int k, int at, int bt, float alpha, float beta) {
    int lda = (at ? m : k) + 3, ldb = (bt ? k : n) + 5, ldc = n + 7;
    size_t na = (size_t)(at ? k : m) * lda;
    size_t nb = (size_t)(bt ? n : k) * ldb, nc = (size_t)m * ldc;
    float *a = alloc_f32(na), *b = alloc_f32(nb);
    float *c = alloc_f32(nc + 16), *old = alloc_f32(nc + 16);
    for (size_t i = 0; i < na; i++) a[i] = random_f32();
    for (size_t i = 0; i < nb; i++) b[i] = random_f32();
    for (size_t i = 0; i < nc + 16; i++)
        old[i] = c[i] = beta == 0.f ? NAN : random_f32();
    tkc_gemm(at ? 't' : 'n', bt ? 't' : 'n', m, n, k, alpha,
             a, lda, b, ldb, beta, c, ldc);
    double err = 0, norm = 0;
    int bad = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0, sumabs = 0;
            for (int p = 0; p < k; p++) {
                double product = (double)a[at ? (size_t)p*lda+i : (size_t)i*lda+p]
                                       * b[bt ? (size_t)j*ldb+p : (size_t)p*ldb+j];
                sum += product;
                sumabs += fabs(product);
            }
            double want = alpha * sum + (beta != 0.f ? beta * (double)old[(size_t)i*ldc+j] : 0);
            double diff = c[(size_t)i*ldc+j] - want;
            err += diff * diff;
            norm += want * want;
            if (!isfinite(diff) || fabs(diff) > 2e-6 * fabs(alpha) * sumabs + 2e-6) bad = 1;
        }
        if (memcmp(c + (size_t)i*ldc+n, old + (size_t)i*ldc+n, 7*sizeof(float))) bad = 1;
    }
    if (memcmp(c + nc, old + nc, 16*sizeof(float))) bad = 1;
    double rel = sqrt(err / (norm + 1e-30));
    if (rel > 3e-6) bad = 1;
    if (bad)
        fprintf(stderr, "FAIL %dx%dx%d %c%c alpha=%g beta=%g relative=%g\n",
                m, n, k, at?'T':'N', bt?'T':'N', alpha, beta, rel);
    free(a); free(b); free(c); free(old);
    return bad;
}

static int check_const_case(int m, int n, int k, int at, int bt) {
    int lda = (at ? m : k) + 1, ldb = (bt ? k : n) + 2, ldc = n + 3;
    size_t na = (size_t)(at ? k : m) * lda;
    size_t nb = (size_t)(bt ? n : k) * ldb;
    size_t nc = (size_t)m * ldc;
    float *a = alloc_f32(na), *b = alloc_f32(nb);
    float *normal = alloc_f32(nc), *cached = alloc_f32(nc), *seed = alloc_f32(nc);
    for (size_t i = 0; i < na; i++) a[i] = random_f32();
    for (size_t i = 0; i < nb; i++) b[i] = random_f32();
    for (size_t i = 0; i < nc; i++) seed[i] = normal[i] = cached[i] = random_f32();
    tkc_gemm(at ? 'T' : 'N', bt ? 'T' : 'N', m, n, k, -0.7f,
             a, lda, b, ldb, 0.3f, normal, ldc);
    tkc_gemm_const(at ? 'T' : 'N', bt ? 'T' : 'N', m, n, k, -0.7f,
                   a, lda, b, ldb, 0.3f, cached, ldc);
    /* Restore the input C and call again: this exercises the retained packed
     * panels rather than only the cache-miss construction path. */
    memcpy(cached, seed, nc * sizeof(*cached));
    tkc_gemm_const(at ? 'T' : 'N', bt ? 'T' : 'N', m, n, k, -0.7f,
                   a, lda, b, ldb, 0.3f, cached, ldc);
    int bad = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float x = normal[(size_t)i * ldc + j];
            float y = cached[(size_t)i * ldc + j];
            if (!isfinite(y) || fabsf(x - y) > 4e-5f * (1.f + fabsf(x))) bad = 1;
        }
    free(a); free(b); free(normal); free(cached); free(seed);
    if (bad) fprintf(stderr, "FAIL immutable-weight GEMM %dx%dx%d %c%c\n",
                     m, n, k, at ? 'T' : 'N', bt ? 'T' : 'N');
    return bad;
}

static void *thread_check(void *arg) {
    (void)arg;
    float a[7*9], b[9*19], c[7*19];
    for (int i = 0; i < 7*9; i++) a[i] = 1;
    for (int i = 0; i < 9*19; i++) b[i] = 1;
    for (int r = 0; r < 3; r++) {
        tkc_gemm('N', 'N', 7, 19, 9, 1, a, 9, b, 19, 0, c, 19);
        for (int i = 0; i < 7*19; i++) if (c[i] != 9) return (void *)1;
    }
    return NULL;
}

int main(void) {
    static const int shapes[][3] = {
        {1,1,1},{2,7,3},{3,8,17},{4,15,31},{5,16,32},{6,17,33},{7,23,65},
        {11,24,63},{13,25,64},{17,31,127},{19,32,129},{23,33,255},
        {89,53,71},{97,53,71},{95,255,257},{97,257,259},
        {7,273,513},{13,33,1025},{149,256,256},{89,256,1024},
        {17,1,33},{97,1,257},{7,1,1025}
    };
    pthread_t threads[4];
    int bad = 0, cases = 0;
    /* Also check simultaneous first calls through CPU dispatch and TLS setup. */
    for (int i = 0; i < 4; i++)
        if (pthread_create(threads+i, NULL, thread_check, NULL)) exit(2);
    for (int i = 0; i < 4; i++) {
        void *result;
        pthread_join(threads[i], &result);
        if (result) bad++;
    }
    for (size_t s = 0; s < sizeof(shapes)/sizeof(shapes[0]); s++)
        for (int at = 0; at < 2; at++) for (int bt = 0; bt < 2; bt++) {
            bad += check_case(shapes[s][0], shapes[s][1], shapes[s][2], at, bt, 1, 0);
            cases++;
            bad += check_case(shapes[s][0], shapes[s][1], shapes[s][2], at, bt, -0.7f, 0.3f);
            cases++;
        }
    bad += check_case(7, 19, 513, 0, 1, 0, 1); cases++;
    bad += check_case(7, 19, 513, 1, 0, 0, 0); cases++;
    for (int b = 0; b < 3; b++) {
        float beta = b == 0 ? 0 : b == 1 ? 1 : -0.5f;
        float c[10] = {1,2,3,7,8,4,5,6,9,10};
        tkc_gemm('N', 'N', 2, 3, 0, 1, NULL, 0, NULL, 0, beta, c, 5);
        for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++)
            if (c[i*5+j] != beta * (i*3+j+1)) bad++;
        if (c[3] != 7 || c[4] != 8 || c[8] != 9 || c[9] != 10) bad++;
    }
    /* The production path uses this immutable-weight variant for model
     * matrices; cover all transpose layouts, tails, and a split-K shape. */
    for (int at = 0; at < 2; at++) for (int bt = 0; bt < 2; bt++) {
        bad += check_const_case(149, 257, 256, at, bt);
        bad += check_const_case(89, 1024, 513, at, bt);
    }
    float z[2] = {3,5};
    tkc_gemm('N', 'N', 0, 1, 1, 1, z, 1, z, 1, 0, z, 1);
    tkc_gemm('N', 'N', 1, 0, 1, 1, z, 1, z, 1, 0, z, 1);
    tkc_gemm('N', 'N', 1, 1, 1, 1, z, 1, z, 1, 0, NULL, 1);
    if (z[0] != 3 || z[1] != 5) bad++;
    tkc_gemm('N', 'N', 1, 2, 9, 1, NULL, 0, z, 2, 2, z, 2);
    if (z[0] != 6 || z[1] != 10) bad++;
    printf("gemm: %d double-reference cases, edge cases and 4 threads: %s\n",
           cases, bad ? "FAIL" : "PASS");
    return bad != 0;
}
