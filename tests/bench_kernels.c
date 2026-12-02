/* bench_kernels.c — GMAC/s + roofline-ish % (peak = measured max observed as 100%
 * is misleading; we report absolute numbers and cycles/element), FFT, and a full
 * synthetic segment (random weights => structure identical to trained run). */
#include "tkc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec*1e-9; }

int main(int argc, char **argv) {
    /* GEMM bench 1024^3 */
    const int M = 1024, N = 1024, K = 1024;
    float *A = malloc((size_t)M*K*4), *B = malloc((size_t)K*N*4), *C = malloc((size_t)M*N*4);
    for (int i = 0; i < M*K; i++) A[i] = (float)(i % 7) * 0.001f;
    for (int i = 0; i < K*N; i++) B[i] = (float)(i % 5) * 0.001f;
    double t0 = now_s();
    int reps = 3;
    for (int r = 0; r < reps; r++) tkc_gemm('N','N',M,N,K,1.f,A,K,B,N,0.f,C,N);
    double dt = now_s() - t0;
    double gmac = (double)reps * M * N * K / dt / 1e9;
    printf("gemm %dx%dx%d: %.1f GMAC/s (%.1f GFLOP/s)\n", M, N, K, gmac, 2*gmac);
    free(A); free(B); free(C);

    if (argc > 1) {
        tkc_t *tk; tkc_config cfg = {0}; cfg.threads = 1;
        tkc_create(&tk, &cfg);
        if (tkc_load_weights(tk, argv[1]) != TKC_OK) { printf("no weights\n"); return 1; }
        /* full 16s segment (random weights) */
        float *seg = malloc((size_t)705600 * 4);
        for (int i = 0; i < 705600; i++) seg[i] = 0.1f * ((i % 100) / 50.0f - 1.0f);
        tkc_note *notes; int nn, lp[90];
        int forced[90]; for (int i = 0; i < 90; i++) forced[i] = 344;
        t0 = now_s();
        tkc_transcribe_segment(tk, seg, 705600, forced, 689, &notes, &nn, lp);
        dt = now_s() - t0;
        printf("segment 16s (synthetic weights): %.2f s  RTF %.2f  notes=%d arena_peak=%.0fMB\n",
               dt, dt/16.0, nn, tk->arena_peak/1048576.0);
        free(notes); free(seg);
        tkc_free(tk);
    }
    return 0;
}
