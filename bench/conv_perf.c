#include "tkc.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <string.h>

static uint32_t rng_state = 1;
static float frand(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((int)(rng_state >> 8) / 8388608.0f) - 1.0f;
}
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec + 1e-9 * ts.tv_nsec;
}
static void run_one(tkc_t *tk, const char *name, int T, int F, int Cin, int Cout,
                    int st, int sf, int reps) {
    int To = (T - 1) / st + 1, Fo = (F - 1) / sf + 1;
    size_t ni = (size_t)T * F * Cin, nw = (size_t)Cout * Cin * 9;
    size_t no = (size_t)To * Fo * Cout;
    float *in = malloc(ni * sizeof(*in));
    float *w = malloc(nw * sizeof(*w));
    float *b = malloc((size_t)Cout * sizeof(*b));
    float *out = malloc(no * sizeof(*out));
    if (!in || !w || !b || !out) { fprintf(stderr, "alloc failed\n"); exit(2); }
    for (size_t i = 0; i < ni; i++) in[i] = frand();
    for (size_t i = 0; i < nw; i++) w[i] = frand();
    for (int i = 0; i < Cout; i++) b[i] = frand();
    memset(out, 0, no * sizeof(*out));
    tkc_conv3x3_pooled(tk, in, 1, T, F, Cin, w, b, out, Cout, st, sf, &To, &Fo);
    double t0 = now_s();
    for (int r = 0; r < reps; r++)
        tkc_conv3x3_pooled(tk, in, 1, T, F, Cin, w, b, out, Cout, st, sf, &To, &Fo);
    double dt = now_s() - t0;
    double sum = 0.0;
    for (size_t i = 0; i < no; i += no / 17 + 1) sum += out[i];
    printf("%s T=%d F=%d C=%d->%d s=%d,%d reps=%d %.6f s/call checksum=%.9g\n",
           name, T, F, Cin, Cout, st, sf, reps, dt / reps, sum);
    free(in); free(w); free(b); free(out);
}
int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    tkc_t tk;
    memset(&tk, 0, sizeof(tk));
    tk.cfg.threads = threads;
    if (threads > 1) tk.pool = tkc_pool_create(threads);
    run_one(&tk, "input", 64, 229, 6, 64, 1, 1, reps);
    run_one(&tk, "down1", 64 + 7, 229 + 3, 64, 128, 2, 1, reps);
    run_one(&tk, "down2", 36, 232, 128, 256, 2, 2, reps);
    run_one(&tk, "down3", 18, 116, 256, 256, 2, 2, reps);
    run_one(&tk, "down4", 9, 58, 256, 256, 1, 1, reps);
    if (tk.pool) tkc_pool_destroy(tk.pool);
    return 0;
}
