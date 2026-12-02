#include "tkc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned state = 7u;
static float next_float(void) {
    state = state * 1664525u + 1013904223u;
    return ((int)(state >> 8) / 8388608.0f) - 1.0f;
}

static void reference(const float *in, int N, int T, int F, int Cin,
                     const float *w, const float *bias, float *out,
                     int Cout, int st, int sf, int *To, int *Fo) {
    *To = (T - 1) / st + 1;
    *Fo = (F - 1) / sf + 1;
    for (int n = 0; n < N; n++)
        for (int t = 0; t < *To; t++)
            for (int f = 0; f < *Fo; f++)
                for (int c = 0; c < Cout; c++) {
                    float acc = bias[c];
                    for (int ky = 0; ky < 3; ky++) {
                        int ti = t * st + ky - 1;
                        if (ti < 0 || ti >= T) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int fi = f * sf + kx - 1;
                            if (fi < 0 || fi >= F) continue;
                            const float *ir = in + ((size_t)n * T + ti) * F * Cin
                                            + (size_t)fi * Cin;
                            const float *wr = w + ((size_t)c * Cin) * 9 + ky * 3 + kx;
                            for (int ci = 0; ci < Cin; ci++) acc += ir[ci] * wr[(size_t)ci * 9];
                        }
                    }
                    out[((size_t)n * *To * *Fo + (size_t)t * *Fo + f) * Cout + c] = acc;
                }
}

static double rel_err(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num / (den > 0.0 ? den : 1.0));
}

static int run_case(const char *name, int N, int T, int F, int Cin, int Cout,
                    int st, int sf, tkc_t *serial, tkc_t *threaded) {
    int To = (T - 1) / st + 1, Fo = (F - 1) / sf + 1;
    size_t ni = (size_t)N * T * F * Cin;
    size_t nw = (size_t)Cout * Cin * 9;
    size_t no = (size_t)N * To * Fo * Cout;
    float *in = malloc(ni * sizeof(*in));
    float *w = malloc(nw * sizeof(*w));
    float *b = malloc((size_t)Cout * sizeof(*b));
    float *ref = malloc(no * sizeof(*ref));
    float *a = malloc(no * sizeof(*a));
    float *z = malloc(no * sizeof(*z));
    if (!in || !w || !b || !ref || !a || !z) {
        fprintf(stderr, "%s: allocation failed\n", name);
        free(in); free(w); free(b); free(ref); free(a); free(z);
        return 0;
    }
    for (size_t i = 0; i < ni; i++) in[i] = next_float();
    for (size_t i = 0; i < nw; i++) w[i] = next_float();
    for (int i = 0; i < Cout; i++) b[i] = next_float();
    reference(in, N, T, F, Cin, w, b, ref, Cout, st, sf, &To, &Fo);
    int ta = 0, fa = 0, tz = 0, fz = 0;
    tkc_conv3x3_pooled(serial, in, N, T, F, Cin, w, b, a, Cout, st, sf, &ta, &fa);
    tkc_conv3x3_pooled(threaded, in, N, T, F, Cin, w, b, z, Cout, st, sf, &tz, &fz);
    double rel = rel_err(a, ref, no);
    int ok = ta == To && fa == Fo && tz == To && fz == Fo && rel < 2e-5;
    if (!ok || memcmp(a, z, no * sizeof(*a)) != 0) {
        fprintf(stderr, "%s: FAIL sizes=%d,%d/%d,%d rel=%g equal=%d\n",
                name, ta, fa, tz, fz, rel, memcmp(a, z, no * sizeof(*a)) == 0);
        ok = 0;
    } else {
        printf("[ok] %-24s rel=%g bit-identical\n", name, rel);
    }
    free(in); free(w); free(b); free(ref); free(a); free(z);
    return ok;
}

int main(void) {
    tkc_t serial, threaded;
    memset(&serial, 0, sizeof(serial));
    memset(&threaded, 0, sizeof(threaded));
    serial.cfg.threads = 1;
    threaded.cfg.threads = 4;
    threaded.pool = tkc_pool_create(4);
    if (!threaded.pool) {
        fprintf(stderr, "thread pool creation failed\n");
        return 2;
    }
    int ok = 1;
    /* Cin<32 keeps this on the direct AVX2 path while Cout=64 exercises a
     * complete vector block rather than only the old Cout=13 tail case. */
    ok &= run_case("direct full vector block", 2, 17, 19, 16, 64, 1, 1,
                   &serial, &threaded);
    ok &= run_case("direct stride tails", 2, 17, 19, 16, 64, 2, 2,
                   &serial, &threaded);
    /* These dimensions match the large down-convolution channel regime and
     * select the tiled im2col/GEMM implementation. */
    ok &= run_case("production 64->128", 2, 23, 37, 64, 128, 2, 1,
                   &serial, &threaded);
    ok &= run_case("production 128->256", 2, 19, 23, 128, 256, 2, 2,
                   &serial, &threaded);
    ok &= run_case("production 256->256", 1, 11, 17, 256, 256, 1, 1,
                   &serial, &threaded);
    tkc_pool_destroy(threaded.pool);
    return ok ? 0 : 1;
}
