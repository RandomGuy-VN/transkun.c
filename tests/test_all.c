/* test_all.c - unit + integration tests.
 *
 * Everything here is self-contained: no checkpoint and no Python are needed.
 * Kernels are checked against naive reference implementations, threaded
 * kernels are additionally checked bit-for-bit against their serial path, and
 * the loaders are fed malformed inputs.  Passing a .tkw path adds a full
 * synthetic-weight end-to-end transcription (make e2e).
 */
#define _POSIX_C_SOURCE 200809L
#include "tkc.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

/* ---------------- deterministic RNG / helpers ---------------- */
static uint32_t rng_state = 0x12345678u;
static uint32_t xr(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}
static float frand(float lo, float hi) {
    return lo + (hi - lo) * (float)(xr() >> 8) / 16777216.0f;
}
static void fill(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = frand(lo, hi);
}
static double rel_err(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num / (den > 0 ? den : 1.0));
}
static int same_floats(const float *a, const float *b, size_t n) {
    return memcmp(a, b, n * sizeof(float)) == 0;
}
static int write_file(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = (n == 0) || (fwrite(data, 1, n, f) == n);
    if (fclose(f) != 0) ok = 0;
    return ok;
}
static tkc_t *mk_ctx(int threads) {
    tkc_t *tk = NULL;
    tkc_config cfg = {0};
    cfg.threads = threads;
    if (tkc_create(&tk, &cfg) != TKC_OK) return NULL;
    return tk;
}

/* ---------------- naive references ---------------- */

/* out[n][to][fo][Cout], W[Cout][Cin][3][3], pad=1 */
static void ref_conv3x3(const float *in, int N, int T, int F, int Cin,
                        const float *w, const float *bias, float *out,
                        int Cout, int st, int sf, int *To, int *Fo) {
    int to = (T - 1) / st + 1, fo = (F - 1) / sf + 1;
    *To = to; *Fo = fo;
    for (int n = 0; n < N; n++)
        for (int t = 0; t < to; t++)
            for (int f = 0; f < fo; f++)
                for (int c = 0; c < Cout; c++) {
                    double acc = bias[c];
                    for (int ky = 0; ky < 3; ky++) {
                        int ti = t * st + ky - 1;
                        if (ti < 0 || ti >= T) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int fi = f * sf + kx - 1;
                            if (fi < 0 || fi >= F) continue;
                            for (int ci = 0; ci < Cin; ci++) {
                                double v = in[((size_t)n * T + ti) * F * Cin + (size_t)fi * Cin + ci];
                                double ww = w[((size_t)c * Cin + ci) * 9 + ky * 3 + kx];
                                acc += v * ww;
                            }
                        }
                    }
                    out[((size_t)n * to + t) * fo * Cout + (size_t)f * Cout + c] = (float)acc;
                }
}

/* NHWC x/out [N][HW][C] */
static void ref_gn_nhwc(const float *x, float *out, const float *w, const float *b,
                        int N, int HW, int C, int groups) {
    int cg = C / groups;
    for (int n = 0; n < N; n++)
        for (int g = 0; g < groups; g++) {
            double s = 0, ss = 0;
            long long cnt = (long long)HW * cg;
            for (int p = 0; p < HW; p++)
                for (int c = g * cg; c < (g + 1) * cg; c++) {
                    double v = x[((size_t)n * HW + p) * C + c];
                    s += v; ss += v * v;
                }
            double mean = s / cnt;
            double var = ss / cnt - mean * mean;
            if (var < 0) var = 0;
            double inv = 1.0 / sqrt(var + 1e-5);
            for (int p = 0; p < HW; p++)
                for (int c = g * cg; c < (g + 1) * cg; c++) {
                    double v = x[((size_t)n * HW + p) * C + c];
                    out[((size_t)n * HW + p) * C + c] =
                        (float)((v - mean) * inv * w[c] + b[c]);
                }
        }
}

/* NCHW x/out [N][C][HW] */
static void ref_gn_nchw(const float *x, float *out, const float *w, const float *b,
                        int N, int C, int HW, int groups) {
    int cg = C / groups;
    for (int n = 0; n < N; n++)
        for (int g = 0; g < groups; g++) {
            double s = 0, ss = 0;
            long long cnt = (long long)HW * cg;
            for (int c = g * cg; c < (g + 1) * cg; c++)
                for (int p = 0; p < HW; p++) {
                    double v = x[((size_t)n * C + c) * HW + p];
                    s += v; ss += v * v;
                }
            double mean = s / cnt;
            double var = ss / cnt - mean * mean;
            if (var < 0) var = 0;
            double inv = 1.0 / sqrt(var + 1e-5);
            for (int c = g * cg; c < (g + 1) * cg; c++)
                for (int p = 0; p < HW; p++) {
                    double v = x[((size_t)n * C + c) * HW + p];
                    out[((size_t)n * C + c) * HW + p] =
                        (float)((v - mean) * inv * w[c] + b[c]);
                }
        }
}

/* ConvTranspose1d k=8 s=8: out[s][t0*8+ph][c] = bias[c] + sum_i in[s][t0][i]*w[i][c][ph] */
static void ref_upconv(const float *in, int n_sym, int n_rows, int Cin,
                       const float *w, const float *bias, float *out,
                       int Cout, int T_out) {
    for (int s = 0; s < n_sym; s++)
        for (int t0 = 0; t0 < n_rows; t0++)
            for (int ph = 0; ph < 8; ph++) {
                int t = t0 * 8 + ph;
                if (t >= T_out) break;
                for (int c = 0; c < Cout; c++) {
                    double acc = bias[c];
                    for (int i = 0; i < Cin; i++)
                        acc += (double)in[((size_t)s * n_rows + t0) * Cin + i]
                             * w[((size_t)i * Cout + c) * 8 + ph];
                    out[((size_t)s * T_out + t) * Cout + c] = (float)acc;
                }
            }
}

/* reference posemb: coords [n][cd] -> MLP(cos(coord@W^T+b)) */
static void ref_posemb(const float *coords, int n, int cd, int E, int H,
                       const float *pw, const float *pb,
                       const float *m0w, const float *m0b,
                       const float *m2w, const float *m2b, float *out) {
    double *z = (double*)malloc((size_t)E * sizeof(double));
    double *h = (double*)malloc((size_t)H * sizeof(double));
    double scale = 1.0 / sqrt((double)E / 2.0);
    for (int p = 0; p < n; p++) {
        for (int e = 0; e < E; e++) {
            double phi = pb[e];
            for (int d = 0; d < cd; d++)
                phi += (double)coords[(size_t)p * cd + d] * pw[(size_t)e * cd + d];
            z[e] = cos(phi) * scale;
        }
        for (int j = 0; j < H; j++) {
            double acc = m0b[j];
            for (int e = 0; e < E; e++) acc += z[e] * m0w[(size_t)j * E + e];
            h[j] = tkc_gelu((float)acc);
        }
        for (int e = 0; e < E; e++) {
            double acc = m2b[e];
            for (int j = 0; j < H; j++) acc += h[j] * m2w[(size_t)e * H + j];
            out[(size_t)p * E + e] = (float)acc;
        }
    }
    free(z); free(h);
}

/* reference one BasicBlock axis: rows are contiguous 256 floats.
 * q/k/v projection W is [in][out]; out_proj and FFN weights use [out][in]. */
static void ref_axis(float *xq, const float *xk, int tokens, const tkc_block_mod *m) {
    const int D = 256, H = 8, HD = 32;
    size_t td = (size_t)tokens * D;
    double *normed = (double*)malloc(td * sizeof(double));
    double *q = (double*)malloc(td * sizeof(double));
    double *k = (double*)malloc(td * sizeof(double));
    double *v = (double*)malloc(td * sizeof(double));
    double *av = (double*)malloc(td * sizeof(double));
    double *s = (double*)malloc((size_t)tokens * tokens * sizeof(double));
    double *ffn = (double*)malloc((size_t)tokens * TKC_FFN_HIDDEN * sizeof(double));
    for (int a = 0; a < tokens; a++) {
        double ss = 0;
        for (int d = 0; d < D; d++) ss += (double)xq[(size_t)a * D + d] * xq[(size_t)a * D + d];
        double inv = 1.0 / sqrt(ss / D + TKC_RMS_EPS);
        for (int d = 0; d < D; d++) normed[(size_t)a * D + d] = xq[(size_t)a * D + d] * inv;
    }
    for (int a = 0; a < tokens; a++)
        for (int d = 0; d < D; d++) {
            double aq = 0, ak = 0, avv = 0;
            for (int e = 0; e < D; e++) {
                aq  += normed[(size_t)a * D + e] * m->wq[(size_t)e * D + d];
                ak  += (double)xk[(size_t)a * D + e] * m->wk[(size_t)e * D + d];
                avv += (double)xk[(size_t)a * D + e] * m->wv[(size_t)e * D + d];
            }
            q[(size_t)a * D + d] = aq;
            k[(size_t)a * D + d] = ak;
            v[(size_t)a * D + d] = avv;
        }
    for (int hd = 0; hd < H; hd++) {
        for (int a = 0; a < tokens; a++)
            for (int b = 0; b < tokens; b++) {
                double acc = 0;
                for (int d = 0; d < HD; d++)
                    acc += q[(size_t)a * D + hd * HD + d] * k[(size_t)b * D + hd * HD + d];
                s[(size_t)a * tokens + b] = acc / sqrt((double)HD);
            }
        for (int a = 0; a < tokens; a++) {
            double *row = s + (size_t)a * tokens;
            double mx = row[0];
            for (int b = 1; b < tokens; b++) if (row[b] > mx) mx = row[b];
            double sum = 0;
            for (int b = 0; b < tokens; b++) { row[b] = exp(row[b] - mx); sum += row[b]; }
            for (int b = 0; b < tokens; b++) row[b] /= sum;
        }
        for (int a = 0; a < tokens; a++)
            for (int d = 0; d < HD; d++) {
                double acc = 0;
                for (int b = 0; b < tokens; b++)
                    acc += s[(size_t)a * tokens + b] * v[(size_t)b * D + hd * HD + d];
                av[(size_t)a * D + hd * HD + d] = acc;
            }
    }
    for (int a = 0; a < tokens; a++)
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int e = 0; e < D; e++) acc += av[(size_t)a * D + e] * m->wo[(size_t)d * D + e];
            xq[(size_t)a * D + d] += (float)(m->scale[d] * (acc + m->bo[d]));
        }
    for (int a = 0; a < tokens; a++) {
        double ss = 0;
        for (int d = 0; d < D; d++) ss += (double)xq[(size_t)a * D + d] * xq[(size_t)a * D + d];
        double inv = 1.0 / sqrt(ss / D + TKC_RMS_EPS);
        for (int d = 0; d < D; d++) normed[(size_t)a * D + d] = xq[(size_t)a * D + d] * inv;
    }
    for (int a = 0; a < tokens; a++)
        for (int j = 0; j < TKC_FFN_HIDDEN; j++) {
            double acc = m->f0b[j];
            for (int e = 0; e < D; e++) acc += normed[(size_t)a * D + e] * m->f0w[(size_t)j * D + e];
            ffn[(size_t)a * TKC_FFN_HIDDEN + j] = tkc_gelu((float)acc);
        }
    for (int a = 0; a < tokens; a++)
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int j = 0; j < TKC_FFN_HIDDEN; j++)
                acc += ffn[(size_t)a * TKC_FFN_HIDDEN + j] * m->f2w[(size_t)d * TKC_FFN_HIDDEN + j];
            xq[(size_t)a * D + d] += (float)(m->fscale[d] * (acc + m->f2b[d]));
        }
    free(normed); free(q); free(k); free(v); free(av); free(s); free(ffn);
}

static void transpose_256(float *dst, const float *src, int A, int B) {
    for (int a = 0; a < A; a++)
        for (int b = 0; b < B; b++)
            memcpy(dst + ((size_t)b * A + a) * 256, src + ((size_t)a * B + b) * 256,
                   256 * sizeof(float));
}

static void ref_basic_block(const float *h0, int T, int F,
                            const tkc_block_mod *mF, const tkc_block_mod *mT,
                            float *out) {
    size_t n = (size_t)T * F * 256;
    float *h = (float*)malloc(n * sizeof(float));
    float *h0T = (float*)malloc(n * sizeof(float));
    float *hT = (float*)malloc(n * sizeof(float));
    memcpy(h, h0, n * sizeof(float));
    for (int t = 0; t < T; t++)
        ref_axis(h + (size_t)t * F * 256, h0 + (size_t)t * F * 256, F, mF);
    transpose_256(hT, h, T, F);
    transpose_256(h0T, h0, T, F);
    for (int f = 0; f < F; f++)
        ref_axis(hT + (size_t)f * T * 256, h0T + (size_t)f * T * 256, T, mT);
    transpose_256(out, hT, F, T);
    free(h); free(h0T); free(hT);
}

/* ---------------- front-end / math smoke tests ---------------- */

/* naive complex DFT (double) for reference */
static void naive_rfft(const float *x, int N, double *out_re, double *out_im) {
    for (int k = 0; k <= N / 2; k++) {
        double re = 0, im = 0;
        for (int n = 0; n < N; n++) {
            double a = -2.0 * M_PI * k * n / N;
            re += (double)x[n] * cos(a);
            im += (double)x[n] * sin(a);
        }
        out_re[k] = re / sqrt((double)N);   /* ortho */
        out_im[k] = im / sqrt((double)N);
    }
}

static void test_fft(void) {
    tkc_t *tk = mk_ctx(1);
    CHECK(tk != NULL, "create");
    if (!tk) return;
    static float x[4096];
    fill(x, 4096, -0.5f, 0.5f);
    float spec[2049 * 2];
    tkc_fft_rfft_ortho(tk, x, 1, 0, spec);
    double re[2049], im[2049];
    naive_rfft(x, 4096, re, im);
    double num = 0, den = 0;
    for (int k = 0; k < 2049; k++) {
        double dr = spec[2*k] - re[k], di = spec[2*k+1] - im[k];
        num += dr*dr + di*di;
        den += re[k]*re[k] + im[k]*im[k];
    }
    double rel = sqrt(num / den);
    CHECK(rel < 1e-4, "rfft rel err %g", rel);
    tkc_free(tk);
    printf("[ok] fft rel_err=%.3e\n", rel);
}

static void test_gemm(void) {
    const int M = 97, N = 53, K = 71;
    static float A[97*71], A2[71*97], B[71*53], B2[53*71], C[97*53], Cn[97*53];
    fill(A, M*K, -1.0f, 1.0f);
    fill(B, K*N, -1.0f, 1.0f);
    for (int k = 0; k < K; k++) for (int m = 0; m < M; m++) A2[k*97+m] = A[m*71+k];
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) B2[n*71+k] = B[k*53+n];
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        double acc = 0; for (int k = 0; k < K; k++) acc += (double)A[m*71+k]*B[k*53+n];
        Cn[m*53+n] = (float)acc;
    }
    tkc_gemm('N', 'N', M, N, K, 1.0f, A, K, B, N, 0.f, C, N);
    double rel1 = rel_err(C, Cn, (size_t)M*N);
    float Ct[97*53];
    tkc_gemm('N', 'T', M, N, K, 1.0f, A, K, B2, 71, 0.f, Ct, N);
    double rel2 = rel_err(Ct, Cn, (size_t)M*N);
    tkc_gemm('T', 'N', M, N, K, 1.0f, A2, 97, B, N, 0.f, C, N);
    double rel3 = rel_err(C, Cn, (size_t)M*N);
    tkc_gemm('T', 'T', M, N, K, 1.0f, A2, 97, B2, 71, 0.f, C, N);
    double rel4 = rel_err(C, Cn, (size_t)M*N);
    /* beta / alpha / K=0 paths */
    float Cb[4] = {1,2,3,4}, Cb0[4] = {1,2,3,4};
    tkc_gemm('N', 'N', 2, 2, 0, 1.0f, NULL, 0, NULL, 0, 0.f, Cb, 2);
    CHECK(Cb[0] == 0.f && Cb[3] == 0.f, "gemm K=0 beta=0");
    tkc_gemm('N', 'N', 2, 2, 0, 1.0f, NULL, 0, NULL, 0, 2.f, Cb0, 2);
    CHECK(Cb0[0] == 2.f && Cb0[3] == 8.f, "gemm K=0 beta=2");
    CHECK(rel1 < 1e-5 && rel2 < 1e-5 && rel3 < 1e-5 && rel4 < 1e-5,
          "gemm rel errs %g %g %g %g", rel1, rel2, rel3, rel4);
    printf("[ok] gemm rel NN=%.2e NT=%.2e TN=%.2e TT=%.2e\n", rel1, rel2, rel3, rel4);
}

static void test_gelu_mel(void) {
    CHECK(tkc_gelu(0.f) == 0.f, "gelu(0)");
    double g1 = tkc_gelu(1.f);
    CHECK(fabs(g1 - 0.841344746) < 2e-5, "gelu(1)=%.7f", g1);
    CHECK(fabs(tkc_gelu(-8.f)) < 1e-6, "gelu(-8)=%g", tkc_gelu(-8.f));
    float v[8] = {0, 1, -8, 8, 0.5f, -0.5f, 2, -2};
    tkc_vec_gelu(v, 8);
    CHECK(fabs(v[1] - 0.841344746) < 2e-5 && fabs(v[6] - 1.954499736) < 2e-5,
          "vec_gelu");
    float m[6] = {0.f, -1.f, 1.f, 1e-5f, INFINITY, -INFINITY};
    tkc_mel_lognorm(m, 6, 1e-5f);
    CHECK(m[0] == 0.f && m[1] == 0.f, "lognorm low clamp");
    CHECK(fabs(m[2] - 1.f) < 1e-5, "lognorm 1 -> %g", m[2]);
    CHECK(m[4] == 0.f && m[5] == 0.f, "lognorm non-finite");
    /* upstream maps log(x+eps): values above 1 remain possible for x > 1 */
    for (int i = 0; i < 6; i++) CHECK(isfinite(m[i]) && m[i] >= 0.f && m[i] <= 100.f,
                                      "lognorm range %d", i);
    float keep[2] = {0.25f, 0.75f};
    tkc_mel_lognorm(keep, 2, 0.f);
    CHECK(keep[0] == 0.25f && keep[1] == 0.75f, "lognorm bad eps untouched");
    tkc_rmsnorm(keep, keep, NULL, 2, 1);
    CHECK(fabsf(keep[0] - 0.44721360f) < 1e-5, "rmsnorm %g", keep[0]);
    printf("[ok] gelu/mel/rmsnorm\n");
}

static void test_frontend(void) {
    tkc_t *tk = mk_ctx(1);
    CHECK(tk != NULL, "create");
    if (!tk) return;
    static float pcm[1234];
    fill(pcm, 1234, -0.4f, 0.4f);
    int T = 0;
    float mel[3 * TKC_NMEL * TKC_NWIN];
    int rc = tkc_frontend(tk, pcm, 1234, TKC_FS, 1, mel, &T);
    CHECK(rc == TKC_OK, "frontend rc=%d", rc);
    int T_ok = T;
    CHECK(T_ok == (int)ceil(1234.0 / TKC_HOP) + 1, "frontend T=%d", T_ok);
    int bad = 0;
    for (int i = 0; i < T_ok * TKC_NMEL * TKC_NWIN; i++)
        if (!isfinite(mel[i]) || mel[i] < 0.f || mel[i] > 100.f) bad++;
    CHECK(bad == 0, "frontend mel range bad=%d", bad);
    CHECK(tkc_frontend(tk, pcm, 1234, 8000, 1, mel, &T) == TKC_ERR_ARG, "frontend sr");
    CHECK(tkc_frontend(tk, NULL, 10, TKC_FS, 1, mel, &T) == TKC_ERR_ARG, "frontend null pcm");
    CHECK(tkc_frontend(tk, pcm, -1, TKC_FS, 1, mel, &T) == TKC_ERR_ARG, "frontend neg n");
    CHECK(tkc_frontend(tk, pcm, 10, TKC_FS, 1, NULL, &T) == TKC_ERR_ARG, "frontend null out");
    CHECK(tkc_frontend(tk, NULL, 0, TKC_FS, 1, mel, &T) == TKC_OK, "frontend empty");
    tkc_free(tk);
    printf("[ok] frontend T=%d range\n", T_ok);
}

/* ---------------- conv / groupnorm / upconv ---------------- */

static void test_conv(void) {
    enum { N = 2, T = 17, F = 11, Cin = 5, Cout = 13 };
    float *in = (float*)malloc((size_t)N * T * F * Cin * sizeof(float));
    float *w = (float*)malloc((size_t)Cout * Cin * 9 * sizeof(float));
    float *bias = (float*)malloc(Cout * sizeof(float));
    float *ref = (float*)malloc((size_t)N * T * F * Cout * sizeof(float));
    float *o1 = (float*)malloc((size_t)N * T * F * Cout * sizeof(float));
    float *o2 = (float*)malloc((size_t)N * T * F * Cout * sizeof(float));
    tkc_t *serial = NULL, *threaded = NULL;
    CHECK(in && w && bias && ref && o1 && o2, "conv alloc");
    if (!in || !w || !bias || !ref || !o1 || !o2) goto done;
    fill(in, (size_t)N * T * F * Cin, -1.f, 1.f);
    fill(w, (size_t)Cout * Cin * 9, -0.5f, 0.5f);
    fill(bias, Cout, -0.5f, 0.5f);

    serial = mk_ctx(1);
    threaded = mk_ctx(4);
    CHECK(serial && threaded, "conv ctx");
    static const int sts[4] = {1, 2, 2, 1};
    static const int sfs[4] = {1, 1, 2, 2};
    for (int k = 0; k < 4; k++) {
        int to = 0, fo = 0, t2 = 0, f2 = 0;
        ref_conv3x3(in, N, T, F, Cin, w, bias, ref, Cout, sts[k], sfs[k], &to, &fo);
        memset(o1, 0, (size_t)N * T * F * Cout * sizeof(float));
        memset(o2, 0, (size_t)N * T * F * Cout * sizeof(float));
        tkc_conv3x3_pooled(serial, in, N, T, F, Cin, w, bias, o1, Cout,
                           sts[k], sfs[k], &t2, &f2);
        tkc_conv3x3_pooled(threaded, in, N, T, F, Cin, w, bias, o2, Cout,
                           sts[k], sfs[k], &t2, &f2);
        size_t n_out = (size_t)N * to * fo * Cout;
        double rel = rel_err(o1, ref, n_out);
        CHECK(to == t2 && fo == f2, "conv sizes %d %d vs %d %d", to, fo, t2, f2);
        CHECK(rel < 2e-5, "conv stride %d,%d rel=%g", sts[k], sfs[k], rel);
        CHECK(same_floats(o1, o2, n_out), "conv threaded bit mismatch %d,%d",
              sts[k], sfs[k]);
    }
    int to = 7, fo = 7;
    tkc_conv3x3(NULL, N, T, F, Cin, NULL, NULL, o1, Cout, 1, 1, &to, &fo);
    CHECK(to == 0 && fo == 0, "conv invalid outs");
    tkc_conv3x3(in, 0, T, F, Cin, w, bias, o1, Cout, 1, 1, &to, &fo);
    CHECK(to == 0 && fo == 0, "conv invalid N");
done:
    tkc_free(serial);
    tkc_free(threaded);
    free(in); free(w); free(bias); free(ref); free(o1); free(o2);
    printf("[ok] conv 4 stride combos (serial+threaded)\n");
}

static void test_groupnorm(void) {
    enum { N = 2, HW = 19, C = 32 };
    size_t n = (size_t)N * HW * C;
    float *x = (float*)malloc(n * sizeof(float));
    float *ref = (float*)malloc(n * sizeof(float));
    float *o1 = (float*)malloc(n * sizeof(float));
    float *o2 = (float*)malloc(n * sizeof(float));
    float *w = (float*)malloc(C * sizeof(float));
    float *b = (float*)malloc(C * sizeof(float));
    tkc_t *serial = NULL, *threaded = NULL;
    CHECK(x && ref && o1 && o2 && w && b, "gn alloc");
    if (!x || !ref || !o1 || !o2 || !w || !b) goto done;
    fill(x, n, -2.f, 2.f);
    fill(w, C, -1.f, 1.f);
    fill(b, C, -1.f, 1.f);
    serial = mk_ctx(1);
    threaded = mk_ctx(4);
    CHECK(serial && threaded, "gn ctx");
    int groups = 4;
    ref_gn_nhwc(x, ref, w, b, N, HW, C, groups);
    tkc_groupnorm_nhwc_pooled(serial, x, o1, w, b, N, HW, C, groups);
    tkc_groupnorm_nhwc_pooled(threaded, x, o2, w, b, N, HW, C, groups);
    double rel = rel_err(o1, ref, n);
    CHECK(rel < 2e-5, "gn nhwc rel=%g", rel);
    CHECK(same_floats(o1, o2, n), "gn nhwc threaded bit mismatch");

    /* NCHW path vs NHWC on the same mathematical tensor */
    float *xn = (float*)malloc(n * sizeof(float));
    float *on = (float*)malloc(n * sizeof(float));
    CHECK(xn && on, "gn nchw alloc");
    if (xn && on) {
        for (int nn = 0; nn < N; nn++)
            for (int c = 0; c < C; c++)
                for (int p = 0; p < HW; p++)
                    xn[((size_t)nn * C + c) * HW + p] = x[((size_t)nn * HW + p) * C + c];
        tkc_groupnorm(xn, on, w, b, N, C, HW, groups);
        float *refn = (float*)malloc(n * sizeof(float));
        if (refn) {
            ref_gn_nchw(xn, refn, w, b, N, C, HW, groups);
            CHECK(rel_err(on, refn, n) < 2e-5, "gn nchw rel=%g", rel_err(on, refn, n));
            free(refn);
        }
        int mism = 0;
        for (int nn = 0; nn < N; nn++)
            for (int c = 0; c < C; c++)
                for (int p = 0; p < HW; p++) {
                    float a = on[((size_t)nn * C + c) * HW + p];
                    float bb = o1[((size_t)nn * HW + p) * C + c];
                    if (fabsf(a - bb) > 2e-5f * (1.f + fabsf(bb))) mism++;
                }
        CHECK(mism == 0, "gn nchw vs nhwc mism=%d", mism);
    }

    /* invalid group count: output must be untouched, no crash */
    float sent[8];
    for (int i = 0; i < 8; i++) sent[i] = 42.f;
    tkc_groupnorm_nhwc_pooled(serial, x, sent, w, b, N, HW, C, 7);
    int untouched = 1;
    for (int i = 0; i < 8; i++) if (sent[i] != 42.f) untouched = 0;
    CHECK(untouched, "gn invalid groups untouched");
    free(xn); free(on);
done:
    tkc_free(serial); tkc_free(threaded);
    free(x); free(ref); free(o1); free(o2); free(w); free(b);
    printf("[ok] groupnorm nhwc/nchw (serial+threaded)\n");
}

static void test_upconv(void) {
    enum { NS = 3, ROWS = 5, CIN = 4, COUT = 7, TOUT = 37 };
    size_t ni = (size_t)NS * ROWS * CIN;
    size_t no = (size_t)NS * TOUT * COUT;
    float *in = (float*)malloc(ni * sizeof(float));
    float *w = (float*)malloc((size_t)CIN * COUT * 8 * sizeof(float));
    float *bias = (float*)malloc(COUT * sizeof(float));
    float *ref = (float*)malloc(no * sizeof(float));
    float *o1 = (float*)malloc(no * sizeof(float));
    float *o2 = (float*)malloc(no * sizeof(float));
    float *o3 = (float*)malloc(no * sizeof(float));
    tkc_t *serial = NULL, *threaded = NULL;
    CHECK(in && w && bias && ref && o1 && o2 && o3, "upconv alloc");
    if (!in || !w || !bias || !ref || !o1 || !o2 || !o3) goto done;
    fill(in, ni, -1.f, 1.f);
    fill(w, (size_t)CIN * COUT * 8, -0.5f, 0.5f);
    fill(bias, COUT, -0.5f, 0.5f);
    ref_upconv(in, NS, ROWS, CIN, w, bias, ref, COUT, TOUT);
    serial = mk_ctx(1);
    threaded = mk_ctx(4);
    CHECK(serial && threaded, "upconv ctx");
    tkc_upconv_k8s8_n(serial, in, NS, ROWS, CIN, w, bias, o1, COUT, TOUT);
    tkc_upconv_k8s8_n(threaded, in, NS, ROWS, CIN, w, bias, o2, COUT, TOUT);
    for (int s = 0; s < NS; s++)
        tkc_upconv_k8s8(in + (size_t)s * ROWS * CIN, ROWS, CIN, w, bias,
                        o3 + (size_t)s * TOUT * COUT, COUT, TOUT);
    double rel = rel_err(o1, ref, no);
    CHECK(rel < 2e-6, "upconv rel=%g", rel);
    CHECK(same_floats(o1, o2, no), "upconv threaded bit mismatch");
    CHECK(same_floats(o1, o3, no), "upconv batch vs single mismatch");
    float sent[16];
    for (int i = 0; i < 16; i++) sent[i] = 7.f;
    tkc_upconv_k8s8_n(serial, NULL, 1, ROWS, CIN, w, bias, sent, COUT, TOUT);
    CHECK(sent[0] == 7.f, "upconv invalid untouched");
done:
    tkc_free(serial); tkc_free(threaded);
    free(in); free(w); free(bias); free(ref); free(o1); free(o2); free(o3);
    printf("[ok] upconv Tail T_out=%d (serial+threaded+batch)\n", TOUT);
}

/* ---------------- attention / posemb ---------------- */

typedef struct {
    float *wq, *wk, *wv, *wo, *bo, *scale;
    float *f0w, *f0b, *f2w, *f2b, *fscale;
    tkc_block_mod m;
} block_store;

static void block_init(block_store *s) {
    s->wq = (float*)malloc(256 * 256 * sizeof(float));
    s->wk = (float*)malloc(256 * 256 * sizeof(float));
    s->wv = (float*)malloc(256 * 256 * sizeof(float));
    s->wo = (float*)malloc(256 * 256 * sizeof(float));
    s->bo = (float*)malloc(256 * sizeof(float));
    s->scale = (float*)malloc(256 * sizeof(float));
    s->f0w = (float*)malloc(1024 * 256 * sizeof(float));
    s->f0b = (float*)malloc(1024 * sizeof(float));
    s->f2w = (float*)malloc(256 * 1024 * sizeof(float));
    s->f2b = (float*)malloc(256 * sizeof(float));
    s->fscale = (float*)malloc(256 * sizeof(float));
    if (!s->wq || !s->wk || !s->wv || !s->wo || !s->bo || !s->scale ||
        !s->f0w || !s->f0b || !s->f2w || !s->f2b || !s->fscale) return;
    fill(s->wq, 256*256, -0.2f, 0.2f);
    fill(s->wk, 256*256, -0.2f, 0.2f);
    fill(s->wv, 256*256, -0.2f, 0.2f);
    fill(s->wo, 256*256, -0.2f, 0.2f);
    fill(s->bo, 256, -0.2f, 0.2f);
    fill(s->scale, 256, -1.f, 1.f);
    fill(s->f0w, 1024*256, -0.1f, 0.1f);
    fill(s->f0b, 1024, -0.1f, 0.1f);
    fill(s->f2w, 256*1024, -0.1f, 0.1f);
    fill(s->f2b, 256, -0.1f, 0.1f);
    fill(s->fscale, 256, -1.f, 1.f);
    s->m.wq = s->wq; s->m.wk = s->wk; s->m.wv = s->wv;
    s->m.wo = s->wo; s->m.bo = s->bo; s->m.scale = s->scale;
    s->m.f0w = s->f0w; s->m.f0b = s->f0b; s->m.f2w = s->f2w;
    s->m.f2b = s->f2b; s->m.fscale = s->fscale;
}

static void block_free(block_store *s) {
    free(s->wq); free(s->wk); free(s->wv); free(s->wo); free(s->bo); free(s->scale);
    free(s->f0w); free(s->f0b); free(s->f2w); free(s->f2b); free(s->fscale);
}

static void test_attention(void) {
    enum { T = 2, F = 3 };
    size_t nh = (size_t)T * F * 256;
    int G = T > F ? T : F;
    size_t per = 6 * (size_t)G * 256 + (size_t)G * G + (size_t)G * 1024;
    size_t nsc = 16 * per + 2 * nh;
    float *h0 = (float*)malloc(nh * sizeof(float));
    float *hs = (float*)malloc(nh * sizeof(float));
    float *ht = (float*)malloc(nh * sizeof(float));
    float *href = (float*)malloc(nh * sizeof(float));
    float *scratch = (float*)malloc(nsc * sizeof(float));
    block_store sf, st;
    memset(&sf, 0, sizeof sf); memset(&st, 0, sizeof st);
    block_init(&sf); block_init(&st);
    tkc_t *serial = NULL, *threaded = NULL;
    int ok = h0 && hs && ht && href && scratch && sf.wq && st.wq;
    CHECK(ok, "attention alloc");
    if (ok) {
        fill(h0, nh, -1.f, 1.f);
        serial = mk_ctx(1);
        threaded = mk_ctx(4);
        CHECK(serial && threaded, "attention ctx");
        memcpy(hs, h0, nh * sizeof(float));
        memcpy(ht, h0, nh * sizeof(float));
        tkc_basic_block(serial, hs, T, F, &sf.m, &st.m, scratch);
        tkc_basic_block(threaded, ht, T, F, &sf.m, &st.m, scratch);
        CHECK(same_floats(hs, ht, nh), "attention threaded bit mismatch");
        ref_basic_block(h0, T, F, &sf.m, &st.m, href);
        double rel = rel_err(hs, href, nh);
        CHECK(rel < 5e-4, "attention vs reference rel=%g", rel);
        int bad = 0;
        for (size_t i = 0; i < nh; i++) if (!isfinite(hs[i])) bad++;
        CHECK(bad == 0, "attention non-finite");
        printf("[ok] basic block ref rel=%.2e (serial+threaded)\n", rel);
    }
    tkc_free(serial);
    tkc_free(threaded);
    block_free(&sf); block_free(&st);
    free(h0); free(hs); free(ht); free(href); free(scratch);
}

typedef struct {
    tkc_tensor ts[32];
    float *data[32];
    int n;
} synth_tab;

static int synth_add(synth_tab *st, const char *name, int nd,
                     const uint32_t *dims, int zero) {
    int i = st->n++;
    tkc_tensor *t = &st->ts[i];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->dtype = 0;
    t->ndim = (uint32_t)nd;
    size_t cnt = 1;
    for (int d = 0; d < nd; d++) { t->dims[d] = dims[d]; cnt *= dims[d]; }
    t->nbytes = (uint64_t)cnt * 4;
    float *p = (float*)malloc(cnt * sizeof(float));
    if (!p) return 0;
    if (zero) memset(p, 0, cnt * sizeof(float));
    else fill(p, cnt, -0.2f, 0.2f);
    t->data = p;
    st->data[i] = p;
    return 1;
}

static int synth_install(tkc_t *tk, const synth_tab *st) {
    tkc_tensor *a = (tkc_tensor*)malloc((size_t)st->n * sizeof *a);
    if (!a) return 0;
    memcpy(a, st->ts, (size_t)st->n * sizeof *a);
    tk->tensors = a;
    tk->n_tensors = st->n;
    return 1;
}

static int synth_posemb(synth_tab *st, int zero) {
    int ok = 1;
    ok &= synth_add(st, "backbone.posEmbedBuilder.proj.weight", 2, (uint32_t[]){64,1}, zero);
    ok &= synth_add(st, "backbone.posEmbedBuilder.proj.bias", 1, (uint32_t[]){64}, zero);
    ok &= synth_add(st, "backbone.posEmbedBuilder.mlp.0.weight", 2, (uint32_t[]){256,64}, zero);
    ok &= synth_add(st, "backbone.posEmbedBuilder.mlp.0.bias", 1, (uint32_t[]){256}, zero);
    ok &= synth_add(st, "backbone.posEmbedBuilder.mlp.3.weight", 2, (uint32_t[]){64,256}, zero);
    ok &= synth_add(st, "backbone.posEmbedBuilder.mlp.3.bias", 1, (uint32_t[]){64}, zero);
    const char *base[2] = { "backbone.posEmbedBuilderAttnTF",
                            "backbone.posEmbedBuilderAttnTE" };
    for (int b = 0; b < 2; b++) {
        char nm[96];
        snprintf(nm, sizeof nm, "%s.proj.weight", base[b]);
        ok &= synth_add(st, nm, 2, (uint32_t[]){256,2}, zero);
        snprintf(nm, sizeof nm, "%s.proj.bias", base[b]);
        ok &= synth_add(st, nm, 1, (uint32_t[]){256}, zero);
        snprintf(nm, sizeof nm, "%s.mlp.0.weight", base[b]);
        ok &= synth_add(st, nm, 2, (uint32_t[]){1024,256}, zero);
        snprintf(nm, sizeof nm, "%s.mlp.0.bias", base[b]);
        ok &= synth_add(st, nm, 1, (uint32_t[]){1024}, zero);
        snprintf(nm, sizeof nm, "%s.mlp.3.weight", base[b]);
        ok &= synth_add(st, nm, 2, (uint32_t[]){256,1024}, zero);
        snprintf(nm, sizeof nm, "%s.mlp.3.bias", base[b]);
        ok &= synth_add(st, nm, 1, (uint32_t[]){256}, zero);
    }
    return ok;
}

static void test_posemb(void) {
    synth_tab *st = (synth_tab*)calloc(1, sizeof *st);
    tkc_t *serial = NULL, *threaded = NULL, *empty = NULL;
    CHECK(st != NULL, "posemb tab");
    if (!st) return;
    int ok = synth_posemb(st, 0);
    CHECK(ok, "posemb tensors");
    if (!ok) goto done;
    serial = mk_ctx(1);
    threaded = mk_ctx(4);
    empty = mk_ctx(1);
    CHECK(serial && threaded && empty, "posemb ctx");
    if (!serial || !threaded || !empty) goto done;
    CHECK(synth_install(serial, st) && synth_install(threaded, st), "posemb install");

    /* input embedding: 7 points vs reference */
    {
        enum { NP = 7 };
        float out1[NP * 64], out2[NP * 64];
        float coords[NP];
        for (int i = 0; i < NP; i++) coords[i] = (float)i;
        const float *pw = st->data[0], *pb = st->data[1];
        const float *m0w = st->data[2], *m0b = st->data[3];
        const float *m2w = st->data[4], *m2b = st->data[5];
        tkc_posemb_input(serial, NP, out1);
        ref_posemb(coords, NP, 1, 64, 256, pw, pb, m0w, m0b, m2w, m2b, out2);
        double rel = rel_err(out1, out2, NP * 64);
        CHECK(rel < 5e-5, "posemb input rel=%g", rel);
    }
    /* grid embedding 3x2 */
    {
        enum { NT = 3, NF = 2 };
        float out1[NT * NF * 256], out2[NT * NF * 256];
        float coords[NT * NF * 2];
        int p = 0;
        for (int t = 0; t < NT; t++)
            for (int f = 0; f < NF; f++, p++) {
                coords[p*2] = (float)t; coords[p*2+1] = (float)f;
            }
        const float *pw = st->data[6], *pb = st->data[7];
        const float *m0w = st->data[8], *m0b = st->data[9];
        const float *m2w = st->data[10], *m2b = st->data[11];
        tkc_posemb_grid(serial, NT, NF, out1);
        ref_posemb(coords, NT * NF, 2, 256, 1024, pw, pb, m0w, m0b, m2w, m2b, out2);
        double rel = rel_err(out1, out2, NT * NF * 256);
        CHECK(rel < 5e-5, "posemb grid rel=%g", rel);
    }
    /* event embedding, 90 symbols at t=0 */
    {
        float out1[TKC_NSYM * 256], out2[TKC_NSYM * 256];
        float coords[TKC_NSYM * 2];
        for (int s = 0; s < TKC_NSYM; s++) {
            coords[s*2] = 0.f; coords[s*2+1] = (float)tkc_symbols[s];
        }
        const float *pw = st->data[12], *pb = st->data[13];
        const float *m0w = st->data[14], *m0b = st->data[15];
        const float *m2w = st->data[16], *m2b = st->data[17];
        tkc_posemb_events(serial, 1, out1);
        ref_posemb(coords, TKC_NSYM, 2, 256, 1024, pw, pb, m0w, m0b, m2w, m2b, out2);
        double rel = rel_err(out1, out2, TKC_NSYM * 256);
        CHECK(rel < 5e-5, "posemb events rel=%g", rel);
    }
    /* enough points to produce >1 tile: threaded vs serial bit-exact */
    {
        enum { NP = 600 };
        float *o1 = (float*)malloc(NP * 64 * sizeof(float));
        float *o2 = (float*)malloc(NP * 64 * sizeof(float));
        CHECK(o1 && o2, "posemb tiled alloc");
        if (o1 && o2) {
            tkc_posemb_input(serial, NP, o1);
            tkc_posemb_input(threaded, NP, o2);
            CHECK(same_floats(o1, o2, NP * 64), "posemb threaded bit mismatch");
            free(o1); free(o2);
        }
    }
    /* no weights: functions zero their output and never crash */
    {
        float out[4 * 64];
        for (int i = 0; i < 4 * 64; i++) out[i] = 9.f;
        tkc_posemb_input(empty, 4, out);
        int zero = 1;
        for (int i = 0; i < 4 * 64; i++) if (out[i] != 0.f) zero = 0;
        CHECK(zero, "posemb missing weights zeroed");
    }
    printf("[ok] posemb input/grid/events (ref+tiled)\n");
done:
    tkc_free(serial);
    tkc_free(threaded);
    tkc_free(empty);
    if (st->n > 0) {
        for (int i = 0; i < st->n; i++) free(st->data[i]);
    }
    free(st);
}

/* ---------------- semi-CRF / decode ---------------- */

static void test_viterbi(void) {
    enum { T = 10, MAXIV = 2 * T };
    float S[T*T];
    int iv[MAXIV*2], niv = -1;
    memset(S, 0, sizeof S);
    for (int i = 0; i < T; i++) S[i*T+i] = 1.f;
    int rc = tkc_viterbi_backward_capped(S, T, 0, iv, &niv, T - 1);
    CHECK(rc == TKC_ERR_MEM, "viterbi capped rc=%d", rc);
    CHECK(niv == 0, "viterbi capped niv=%d", niv);
    rc = tkc_viterbi_backward_capped(S, T, 0, iv, &niv, T);
    CHECK(rc == TKC_OK && niv == T, "viterbi cap exact rc=%d n=%d", rc, niv);
    for (int i = 0; i < niv; i++) CHECK(iv[2*i] == i && iv[2*i+1] == i, "viterbi singleton %d", i);
    memset(S, 0, sizeof S);
    tkc_viterbi_backward(S, T, 0, iv, &niv);
    CHECK(niv == 0, "viterbi all-zero n=%d", niv);
    S[T*T-1] = 1.f;
    tkc_viterbi_backward_capped(S, T, 0, iv, &niv, T);
    CHECK(niv == 1 && iv[0] == T-1 && iv[1] == T-1, "viterbi last singleton n=%d", niv);
    CHECK(tkc_viterbi_backward_capped(NULL, T, 0, iv, &niv, T) == TKC_ERR_ARG, "viterbi null score");
    CHECK(tkc_viterbi_backward_capped(S, 0, 0, iv, &niv, T) == TKC_ERR_ARG, "viterbi T=0");
    CHECK(tkc_viterbi_backward_capped(S, T, 0, iv, &niv, -1) == TKC_ERR_ARG, "viterbi max<0");
    /* forced start beyond the end must clamp, not read out of bounds */
    memset(S, 0, sizeof S);
    S[0] = 1.f;
    tkc_viterbi_backward_capped(S, T, T + 99, iv, &niv, T);
    CHECK(niv == 0, "viterbi forced clamp n=%d", niv);
    printf("[ok] viterbi capped/forced/clamps\n");
}

static void test_semicrf_decode(void) {
    enum { T = 12, MAXIV = 2 * T };
    size_t nq = (size_t)TKC_NSYM * T * 256;
    float *q = (float*)malloc(nq * sizeof(float));
    float *k = (float*)malloc(nq * sizeof(float));
    float *diag = (float*)malloc((size_t)TKC_NSYM * T * sizeof(float));
    int *forced = (int*)malloc(TKC_NSYM * sizeof(int));
    int *ivs = (int*)malloc((size_t)TKC_NSYM * MAXIV * 2 * sizeof(int));
    int *ivt = (int*)malloc((size_t)TKC_NSYM * MAXIV * 2 * sizeof(int));
    int *nivs = (int*)malloc(TKC_NSYM * sizeof(int));
    int *nivt = (int*)malloc(TKC_NSYM * sizeof(int));
    float *S = (float*)malloc((size_t)T * T * sizeof(float));
    int *ivr = (int*)malloc(MAXIV * 2 * sizeof(int));
    tkc_t *serial = NULL, *threaded = NULL;
    int ok = q && k && diag && forced && ivs && ivt && nivs && nivt && S && ivr;
    CHECK(ok, "semicrf alloc");
    if (!ok) goto done;
    fill(q, nq, -0.1f, 0.1f);
    fill(k, nq, -0.2f, 0.2f);
    fill(diag, (size_t)TKC_NSYM * T, -1.f, 1.f);
    for (int p = 0; p < TKC_NSYM; p++)
        forced[p] = (p % 3 == 0) ? -5 : (p % 3 == 1 ? T + 7 : 2);
    serial = mk_ctx(1);
    threaded = mk_ctx(4);
    CHECK(serial && threaded, "semicrf ctx");
    int rc1 = tkc_semicrf_decode(serial, q, k, diag, T, forced, ivs, nivs, MAXIV);
    int rc2 = tkc_semicrf_decode(threaded, q, k, diag, T, forced, ivt, nivt, MAXIV);
    CHECK(rc1 == TKC_OK && rc2 == TKC_OK, "semicrf rc %d %d", rc1, rc2);
    if (rc1 == TKC_OK && rc2 == TKC_OK) {
        CHECK(memcmp(nivs, nivt, TKC_NSYM * sizeof(int)) == 0, "semicrf threaded niv mismatch");
        size_t stride = (size_t)MAXIV * 2;
        for (int p = 0; p < TKC_NSYM; p++)
            CHECK(memcmp(ivs + (size_t)p * stride, ivt + (size_t)p * stride,
                         (size_t)nivs[p] * 2 * sizeof(int)) == 0,
                  "semicrf threaded iv mismatch p=%d", p);
        /* reference: same GEMM layout as decode, then capped viterbi per symbol */
        int mism = 0;
        for (int p = 0; p < TKC_NSYM; p++) {
            const float *qp = q + (size_t)p * T * 256;
            const float *kp = k + (size_t)p * T * 256;
            tkc_gemm('N', 'T', T, T, 256, 1.0f, kp, 256, qp, 256, 0.f, S, T);
            for (int e = 0; e < T; e++) {
                for (int b = e; b < T; b++) S[e*T+b] *= (float)(b - e);
                S[e*T+e] += diag[(size_t)p * T + e];
            }
            int fs = forced[p];
            if (fs < 0) fs = 0;
            if (fs >= T) fs = T - 1;
            int nr = 0;
            int rrc = tkc_viterbi_backward_capped(S, T, fs, ivr, &nr, MAXIV);
            if (rrc != TKC_OK || nr != nivs[p] ||
                memcmp(ivr, ivs + (size_t)p * MAXIV * 2,
                       (size_t)nr * 2 * sizeof(int)) != 0) mism++;
        }
        CHECK(mism == 0, "semicrf reference mism=%d", mism);
    }
    CHECK(tkc_semicrf_decode(serial, NULL, k, diag, T, forced, ivs, nivs, MAXIV) == TKC_ERR_ARG,
          "semicrf null");
    CHECK(tkc_semicrf_decode(serial, q, k, diag, T, forced, ivs, nivs, 0) == TKC_ERR_ARG,
          "semicrf maxiv=0");
    printf("[ok] semicrf decode threaded/ref\n");
done:
    tkc_free(serial);
    tkc_free(threaded);
    free(q); free(k); free(diag); free(forced);
    free(ivs); free(ivt); free(nivs); free(nivt); free(S); free(ivr);
}

static void test_resolve_overlapping(void) {
    tkc_note n[5];
    n[0] = (tkc_note){0, 2, 60, 100, 1, 1};
    n[1] = (tkc_note){1, 3, 60, 100, 1, 1};
    n[2] = (tkc_note){0, 1, 61, 100, 1, 1};
    n[3] = (tkc_note){2, 2, 62, 100, 1, 1};
    n[4] = (tkc_note){1, 2, 61, 100, 1, 1};
    int cnt = 5;
    tkc_resolve_overlapping(n, &cnt);
    CHECK(cnt == 4, "resolve n=%d", cnt);
    if (cnt == 4) {
        CHECK(n[0].pitch == 60 && n[0].start == 0 && n[0].end == 1,
              "resolve first %.2f %.2f %d", n[0].start, n[0].end, n[0].pitch);
        CHECK(n[1].pitch == 61 && n[1].start == 0 && n[1].end == 1, "resolve second");
        CHECK(n[2].pitch == 61 && n[2].start == 1 && n[2].end == 2, "resolve third");
        CHECK(n[3].pitch == 60 && n[3].start == 1 && n[3].end == 3, "resolve fourth");
    }
    int zero = 0;
    tkc_resolve_overlapping(NULL, &zero);
    CHECK(zero == 0, "resolve null");
    printf("[ok] resolveOverlapping\n");
}

static void test_arena_config(void) {
    tkc_t *tk = mk_ctx(1);
    CHECK(tk != NULL, "create");
    if (!tk) return;
    size_t mark = 0;
    tkc_arena_mark(tk, &mark);
    void *p = tkc_arena_alloc(tk, 1);
    CHECK(p != NULL && ((uintptr_t)p % TKC_ALIGN) == 0, "arena alignment");
    CHECK(tkc_arena_alloc(tk, tk->arena_size) == NULL, "arena exhaustion");
    tkc_arena_restore(tk, mark);
    void *p2 = tkc_arena_alloc(tk, 64);
    CHECK(p2 == p, "arena restore");
    CHECK(tkc_arena_alloc(NULL, 8) == NULL, "arena null");
    tkc_free(tk);

    tkc_config c = {0};
    c.threads = -5; c.segment_s = 0; c.segment_hop_s = 0; c.profile = 9;
    tkc_t *a = NULL;
    CHECK(tkc_create(&a, &c) == TKC_OK, "create invalid cfg");
    if (a) {
        CHECK(a->cfg.threads == 1 && a->cfg.segment_s == 16.0 &&
              a->cfg.segment_hop_s == 8.0 && a->cfg.profile == TKC_PROFILE_EXACT,
              "cfg clamp basic: %d %.3f %.3f %d", a->cfg.threads,
              a->cfg.segment_s, a->cfg.segment_hop_s, a->cfg.profile);
        tkc_free(a);
    }
    c = (tkc_config){0};
    c.threads = 1; c.segment_s = 100; c.segment_hop_s = 100;
    a = NULL;
    CHECK(tkc_create(&a, &c) == TKC_OK, "create clamp2");
    if (a) {
        CHECK(a->cfg.segment_s == 60.0 && a->cfg.segment_hop_s == 30.0,
              "cfg clamp2 %.3f %.3f", a->cfg.segment_s, a->cfg.segment_hop_s);
        tkc_free(a);
    }
    c = (tkc_config){0};
    c.threads = 1; c.segment_s = NAN; c.segment_hop_s = 0.01;
    a = NULL;
    CHECK(tkc_create(&a, &c) == TKC_OK, "create clamp3");
    if (a) {
        CHECK(a->cfg.segment_s == 16.0 && a->cfg.segment_hop_s == 0.1,
              "cfg clamp3 %.3f %.3f", a->cfg.segment_s, a->cfg.segment_hop_s);
        tkc_free(a);
    }
    c = (tkc_config){0};
    c.threads = 65; c.segment_s = 1.5; c.segment_hop_s = 1.0;
    a = NULL;
    CHECK(tkc_create(&a, &c) == TKC_OK, "create clamp4");
    if (a) {
        tkc_cpuinfo ci;
        tkc_cpu_detect(&ci);
        int want = ci.has_threads ? 64 : 1;
        CHECK(a->cfg.threads == want, "cfg threads clamp %d (want %d)",
              a->cfg.threads, want);
        tkc_free(a);
    }
    a = NULL;
    CHECK(tkc_create(&a, NULL) == TKC_OK && a && a->cfg.threads == 1, "create null cfg");
    tkc_free(a);
    CHECK(tkc_create(NULL, NULL) == TKC_ERR_ARG, "create null out");
    CHECK(tkc_free(NULL) == TKC_OK, "free null");
    printf("[ok] arena + config clamps\n");
}

/* ---------------- WAV ---------------- */

typedef struct { uint8_t *p; size_t n, cap; } bbuf;

static void bb_need(bbuf *b, size_t extra) {
    if (b->n + extra <= b->cap) return;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->n + extra) cap *= 2;
    uint8_t *p = (uint8_t*)realloc(b->p, cap);
    if (!p) return;   /* tests are small; allocation failure would fail later */
    b->p = p;
    b->cap = cap;
}
static void bb_u8(bbuf *b, uint8_t v) { bb_need(b, 1); b->p[b->n++] = v; }
static void bb_u16(bbuf *b, uint16_t v) {
    bb_u8(b, (uint8_t)v); bb_u8(b, (uint8_t)(v >> 8));
}
static void bb_u32(bbuf *b, uint32_t v) {
    bb_u8(b, (uint8_t)v); bb_u8(b, (uint8_t)(v >> 8));
    bb_u8(b, (uint8_t)(v >> 16)); bb_u8(b, (uint8_t)(v >> 24));
}
static void bb_mem(bbuf *b, const void *p, size_t n) {
    bb_need(b, n);
    if (n) memcpy(b->p + b->n, p, n);
    b->n += n;
}

static uint8_t *make_wav(int fmt, int ch, uint32_t rate, int bits,
                         const uint8_t *data, size_t dlen, int junk_odd,
                         size_t *out_n) {
    bbuf b = {0};
    bb_mem(&b, "RIFF", 4); bb_u32(&b, 0); bb_mem(&b, "WAVE", 4);
    if (junk_odd) {
        bb_mem(&b, "JUNK", 4); bb_u32(&b, 3);
        bb_mem(&b, "abc", 3); bb_u8(&b, 0);
    }
    bb_mem(&b, "fmt ", 4); bb_u32(&b, 16);
    bb_u16(&b, (uint16_t)fmt); bb_u16(&b, (uint16_t)ch);
    bb_u32(&b, rate);
    bb_u32(&b, (uint32_t)(rate * (uint64_t)(ch > 0 ? ch : 1) * (uint64_t)bits / 8));
    bb_u16(&b, (uint16_t)((ch > 0 ? ch : 1) * bits / 8));
    bb_u16(&b, (uint16_t)bits);
    bb_mem(&b, "data", 4); bb_u32(&b, (uint32_t)dlen);
    if (dlen) bb_mem(&b, data, dlen);
    if (dlen & 1u) bb_u8(&b, 0);
    uint32_t riff = (uint32_t)(b.n - 8);
    b.p[4] = (uint8_t)riff; b.p[5] = (uint8_t)(riff >> 8);
    b.p[6] = (uint8_t)(riff >> 16); b.p[7] = (uint8_t)(riff >> 24);
    *out_n = b.n;
    return b.p;
}

static void test_wav(void) {
    const char *path = "/tmp/tkc_test_wav.wav";
    size_t wn = 0;
    /* s16 mono */
    {
        enum { N = 1000 };
        int16_t buf[N];
        for (int i = 0; i < N; i++) buf[i] = (int16_t)(3000.0 * sin(2 * M_PI * i / 50.0));
        uint8_t *w = make_wav(1, 1, 44100, 16, (uint8_t*)buf, N * 2, 0, &wn);
        CHECK(write_file(path, w, wn), "wav write");
        free(w);
        float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
        int rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
        CHECK(rc == TKC_OK, "wav rc=%d", rc);
        if (rc == TKC_OK) {
            CHECK(n == N && sr == 44100 && ch == 1, "wav n=%lld sr=%d ch=%d",
                  (long long)n, sr, ch);
            CHECK(fabs(pcm[10] - buf[10] / 32768.0f) < 1e-6, "wav sample");
            free(pcm);
        }
    }
    /* s16 stereo -> mono fold */
    {
        int16_t buf[6] = {1000, -1000, 2000, 0, 3000, 1000};
        uint8_t *w = make_wav(1, 2, 48000, 16, (uint8_t*)buf, 12, 1, &wn);
        CHECK(write_file(path, w, wn), "wav stereo write");
        free(w);
        float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
        int rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
        CHECK(rc == TKC_OK && n == 3 && sr == 48000 && ch == 1,
              "wav stereo rc=%d n=%lld sr=%d ch=%d", rc, (long long)n, sr, ch);
        if (rc == TKC_OK) {
            CHECK(pcm[0] == 0.f && fabsf(pcm[1] - 1000.f/32768.f) < 1e-7 &&
                  fabsf(pcm[2] - 2000.f/32768.f) < 1e-7, "wav stereo fold");
            free(pcm);
        }
    }
    /* float32 */
    {
        float f[4] = {0.5f, -0.25f, 0.125f, -1.f};
        uint8_t *w = make_wav(3, 1, 44100, 32, (uint8_t*)f, sizeof f, 0, &wn);
        CHECK(write_file(path, w, wn), "wav f32 write");
        free(w);
        float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
        int rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
        CHECK(rc == TKC_OK && n == 4, "wav f32 rc=%d n=%lld", rc, (long long)n);
        if (rc == TKC_OK) {
            CHECK(pcm[0] == 0.5f && pcm[1] == -0.25f && pcm[3] == -1.f, "wav f32 samples");
            free(pcm);
        }
    }
    /* s24 stereo */
    {
        uint8_t d[12] = {
            0x00,0x00,0x40, 0x00,0x00,0xE0,   /* +0.5, -0.25 */
            0x00,0x00,0x80, 0x00,0x00,0x80,   /* -1.0, -1.0 */
        };
        uint8_t *w = make_wav(1, 2, 44100, 24, d, sizeof d, 0, &wn);
        CHECK(write_file(path, w, wn), "wav s24 write");
        free(w);
        float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
        int rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
        CHECK(rc == TKC_OK && n == 2, "wav s24 rc=%d n=%lld", rc, (long long)n);
        if (rc == TKC_OK) {
            CHECK(fabsf(pcm[0] - 0.125f) < 1e-7 && fabsf(pcm[1] + 1.f) < 1e-7,
                  "wav s24 samples %.6f %.6f", pcm[0], pcm[1]);
            free(pcm);
        }
    }
    /* u8 + empty data */
    {
        uint8_t d[3] = {128, 255, 0};
        uint8_t *w = make_wav(1, 1, 8000, 8, d, 3, 1, &wn);
        CHECK(write_file(path, w, wn), "wav u8 write");
        free(w);
        float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
        int rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
        CHECK(rc == TKC_OK && n == 3, "wav u8 rc=%d n=%lld", rc, (long long)n);
        if (rc == TKC_OK) {
            CHECK(pcm[0] == 0.f && fabsf(pcm[1] - 127.f/128.f) < 1e-7 && pcm[2] == -1.f,
                  "wav u8 samples");
            free(pcm);
        }
        w = make_wav(1, 1, 44100, 16, NULL, 0, 0, &wn);
        CHECK(write_file(path, w, wn), "wav empty write");
        free(w);
        pcm = NULL; n = -1; sr = 0; ch = -1;
        rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
        CHECK(rc == TKC_OK && n == 0 && sr == 44100 && ch == 1 && pcm != NULL,
              "wav empty rc=%d n=%lld ch=%d", rc, (long long)n, ch);
        free(pcm);
    }
    /* malformed inputs: never crash, always an error code */
    {
        float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
        CHECK(tkc_wav_read("/tmp/tkc_no_such_file.wav", &pcm, &n, &sr, &ch) == TKC_ERR_FILE,
              "wav missing file");
        CHECK(tkc_wav_read(NULL, &pcm, &n, &sr, &ch) == TKC_ERR_ARG, "wav null path");
        CHECK(tkc_wav_read(path, NULL, &n, &sr, &ch) == TKC_ERR_ARG, "wav null out");
        uint8_t tiny[5] = {'R','I','F','F',0};
        CHECK(write_file(path, tiny, sizeof tiny), "wav tiny write");
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav tiny");
        uint8_t hdr[12] = {'R','I','F','F',4,0,0,0,'W','A','V','E'};
        CHECK(write_file(path, hdr, sizeof hdr), "wav hdr write");
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav no chunks");
        uint8_t *w = make_wav(1, 1, 44100, 16, (uint8_t*)"\0\0\0\0", 4, 0, &wn);
        CHECK(write_file(path, w, wn - 2), "wav trunc write");
        free(w);
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav truncated");
        w = make_wav(1, 0, 44100, 16, NULL, 0, 0, &wn);
        CHECK(write_file(path, w, wn), "wav ch0 write");
        free(w);
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav channels 0");
        w = make_wav(1, 1, 0, 16, NULL, 0, 0, &wn);
        CHECK(write_file(path, w, wn), "wav rate0 write");
        free(w);
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav rate 0");
        w = make_wav(1, 1, 44100, 12, NULL, 0, 0, &wn);
        CHECK(write_file(path, w, wn), "wav bits12 write");
        free(w);
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav bits 12");
        w = make_wav(1, 1, 44100, 16, NULL, 0, 0, &wn);
        w[4] = 0xFF; w[5] = 0xFF; w[6] = 0xFF; w[7] = 0xFF;
        CHECK(write_file(path, w, wn), "wav rf64 write");
        free(w);
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav RF64");
        uint8_t bad[64];
        memset(bad, 0, sizeof bad);
        memcpy(bad, "RIFF", 4); memcpy(bad + 8, "WAVE", 4);
        memcpy(bad + 12, "fmt ", 4); bad[16] = 200;   /* fmt size beyond file */
        uint32_t rl = 20; memcpy(bad + 4, &rl, 4);
        CHECK(write_file(path, bad, 36), "wav badfmt write");
        CHECK(tkc_wav_read(path, &pcm, &n, &sr, &ch) == TKC_ERR_FORMAT, "wav bad fmt size");
        CHECK(pcm == NULL && n == 0 && ch == 1, "wav error outputs reset");
    }
    unlink(path);
    printf("[ok] wav formats + malformed inputs\n");
}

static void test_resample(void) {
    float *out = NULL;
    int64_t n_out = 0;
    enum { N = 1000 };
    static float in[N];
    fill(in, N, -0.5f, 0.5f);
    int rc = tkc_resample_mono(in, N, 44100, 1, &out, &n_out);
    CHECK(rc == TKC_OK && n_out == N && out != NULL, "resample identity rc=%d n=%lld",
          rc, (long long)n_out);
    if (rc == TKC_OK) {
        CHECK(same_floats(in, out, N), "resample identity bits");
        free(out);
    }
    /* stereo fold at native rate */
    static float st[2 * N];
    for (int i = 0; i < N; i++) { st[2*i] = in[i]; st[2*i+1] = -in[i]; }
    out = NULL; n_out = 0;
    rc = tkc_resample_mono(st, N, 44100, 2, &out, &n_out);
    CHECK(rc == TKC_OK && n_out == N && out != NULL, "resample stereo");
    if (rc == TKC_OK) {
        int bad = 0;
        for (int i = 0; i < N; i++) {
            float want = (st[2*i] + st[2*i+1]) / 2.f;
            if (out[i] != want) bad++;
        }
        CHECK(bad == 0, "resample stereo fold bad=%d", bad);
        free(out);
    }
    /* 22050 -> 44100 upsample of a constant */
    static float dc[500];
    for (int i = 0; i < 500; i++) dc[i] = 0.25f;
    out = NULL; n_out = 0;
    rc = tkc_resample_mono(dc, 500, 22050, 1, &out, &n_out);
    CHECK(rc == TKC_OK && n_out == 1000, "resample up rc=%d n=%lld", rc, (long long)n_out);
    if (rc == TKC_OK) {
        float worst = 0;
        for (int i = 100; i < 900; i++) worst = fmaxf(worst, fabsf(out[i] - 0.25f));
        CHECK(worst < 2e-3, "resample DC worst=%g", worst);
        free(out);
    }
    /* NaN sanitized at native rate */
    float nn[3] = {NAN, INFINITY, 0.5f};
    out = NULL; n_out = 0;
    rc = tkc_resample_mono(nn, 3, 44100, 1, &out, &n_out);
    CHECK(rc == TKC_OK && n_out == 3 && out[0] == 0.f && out[1] == 0.f && out[2] == 0.5f,
          "resample nonfinite");
    free(out);
    /* empty + invalid args */
    out = (float*)1; n_out = 7;
    CHECK(tkc_resample_mono(NULL, 0, 44100, 1, &out, &n_out) == TKC_OK &&
          out == NULL && n_out == 0, "resample empty");
    CHECK(tkc_resample_mono(in, -1, 44100, 1, &out, &n_out) == TKC_ERR_ARG, "resample n<0");
    CHECK(tkc_resample_mono(in, N, 0, 1, &out, &n_out) == TKC_ERR_ARG, "resample sr=0");
    CHECK(tkc_resample_mono(in, N, 44100, 0, &out, &n_out) == TKC_ERR_ARG, "resample ch=0");
    CHECK(tkc_resample_mono(NULL, N, 44100, 1, &out, &n_out) == TKC_ERR_ARG, "resample null in");
    CHECK(tkc_resample_mono(in, N, 44100, 1, NULL, &n_out) == TKC_ERR_ARG, "resample null out");
    printf("[ok] resample identity/fold/upsample/args\n");
}

/* ---------------- MIDI ---------------- */

typedef struct { int tick; uint8_t st, d1, d2; } tev;

static uint32_t be16(const uint8_t *p) { return ((uint32_t)p[0] << 8) | p[1]; }
static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
}
static int rd_vlq(const uint8_t *b, size_t end, size_t *pos, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 5; i++) {
        if (*pos >= end) return 0;
        uint8_t c = b[(*pos)++];
        v = (v << 7) | (c & 0x7Fu);
        if (!(c & 0x80u)) { *out = v; return 1; }
    }
    return 0;
}
static int parse_midi(const char *path, tev *ev, int cap, uint32_t *tempo) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 14) { fclose(f); return -1; }
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t*)malloc((size_t)sz);
    if (!b) { fclose(f); return -1; }
    size_t got = fread(b, 1, (size_t)sz, f);
    fclose(f);
    size_t n = got;
    int ne = 0, fail = 0;
    if (n < 14 || memcmp(b, "MThd", 4) != 0 || be32(b + 4) != 6 ||
        be16(b + 8) != 1 || be16(b + 10) != 2 || be16(b + 12) != 960) fail = 1;
    size_t pos = 14;
    for (int tr = 0; tr < 2 && !fail; tr++) {
        if (pos + 8 > n || memcmp(b + pos, "MTrk", 4) != 0) { fail = 1; break; }
        uint32_t len = be32(b + pos + 4);
        pos += 8;
        size_t end = pos + len;
        if (end > n) { fail = 1; break; }
        int tick = 0, ended = 0;
        while (pos < end) {
            uint32_t delta;
            if (!rd_vlq(b, end, &pos, &delta) || pos >= end) { fail = 1; break; }
            tick += (int)delta;
            uint8_t st = b[pos++];
            if (st == 0xFF) {
                if (pos >= end) { fail = 1; break; }
                uint8_t type = b[pos++];
                uint32_t l;
                if (!rd_vlq(b, end, &pos, &l) || pos + l > end) { fail = 1; break; }
                if (type == 0x51) {
                    if (l != 3 || tempo == NULL) { /* still valid */ }
                    else *tempo = ((uint32_t)b[pos] << 16) | ((uint32_t)b[pos+1] << 8) | b[pos+2];
                }
                pos += l;
                if (type == 0x2F) { ended = 1; break; }
            } else if (st >= 0x80) {
                if (pos >= end) { fail = 1; break; }
                uint8_t d1 = b[pos++];
                uint8_t d2 = 0;
                if ((st & 0xF0) != 0xC0 && (st & 0xF0) != 0xD0) {
                    if (pos >= end) { fail = 1; break; }
                    d2 = b[pos++];
                }
                if (tr == 1 && ne < cap) {
                    ev[ne].tick = tick; ev[ne].st = st; ev[ne].d1 = d1; ev[ne].d2 = d2; ne++;
                }
            } else { fail = 1; break; }
        }
        if (!ended) fail = 1;
        pos = end;
    }
    free(b);
    return fail ? -1 : ne;
}

static void test_midi(void) {
    const char *path = "/tmp/tkc_test_midi.mid";
    uint32_t tempo = 0;
    CHECK(tkc_write_midi(NULL, 0, path, 960) == TKC_OK, "midi empty write");
    int ne = parse_midi(path, NULL, 0, &tempo);
    CHECK(ne == 0, "midi empty events=%d", ne);
    CHECK(tempo == 500000, "midi tempo=%u", tempo);

    tkc_note notes[3] = {
        {0.5, 1.0, 60, 100, 1, 1},
        {0.0, 0.5, 64, 80, 1, 1},
        {0.0, 1.0, -64, 90, 1, 1},
    };
    tev ev[32];
    CHECK(tkc_write_midi(notes, 3, path, 960) == TKC_OK, "midi write");
    ne = parse_midi(path, ev, 32, &tempo);
    CHECK(ne == 6, "midi events=%d", ne);
    if (ne == 6) {
        CHECK(ev[0].tick == 0 && ev[0].st == 0x90 && ev[0].d1 == 64 && ev[0].d2 == 80,
              "midi ev0 on64");
        CHECK(ev[1].tick == 0 && ev[1].st == 0xB0 && ev[1].d1 == 64 && ev[1].d2 == 90,
              "midi ev1 cc64 on");
        CHECK(ev[2].tick == 960 && ev[2].st == 0x80 && ev[2].d1 == 64 && ev[2].d2 == 0,
              "midi ev2 off64");
        CHECK(ev[3].tick == 960 && ev[3].st == 0x90 && ev[3].d1 == 60 && ev[3].d2 == 100,
              "midi ev3 on60");
        CHECK(ev[4].tick == 1920 && ev[4].st == 0x80 && ev[4].d1 == 60 && ev[4].d2 == 0,
              "midi ev4 off60");
        CHECK(ev[5].tick == 1920 && ev[5].st == 0xB0 && ev[5].d1 == 64 && ev[5].d2 == 0,
              "midi ev5 cc64 off");
    }
    tkc_note seq[2] = {
        {0.0, 0.5, 60, 100, 1, 1},
        {0.5, 1.0, 60, 90, 1, 1},
    };
    CHECK(tkc_write_midi(seq, 2, path, 960) == TKC_OK, "midi seq write");
    ne = parse_midi(path, ev, 32, &tempo);
    CHECK(ne == 4, "midi seq events=%d", ne);
    if (ne == 4) {
        CHECK(ev[0].tick == 0 && ev[0].st == 0x90, "midi seq on0");
        CHECK(ev[1].tick == 960 && ev[1].st == 0x80, "midi seq off before on");
        CHECK(ev[2].tick == 960 && ev[2].st == 0x90, "midi seq on1");
        CHECK(ev[3].tick == 1920 && ev[3].st == 0x80, "midi seq off1");
    }
    /* NaN/negative times and clamping */
    tkc_note weird[1] = {{NAN, NAN, 60, 100, 1, 1}};
    CHECK(tkc_write_midi(weird, 1, path, 960) == TKC_OK, "midi weird write");
    ne = parse_midi(path, ev, 32, &tempo);
    CHECK(ne == 2 && ev[0].tick == 0 && ev[1].tick == 1, "midi weird events=%d", ne);
    CHECK(tkc_write_midi(notes, 3, NULL, 960) == TKC_ERR_ARG, "midi null path");
    CHECK(tkc_write_midi(NULL, 1, path, 960) == TKC_ERR_ARG, "midi null notes");
    CHECK(tkc_write_midi(notes, -1, path, 960) == TKC_ERR_ARG, "midi n<0");
    CHECK(tkc_write_midi(notes, 1, path, 0) == TKC_ERR_ARG, "midi res 0");
    CHECK(tkc_write_midi(notes, 1, path, 40000) == TKC_ERR_ARG, "midi res big");
    tkc_note badp[1] = {{0, 1, 128, 100, 1, 1}};
    CHECK(tkc_write_midi(badp, 1, path, 960) == TKC_ERR_ARG, "midi pitch 128");
    tkc_note badcc[1] = {{0, 1, -128, 100, 1, 1}};
    CHECK(tkc_write_midi(badcc, 1, path, 960) == TKC_ERR_ARG, "midi cc 128");
    unlink(path);
    printf("[ok] midi writer/order/CC/tempo/args\n");
}

/* ---------------- .tkw loader hardening ---------------- */

static void wr_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static void wr_u64le(uint8_t *p, uint64_t v) {
    wr_u32le(p, (uint32_t)v); wr_u32le(p + 4, (uint32_t)(v >> 32));
}
static void tkw_header(uint8_t *h, uint32_t version, uint32_t n) {
    memset(h, 0, 16);
    memcpy(h, "TKW1", 4);
    wr_u32le(h + 4, version);
    wr_u32le(h + 8, n);
}
static void tkw_entry(uint8_t *e, const char *name, uint32_t dtype,
                      uint32_t ndim, const uint32_t *dims,
                      uint64_t off, uint64_t nbytes) {
    memset(e, 0, 120);
    if (name) memcpy(e, name, strlen(name) < 64 ? strlen(name) : 63);
    wr_u32le(e + 64, dtype);
    wr_u32le(e + 68, ndim);
    for (int d = 0; d < 8; d++) wr_u32le(e + 72 + 4*d, d < (int)ndim ? dims[d] : 0);
    wr_u64le(e + 104, off);
    wr_u64le(e + 112, nbytes);
}

static void test_tkw_reject(void) {
    const char *path = "/tmp/tkc_test_bad.tkw";
    uint8_t b[512];
    tkc_t *tk = mk_ctx(1);
    CHECK(tk != NULL, "create");
    if (!tk) return;
    int rc;

    CHECK(write_file(path, NULL, 0), "tkw empty write");
    rc = tkc_load_weights(tk, path);
    CHECK(rc == TKC_ERR_FORMAT, "tkw empty rc=%d", rc);
    CHECK(tk->tensors == NULL && tk->n_tensors == 0, "tkw empty context clean");

    memcpy(b, "TKW1", 4);
    CHECK(write_file(path, b, 4), "tkw short write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw short");

    memset(b, 0, 16); memcpy(b, "TKW2", 4);
    CHECK(write_file(path, b, 16), "tkw magic write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw bad magic");

    tkw_header(b, 1, 0);
    CHECK(write_file(path, b, 16), "tkw v1 write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw v1 rejected");

    tkw_header(b, 2, 0);
    CHECK(write_file(path, b, 16), "tkw n0 write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw n=0");

    tkw_header(b, 2, 2);
    CHECK(write_file(path, b, 16), "tkw trunc table write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw truncated table");

    /* structurally valid table but the checkpoint tensors are missing */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "hello", 0, 1, (uint32_t[]){1}, 192, 4);
    CHECK(write_file(path, b, 256), "tkw missing weights write");
    rc = tkc_load_weights(tk, path);
    CHECK(rc == TKC_ERR_WEIGHTS, "tkw missing expected rc=%d", rc);
    CHECK(tk->tensors == NULL, "tkw missing leaves context");

    /* dtype must be f32 */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "hello", 1, 1, (uint32_t[]){1}, 192, 4);
    CHECK(write_file(path, b, 256), "tkw dtype write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw dtype");

    /* unterminated name */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "x", 0, 1, (uint32_t[]){1}, 192, 4);
    memset(b + 16, 'A', 64);
    CHECK(write_file(path, b, 256), "tkw name write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw name no NUL");

    /* zero dimension */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "x", 0, 1, (uint32_t[]){0}, 192, 0);
    CHECK(write_file(path, b, 256), "tkw dim0 write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw dim 0");

    /* ndim out of range */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "x", 0, 0, NULL, 192, 4);
    CHECK(write_file(path, b, 256), "tkw ndim0 write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw ndim 0");

    /* element count overflow */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    {
        uint32_t huge[8];
        for (int i = 0; i < 8; i++) huge[i] = 0xFFFFFFFFu;
        tkw_entry(b + 16, "x", 0, 8, huge, 192, 4);
    }
    CHECK(write_file(path, b, 256), "tkw overflow write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw count overflow");

    /* nbytes must equal count*4 */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "x", 0, 1, (uint32_t[]){1}, 192, 8);
    CHECK(write_file(path, b, 256), "tkw nbytes write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw nbytes mismatch");

    /* blob offsets must be 64-byte aligned */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "x", 0, 1, (uint32_t[]){1}, 260, 4);
    CHECK(write_file(path, b, 320), "tkw align write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw misaligned offset");

    /* offset+nbytes beyond the mapping */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 1);
    tkw_entry(b + 16, "x", 0, 1, (uint32_t[]){1}, 192, 4);
    CHECK(write_file(path, b, 194), "tkw trunc blob write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw blob truncated");

    /* duplicate names */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 2);
    tkw_entry(b + 16, "a", 0, 1, (uint32_t[]){1}, 256, 4);
    tkw_entry(b + 136, "a", 0, 1, (uint32_t[]){1}, 320, 4);
    CHECK(write_file(path, b, 384), "tkw dup write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw duplicate names");

    /* overlapping byte ranges */
    memset(b, 0, sizeof b);
    tkw_header(b, 2, 2);
    tkw_entry(b + 16, "a", 0, 1, (uint32_t[]){1}, 256, 4);
    tkw_entry(b + 136, "b", 0, 1, (uint32_t[]){1}, 256, 4);
    CHECK(write_file(path, b, 384), "tkw overlap write");
    CHECK(tkc_load_weights(tk, path) == TKC_ERR_FORMAT, "tkw overlapping ranges");

    CHECK(tkc_load_weights(tk, NULL) == TKC_ERR_ARG, "tkw null path");
    CHECK(tkc_load_weights(NULL, path) == TKC_ERR_ARG, "tkw null ctx");
    CHECK(tkc_load_weights(tk, "/tmp/tkc_no_such.tkw") == TKC_ERR_FILE, "tkw missing file");
    unlink(path);

    /* the context is still usable after all those failures */
    static float zeros[1024];
    int T = 0;
    float mel[2 * TKC_NMEL * TKC_NWIN];
    int frc = tkc_frontend(tk, zeros, 1, TKC_FS, 1, mel, &T);
    CHECK(frc == TKC_OK && T == 2, "tkw context usable rc=%d T=%d", frc, T);
    tkc_free(tk);
    printf("[ok] tkw malformed containers rejected\n");
}

/* ---------------- thread pool ---------------- */

typedef struct { void *pool; int done[16]; } reent_job;

static void pool_set(int i, void *u) { ((int*)u)[i] = i * 7 + 1; }
static void pool_add(int i, void *u) { *(int*)u += i + 1; }
static void pool_outer(int id, void *u) {
    reent_job *r = (reent_job*)u;
    int idx = id & 15;
    tkc_pool_for(r->pool, 10, pool_add, &r->done[idx]);
}
static void *pool_host(void *u) {
    void *pool = u;
    int *a = (int*)malloc(2000 * sizeof(int));
    if (!a) return NULL;
    for (int rep = 0; rep < 30; rep++) {
        memset(a, 0, 2000 * sizeof(int));
        tkc_pool_for(pool, 2000, pool_set, a);
        for (int i = 0; i < 2000; i++)
            if (a[i] != i * 7 + 1) { free(a); return (void*)1; }
    }
    free(a);
    return NULL;
}
static void test_threadpool(void) {
    tkc_cpuinfo ci;
    tkc_cpu_detect(&ci);
    if (!ci.has_threads) { printf("[skip] thread pool (TKC_NO_THREADS build)\n"); return; }
    CHECK(tkc_pool_create(1) == NULL, "pool 1 thread");
    CHECK(tkc_pool_create(0) == NULL, "pool 0 threads");
    void *p = tkc_pool_create(4);
    CHECK(p != NULL, "pool create");
    if (!p) return;
    int a[1000];
    memset(a, 0, sizeof a);
    tkc_pool_for(p, 1000, pool_set, a);
    int bad = 0;
    for (int i = 0; i < 1000; i++) if (a[i] != i * 7 + 1) bad++;
    CHECK(bad == 0, "pool tasks bad=%d", bad);
    tkc_pool_for(p, 0, pool_set, a);
    tkc_pool_for(p, 5, NULL, a);

    reent_job r;
    memset(&r, 0, sizeof r);
    r.pool = p;
    tkc_pool_for(p, 8, pool_outer, &r);
    for (int i = 0; i < 8; i++)
        CHECK(r.done[i] == 55, "pool reentrant done[%d]=%d", i, r.done[i]);

    pthread_t th[2];
    int made = 0;
    for (int i = 0; i < 2; i++)
        if (pthread_create(&th[i], NULL, pool_host, p) == 0) made++;
    void *res = NULL;
    for (int i = 0; i < made; i++) {
        void *r2 = NULL;
        pthread_join(th[i], &r2);
        if (r2) res = r2;
    }
    CHECK(made == 2 && res == NULL, "pool concurrent callers made=%d", made);
    tkc_pool_destroy(p);

    int serial[64];
    memset(serial, 0, sizeof serial);
    tkc_pool_for(NULL, 64, pool_set, serial);
    bad = 0;
    for (int i = 0; i < 64; i++) if (serial[i] != i * 7 + 1) bad++;
    CHECK(bad == 0, "pool null pool serial bad=%d", bad);
    tkc_pool_destroy(NULL);
    printf("[ok] thread pool sync/reentrant/concurrent\n");
}

/* ---------------- API validation + e2e ---------------- */

static void test_api_validation(void) {
    tkc_t *tk = mk_ctx(1);
    CHECK(tk != NULL, "create");
    if (!tk) return;
    static float z[16];
    static int iv[16];
    static int niv[16];
    static int vel[16];
    static float ofv[32];
    static int8_t ofp[32];
    CHECK(tkc_transcribe_pcm(NULL, z, 1, 44100, 1, "/tmp/x.mid") == TKC_ERR_ARG, "pcm null ctx");
    CHECK(tkc_transcribe_pcm(tk, z, 1, 44100, 1, NULL) == TKC_ERR_ARG, "pcm null path");
    CHECK(tkc_transcribe_pcm(tk, NULL, 1, 44100, 1, "/tmp/x.mid") == TKC_ERR_ARG, "pcm null buf");
    CHECK(tkc_transcribe_pcm(tk, z, -1, 44100, 1, "/tmp/x.mid") == TKC_ERR_ARG, "pcm neg n");
    CHECK(tkc_transcribe_pcm(tk, z, 1, 0, 1, "/tmp/x.mid") == TKC_ERR_ARG, "pcm sr 0");
    CHECK(tkc_transcribe_pcm(tk, z, 1, 44100, 0, "/tmp/x.mid") == TKC_ERR_ARG, "pcm ch 0");
    CHECK(tkc_stitch_and_write(tk, z, 16, 22050, 1, "/tmp/x.mid") == TKC_ERR_ARG, "stitch sr");
    CHECK(tkc_frontend(tk, z, 16, TKC_FS, 1, NULL, NULL) == TKC_ERR_ARG, "frontend null");
    CHECK(tkc_backbone(tk, NULL, 0, NULL) == TKC_ERR_ARG, "backbone args");
    float *q = NULL, *k = NULL, *dg = NULL;
    static float mel[2 * TKC_NMEL * TKC_NWIN];
    static float ctx[2 * 256];
    CHECK(tkc_backbone(tk, mel, 2, ctx) == TKC_ERR_STATE, "backbone no weights");
    CHECK(tkc_scorer(tk, ctx, 2, &q, &k, &dg) == TKC_ERR_STATE, "scorer no weights");
    CHECK(tkc_attributes(tk, ctx, 2, iv, niv, 1, vel, ofv, ofp) == TKC_ERR_WEIGHTS,
          "attributes no weights");
    tkc_basic_block(tk, NULL, 2, 2, NULL, NULL, NULL);   /* must be a no-op */
    tkc_cpuinfo ci;
    tkc_cpu_detect(&ci);
    CHECK((ci.avx2 == 0 || ci.avx2 == 1) && (ci.has_threads == 0 || ci.has_threads == 1),
          "cpu detect flags");
    CHECK(tkc_strerror(TKC_OK) != NULL && tkc_strerror(-999) != NULL, "strerror");
    tkc_free(tk);
    printf("[ok] API argument validation\n");
}

#if defined(__SANITIZE_ADDRESS__)
#define TKC_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TKC_TEST_ASAN 1
#endif
#endif
#ifndef TKC_TEST_ASAN
#define TKC_TEST_ASAN 0
#endif

static void test_e2e_silence(const char *tkw_path) {
    tkc_t *tk; tkc_config cfg = {0};
    /* Short segments keep the synthetic run usable under ASan while still
     * exercising frontend -> backbone -> scorer -> semi-CRF -> attributes ->
     * stitching -> MIDI.  The real 16 s/8 s defaults are covered by the CLI
     * golden comparisons. */
    cfg.threads = 1;
    cfg.segment_s = TKC_TEST_ASAN ? 1.0 : 2.0;
    cfg.segment_hop_s = TKC_TEST_ASAN ? 0.5 : 1.0;
    int64_t n = TKC_TEST_ASAN ? 22050 : 44100;
    CHECK(tkc_create(&tk, &cfg) == TKC_OK, "create");
    int rc = tkc_load_weights(tk, tkw_path);
    CHECK(rc == TKC_OK, "load %d", rc);
    if (rc != TKC_OK) { tkc_free(tk); return; }
    static float zeros[44100];
    rc = tkc_stitch_and_write(tk, zeros, n, 44100, 1, "/tmp/tkc_silence.mid");
    CHECK(rc == TKC_OK, "stitch rc=%d", rc);
    tev ev[8];
    uint32_t tempo = 0;
    int ne = parse_midi("/tmp/tkc_silence.mid", ev, 8, &tempo);
    CHECK(ne >= 0 && tempo == 500000, "silence midi events=%d tempo=%u", ne, tempo);
    printf("[ok] e2e silence (arena peak %.1f MB)\n", tk->arena_peak/1048576.0);
    tkc_free(tk);
}

int main(int argc, char **argv) {
    test_fft();
    test_gemm();
    test_gelu_mel();
    test_frontend();
    test_conv();
    test_groupnorm();
    test_upconv();
    test_attention();
    test_posemb();
    test_viterbi();
    test_semicrf_decode();
    test_resolve_overlapping();
    test_arena_config();
    test_wav();
    test_resample();
    test_midi();
    test_tkw_reject();
    test_threadpool();
    test_api_validation();
    if (argc > 1) test_e2e_silence(argv[1]);
    else printf("[skip] e2e silence (pass .tkw path)\n");
    printf(failures ? "\n%d FAILURE(S)\n" : "\nALL TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
