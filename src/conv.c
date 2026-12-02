/* conv.c - 3x3 convolutions (stride 1/2, pad 1) + ConvTranspose1d(k=8,s=8).
 *
 * The direct convolution packs the [Cout][Cin][3][3] weight into
 * [Cin][3][3][Cout] once per call so the inner loop can FMA eight output
 * channels at a time from contiguous loads.  The accumulation order per
 * output element is unchanged: bias, then ky, kx, ci.  Work is split by
 * output row over the optional thread pool; every row writes disjoint data.
 */
#include "tkc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__AVX2__)
#define TKC_CONV_AVX2 1
#endif
#endif

typedef struct {
    const float *in;
    const float *wp;        /* packed [Cin][3][3][Cout], or NULL */
    const float *bias;
    float *out;
    int T, F, Cin, Cout, st, sf, Fo, To;
    int r0, r1;             /* output-row range [r0,r1), r = n*To + t */
} conv_job;

static void conv_rows_scalar(const conv_job *j, const float *w) {
    for (int r = j->r0; r < j->r1; r++) {
        int n = r / j->To, t = r % j->To;
        for (int f = 0; f < j->Fo; f++) {
            float *op = j->out + ((size_t)r * j->Fo + f) * j->Cout;
            for (int c = 0; c < j->Cout; c++) {
                float acc = j->bias[c];
                for (int ky = 0; ky < 3; ky++) {
                    int ti = t * j->st + ky - 1;
                    if (ti < 0 || ti >= j->T) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int fi = f * j->sf + kx - 1;
                        if (fi < 0 || fi >= j->F) continue;
                        const float *ir = j->in + ((size_t)n * j->T + ti) * j->F * j->Cin
                                         + (size_t)fi * j->Cin;
                        const float *wr = w + ((size_t)c * j->Cin) * 9 + ky * 3 + kx;
                        for (int ci = 0; ci < j->Cin; ci++) acc += ir[ci] * wr[ci * 9];
                    }
                }
                op[c] = acc;
            }
        }
    }
}

#if defined(TKC_CONV_AVX2)
static void conv_rows_avx2(const conv_job *j) {
    const int Cin = j->Cin, Cout = j->Cout, F = j->F, Fo = j->Fo;
    for (int r = j->r0; r < j->r1; r++) {
        int n = r / j->To, t = r % j->To;
        int tbase = t * j->st - 1;
        for (int f = 0; f < Fo; f++) {
            float *op = j->out + ((size_t)r * Fo + f) * Cout;
            int fbase = f * j->sf - 1;
            int c = 0;
            for (; c + 8 <= Cout; c += 8) {
                __m256 acc = _mm256_loadu_ps(j->bias + c);
                for (int ky = 0; ky < 3; ky++) {
                    int ti = tbase + ky;
                    if (ti < 0 || ti >= j->T) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int fi = fbase + kx;
                        if (fi < 0 || fi >= F) continue;
                        const float *ir = j->in + ((size_t)n * j->T + ti) * F * Cin
                                         + (size_t)fi * Cin;
                        int k = ky * 3 + kx;
                        const float *wc = j->wp + (size_t)k * Cout + c;
                        for (int ci = 0; ci < Cin; ci++)
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(ir[ci]),
                                                  _mm256_loadu_ps(wc + (size_t)ci * 9 * Cout),
                                                  acc);
                    }
                }
                _mm256_storeu_ps(op + c, acc);
            }
            for (; c < Cout; c++) {
                float acc = j->bias[c];
                for (int ky = 0; ky < 3; ky++) {
                    int ti = tbase + ky;
                    if (ti < 0 || ti >= j->T) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int fi = fbase + kx;
                        if (fi < 0 || fi >= F) continue;
                        const float *ir = j->in + ((size_t)n * j->T + ti) * F * Cin
                                         + (size_t)fi * Cin;
                        int k = ky * 3 + kx;
                        for (int ci = 0; ci < Cin; ci++)
                            acc += ir[ci] * j->wp[((size_t)ci * 9 + k) * Cout + c];
                    }
                }
                op[c] = acc;
            }
        }
    }
}
#endif

typedef struct {
    conv_job base;
    const float *w_orig;
    int use_gemm;
} conv_task_arg;

/* Matrix-multiply a tile of output pixels.  A is packed in [Cin][ky][kx]
 * order, matching the row-major K dimension of W[Cout][Cin][3][3] when W is
 * viewed as a transposed [Cout][K] matrix.  The tile keeps the temporary
 * bounded while allowing GEMM's multi-row microkernel to hide FMA latency. */
#if defined(TKC_CONV_AVX2)
static int conv_rows_gemm(const conv_job *j, const float *w) {
    const int K = j->Cin * 9, TILE = 96;
    float *a = (float*)malloc((size_t)TILE * K * sizeof(*a));
    if (!a) return 0;
    for (int r = j->r0; r < j->r1; r++) {
        int n = r / j->To, t = r % j->To;
        for (int f0 = 0; f0 < j->Fo; f0 += TILE) {
            int m = j->Fo - f0;
            if (m > TILE) m = TILE;
            for (int q = 0; q < m; q++) {
                const float *ir[9];
                int fbase = (f0 + q) * j->sf - 1;
                int tbase = t * j->st - 1;
                for (int k = 0; k < 9; k++) {
                    int ti = tbase + k / 3, fi = fbase + k % 3;
                    ir[k] = (ti >= 0 && ti < j->T && fi >= 0 && fi < j->F)
                          ? j->in + ((size_t)n * j->T + ti) * j->F * j->Cin
                                   + (size_t)fi * j->Cin : NULL;
                }
                float *ar = a + (size_t)q * K;
                for (int ci = 0; ci < j->Cin; ci++) {
                    for (int k = 0; k < 9; k++)
                        ar[(size_t)ci * 9 + k] = ir[k] ? ir[k][ci] : 0.f;
                }
            }
            float *op = j->out + ((size_t)r * j->Fo + f0) * j->Cout;
            tkc_gemm('N', 'T', m, j->Cout, K, 1.f, a, K, w, K,
                     0.f, op, j->Cout);
            for (int q = 0; q < m; q++) {
                float *row = op + (size_t)q * j->Cout;
                for (int c = 0; c < j->Cout; c++) row[c] += j->bias[c];
            }
        }
    }
    free(a);
    return 1;
}
#endif

typedef struct { conv_task_arg *args; } conv_dispatch;

static void conv_task_impl(int id, void *user) {
    (void)id;
    conv_task_arg *a = (conv_task_arg*)user;
#ifdef TKC_CONV_AVX2
    if (a->use_gemm && conv_rows_gemm(&a->base, a->w_orig)) return;
    if (a->base.wp) { conv_rows_avx2(&a->base); return; }
#endif
    conv_rows_scalar(&a->base, a->w_orig);
}

static void conv_dispatch_fn(int id, void *user) {
    conv_dispatch *d = (conv_dispatch*)user;
    conv_task_impl(id, &d->args[id]);
}

void tkc_conv3x3_pooled(tkc_t *tk, const float *in, int N, int T, int F, int Cin,
                        const float *w, const float *bias,
                        float *out, int Cout, int st, int sf,
                        int *T_out, int *F_out) {
    if (T_out) *T_out = 0;
    if (F_out) *F_out = 0;
    if (!in || !w || !bias || !out || N <= 0 || T <= 0 || F <= 0 || Cin <= 0 ||
        Cout <= 0 || st <= 0 || sf <= 0) return;
    int To = (T - 1) / st + 1, Fo = (F - 1) / sf + 1;
    int rows = N * To;

    int use_gemm = 0;
#if defined(TKC_CONV_AVX2)
    /* The im2col tile amortizes its packing cost once both channel dimensions
     * are substantial; keep the small-input path on the direct kernel. */
    use_gemm = (Cin >= 32 && Cout >= 32);
#endif

    /* pack W[Cout][Cin][3][3] -> wp[Cin][3][3][Cout] for the direct path */
    float *wp = NULL;
    if (!use_gemm) {
        size_t wsz = (size_t)Cin * 9 * (size_t)Cout;
        wp = (float*)malloc(wsz * sizeof(float));
        if (wp) {
            for (int c = 0; c < Cout; c++)
                for (int ci = 0; ci < Cin; ci++)
                    for (int k = 0; k < 9; k++)
                        wp[((size_t)ci * 9 + k) * Cout + c] = w[((size_t)c * Cin + ci) * 9 + k];
        }
    }

    conv_task_arg arg;
    arg.base.in = in; arg.base.wp = wp; arg.base.bias = bias; arg.base.out = out;
    arg.base.T = T; arg.base.F = F; arg.base.Cin = Cin; arg.base.Cout = Cout;
    arg.base.st = st; arg.base.sf = sf; arg.base.Fo = Fo; arg.base.To = To;
    arg.w_orig = w;
    arg.use_gemm = use_gemm;

    int W = 1;
    if (tk && tk->pool && tk->cfg.threads > 1) W = tk->cfg.threads;
    if (W > rows) W = rows;
    if (W < 1) W = 1;

    if (W == 1) {
        arg.base.r0 = 0; arg.base.r1 = rows;
        conv_task_impl(0, &arg);
    } else {
        conv_task_arg *args = (conv_task_arg*)malloc((size_t)W * sizeof(*args));
        if (!args) {
            arg.base.r0 = 0; arg.base.r1 = rows;
            conv_task_impl(0, &arg);
        } else {
            for (int id = 0; id < W; id++) {
                args[id] = arg;
                args[id].base.r0 = (int)((long long)rows * id / W);
                args[id].base.r1 = (int)((long long)rows * (id + 1) / W);
            }
            conv_dispatch d = { args };
            tkc_parallel_for(tk, W, conv_dispatch_fn, &d);
            free(args);
        }
    }
    free(wp);
    if (T_out) *T_out = To;
    if (F_out) *F_out = Fo;
}

void tkc_conv3x3(const float *in, int N, int T, int F, int Cin,
                 const float *w, const float *bias,
                 float *out, int Cout, int st, int sf,
                 int *T_out, int *F_out) {
    tkc_conv3x3_pooled(NULL, in, N, T, F, Cin, w, bias, out, Cout, st, sf,
                       T_out, F_out);
}

/* torch ConvTranspose1d(k=8, s=8) without overlap: out[s][t0*8+ph] =
 * sum_i in[s][t0][i] * w[i][o][ph] + bias[o].  Used for the batch of 90 event
 * tracks; each track is independent, so work is split by track.  The 8 phases
 * are GEMMs against a packed [Cin][Cout] phase matrix. */

typedef struct {
    const float *in;
    const float *wp;        /* packed [8][Cin][Cout] */
    const float *bias;
    float *out;             /* [n_sym][T_out][Cout] */
    int n_rows, Cin, Cout, T_out;
} up_job;

static void upconv_symbol_scalar(const up_job *j, const float *w_orig, int s) {
    for (int t0 = 0; t0 < j->n_rows; t0++) {
        for (int ph = 0; ph < 8; ph++) {
            int t = t0 * 8 + ph;
            if (t >= j->T_out) break;
            float *op = j->out + ((size_t)s * j->T_out + t) * j->Cout;
            const float *ir = j->in + ((size_t)s * j->n_rows + t0) * j->Cin;
            for (int c = 0; c < j->Cout; c++) op[c] = j->bias[c];
            for (int i = 0; i < j->Cin; i++) {
                float v = ir[i];
                if (v == 0.0f) continue;
                if (j->wp)
                    for (int c = 0; c < j->Cout; c++)
                        op[c] += v * j->wp[((size_t)ph * j->Cin + i) * j->Cout + c];
                else
                    for (int c = 0; c < j->Cout; c++)
                        op[c] += v * w_orig[((size_t)i * j->Cout + c) * 8 + ph];
            }
        }
    }
}

typedef struct {
    up_job base;
    const float *w_orig;
} up_arg;

typedef struct { up_arg *args; } up_dispatch;

static void up_task(int id, void *user) {
    up_arg *a = (up_arg*)user;
    if (a->base.wp) {
        float *tmp = (float*)malloc((size_t)a->base.n_rows * a->base.Cout * sizeof(float));
        if (!tmp) { upconv_symbol_scalar(&a->base, a->w_orig, id); return; }
        const float *A = a->base.in + (size_t)id * a->base.n_rows * a->base.Cin;
        for (int ph = 0; ph < 8; ph++) {
            const float *B = a->base.wp + (size_t)ph * a->base.Cin * a->base.Cout;
            tkc_gemm('N', 'N', a->base.n_rows, a->base.Cout, a->base.Cin, 1.0f,
                     A, a->base.Cin, B, a->base.Cout, 0.f, tmp, a->base.Cout);
            for (int t0 = 0; t0 < a->base.n_rows; t0++) {
                int t = t0 * 8 + ph;
                if (t >= a->base.T_out) break;
                float *op = a->base.out + ((size_t)id * a->base.T_out + t) * a->base.Cout;
                const float *src = tmp + (size_t)t0 * a->base.Cout;
                for (int c = 0; c < a->base.Cout; c++) op[c] = src[c] + a->base.bias[c];
            }
        }
        free(tmp);
    } else {
        upconv_symbol_scalar(&a->base, a->w_orig, id);
    }
}

static void up_dispatch_fn(int id, void *user) {
    up_dispatch *d = (up_dispatch*)user;
    up_task(id, &d->args[id]);
}

void tkc_upconv_k8s8_n(tkc_t *tk, const float *in, int n_sym, int n_rows, int Cin,
                       const float *w, const float *bias,
                       float *out, int Cout, int T_out) {
    if (!in || !w || !bias || !out || n_sym <= 0 || n_rows <= 0 ||
        Cin <= 0 || Cout <= 0 || T_out <= 0) return;

    float *wp = (float*)malloc((size_t)8 * Cin * Cout * sizeof(float));
    if (wp) {
        for (int ph = 0; ph < 8; ph++)
            for (int i = 0; i < Cin; i++)
                for (int c = 0; c < Cout; c++)
                    wp[((size_t)ph * Cin + i) * Cout + c] = w[((size_t)i * Cout + c) * 8 + ph];
    }

    up_arg *args = (up_arg*)malloc((size_t)n_sym * sizeof(*args));
    if (!args) {
        if (wp) {
            up_job j = { in, wp, bias, out, n_rows, Cin, Cout, T_out };
            for (int s = 0; s < n_sym; s++) upconv_symbol_scalar(&j, w, s);
        } else {
            up_job j = { in, NULL, bias, out, n_rows, Cin, Cout, T_out };
            for (int s = 0; s < n_sym; s++) upconv_symbol_scalar(&j, w, s);
        }
        free(wp);
        return;
    }
    for (int s = 0; s < n_sym; s++) {
        args[s].base.in = in; args[s].base.wp = wp; args[s].base.bias = bias;
        args[s].base.out = out; args[s].base.n_rows = n_rows;
        args[s].base.Cin = Cin; args[s].base.Cout = Cout; args[s].base.T_out = T_out;
        args[s].w_orig = w;
    }
    up_dispatch d = { args };
    tkc_parallel_for(tk, n_sym, up_dispatch_fn, &d);
    free(args);
    free(wp);
}

void tkc_upconv_k8s8(const float *in, int n_rows, int Cin, const float *w, const float *bias,
                     float *out, int Cout, int T_out) {
    tkc_upconv_k8s8_n(NULL, in, 1, n_rows, Cin, w, bias, out, Cout, T_out);
}
