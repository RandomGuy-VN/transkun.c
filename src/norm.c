/* norm.c + act.c fused: GELU (erf), RMSNorm, GroupNorm.
 * GELU: exact torch.nn.GELU default = 0.5*x*(1+erf(x/sqrt(2))). erf via
 * Abramowitz-Stegun 7.1.26 (|err|<1.5e-7) - covered by 1e-4 layer tolerance. */
#include "tkc.h"
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline float erf_poly(float x) {
    /* Abramowitz-Stegun 7.1.26: erf(x) = 1 - (p1 t + ... + p5 t^5) e^{-x^2}, t=1/(1+0.3275911 x) */
    static const float p[5] = {0.254829592f, -0.284496736f, 1.421413741f,
                               -1.453152027f, 1.061405429f};
    float z = fabsf(x);
    float t = 1.f / (1.f + 0.3275911f * z);
    float poly = ((((p[4]*t + p[3])*t + p[2])*t + p[1])*t + p[0])*t;
    float y = 1.f - poly * expf(-z*z);
    return (x < 0.f) ? -y : y;
}

float tkc_gelu(float x) {
    return 0.5f * x * (1.f + erf_poly(x * 0.70710678118654752440f));
}

#if defined(__AVX2__)
/* Vector exp approximation from the usual range-reduced degree-5 minimax
 * polynomial.  The GELU input is bounded by model activations, so the clamp
 * also keeps the integer exponent construction defined for pathological API
 * callers. */
static inline __m256 exp8_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 fx = _mm256_add_ps(_mm256_mul_ps(x, log2e), half);
    __m256i n = _mm256_cvttps_epi32(fx);
    fx = _mm256_cvtepi32_ps(n);
    __m256 z = _mm256_sub_ps(x, _mm256_mul_ps(fx, c1));
    z = _mm256_sub_ps(z, _mm256_mul_ps(fx, c2));
    __m256 y = _mm256_add_ps(_mm256_mul_ps(z, p0), p1);
    y = _mm256_add_ps(p2, _mm256_mul_ps(z, y));
    y = _mm256_add_ps(p3, _mm256_mul_ps(z, y));
    y = _mm256_add_ps(p4, _mm256_mul_ps(z, y));
    y = _mm256_add_ps(p5, _mm256_mul_ps(z, y));
    __m256 zz = _mm256_mul_ps(z, z);
    y = _mm256_add_ps(_mm256_mul_ps(y, zz), z);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.f));
    n = _mm256_add_epi32(n, _mm256_set1_epi32(0x7f));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(n, 23));
    return _mm256_mul_ps(y, pow2n);
}

static inline __m256 erf8_ps(__m256 x) {
    const __m256 sign = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000)));
    const __m256 z = _mm256_andnot_ps(sign, x);
    const __m256 t = _mm256_div_ps(_mm256_set1_ps(1.f),
                                   _mm256_add_ps(_mm256_set1_ps(1.f),
                                                 _mm256_mul_ps(_mm256_set1_ps(0.3275911f), z)));
    __m256 p = _mm256_add_ps(_mm256_mul_ps(t, _mm256_set1_ps(1.061405429f)),
                             _mm256_set1_ps(-1.453152027f));
    p = _mm256_add_ps(_mm256_set1_ps(1.421413741f), _mm256_mul_ps(t, p));
    p = _mm256_add_ps(_mm256_set1_ps(-0.284496736f), _mm256_mul_ps(t, p));
    p = _mm256_add_ps(_mm256_set1_ps(0.254829592f), _mm256_mul_ps(t, p));
    p = _mm256_mul_ps(t, p);
    __m256 y = _mm256_sub_ps(_mm256_set1_ps(1.f),
                             _mm256_mul_ps(p, exp8_ps(_mm256_sub_ps(_mm256_setzero_ps(),
                                                                     _mm256_mul_ps(z, z)))));
    return _mm256_xor_ps(y, sign);
}
#endif

void tkc_vec_gelu(float *x, long long n) {
    if (!x) return;
#if defined(__AVX2__)
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.f);
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    long long i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = erf8_ps(_mm256_mul_ps(v, inv_sqrt2));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(half, v),
                                              _mm256_add_ps(one, e)));
    }
    for (; i < n; i++) x[i] = tkc_gelu(x[i]);
#else
    for (long long i = 0; i < n; i++) x[i] = tkc_gelu(x[i]);
#endif
}

/* RMSNorm (no weight, verified): x*rsqrt(mean(x^2)+eps), eps=1e-6.
 * rows = leading batch; n = normalized length per row. */
void tkc_rmsnorm(float *out, const float *x, const float *scale, long long n, int rows) {
    if (!out || !x || n <= 0 || rows <= 0) return;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (long long)r * n;
        float *outr = out + (long long)r * n;
        double ssq = 0.0;
        for (long long i = 0; i < n; i++) ssq += (double)xr[i] * xr[i];
        float inv = 1.f / sqrtf((float)(ssq / (double)n) + TKC_RMS_EPS);
        for (long long i = 0; i < n; i++)
            outr[i] = xr[i] * inv * (scale ? scale[i] : 1.f);
    }
}

/* GroupNorm(4) affine, over [N, C, HW]: stats per (n, c-group) across C/G*HW.
 * in/out may alias. (Kept for API compatibility / NCHW callers.) */
void tkc_groupnorm(float *x, float *out, const float *w, const float *b,
                   int N, int C, int HW, int groups) {
    if (!x || !out || !w || !b || N <= 0 || C <= 0 || HW <= 0 || groups <= 0 ||
        C % groups != 0) return;
    int cg = C / groups;
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < groups; g++) {
            const float *base = x + ((size_t)n * C + (size_t)g * cg) * HW;
            double s = 0, ss = 0;
            long long cnt = (long long)cg * HW;
            for (long long i = 0; i < cnt; i++) { s += base[i]; ss += (double)base[i] * base[i]; }
            float mean = (float)(s / cnt);
            float var  = (float)(ss / cnt - (double)mean * mean);
            if (var < 0.f) var = 0.f;
            float inv = 1.f / sqrtf(var + 1e-5f);
            for (int c = 0; c < cg; c++) {
                float ww = w[g*cg + c], bb = b[g*cg + c];
                const float *src = base + (size_t)c * HW;
                float *dst = out + ((size_t)n * C + (size_t)g * cg + c) * HW;
                for (int i = 0; i < HW; i++) dst[i] = (src[i] - mean) * inv * ww + bb;
            }
        }
    }
}

/* GroupNorm(4) affine for the NHWC layout produced by tkc_conv3x3:
 * x/out [N][HW][C]. Statistics are over the same elements as the NCHW
 * formulation (channels of one group x all spatial positions). */
typedef struct {
    float *x, *out;
    const float *w, *b;
    int N, HW, C, groups;
} gn_job;

static void gn_one_group(const gn_job *j, int n, int g) {
    int cg = j->C / j->groups;
    int c0 = g * cg, c1 = c0 + cg;
    const float *xn = j->x + (size_t)n * j->HW * j->C;
    float *on = j->out + (size_t)n * j->HW * j->C;
    double s = 0, ss = 0;
#if defined(__AVX2__)
    if (cg >= 8) {
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d q0 = _mm256_setzero_pd(), q1 = _mm256_setzero_pd();
        int c = 0;
        for (int p = 0; p < j->HW; p++) {
            const float *row = xn + (size_t)p * j->C + c0;
            for (c = 0; c + 8 <= cg; c += 8) {
                __m256 v = _mm256_loadu_ps(row + c);
                __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
                s0 = _mm256_add_pd(s0, d0);
                s1 = _mm256_add_pd(s1, d1);
                q0 = _mm256_add_pd(q0, _mm256_mul_pd(d0, d0));
                q1 = _mm256_add_pd(q1, _mm256_mul_pd(d1, d1));
            }
            for (; c < cg; c++) { double v = row[c]; s += v; ss += v * v; }
        }
        double t0[4], t1[4];
        _mm256_storeu_pd(t0, s0); _mm256_storeu_pd(t1, s1);
        s += t0[0] + t0[1] + t0[2] + t0[3] + t1[0] + t1[1] + t1[2] + t1[3];
        _mm256_storeu_pd(t0, q0); _mm256_storeu_pd(t1, q1);
        ss += t0[0] + t0[1] + t0[2] + t0[3] + t1[0] + t1[1] + t1[2] + t1[3];
    } else
#endif
    {
        for (int p = 0; p < j->HW; p++) {
            const float *row = xn + (size_t)p * j->C;
            for (int c = c0; c < c1; c++) { double v = row[c]; s += v; ss += v * v; }
        }
    }
    long long cnt = (long long)j->HW * cg;
    float mean = (float)(s / cnt);
    float var = (float)(ss / cnt - (double)mean * mean);
    if (var < 0.f) var = 0.f;
    float inv = 1.f / sqrtf(var + 1e-5f);
#if defined(__AVX2__)
    if (cg >= 8) {
        __m256 vmean = _mm256_set1_ps(mean), vinv = _mm256_set1_ps(inv);
        for (int p = 0; p < j->HW; p++) {
            const float *src = xn + (size_t)p * j->C + c0;
            float *dst = on + (size_t)p * j->C + c0;
            int c = 0;
            for (; c + 8 <= cg; c += 8) {
                __m256 v = _mm256_loadu_ps(src + c);
                __m256 t = _mm256_mul_ps(_mm256_sub_ps(v, vmean), vinv);
                __m256 r = _mm256_fmadd_ps(t, _mm256_loadu_ps(j->w + c0 + c),
                                           _mm256_loadu_ps(j->b + c0 + c));
                _mm256_storeu_ps(dst + c, r);
            }
            for (; c < cg; c++)
                dst[c] = (src[c] - mean) * inv * j->w[c0 + c] + j->b[c0 + c];
        }
    } else
#endif
    {
        for (int p = 0; p < j->HW; p++) {
            const float *src = xn + (size_t)p * j->C;
            float *dst = on + (size_t)p * j->C;
            for (int c = c0; c < c1; c++)
                dst[c] = (src[c] - mean) * inv * j->w[c] + j->b[c];
        }
    }
}

static void gn_task(int id, void *user) {
    gn_job *j = (gn_job*)user;
    gn_one_group(j, id / j->groups, id % j->groups);
}

void tkc_groupnorm_nhwc_pooled(tkc_t *tk, float *x, float *out, const float *w, const float *b,
                               int N, int HW, int C, int groups) {
    if (!x || !out || !w || !b || N <= 0 || C <= 0 || HW <= 0 || groups <= 0 ||
        C % groups != 0) return;
    gn_job j = { x, out, w, b, N, HW, C, groups };
    int total = N * groups;
    if (tk && tk->pool && tk->cfg.threads > 1 && total > 1)
        tkc_parallel_for(tk, total, gn_task, &j);
    else
        for (int i = 0; i < total; i++) gn_task(i, &j);
}

void tkc_groupnorm_nhwc(float *x, float *out, const float *w, const float *b,
                        int N, int HW, int C, int groups) {
    tkc_groupnorm_nhwc_pooled(NULL, x, out, w, b, N, HW, C, groups);
}
