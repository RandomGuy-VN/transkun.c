/* gemm_f32.c - blocked GEMM with AVX2 FMA microkernel + scalar reference.
 * C = alpha*op(A)*op(B) + beta*C.  Row-major convention: non-transposed A is
 * [M][lda], transposed A is [K][lda]; same for B.  The AVX2 path is compiled
 * only when the compiler targets AVX2 and is selected at runtime (OS support
 * included) by cpu.c.
 */
#include "tkc.h"
#include <stdatomic.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__AVX2__)
#define TKC_HAVE_AVX2 1
#endif
#endif

/* ---------------- scalar blocked reference ---------------- */
static void gemm_scalar(int M, int N, int K, float alpha,
                        const float *A, int lda_t, int at,
                        const float *B, int ldb_t, int bt,
                        float beta, float *C, int ldc) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.f;
            if (!at && !bt)      for (int k = 0; k < K; k++) acc += A[(size_t)m*lda_t + k] * B[(size_t)k*ldb_t + n];
            else if (at && !bt)  for (int k = 0; k < K; k++) acc += A[(size_t)k*lda_t + m] * B[(size_t)k*ldb_t + n];
            else if (!at && bt)  for (int k = 0; k < K; k++) acc += A[(size_t)m*lda_t + k] * B[(size_t)n*ldb_t + k];
            else                 for (int k = 0; k < K; k++) acc += A[(size_t)k*lda_t + m] * B[(size_t)n*ldb_t + k];
            float c = beta != 0.f ? beta * C[(size_t)m*ldc + n] : 0.f;
            C[(size_t)m*ldc + n] = c + alpha * acc;
        }
    }
}

#if defined(TKC_HAVE_AVX2)
/* ---------------- AVX2: 6x16 microkernel over packed panels ---------------- */
enum { GEMM_CACHE_SLOTS = 8, GEMM_CACHE_MAX_ELEMS = 262144 };

typedef struct {
    const float *b;
    int ldb, n, k, bt;
    unsigned alpha_bits;
    float *packed;
    unsigned age;
} gemm_cache_entry;

static _Thread_local gemm_cache_entry gemm_cache[GEMM_CACHE_SLOTS];
static _Thread_local unsigned gemm_cache_clock;

static void gemm_cache_drop(gemm_cache_entry *e) {
    free(e->packed);
    memset(e, 0, sizeof(*e));
}

void tkc_gemm_cache_clear(void) {
    for (int i = 0; i < GEMM_CACHE_SLOTS; i++) gemm_cache_drop(&gemm_cache[i]);
    gemm_cache_clock = 0;
}

static const float *gemm_cache_get(const float *B, int ldb, int N, int K,
                                   int bt, float alpha) {
    const int npanels = (N + 15) / 16;
    size_t elems = (size_t)npanels * (size_t)K * 16;
    if (!B || N <= 0 || K <= 0 || elems > GEMM_CACHE_MAX_ELEMS) return NULL;
    unsigned alpha_bits;
    memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    for (int i = 0; i < GEMM_CACHE_SLOTS; i++) {
        gemm_cache_entry *e = &gemm_cache[i];
        if (e->b == B && e->ldb == ldb && e->n == N && e->k == K &&
            e->bt == bt && e->alpha_bits == alpha_bits) {
            e->age = ++gemm_cache_clock;
            return e->packed;
        }
    }
    int victim = 0;
    for (int i = 1; i < GEMM_CACHE_SLOTS; i++) {
        if (!gemm_cache[i].packed || gemm_cache[i].age < gemm_cache[victim].age)
            victim = i;
    }
    gemm_cache_entry *e = &gemm_cache[victim];
    gemm_cache_drop(e);
    e->packed = (float*)malloc(elems * sizeof(float));
    if (!e->packed) return NULL;
    for (int panel = 0; panel < npanels; panel++) {
        int n0 = panel * 16;
        int nc = N - n0;
        if (nc > 16) nc = 16;
        float *dst = e->packed + (size_t)panel * K * 16;
        for (int k = 0; k < K; k++) {
            for (int n = 0; n < nc; n++)
                dst[(size_t)k * 16 + n] = alpha * (bt
                    ? B[(size_t)(n0 + n) * ldb + k]
                    : B[(size_t)k * ldb + n0 + n]);
            for (int n = nc; n < 16; n++) dst[(size_t)k * 16 + n] = 0.f;
        }
    }
    e->b = B; e->ldb = ldb; e->n = N; e->k = K; e->bt = bt;
    e->alpha_bits = alpha_bits; e->age = ++gemm_cache_clock;
    return e->packed;
}

static inline void gemm_store16(float *c, int n, float beta,
                                 __m256 x, __m256 y) {
    if (n == 16) {
        if (beta != 0.f) {
            __m256 b = _mm256_set1_ps(beta);
            x = _mm256_fmadd_ps(b, _mm256_loadu_ps(c), x);
            y = _mm256_fmadd_ps(b, _mm256_loadu_ps(c + 8), y);
        }
        _mm256_storeu_ps(c, x);
        _mm256_storeu_ps(c + 8, y);
    } else {
        float tail[16];
        _mm256_storeu_ps(tail, x);
        _mm256_storeu_ps(tail + 8, y);
        for (int j = 0; j < n; j++)
            c[j] = tail[j] + (beta != 0.f ? beta * c[j] : 0.f);
    }
}

static void gemm_avx2(int M, int N, int K, float alpha,
                      const float *A, int lda_t, int at,
                      const float *B, int ldb_t, int bt,
                      float beta, float *C, int ldc, int const_b) {
    enum { MR = 6, NR = 16, MC = 96, NC = 256, KC = 256 };
    if (N == 1 && !at && (bt || ldb_t == 1)) {
        for (int m = 0; m < M; m++) {
            const float *a = A + (size_t)m*lda_t;
            __m256 x0 = _mm256_setzero_ps(), x1 = x0, x2 = x0, x3 = x0;
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                x0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+k), _mm256_loadu_ps(B+k), x0);
                x1 = _mm256_fmadd_ps(_mm256_loadu_ps(a+k+8), _mm256_loadu_ps(B+k+8), x1);
                x2 = _mm256_fmadd_ps(_mm256_loadu_ps(a+k+16), _mm256_loadu_ps(B+k+16), x2);
                x3 = _mm256_fmadd_ps(_mm256_loadu_ps(a+k+24), _mm256_loadu_ps(B+k+24), x3);
            }
            for (; k + 8 <= K; k += 8)
                x0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+k), _mm256_loadu_ps(B+k), x0);
            x0 = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            __m128 sum = _mm_add_ps(_mm256_castps256_ps128(x0), _mm256_extractf128_ps(x0, 1));
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            float acc = _mm_cvtss_f32(sum);
            for (; k < K; k++) acc += a[k] * B[k];
            float *c = C + (size_t)m*ldc;
            *c = alpha * acc + (beta != 0.f ? beta * *c : 0.f);
        }
        return;
    }
    static _Thread_local float *pa = NULL;
    static _Thread_local size_t cap = 0;
    const size_t acap = (size_t)MC * KC;
    const size_t need = acap + (size_t)KC * NC;
    if (need > cap) {
        float *tmp = (float*)realloc(pa, need * sizeof(float));
        if (!tmp) { gemm_scalar(M, N, K, alpha, A, lda_t, at, B, ldb_t, bt, beta, C, ldc); return; }
        pa = tmp;
        cap = need;
    }
    float *pb = pa + acap;
    const float *cached_b = const_b ? gemm_cache_get(B, ldb_t, N, K, bt, alpha) : NULL;

    for (int n0 = 0; n0 < N; n0 += NC) {
        int nc = (N - n0 < NC) ? N - n0 : NC;
        for (int k0 = 0; k0 < K; k0 += KC) {
            int kc = (K - k0 < KC) ? K - k0 : KC;
            /* Contiguous K panels keep the kernel's B loads in L1. */
            for (int n = 0; n < nc; n += NR) {
                int nb = (nc - n < NR) ? nc - n : NR;
                float *bp = cached_b
                    ? (float*)(cached_b + (size_t)((n0 + n) / NR) * K * NR + (size_t)k0 * NR)
                    : pb + (size_t)n * kc;
                if (!cached_b && bt) {
                    int j = 0;
                    for (; j + 4 <= nb; j += 4) {
                        const float *b = B + (size_t)(n0+n+j)*ldb_t + k0;
                        int k = 0;
                        for (; k + 4 <= kc; k += 4) {
                            __m128 r0 = _mm_loadu_ps(b + k);
                            __m128 r1 = _mm_loadu_ps(b + (size_t)ldb_t + k);
                            __m128 r2 = _mm_loadu_ps(b + (size_t)2*ldb_t + k);
                            __m128 r3 = _mm_loadu_ps(b + (size_t)3*ldb_t + k);
                            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
                            __m128 scale = _mm_set1_ps(alpha);
                            _mm_storeu_ps(bp + (size_t)k*NR + j, _mm_mul_ps(r0, scale));
                            _mm_storeu_ps(bp + (size_t)(k+1)*NR + j, _mm_mul_ps(r1, scale));
                            _mm_storeu_ps(bp + (size_t)(k+2)*NR + j, _mm_mul_ps(r2, scale));
                            _mm_storeu_ps(bp + (size_t)(k+3)*NR + j, _mm_mul_ps(r3, scale));
                        }
                        for (; k < kc; k++)
                            for (int i = 0; i < 4; i++)
                                bp[(size_t)k*NR+j+i] = alpha * b[(size_t)i*ldb_t+k];
                    }
                    for (int k = 0; k < kc; k++) {
                        for (int i = j; i < nb; i++)
                            bp[(size_t)k*NR+i] = alpha * B[(size_t)(n0+n+i)*ldb_t+k0+k];
                        for (int i = nb; i < NR; i++) bp[(size_t)k*NR+i] = 0.f;
                    }
                } else if (!cached_b) {
                    for (int k = 0; k < kc; k++) {
                        for (int j = 0; j < nb; j++)
                            bp[(size_t)k*NR+j] = alpha * B[(size_t)(k0+k)*ldb_t+n0+n+j];
                        for (int j = nb; j < NR; j++) bp[(size_t)k*NR+j] = 0.f;
                    }
                }
            }
            for (int m0 = 0; m0 < M; m0 += MC) {
                int mc = (M - m0 < MC) ? M - m0 : MC;
                for (int m = 0; m < mc; m += MR) {
                    int mb = (mc - m < MR) ? mc - m : MR;
                    float *ap = pa + (size_t)m * kc;
                    for (int k = 0; k < kc; k++) {
                        for (int i = 0; i < mb; i++)
                            ap[(size_t)k * MR + i] = at
                                ? A[(size_t)(k0+k)*lda_t + m0+m+i]
                                : A[(size_t)(m0+m+i)*lda_t + k0+k];
                        for (int i = mb; i < MR; i++) ap[(size_t)k * MR + i] = 0.f;
                    }
                }
                float beta_use = (k0 == 0) ? beta : 1.f;
                for (int n = 0; n < nc; n += NR) {
                    int nb = (nc - n < NR) ? nc - n : NR;
                    for (int m = 0; m < mc; m += MR) {
                        int mb = (mc - m < MR) ? mc - m : MR;
                        __m256 x0 = _mm256_setzero_ps(), y0 = x0;
                        __m256 x1 = x0, y1 = x0, x2 = x0, y2 = x0;
                        __m256 x3 = x0, y3 = x0, x4 = x0, y4 = x0, x5 = x0, y5 = x0;
                        const float *ap = pa + (size_t)m * kc;
                         const float *bp = cached_b
                             ? cached_b + (size_t)((n0 + n) / NR) * K * NR + (size_t)k0 * NR
                             : pb + (size_t)n * kc;
                        for (int k = 0; k < kc; k++, ap += MR, bp += NR) {
                            __m256 b0 = _mm256_loadu_ps(bp);
                            __m256 b1 = _mm256_loadu_ps(bp + 8);
#define GEMM_ROW(i) do { \
                            __m256 a = _mm256_broadcast_ss(ap + i); \
                            x##i = _mm256_fmadd_ps(a, b0, x##i); \
                            y##i = _mm256_fmadd_ps(a, b1, y##i); \
                        } while (0)
                            GEMM_ROW(0); GEMM_ROW(1); GEMM_ROW(2);
                            GEMM_ROW(3); GEMM_ROW(4); GEMM_ROW(5);
#undef GEMM_ROW
                        }
                        float *c = C + (size_t)(m0+m)*ldc + n0+n;
                        gemm_store16(c, nb, beta_use, x0, y0);
                        if (mb > 1) gemm_store16(c + (size_t)ldc, nb, beta_use, x1, y1);
                        if (mb > 2) gemm_store16(c + (size_t)2*ldc, nb, beta_use, x2, y2);
                        if (mb > 3) gemm_store16(c + (size_t)3*ldc, nb, beta_use, x3, y3);
                        if (mb > 4) gemm_store16(c + (size_t)4*ldc, nb, beta_use, x4, y4);
                        if (mb > 5) gemm_store16(c + (size_t)5*ldc, nb, beta_use, x5, y5);
                    }
                }
            }
        }
    }
}
#endif

void tkc_gemm(char transa, char transb, int M, int N, int K, float alpha,
              const float *A, int lda, const float *B, int ldb,
              float beta, float *C, int ldc) {
    if (M <= 0 || N <= 0 || !C) return;
    if (K <= 0 || !A || !B) {
        if (beta == 0.f) {
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++) C[(size_t)m*ldc + n] = 0.f;
        } else if (beta != 1.f) {
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++) C[(size_t)m*ldc + n] *= beta;
        }
        return;
    }
    int at = (transa == 'T' || transa == 't');
    int bt = (transb == 'T' || transb == 't');
#if defined(TKC_HAVE_AVX2)
    static _Atomic int use_avx2 = -1;
    int sel = atomic_load_explicit(&use_avx2, memory_order_relaxed);
    if (sel < 0) {
        tkc_cpuinfo ci;
        tkc_cpu_detect(&ci);
        sel = (ci.avx2 && ci.fma) ? 1 : 0;
        atomic_store_explicit(&use_avx2, sel, memory_order_relaxed);
    }
    if (sel) { gemm_avx2(M, N, K, alpha, A, lda, at, B, ldb, bt, beta, C, ldc, 0); return; }
#endif
    gemm_scalar(M, N, K, alpha, A, lda, at, B, ldb, bt, beta, C, ldc);
}

void tkc_gemm_const(char transa, char transb, int M, int N, int K, float alpha,
                    const float *A, int lda, const float *B, int ldb,
                    float beta, float *C, int ldc) {
    if (M <= 0 || N <= 0 || !C) return;
    if (K <= 0 || !A || !B) {
        tkc_gemm(transa, transb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    int at = (transa == 'T' || transa == 't');
    int bt = (transb == 'T' || transb == 't');
#if defined(TKC_HAVE_AVX2)
    static _Atomic int use_avx2_const = -1;
    int sel = atomic_load_explicit(&use_avx2_const, memory_order_relaxed);
    if (sel < 0) {
        tkc_cpuinfo ci;
        tkc_cpu_detect(&ci);
        sel = (ci.avx2 && ci.fma) ? 1 : 0;
        atomic_store_explicit(&use_avx2_const, sel, memory_order_relaxed);
    }
    if (sel) { gemm_avx2(M, N, K, alpha, A, lda, at, B, ldb, bt, beta, C, ldc, 1); return; }
#endif
    gemm_scalar(M, N, K, alpha, A, lda, at, B, ldb, bt, beta, C, ldc);
}

#if !defined(TKC_HAVE_AVX2)
void tkc_gemm_cache_clear(void) { }
#endif
