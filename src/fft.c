/* fft.c - real FFT n=4096, norm="ortho" (verified torch.fft.rfft).
 * Half-size complex trick: 2048-pt radix-2 DIT complex FFT, fp32 data,
 * fp64-generated twiddles cast to fp32. out_spec: [n_frames][2049] interleaved re,im.
 */
#include "tkc.h"
#include <math.h>
#include <stdlib.h>

#define FFT_HN 2048              /* complex half size */
#define LOG2_HN 11

int tkc_fft_init_tables(tkc_t *tk) {  /* called by tkc_create */
    if (!tk) return TKC_ERR_ARG;
    tk->fft_rev = (int32_t*)malloc((size_t)FFT_HN * sizeof(int32_t));
    /* [FFT_HN/2][2] complex twiddles followed by [FFT_HN+1][2] split twiddles */
    tk->fft_twiddle = (float*)malloc(((size_t)FFT_HN + 2 * (FFT_HN + 1)) * sizeof(float));
    if (!tk->fft_rev || !tk->fft_twiddle) {
        free(tk->fft_rev); tk->fft_rev = NULL;
        free(tk->fft_twiddle); tk->fft_twiddle = NULL;
        return TKC_ERR_MEM;
    }
    for (int i = 0; i < FFT_HN; i++) {
        int r = 0;
        for (int b = 0; b < LOG2_HN; b++) if (i & (1 << b)) r |= 1 << (LOG2_HN - 1 - b);
        tk->fft_rev[i] = r;
    }
    /* complex FFT(2048) twiddles: e^{-2pi i k/2048}, k = 0..1023 */
    float *w = tk->fft_twiddle;
    for (int k = 0; k < FFT_HN / 2; k++) {
        double a = -2.0 * M_PI * k / FFT_HN;
        w[2*k]   = (float)cos(a);
        w[2*k+1] = (float)sin(a);
    }
    /* split twiddles: e^{-2pi i k/4096}, k = 0..2048 (2049 entries) */
    float *ws = tk->fft_twiddle + FFT_HN;
    for (int k = 0; k <= FFT_HN; k++) {
        double a = -2.0 * M_PI * k / (2.0 * FFT_HN);
        ws[2*k]   = (float)cos(a);
        ws[2*k+1] = (float)sin(a);
    }
    return TKC_OK;
}

/* complex radix-2 DIT in-place, n=2048 */
static void cfft_2048(const tkc_t *tk, float *re, float *im) {
    const int32_t *rev = tk->fft_rev;
    const float *w = tk->fft_twiddle;
    for (int i = 0; i < FFT_HN; i++) {
        int j = rev[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= FFT_HN; len <<= 1) {
        int half = len >> 1, step = FFT_HN / len;
        for (int i = 0; i < FFT_HN; i += len) {
            for (int j = 0; j < half; j++) {
                float wr = w[2*j*step], wi = w[2*j*step+1];
                int a = i + j, b = a + half;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
            }
        }
    }
}

void tkc_fft_rfft_ortho(const tkc_t *tk, const float *x, int n_frames,
                        int frame_stride, float *out_spec) {
    if (!tk || !tk->fft_twiddle || !x || !out_spec || n_frames <= 0) return;
    const float *ws = tk->fft_twiddle + FFT_HN;  /* split twiddles [2049][2] */
    static _Thread_local float zr[FFT_HN], zi[FFT_HN];
    const float inv = 1.0f / sqrtf((float)(2 * FFT_HN));  /* ortho for N=4096 */
    for (int f = 0; f < n_frames; f++) {
        const float *frame = x + (size_t)f * frame_stride;
        for (int i = 0; i < FFT_HN; i++) {
            zr[i] = frame[2*i];
            zi[i] = frame[2*i+1];
        }
        cfft_2048(tk, zr, zi);
        float *out = out_spec + (size_t)f * TKC_NFREQ * 2;
        for (int k = 0; k <= FFT_HN; k++) {
            int k2 = (k == FFT_HN) ? 0 : k;         /* Z[N2] == Z[0] (periodic) */
            int kc2 = (k == 0) ? 0 : FFT_HN - k;    /* Z[M-k], Z[M]==Z[0] periodic */
            float zr_k = zr[k2], zi_k = zi[k2];
            float zr_c = zr[kc2];
            float zi_c = -zi[kc2];
            float er = 0.5f * (zr_k + zr_c);        /* even part */
            float ei = 0.5f * (zi_k + zi_c);
            float orr = 0.5f * (zi_k - zi_c);       /* odd part (times i) */
            float oii = -0.5f * (zr_k - zr_c);
            float wr = ws[2*k], wi = ws[2*k+1];
            /* X[k] = E + W^k * O,  E = (Z[k]+conj(Z[M-k]))/2, O = -i(Z[k]-conj(Z[M-k]))/2 */
            out[2*k]   = (er + wr*orr - wi*oii) * inv;
            out[2*k+1] = (ei + wr*oii + wi*orr) * inv;
        }
    }
}
