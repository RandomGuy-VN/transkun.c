/* mel.c - windows (hann + 5 learnable gaussian), torchaudio melscale_fbanks
 * (htk mel scale, norm=None - verified defaults), log normalization.
 *
 * The checkpoint stores its own periodic hann window
 * (`...spectrogramExtractor.win`); when present it is copied verbatim so the
 * front-end matches torch bit-for-bit up to float rounding.  The gaussian
 * windows are reconstructed from the learned sigma/center parameters exactly
 * like Util.GaussianWindows.get().
 */
#include "tkc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float hz_to_mel_htk(float f) { return 2595.0f * log10f(1.0f + f / 700.0f); }
static inline float mel_to_hz_htk(float m) { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

static void free_windows(tkc_t *tk) {
    free(tk->hann); tk->hann = NULL;
    for (int i = 0; i < 5; i++) { free(tk->gauss[i]); tk->gauss[i] = NULL; }
}

static int alloc_windows(tkc_t *tk) {
    float *hann = (float*)malloc((size_t)TKC_WIN * sizeof(float));
    float *g[5] = { NULL, NULL, NULL, NULL, NULL };
    if (!hann) return TKC_ERR_MEM;
    for (int i = 0; i < 5; i++) {
        g[i] = (float*)malloc((size_t)TKC_WIN * sizeof(float));
        if (!g[i]) {
            free(hann);
            for (int j = 0; j < i; j++) free(g[j]);
            return TKC_ERR_MEM;
        }
    }
    free_windows(tk);
    tk->hann = hann;
    for (int i = 0; i < 5; i++) tk->gauss[i] = g[i];
    return TKC_OK;
}

int tkc_build_windows(tkc_t *tk) {
    if (!tk) return TKC_ERR_ARG;
    int rc = alloc_windows(tk);
    if (rc != TKC_OK) return rc;

    /* Prefer the checkpoint's hann window. torch.hann_window(4096) periodic. */
    const uint32_t dw[1] = { TKC_WIN };
    const float *win = tkc_w(tk, "framewiseFeatureExtractor.spectrogramExtractor.win", dw, 1, NULL);
    if (win) {
        memcpy(tk->hann, win, (size_t)TKC_WIN * sizeof(float));
    } else {
        for (int i = 0; i < TKC_WIN; i++)
            tk->hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / TKC_WIN));
    }

    /* gaussian windows: Y[x,j] = exp(-0.5*((x - N*center_j)/(sigma_j*N/2))^2) */
    const uint32_t d1[1] = { 5 };
    const float *sigma = tkc_w(tk, "framewiseFeatureExtractor.spectrogramExtractor.winGen.sigma", d1, 1, NULL);
    const float *center = tkc_w(tk, "framewiseFeatureExtractor.spectrogramExtractor.winGen.center", d1, 1, NULL);
    if (sigma && center) {
        for (int j = 0; j < 5; j++) {
            float s = 1.0f / (1.0f + expf(-sigma[j]));    /* sigmoid */
            float c = 1.0f / (1.0f + expf(-center[j]));
            for (int x = 0; x < TKC_WIN; x++) {
                float t = ((float)x - TKC_WIN * c) / (s * TKC_WIN * 0.5f);
                tk->gauss[j][x] = expf(-0.5f * t * t);
            }
        }
    } else {
        /* no checkpoint yet: neutral windows so the front-end stays finite */
        for (int j = 0; j < 5; j++)
            for (int x = 0; x < TKC_WIN; x++) tk->gauss[j][x] = 1.0f;
    }
    return TKC_OK;
}

int tkc_build_mel_fbanks(tkc_t *tk) {
    if (!tk) return TKC_ERR_ARG;
    /* Always keep an owned copy: this avoids dangling pointers if the weight
     * mapping is later unmapped/reloaded. */
    float *dst = (float*)malloc((size_t)TKC_NFREQ * TKC_NMEL * sizeof(float));
    if (!dst) return TKC_ERR_MEM;
    const uint32_t d2[2] = { TKC_NFREQ, TKC_NMEL };
    const float *fb = tkc_w(tk, "framewiseFeatureExtractor.freq2mels", d2, 2, NULL);
    if (fb) {
        memcpy(dst, fb, (size_t)TKC_NFREQ * TKC_NMEL * sizeof(float));
    } else {
        float f_min = 30.0f, f_max = 8000.0f;
        float m_min = hz_to_mel_htk(f_min), m_max = hz_to_mel_htk(f_max);
        /* f_pts: n_mels+2 points (mel linspace then to hz) */
        float f_pts[TKC_NMEL + 2];
        for (int i = 0; i <= TKC_NMEL + 1; i++)
            f_pts[i] = mel_to_hz_htk(m_min + (m_max - m_min) * i / (TKC_NMEL + 1));
        memset(dst, 0, (size_t)TKC_NFREQ * TKC_NMEL * sizeof(float));
        for (int b = 0; b < TKC_NFREQ; b++) {
            float f = 22050.0f * b / (TKC_NFREQ - 1);  /* linspace(0, sr//2, n_freqs) */
            for (int m = 0; m < TKC_NMEL; m++) {
                /* torchaudio: down = (f - f_pts[m]) / fdiff[m], up = (f_pts[m+2] - f) / fdiff[m+1] */
                float down = (f - f_pts[m]) / (f_pts[m+1] - f_pts[m]);
                float up   = (f_pts[m+2] - f) / (f_pts[m+2] - f_pts[m+1]);
                float v = fminf(down, up);
                if (v < 0.0f) v = 0.0f;
                dst[(size_t)b * TKC_NMEL + m] = v;
            }
        }
    }
    free(tk->freq2mels);
    tk->freq2mels = dst;
    return TKC_OK;
}

void tkc_mel_lognorm(float *mel, long long n, float eps) {
    if (!mel || n <= 0 || !(eps > 0.0f) || eps >= 1.0f) return;
    const float inv = -1.0f / logf(eps);
    for (long long i = 0; i < n; i++) {
        float v = mel[i];
        if (!isfinite(v)) v = 0.0f;
        if (v < 0.0f) v = 0.0f;
        mel[i] = (logf(v + eps) - logf(eps)) * inv;
    }
}
