/* resample.c - arbitrary-ratio per-channel resampler to 44.1 kHz.
 * [A1 approximation] windowed-sinc (Hann window, 16 taps/side, phase-quantized
 * filter).  The filter table is built on the stack-local heap on every call so
 * concurrent transcriptions never share mutable state.  Reference pipeline
 * uses soxr HQ; the delta is covered by the onset tolerance for resampled
 * inputs and bypassed entirely at native 44.1 kHz.
 */
#include "tkc.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define RS_TAPS 32           /* 16 per side */
#define RS_PHASES 256

/* Build a normalized polyphase windowed-sinc table [RS_PHASES][RS_TAPS].
 * Returns NULL on allocation failure.  Each phase has unity DC gain so a
 * constant input stays constant. */
static float *build_filters(double ratio) {
    float *filt = (float*)malloc((size_t)RS_PHASES * RS_TAPS * sizeof(float));
    if (!filt) return NULL;
    double cutoff = 0.47 * (ratio < 1.0 ? ratio : 1.0);
    if (!(cutoff > 1e-6)) cutoff = 1e-6;
    if (cutoff > 0.5) cutoff = 0.5;
    for (int ph = 0; ph < RS_PHASES; ph++) {
        double off = (double)ph / RS_PHASES;
        double sum = 0.0;
        for (int i = 0; i < RS_TAPS; i++) {
            double t = (i - RS_TAPS / 2.0 + 1.0 + off);   /* distance in input samples */
            double x = 2.0 * M_PI * cutoff * t;
            double w = 0.5 * (1.0 - cos(2.0 * M_PI * (t / RS_TAPS + 0.5)));  /* hann */
            double v = ((fabs(x) < 1e-12) ? 1.0 : sin(x) / x) * w;
            filt[(size_t)ph * RS_TAPS + i] = (float)v;
            sum += v;
        }
        if (fabs(sum) < 1e-12) {
            for (int i = 0; i < RS_TAPS; i++) filt[(size_t)ph * RS_TAPS + i] = 0.f;
            filt[(size_t)ph * RS_TAPS + RS_TAPS / 2] = 1.f;
        } else {
            float inv = (float)(1.0 / sum);
            for (int i = 0; i < RS_TAPS; i++) filt[(size_t)ph * RS_TAPS + i] *= inv;
        }
    }
    return filt;
}

int tkc_resample_interleaved(const float *in, int64_t n, int sr, int ch,
                            float **out, int64_t *n_out) {
    if (!out || !n_out) return TKC_ERR_ARG;
    *out = NULL;
    *n_out = 0;
    if (n < 0 || sr <= 0 || ch < 1) return TKC_ERR_ARG;
    if (n > 0 && !in) return TKC_ERR_ARG;
    if ((uint64_t)ch > SIZE_MAX / sizeof(float) ||
        (uint64_t)n > SIZE_MAX / (uint64_t)ch / sizeof(float))
        return TKC_ERR_ARG;
    if (n == 0) return TKC_OK;

    if (sr == TKC_FS) {
        size_t values = (size_t)n * (size_t)ch;
        float *o = (float*)malloc(values * sizeof(float));
        if (!o) return TKC_ERR_MEM;
        for (size_t i = 0; i < values; i++) o[i] = isfinite(in[i]) ? in[i] : 0.f;
        *out = o;
        *n_out = n;
        return TKC_OK;
    }

    double ratio = (double)TKC_FS / (double)sr;
    double count = ceil((double)n * ratio);
    if (!isfinite(count) || count >= (double)INT64_MAX) return TKC_ERR_MEM;
    int64_t out_n = count > 0 ? (int64_t)count : 1;
    if ((uint64_t)out_n > SIZE_MAX / (uint64_t)ch / sizeof(float)) return TKC_ERR_MEM;

    float *filt = build_filters(ratio);
    float *o = (float*)malloc((size_t)out_n * (size_t)ch * sizeof(float));
    if (!filt || !o) { free(filt); free(o); return TKC_ERR_MEM; }

    double step = 1.0 / ratio;
    double pos = 0.0;
    for (int64_t i = 0; i < out_n; i++) {
        int64_t ip = (int64_t)pos;
        int ph = (int)((pos - (double)ip) * RS_PHASES);
        if (ph < 0) ph = 0;
        if (ph >= RS_PHASES) { ph -= RS_PHASES; ip += 1; }
        for (int c = 0; c < ch; c++) {
            double acc = 0.0;
            for (int t = 0; t < RS_TAPS; t++) {
                int64_t idx = ip - RS_TAPS / 2 + 1 + t;
                if (idx < 0 || idx >= n) continue;
                float v = in[(size_t)idx * (size_t)ch + c];
                if (!isfinite(v)) v = 0.f;
                acc += (double)v * filt[(size_t)ph * RS_TAPS + t];
            }
            o[(size_t)i * (size_t)ch + c] = isfinite(acc) ? (float)acc : 0.f;
        }
        pos += step;
    }
    free(filt);
    *out = o;
    *n_out = out_n;
    return TKC_OK;
}

int tkc_resample_mono(const float *in, int64_t n, int sr, int ch,
                      float **out, int64_t *n_out) {
    if (!out || !n_out) return TKC_ERR_ARG;
    *out = NULL;
    *n_out = 0;
    if (n < 0 || sr <= 0 || ch < 1 || (n > 0 && !in)) return TKC_ERR_ARG;
    if ((uint64_t)ch > SIZE_MAX / sizeof(float) ||
        (uint64_t)n > SIZE_MAX / (uint64_t)ch / sizeof(float)) return TKC_ERR_ARG;
    if (ch == 1 || n == 0)
        return tkc_resample_interleaved(in, n, sr, ch, out, n_out);

    /* Keep the legacy fold-before-resampling rounding and sanitization. */
    float *mono = (float*)malloc((size_t)n * sizeof(float));
    if (!mono) return TKC_ERR_MEM;
    for (int64_t i = 0; i < n; i++) {
        float s = 0.f;
        for (int c = 0; c < ch; c++) s += in[(size_t)i * (size_t)ch + c];
        s /= (float)ch;
        mono[i] = isfinite(s) ? s : 0.f;
    }
    int rc = tkc_resample_interleaved(mono, n, sr, 1, out, n_out);
    free(mono);
    return rc;
}
