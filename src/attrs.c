/* attrs.c - velocity + refined onset/offset heads (verified ModelTransformer.transcribeFrames):
 *   attributeInput = [ctx_begin, ctx_end, ctx_begin*ctx_end] (768)
 *   velocity = argmax softmax(MLP768->512->GELU->128)   (criterion "hamming" = mode;
 *              argmax logits == argmax softmax, first-max tie semantics)
 *   ofValue  = (ContinuousBernoulli(logits).mean - 0.5)/0.99, clamp [-0.5, 0.5]
 *   ofPresence = logits > 0
 */
#include "tkc.h"
#include <limits.h>
#include <math.h>

static void mlp512(const float *w0, const float *b0, const float *w2, const float *b2,
                   const float *in, int rows, float *out, int out_dim, float *tmp512) {
    tkc_gemm_const('N', 'T', rows, 512, TKC_ATTR_IN, 1.f,
             in, TKC_ATTR_IN, w0, TKC_ATTR_IN, 0.f, tmp512, 512);
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < 512; j++) tmp512[(size_t)r*512+j] += b0[j];
    tkc_vec_gelu(tmp512, (long long)rows*512);
    tkc_gemm_const('N', 'T', rows, out_dim, 512, 1.f,
             tmp512, 512, w2, 512, 0.f, out, out_dim);
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < out_dim; j++) out[(size_t)r*out_dim+j] += b2[j];
}

/* torch ContinuousBernoulli.mean (verified formula incl. unstable region) */
static float cb_mean(float logits) {
    float p = 1.0f / (1.0f + expf(-logits));
    if (p <= 0.499f || p > 0.501f) {
        float a = p / (2.0f * p - 1.0f);
        float b = 1.0f / (log1pf(-p) - logf(p));
        return a + b;
    }
    float x = p - 0.5f;
    return 0.5f + (1.0f / 3.0f + 16.0f / 45.0f * x * x) * x;
}

int tkc_attributes(tkc_t *tk, const float *ctx, int T,
                   const int *iv, const int *niv, int max_iv,
                   int *velocity, float *of_value, int8_t *of_presence) {
    if (!tk || !ctx || !iv || !niv || !velocity || !of_value || !of_presence ||
        T <= 0 || max_iv <= 0) return TKC_ERR_ARG;
    const float *vw0 = tkc_w(tk, "velocityPredictor.0.weight", NULL, 0, NULL);
    const float *vb0 = tkc_w(tk, "velocityPredictor.0.bias", NULL, 0, NULL);
    const float *vw2 = tkc_w(tk, "velocityPredictor.3.weight", NULL, 0, NULL);
    const float *vb2 = tkc_w(tk, "velocityPredictor.3.bias", NULL, 0, NULL);
    const float *ow0 = tkc_w(tk, "refinedOFPredictor.0.weight", NULL, 0, NULL);
    const float *ob0 = tkc_w(tk, "refinedOFPredictor.0.bias", NULL, 0, NULL);
    const float *ow2 = tkc_w(tk, "refinedOFPredictor.3.weight", NULL, 0, NULL);
    const float *ob2 = tkc_w(tk, "refinedOFPredictor.3.bias", NULL, 0, NULL);
    if (!vw0 || !vb0 || !vw2 || !vb2 || !ow0 || !ob0 || !ow2 || !ob2)
        return TKC_ERR_WEIGHTS;
    int total = 0;
    for (int p = 0; p < TKC_NSYM; p++) {
        if (niv[p] < 0 || niv[p] > max_iv || niv[p] > INT_MAX - total) return TKC_ERR_ARG;
        total += niv[p];
        for (int m = 0; m < niv[p]; m++) {
            const int *pair = iv + ((size_t)p * max_iv + m) * 2;
            if (pair[0] < 0 || pair[1] < pair[0] || pair[1] >= T) return TKC_ERR_ARG;
        }
    }
    enum { TILE = 32 };
    /* Bound scratch independently of the number of decoded intervals. */
    float in[TILE*TKC_ATTR_IN], vlog[TILE*128], olog[TILE*4], tmp512[TILE*512];
    int p = 0, m = 0;
    for (int idx = 0; idx < total; ) {
        int rows = total - idx < TILE ? total - idx : TILE;
        for (int r = 0; r < rows; r++, m++) {
            while (m == niv[p]) { p++; m = 0; }
            const int *pair = iv + ((size_t)p * max_iv + m) * 2;
            const float *a = ctx + ((size_t)p * T + pair[0]) * 256;
            const float *c = ctx + ((size_t)p * T + pair[1]) * 256;
            float *x = in + (size_t)r * TKC_ATTR_IN;
            for (int d = 0; d < 256; d++) { x[d] = a[d]; x[256+d] = c[d]; x[512+d] = a[d]*c[d]; }
        }
        mlp512(vw0, vb0, vw2, vb2, in, rows, vlog, 128, tmp512);
        mlp512(ow0, ob0, ow2, ob2, in, rows, olog, 4, tmp512);
        for (int r = 0; r < rows; r++) {
            const float *v = vlog + (size_t)r*128, *o = olog + (size_t)r*4;
            int am = 0; float mx = v[0];
            for (int i = 1; i < 128; i++) if (v[i] > mx) { mx = v[i]; am = i; }
            velocity[idx+r] = am;
            float on = (cb_mean(o[0]) - 0.5f) / 0.99f;
            float off = (cb_mean(o[1]) - 0.5f) / 0.99f;
            if (on < -0.5f) on = -0.5f;
            if (on > 0.5f) on = 0.5f;
            if (off < -0.5f) off = -0.5f;
            if (off > 0.5f) off = 0.5f;
            of_value[2*(size_t)(idx+r)] = on;
            of_value[2*(size_t)(idx+r)+1] = off;
            of_presence[2*(size_t)(idx+r)] = o[2] > 0;
            of_presence[2*(size_t)(idx+r)+1] = o[3] > 0;
        }
        idx += rows;
    }
    return total;
}
