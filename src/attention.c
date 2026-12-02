/* attention.c - MultiHeadAttentionKernel (kernel=None -> standard SDPA, verified)
 * + ResBlock(LayerScale init 1e-2, RMSNorm pre-norm eps 1e-6, no norm weights)
 * + FFN(256->1024 GELU->256). One BasicBlock = F-attn, F-FFN, transpose,
 * T-attn, T-FFN (verified order in LayersTransformer.BasicBlock.forward).
 *
 * Verified upstream details that matter:
 *  - RMSNorm is per token over the last dim (256), not over a whole axis.
 *  - Both axes are cross-attention against the raw block input: ResBlock
 *    pre-normalizes only the query, while MultiHeadAttentionKernel receives
 *    (norm(x), mem, mem) with mem == the block input.
 *  - Each ResBlock normalizes its own input, so the FFN sees the updated h.
 */
#include "tkc.h"
#include <math.h>
#include <string.h>

/* normalize each of `tokens` rows of D elements independently */
static void rmsnorm_tokens(float *dst, const float *src, int tokens, int D) {
    for (int t = 0; t < tokens; t++) {
        const float *x = src + (size_t)t * D;
        float *o = dst + (size_t)t * D;
        double ssq = 0.0;
        for (int d = 0; d < D; d++) ssq += (double)x[d] * x[d];
        float inv = 1.0f / sqrtf((float)(ssq / (double)D) + TKC_RMS_EPS);
        for (int d = 0; d < D; d++) o[d] = x[d] * inv;
    }
}

/* self/cross attention + FFN over one axis for `groups` matrices of
 * [tokens x 256] rows (row stride `row_stride`, element stride 256).
 * If `kv` is NULL the axis is self-attention (normalized h is q/k/v);
 * otherwise key/value are taken raw from `kv` at `kv_row_stride`. */
static void attn_ffn_axis(const tkc_block_mod *m, float *hq,
                          size_t row_stride, const float *kv, size_t kv_row_stride,
                          int groups, int tokens, int g0, int g1,
                          float *normed, float *tq, float *tk_, float *tv,
                          float *scores, float *av, float *ffn, float *out) {
    const int D = TKC_EMB, H = TKC_NHEAD, HD = TKC_HEAD_DIM;
    const float scale = 1.0f / sqrtf((float)HD);
    for (int g = g0; g < g1; g++) {
        float *xq = hq + (size_t)g * row_stride;
        const float *xk = kv ? kv + (size_t)g * kv_row_stride : NULL;

        /* ---- attention ResBlock: pre-norm on the query, key/value raw for cross ---- */
        rmsnorm_tokens(normed, xq, tokens, D);
        /* q/k/v = normed @ W  (torch Parameter [embed,hidden], y=x@W verified) */
        tkc_gemm_const('N', 'N', tokens, D, D, 1.0f, normed, D, m->wq, D, 0.f, tq, D);
        tkc_gemm_const('N', 'N', tokens, D, D, 1.0f, xk ? xk : normed, D, m->wk, D, 0.f, tk_, D);
        tkc_gemm_const('N', 'N', tokens, D, D, 1.0f, xk ? xk : normed, D, m->wv, D, 0.f, tv, D);
        /* per-head SDPA: scores = q k^T / sqrt(HD), softmax rows, out = P v */
        for (int hd = 0; hd < H; hd++) {
            const float *q = tq + hd * HD, *kk = tk_ + hd * HD, *vv = tv + hd * HD;
            float *s = scores;
            tkc_gemm('N', 'T', tokens, tokens, HD, scale,
                     q, D, kk, D, 0.f, s, tokens);
            for (int a = 0; a < tokens; a++) {
                float *row = s + (size_t)a * tokens;
                float mx = row[0];
                for (int b = 1; b < tokens; b++) if (row[b] > mx) mx = row[b];
                float sum = 0.f;
                for (int b = 0; b < tokens; b++) { row[b] = expf(row[b] - mx); sum += row[b]; }
                float rs = 1.0f / sum;
                for (int b = 0; b < tokens; b++) row[b] *= rs;
            }
            float *o = av + hd * HD;
            tkc_gemm('N', 'N', tokens, HD, tokens, 1.0f,
                     s, tokens, vv, D, 0.f, o, D);
        }
        /* out = av @ Wo^T + bo  (nn.Linear: y = x W^T + b) */
        tkc_gemm_const('N', 'T', tokens, D, D, 1.0f, av, D, m->wo, D, 0.f, out, D);
        for (int t = 0; t < tokens; t++)
            for (int d = 0; d < D; d++) {
                float *hr = xq + (size_t)t * D + d;
                *hr += m->scale[d] * (out[(size_t)t * D + d] + m->bo[d]);
            }

        /* ---- FFN ResBlock: normalize the *updated* h ---- */
        rmsnorm_tokens(normed, xq, tokens, D);
        tkc_gemm_const('N', 'T', tokens, TKC_FFN_HIDDEN, D, 1.0f, normed, D, m->f0w, D, 0.f, ffn, TKC_FFN_HIDDEN);
        for (int i = 0; i < tokens * TKC_FFN_HIDDEN; i++) ffn[i] += m->f0b[i % TKC_FFN_HIDDEN];
        tkc_vec_gelu(ffn, (long long)tokens * TKC_FFN_HIDDEN);
        tkc_gemm_const('N', 'T', tokens, D, TKC_FFN_HIDDEN, 1.0f, ffn, TKC_FFN_HIDDEN, m->f2w, TKC_FFN_HIDDEN, 0.f, out, D);
        for (int t = 0; t < tokens; t++)
            for (int d = 0; d < D; d++) {
                float *hr = xq + (size_t)t * D + d;
                *hr += m->fscale[d] * (out[(size_t)t * D + d] + m->f2b[d]);
            }
    }
}

/* transpose [A][B][D] <-> [B][A][D] */
static void transpose_ax(float *dst, const float *src, int A, int B, int D) {
    for (int a = 0; a < A; a++)
        for (int b = 0; b < B; b++)
            memcpy(dst + ((size_t)b * A + a) * D, src + ((size_t)a * B + b) * D,
                   (size_t)D * sizeof(float));
}

static int mod_ok(const tkc_block_mod *m) {
    return m && m->wq && m->wk && m->wv && m->wo && m->bo && m->scale &&
           m->f0w && m->f0b && m->f2w && m->f2b && m->fscale;
}

typedef struct {
    const tkc_block_mod *m;
    float *hq;
    size_t row_stride;
    const float *kv;
    size_t kv_row_stride;
    int groups, tokens, nw;
    float *scratch;
    size_t per;
} axis_job;

static void axis_task(int id, void *user) {
    axis_job *j = (axis_job*)user;
    int g0 = (int)((long long)j->groups * id / j->nw);
    int g1 = (int)((long long)j->groups * (id + 1) / j->nw);
    float *s = j->scratch + (size_t)id * j->per;
    int G = (j->groups > j->tokens) ? j->groups : j->tokens;
    float *normed = s;
    float *tq = normed + (size_t)G * 256;
    float *tk_ = tq + (size_t)G * 256;
    float *tv = tk_ + (size_t)G * 256;
    float *scores = tv + (size_t)G * 256;
    float *av = scores + (size_t)G * G;
    float *ffn = av + (size_t)G * 256;
    float *out = ffn + (size_t)G * 1024;
    attn_ffn_axis(j->m, j->hq, j->row_stride, j->kv, j->kv_row_stride,
                  j->groups, j->tokens, g0, g1,
                  normed, tq, tk_, tv, scores, av, ffn, out);
}

void tkc_basic_block(tkc_t *tk, float *h,           /* [T][F][256] */
                     int T, int F,
                     const tkc_block_mod *mF, const tkc_block_mod *mT,
                     float *scratch) {
    if (!h || !scratch || T <= 0 || F <= 0 || !mod_ok(mF) || !mod_ok(mT)) return;
    int G = (T > F) ? T : F;
    size_t per = 6 * (size_t)G * 256 + (size_t)G * G + (size_t)G * 1024;
    int nw = 1;
    if (tk && tk->pool && tk->cfg.threads > 1) nw = tk->cfg.threads;
    if (nw > 16) nw = 16;
    if (nw > G) nw = G;
    if (nw < 1) nw = 1;
    float *memT = scratch + (size_t)nw * per;  /* block input transposed [F][T][256] */
    float *hT   = memT + (size_t)T * F * 256;  /* h after F stage transposed */

    /* snapshot the block input: T attention uses it as key/value */
    transpose_ax(memT, h, T, F, 256);

    /* F axis: groups = T (each time row attends over F). Upstream BasicBlock
     * calls mhaBlockF(h, mem) with mem == the block input, so query is the
     * normalized h but key/value are the *raw* block input. */
    axis_job jf = { mF, h, (size_t)F * 256, h, (size_t)F * 256,
                    T, F, nw, scratch, per };
    tkc_parallel_for(tk, nw, axis_task, &jf);
    transpose_ax(hT, h, T, F, 256);
    /* T axis: groups = F - cross attention against the block input */
    axis_job jt = { mT, hT, (size_t)T * 256, memT, (size_t)T * 256,
                    F, T, nw, scratch, per };
    tkc_parallel_for(tk, nw, axis_task, &jt);
    transpose_ax(h, hT, F, T, 256);
}
