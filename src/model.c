/* model.c - backbone (verified vs LayersTransformer.Backbone) + scorer + segment driver.
 * Verified pipeline for T=691 frames:
 *   inputConv 6->64 k3p1 (+freq posemb) -> pad (T+7,F+3) -> 4x conv k3
 *   strides (2,1)(2,2)(2,2)(1,1) with GN(4)+GELU (last GN only)
 *   -> [88,58,256] -> permute [T'][F'][D] -> zero pad row0/col0 -> [89,59,256]
 *   -> +posembTF ; event tracks = posembTE (content-free, verified)
 *   -> hAll [89,149,256] -> 6x BasicBlock(F-attn/F-FFN/T-cross-attn/T-FFN)
 *   -> split -> drop t=0 -> [88,90,256] -> ConvTranspose1d(256,256,k8,s8)
 *   -> trim 704->691 -> ctx [90,691,256]
 */
#include "tkc.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

const int16_t tkc_symbols[TKC_NSYM] = { -64, -67, 21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
    41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,
    75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108 };


/* arena allocation with error propagation */
#define A(var, bytes) do { \
    (var) = (float*)tkc_arena_alloc(tk, (bytes)); \
    if (!(var)) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; } \
} while (0)

/* ---------------- front-end ---------------- */
typedef struct {
    tkc_t *tk;
    const float *pcm;
    int64_t n;
    int ch, T, workers;
    float mean, denom;
    const float *wins[TKC_NWIN];
    int first[TKC_NFREQ], end[TKC_NFREQ];
    float *scratch, *mel;
    size_t scratch_stride;
} frontend_job;

static void frontend_task(int id, void *user) {
    frontend_job *j = (frontend_job*)user;
    float *frame = j->scratch + (size_t)id * j->scratch_stride;
    float *wframe = frame + TKC_WIN;
    float *spec = wframe + TKC_WIN;
    float *power = spec + 2 * TKC_NFREQ;
    const float inv_ch = 1.0f / (float)j->ch;
    int t0 = (int)((int64_t)j->T * id / j->workers);
    int t1 = (int)((int64_t)j->T * (id + 1) / j->workers);
    for (int t = t0; t < t1; t++) {
        int64_t base = (int64_t)t * TKC_HOP - TKC_WIN / 2;
        memset(power, 0, (size_t)TKC_NWIN * TKC_NFREQ * sizeof(float));
        for (int c = 0; c < j->ch; c++) {
            for (int x = 0; x < TKC_WIN; x++) {
                int64_t idx = base + x;
                float v = (idx >= 0 && idx < j->n)
                    ? j->pcm[(size_t)idx * (size_t)j->ch + c] : 0.f;
                frame[x] = (v - j->mean) / j->denom;
            }
            for (int w = 0; w < TKC_NWIN; w++) {
                for (int x = 0; x < TKC_WIN; x++) wframe[x] = frame[x] * j->wins[w][x];
                tkc_fft_rfft_ortho(j->tk, wframe, 1, 0, spec);
                float *pw = power + (size_t)w * TKC_NFREQ;
                for (int f = 0; f < TKC_NFREQ; f++)
                    pw[f] += spec[2*f] * spec[2*f] + spec[2*f+1] * spec[2*f+1];
            }
        }
        float *mel = j->mel + (size_t)t * TKC_NMEL * TKC_NWIN;
        memset(mel, 0, (size_t)TKC_NMEL * TKC_NWIN * sizeof(float));
        for (int w = 0; w < TKC_NWIN; w++) {
            for (int f = 0; f < TKC_NFREQ; f++) {
                float pw = power[(size_t)w * TKC_NFREQ + f] * inv_ch;
                const float *fb = j->tk->freq2mels + (size_t)f * TKC_NMEL;
                /* Frequency order is unchanged, including arbitrary nontriangular banks. */
                for (int m = j->first[f]; m < j->end[f]; m++)
                    if (fb[m] != 0.f) mel[(size_t)m * TKC_NWIN + w] += pw * fb[m];
            }
        }
        tkc_mel_lognorm(mel, TKC_NMEL * TKC_NWIN, TKC_MEL_EPS);
    }
}

int tkc_frontend(tkc_t *tk, const float *pcm, int64_t n_samples, int sr, int ch,
                 float *mel_out, int *T_out) {
    if (!tk || !mel_out || !T_out) return TKC_ERR_ARG;
    if (sr != TKC_FS || n_samples < 0 || ch < 1) return TKC_ERR_ARG;
    if (n_samples > 0 && !pcm) return TKC_ERR_ARG;
    if (n_samples > (int64_t)(INT32_MAX - 2) * TKC_HOP) return TKC_ERR_ARG;
    if ((uint64_t)ch > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_samples > SIZE_MAX / (uint64_t)ch / sizeof(float)) return TKC_ERR_ARG;
    if (!tk->hann || !tk->freq2mels || !tk->fft_twiddle || !tk->fft_rev) return TKC_ERR_STATE;
    for (int w = 0; w < 5; w++) if (!tk->gauss[w]) return TKC_ERR_STATE;
    int T = (int)((n_samples + TKC_HOP - 1) / TKC_HOP) + 1;
    if ((uint64_t)T * TKC_WIN > SIZE_MAX / (uint64_t)ch / sizeof(float) ||
        (uint64_t)T > SIZE_MAX / TKC_NMEL / TKC_NWIN / sizeof(float)) return TKC_ERR_MEM;

    /* torch.std uses every channel and padded overlapping frame (unbiased). */
    double s = 0.0, ss = 0.0;
    int64_t count = (int64_t)T * TKC_WIN * ch;
    for (int t = 0; t < T; t++) {
        int64_t base = (int64_t)t * TKC_HOP - TKC_WIN / 2;
        int begin = base < 0 ? (int)-base : 0;
        int end = n_samples - base < TKC_WIN ? (int)(n_samples - base) : TKC_WIN;
        for (int x = begin; x < end; x++) {
            const float *v = pcm + (size_t)(base + x) * (size_t)ch;
            for (int c = 0; c < ch; c++) { s += v[c]; ss += (double)v[c] * v[c]; }
        }
    }
    float mean = (float)(s / count);
    double var = ss / count - (double)mean * mean;
    if (var < 0.0) var = 0.0;
    float std = (float)sqrt(var * (double)count / (double)(count - 1));

    frontend_job j = {0};
    j.tk = tk; j.pcm = pcm; j.n = n_samples; j.ch = ch; j.T = T;
    j.mean = mean; j.denom = std + 1e-8f; j.mel = mel_out;
    j.wins[0] = tk->hann;
    for (int w = 0; w < 5; w++) j.wins[w + 1] = tk->gauss[w];
    /* Rebuild per call so reloaded or edited filterbanks cannot leave stale spans. */
    for (int f = 0; f < TKC_NFREQ; f++) {
        const float *fb = tk->freq2mels + (size_t)f * TKC_NMEL;
        int first = TKC_NMEL, end = TKC_NMEL;
        for (int m = 0; m < TKC_NMEL; m++) if (fb[m] != 0.f) {
            if (first == TKC_NMEL) first = m;
            end = m + 1;
        }
        j.first[f] = first; j.end[f] = end;
    }
    j.workers = (tk->pool && tk->cfg.threads > 1) ? tk->cfg.threads : 1;
    if (j.workers > 64) j.workers = 64;
    if (j.workers > T) j.workers = T;
    j.scratch_stride = (2 * TKC_WIN + (2 + TKC_NWIN) * TKC_NFREQ + 15) & ~(size_t)15;
    size_t mark; tkc_arena_mark(tk, &mark);
    j.scratch = (float*)tkc_arena_alloc(tk, (size_t)j.workers * j.scratch_stride * sizeof(float));
    if (!j.scratch) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    tkc_parallel_for(tk, j.workers, frontend_task, &j);
    *T_out = T;
    tkc_arena_restore(tk, mark);
    return TKC_OK;
}

/* ---------------- backbone ---------------- */
static int downconv_stage(tkc_t *tk, float *in, int T, int F, int Cin,
                          const char *conv_name, const char *gn_name,
                          int stride_t, int stride_f, int apply_gelu,
                          float *out, int Cout, int *T_out, int *F_out) {
    char name[64];
    snprintf(name, sizeof name, "backbone.downConv.%s.weight", conv_name);
    const float *w = tkc_w(tk, name, NULL, 0, NULL);
    snprintf(name, sizeof name, "backbone.downConv.%s.bias", conv_name);
    const float *b = tkc_w(tk, name, NULL, 0, NULL);
    snprintf(name, sizeof name, "backbone.downConv.%s.weight", gn_name);
    const float *gw = tkc_w(tk, name, NULL, 0, NULL);
    snprintf(name, sizeof name, "backbone.downConv.%s.bias", gn_name);
    const float *gb = tkc_w(tk, name, NULL, 0, NULL);
    if (!w || !b || !gw || !gb) return TKC_ERR_WEIGHTS;
    tkc_conv3x3_pooled(tk, in, 1, T, F, Cin, w, b, out, Cout, stride_t, stride_f, T_out, F_out);
    if (*T_out <= 0 || *F_out <= 0) return TKC_ERR_STATE;
    /* conv output is NHWC; GroupNorm statistics are layout independent but the
     * memory traversal must follow NHWC (torch's tensor is NCHW). */
    tkc_groupnorm_nhwc_pooled(tk, out, out, gw, gb, 1, (*T_out) * (*F_out), Cout, 4);
    if (apply_gelu) tkc_vec_gelu(out, (long long)(*T_out) * (*F_out) * Cout);
    return TKC_OK;
}

#define BLK_PTRS(var, axis) do { \
    char nm[64]; \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.mhaBlock" #axis ".module.q_proj_weight", layer); \
    m##axis.wq = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.mhaBlock" #axis ".module.k_proj_weight", layer); \
    m##axis.wk = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.mhaBlock" #axis ".module.v_proj_weight", layer); \
    m##axis.wv = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.mhaBlock" #axis ".module.out_proj.weight", layer); \
    m##axis.wo = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.mhaBlock" #axis ".module.out_proj.bias", layer); \
    m##axis.bo = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.mhaBlock" #axis ".scale", layer); \
    m##axis.scale = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.fnnBlock" #axis ".module.0.weight", layer); \
    m##axis.f0w = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.fnnBlock" #axis ".module.0.bias", layer); \
    m##axis.f0b = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.fnnBlock" #axis ".module.3.weight", layer); \
    m##axis.f2w = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.fnnBlock" #axis ".module.3.bias", layer); \
    m##axis.f2b = tkc_w(tk, nm, NULL, 0, NULL); \
    snprintf(nm, sizeof nm, "backbone.encoderLayers.%d.fnnBlock" #axis ".scale", layer); \
    m##axis.fscale = tkc_w(tk, nm, NULL, 0, NULL); \
    } while(0)

static int blk_ptrs_ok(const tkc_block_mod *m) {
    return m->wq && m->wk && m->wv && m->wo && m->bo && m->scale &&
           m->f0w && m->f0b && m->f2w && m->f2b && m->fscale;
}

int tkc_backbone(tkc_t *tk, const float *mel /*[T][229][6]*/, int T, float *ctx) {
    if (!tk || !mel || !ctx || T <= 0) return TKC_ERR_ARG;
    if (T > 100000) return TKC_ERR_ARG;
    if (!tk->tensors) return TKC_ERR_STATE;
    size_t mark; tkc_arena_mark(tk, &mark);
    int F = TKC_NMEL;

    /* analytic output sizes (k3/p1, same formulas as tkc_conv3x3) */
    int Tp = T + 7, Fp = F + 3;
    int T1 = (Tp - 1) / 2 + 1, F1 = Fp;
    int T2 = (T1 - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1;
    int T3 = (T2 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1;
    int T4 = T3, F4 = F3;
    int TT = T4 + 1, FF = F4 + 1 + TKC_NSYM;   /* 89 x 149 for the 16 s segment */

    /* allocate the transformer input first so the conv scratch can be freed
     * before the (large) score/attention scratch is needed. */
    float *hall2 = (float*)tkc_arena_alloc(tk, (size_t)TT * FF * 256 * sizeof(float));
    if (!hall2) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    memset(hall2, 0, (size_t)TT * FF * 256 * sizeof(float));
    size_t mark_conv = tk->arena_used;

    /* inputConv: k3 p1 stride 1 on [T, F] grid, Cin=6 -> Cout=64 */
    float *h = (float*)tkc_arena_alloc(tk, (size_t)T * F * TKC_BASE * sizeof(float));
    if (!h) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    {
        const float *w = tkc_w(tk, "backbone.inputConv.weight", NULL, 0, NULL);
        const float *b = tkc_w(tk, "backbone.inputConv.bias", NULL, 0, NULL);
        if (!w || !b) { tkc_arena_restore(tk, mark); return TKC_ERR_WEIGHTS; }
        int To, Fo;
        tkc_conv3x3_pooled(tk, mel, 1, T, F, TKC_NWIN, w, b, h, TKC_BASE, 1, 1, &To, &Fo);
        if (To != T || Fo != F) { tkc_arena_restore(tk, mark); return TKC_ERR_STATE; }
    }
    /* + freq posemb (broadcast over T) */
    {
        float *pe = (float*)tkc_arena_alloc(tk, (size_t)F * TKC_BASE * sizeof(float));
        if (!pe) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
        tkc_posemb_input(tk, F, pe);
        for (int t = 0; t < T; t++)
            for (int f = 0; f < F; f++)
                for (int c = 0; c < TKC_BASE; c++)
                    h[((size_t)t * F + f) * TKC_BASE + c] += pe[(size_t)f * TKC_BASE + c];
    }
    /* ConstantPad2d((2,1,4,3)): F left 2 right 1; T top 4 bottom 3 */
    float *hp = (float*)tkc_arena_alloc(tk, (size_t)Tp * Fp * TKC_BASE * sizeof(float));
    if (!hp) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    memset(hp, 0, (size_t)Tp * Fp * TKC_BASE * sizeof(float));
    for (int t = 0; t < T; t++)
        memcpy(hp + ((size_t)(t + 4) * Fp + 2) * TKC_BASE, h + (size_t)t * F * TKC_BASE,
               (size_t)F * TKC_BASE * sizeof(float));

    /* downConv stages */
    int t1, f1, t2, f2, t3, f3, t4, f4;
    float *c1 = (float*)tkc_arena_alloc(tk, (size_t)T1 * F1 * 128 * sizeof(float));
    float *c2 = (float*)tkc_arena_alloc(tk, (size_t)T2 * F2 * 256 * sizeof(float));
    float *c3 = (float*)tkc_arena_alloc(tk, (size_t)T3 * F3 * 256 * sizeof(float));
    float *c4 = (float*)tkc_arena_alloc(tk, (size_t)T4 * F4 * 256 * sizeof(float));
    if (!c1 || !c2 || !c3 || !c4) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    if (downconv_stage(tk, hp, Tp, Fp, TKC_BASE, "1", "2", 2, 1, 1, c1, 128, &t1, &f1) != TKC_OK ||
        downconv_stage(tk, c1, t1, f1, 128, "5", "6", 2, 2, 1, c2, 256, &t2, &f2) != TKC_OK ||
        downconv_stage(tk, c2, t2, f2, 256, "9", "10", 2, 2, 1, c3, 256, &t3, &f3) != TKC_OK ||
        downconv_stage(tk, c3, t3, f3, 256, "13", "14", 1, 1, 0, c4, 256, &t4, &f4) != TKC_OK) {
        tkc_arena_restore(tk, mark); return TKC_ERR_WEIGHTS;
    }
    if (t4 != T4 || f4 != F4) { tkc_arena_restore(tk, mark); return TKC_ERR_STATE; }

    /* hall2: [TT][FF][256]; conv features at [t+1][f+1] */
    for (int t = 0; t < T4; t++)
        memcpy(hall2 + ((size_t)(t + 1) * FF + 1) * 256, c4 + (size_t)t * F4 * 256,
               (size_t)F4 * 256 * sizeof(float));
    tkc_arena_restore(tk, mark_conv);   /* free h/hp/c1..c4 */

    /* + posembTF over the [TT][F4+1] grid (row-wise; layouts differ) */
    {
        float *pe = (float*)tkc_arena_alloc(tk, (size_t)TT * (F4 + 1) * 256 * sizeof(float));
        if (!pe) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
        tkc_posemb_grid(tk, TT, F4 + 1, pe);
        for (int t = 0; t < TT; t++)
            for (int f = 0; f < F4 + 1; f++)
                for (int d = 0; d < 256; d++)
                    hall2[((size_t)t * FF + f) * 256 + d] += pe[((size_t)t * (F4 + 1) + f) * 256 + d];
    }
    /* event tracks = posembTE (content-free), appended after the grid columns */
    {
        float *htarget = (float*)tkc_arena_alloc(tk, (size_t)TT * TKC_NSYM * 256 * sizeof(float));
        if (!htarget) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
        tkc_posemb_events(tk, TT, htarget);
        for (int t = 0; t < TT; t++)
            memcpy(hall2 + ((size_t)t * FF + (F4 + 1)) * 256,
                   htarget + (size_t)t * TKC_NSYM * 256,
                   (size_t)TKC_NSYM * 256 * sizeof(float));
    }
    /* 6 BasicBlocks; scratch = 4*G*256 + G*G + G*256 + G*1024 + G*256 + 2*T*F*256 */
#ifdef TKC_CUDA
    if (tk->cuda) {
        int rc = tkc_cuda_transformer(tk, hall2, TT, FF);
        if (rc != TKC_OK) { tkc_arena_restore(tk, mark); return rc; }
    } else
#endif
    {
        size_t G = (TT > FF) ? (size_t)TT : (size_t)FF;
        int nw = 1;
        if (tk->pool && tk->cfg.threads > 1) nw = tk->cfg.threads;
        if (nw > 16) nw = 16;
        if ((size_t)nw > G) nw = (int)G;
        if (nw < 1) nw = 1;
        size_t per = 6 * G * 256 + G * G + G * 1024;
        size_t nfloats = (size_t)nw * per
                       + 2 * (size_t)TT * FF * 256;
        float *scratch = (float*)tkc_arena_alloc(tk, nfloats * sizeof(float));
        if (!scratch) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
        for (int layer = 0; layer < TKC_NLAYER; layer++) {
            tkc_block_mod mF, mT;
            BLK_PTRS(mF, F); BLK_PTRS(mT, T);
            if (!blk_ptrs_ok(&mF) || !blk_ptrs_ok(&mT)) {
                tkc_arena_restore(tk, mark); return TKC_ERR_WEIGHTS;
            }
            tkc_basic_block(tk, hall2, TT, FF, &mF, &mT, scratch);
        }
    }
    /* hTarget rows t=1..: [T4][90][256] -> permute [90][T4][256] */
    float *tgt = (float*)tkc_arena_alloc(tk, (size_t)TKC_NSYM * T4 * 256 * sizeof(float));
    if (!tgt) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    for (int s = 0; s < TKC_NSYM; s++)
        for (int t = 0; t < T4; t++)
            memcpy(tgt + ((size_t)s * T4 + t) * 256,
                   hall2 + ((size_t)(t + 1) * FF + (F4 + 1) + s) * 256, 256 * sizeof(float));
    /* upConv1dSkip: ConvTranspose1d(256->256,k8,s8) -> [90][T4*8][256] trim to T frames */
    {
        const float *w = tkc_w(tk, "backbone.upConv1dSkip.weight", NULL, 0, NULL);
        const float *b = tkc_w(tk, "backbone.upConv1dSkip.bias", NULL, 0, NULL);
        if (!w || !b) { tkc_arena_restore(tk, mark); return TKC_ERR_WEIGHTS; }
        int up_rows = T4 * 8;
        if (up_rows <= 0) { tkc_arena_restore(tk, mark); return TKC_ERR_STATE; }
        float *up = (float*)tkc_arena_alloc(tk, (size_t)TKC_NSYM * up_rows * 256 * sizeof(float));
        if (!up) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
        tkc_upconv_k8s8_n(tk, tgt, TKC_NSYM, T4, 256, w, b, up, 256, up_rows);
        int rows = (T < up_rows) ? T : up_rows;
        for (int s = 0; s < TKC_NSYM; s++) {
            float *dst = ctx + (size_t)s * T * 256;
            memcpy(dst, up + (size_t)s * up_rows * 256, (size_t)rows * 256 * sizeof(float));
            if (rows < T) memset(dst + (size_t)rows * 256, 0, (size_t)(T - rows) * 256 * sizeof(float));
        }
    }
    tkc_arena_restore(tk, mark);
    return TKC_OK;
}

/* ---------------- scorer (verified ScaledInnerProductIntervalScorer) ---------------- */
typedef struct {
    const float *ctx, *w, *b;
    float *q, *k, *diag;
    int rows;
} scorer_job;

static void scorer_task(int id, void *user) {
    scorer_job *j = (scorer_job*)user;
    enum { TILE = 768 };
    int r0 = id * TILE;
    int rows = j->rows - r0;
    if (rows > TILE) rows = TILE;
    const float *ctx = j->ctx + (size_t)r0 * 256;
    float *q = j->q + (size_t)r0 * 256;
    float *k = j->k + (size_t)r0 * 256;
    float *diag = j->diag + r0;
    tkc_gemm_const('N', 'T', rows, 256, 256, 1.f, ctx, 256, j->w, 256, 0.f, q, 256);
    tkc_gemm_const('N', 'T', rows, 256, 256, 1.f, ctx, 256, j->w + 256 * 256, 256, 0.f, k, 256);
    /* N=1 uses the dedicated dot-product path; there is no B packing to cache. */
    tkc_gemm('N', 'T', rows, 1, 256, 1.f, ctx, 256, j->w + 512 * 256, 256, 0.f, diag, 1);
    for (int r = 0; r < rows; r++) {
        for (int d = 0; d < 256; d++) {
            q[(size_t)r * 256 + d] = (q[(size_t)r * 256 + d] + j->b[d]) * (1.f / 16.f);
            k[(size_t)r * 256 + d] += j->b[256 + d];
        }
        diag[r] += j->b[512];
    }
}

int tkc_scorer(tkc_t *tk, const float *ctx, int T, float **q, float **k, float **diag) {
    if (!tk || !ctx || !q || !k || !diag || T <= 0) return TKC_ERR_ARG;
    if (T > INT32_MAX / TKC_NSYM) return TKC_ERR_ARG;
    if (!tk->tensors) return TKC_ERR_STATE;
#ifdef TKC_CUDA
    if (tk->cuda) return tkc_cuda_scorer(tk, ctx, T, q, k, diag);
#endif
    size_t mark; tkc_arena_mark(tk, &mark);
    const float *W = tkc_w(tk, "scorer.map.0.weight", NULL, 0, NULL);
    const float *B = tkc_w(tk, "scorer.map.0.bias", NULL, 0, NULL);
    if (!W || !B) { tkc_arena_restore(tk, mark); return TKC_ERR_WEIGHTS; }
    int rows = TKC_NSYM * T;
    if ((size_t)rows > SIZE_MAX / 256 / sizeof(float)) return TKC_ERR_MEM;
    float *Q = (float*)tkc_arena_alloc(tk, (size_t)rows * 256 * sizeof(float));
    float *K = (float*)tkc_arena_alloc(tk, (size_t)rows * 256 * sizeof(float));
    float *DG = (float*)tkc_arena_alloc(tk, (size_t)rows * sizeof(float));
    if (!Q || !K || !DG) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    /* Independent row tiles retain Linear(256->513), split q/k/diag and q/16. */
    scorer_job j = { ctx, W, B, Q, K, DG, rows };
    tkc_parallel_for(tk, (rows - 1) / 768 + 1, scorer_task, &j);
    *q = Q; *k = K; *diag = DG;
    return TKC_OK;
}
