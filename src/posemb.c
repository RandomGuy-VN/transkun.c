/* posemb.c - LearnableSpatialPositionEmbedding (verified):
 * phi = coords @ W^T + b (nn.Linear coordDim->E), z = cos(phi)/sqrt(E/2),
 * then MLP(E -> 4E -> E) with GELU. Three instances in Backbone:
 *   posEmbedBuilder       (coordDim=1, E=64)  freq coords on conv features
 *   posEmbedBuilderAttnTF (coordDim=2, E=256) (t, freqIdx)
 *   posEmbedBuilderAttnTE (coordDim=2, E=256) (t, eventIdx -> symbol value)
 * NOTE: upstream divides by sqrt(phi.shape[-1]/2) where phi.shape[-1] is the
 * embedding size E, not the coordinate dimension.
 *
 * The MLP is evaluated in point tiles with GEMMs (rows=points) instead of one
 * matrix-vector product per point; tiles are independent and run on the pool.
 */
#include "tkc.h"
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

static const float *posemb_w(tkc_t *tk, const char *base, const char *part, const uint32_t *dims, int nd) {
    char name[64];
    snprintf(name, sizeof name, "backbone.%s.%s", base, part);
    return tkc_w(tk, name, dims, nd, NULL);
}

typedef struct {
    const float *proj_w, *proj_b;
    int coord_dim, E;
    const float *m0w, *m0b, *m2w, *m2b;
    const float *coords;      /* [n_points][coord_dim] */
    float *out;               /* [n_points][E] */
    int n_points;
    int tile;
    int ntiles;
} pe_job;

static void pe_task(int id, void *user) {
    pe_job *j = (pe_job*)user;
    const int E = j->E, H = 4 * E;
    int p0 = id * j->tile;
    int p1 = p0 + j->tile;
    if (p1 > j->n_points) p1 = j->n_points;
    int m = p1 - p0;
    if (m <= 0) return;

    float *z = (float*)calloc((size_t)m * (E + H), sizeof(float));
    if (!z) {
        /* last-resort scalar path (never expected for these tiny tiles) */
        for (int p = p0; p < p1; p++) {
            float *dst = j->out + (size_t)p * E;
            for (int e = 0; e < E; e++) {
                float phi = j->proj_b[e];
                for (int d = 0; d < j->coord_dim; d++)
                    phi += j->coords[(size_t)p * j->coord_dim + d] * j->proj_w[(size_t)e * j->coord_dim + d];
                dst[e] = cosf(phi) * (1.0f / sqrtf((float)E / 2.0f));
            }
        }
        return;
    }
    float *h = z + (size_t)m * E;
    const float scale = 1.0f / sqrtf((float)E / 2.0f);
    for (int p = p0; p < p1; p++) {
        float *zr = z + (size_t)(p - p0) * E;
        const float *cr = j->coords + (size_t)p * j->coord_dim;
        for (int e = 0; e < E; e++) {
            float phi = j->proj_b[e];
            for (int d = 0; d < j->coord_dim; d++)
                phi += cr[d] * j->proj_w[(size_t)e * j->coord_dim + d];
            zr[e] = cosf(phi) * scale;
        }
    }
    /* h = GELU(z @ m0w^T + m0b) */
    tkc_gemm_const('N', 'T', m, H, E, 1.0f, z, E, j->m0w, E, 0.f, h, H);
    for (int p = 0; p < m; p++)
        for (int e = 0; e < H; e++) h[(size_t)p * H + e] += j->m0b[e];
    tkc_vec_gelu(h, (long long)m * H);
    /* out = h @ m2w^T + m2b */
    tkc_gemm_const('N', 'T', m, E, H, 1.0f, h, H, j->m2w, H, 0.f,
             j->out + (size_t)p0 * E, E);
    for (int p = 0; p < m; p++)
        for (int e = 0; e < E; e++) j->out[(size_t)(p0 + p) * E + e] += j->m2b[e];
    free(z);
}

static void posemb_run(tkc_t *tk, pe_job *j) {
    int tile = j->tile;
    if (tile < 1) tile = 1;
    j->tile = tile;
    j->ntiles = (j->n_points + tile - 1) / tile;
    tkc_parallel_for(tk, j->ntiles, pe_task, j);
}

void tkc_posemb_input(tkc_t *tk, int n_freq, float *out /*[n_freq][64]*/) {
    if (!tk || !out || n_freq <= 0) return;
    const uint32_t d1[1] = {64};
    const float *w  = posemb_w(tk, "posEmbedBuilder.proj", "weight", d1, 1);
    const float *b  = posemb_w(tk, "posEmbedBuilder.proj", "bias", d1, 1);
    const uint32_t dm[2] = {256, 64};
    const float *m0w = posemb_w(tk, "posEmbedBuilder.mlp.0", "weight", dm, 2);
    const float *m0b = posemb_w(tk, "posEmbedBuilder.mlp.0", "bias", (uint32_t[]){256}, 1);
    const float *m2w = posemb_w(tk, "posEmbedBuilder.mlp.3", "weight", (uint32_t[]){64,256}, 2);
    const float *m2b = posemb_w(tk, "posEmbedBuilder.mlp.3", "bias", d1, 1);
    if (!w || !b || !m0w || !m0b || !m2w || !m2b) { memset(out, 0, (size_t)n_freq * 64 * sizeof(float)); return; }
    float *coords = (float*)malloc((size_t)n_freq * sizeof(float));
    if (!coords) { memset(out, 0, (size_t)n_freq * 64 * sizeof(float)); return; }
    for (int f = 0; f < n_freq; f++) coords[f] = (float)f;
    pe_job j = { w, b, 1, 64, m0w, m0b, m2w, m2b, coords, out, n_freq, 512, 0 };
    posemb_run(tk, &j);
    free(coords);
}

void tkc_posemb_grid(tkc_t *tk, int T, int F, float *out /*[T*F][256]*/) {
    if (!tk || !out || T <= 0 || F <= 0) return;
    if ((long long)T * (long long)F > INT_MAX) return;
    const float *w  = posemb_w(tk, "posEmbedBuilderAttnTF.proj", "weight", (uint32_t[]){256,2}, 2);
    const float *b  = posemb_w(tk, "posEmbedBuilderAttnTF.proj", "bias", (uint32_t[]){256}, 1);
    const float *m0w= posemb_w(tk, "posEmbedBuilderAttnTF.mlp.0", "weight", (uint32_t[]){1024,256}, 2);
    const float *m0b= posemb_w(tk, "posEmbedBuilderAttnTF.mlp.0", "bias", (uint32_t[]){1024}, 1);
    const float *m2w= posemb_w(tk, "posEmbedBuilderAttnTF.mlp.3", "weight", (uint32_t[]){256,1024}, 2);
    const float *m2b= posemb_w(tk, "posEmbedBuilderAttnTF.mlp.3", "bias", (uint32_t[]){256}, 1);
    if (!w || !b || !m0w || !m0b || !m2w || !m2b) { memset(out, 0, (size_t)T * F * 256 * sizeof(float)); return; }
    int n = T * F;
    float *coords = (float*)malloc((size_t)n * 2 * sizeof(float));
    if (!coords) { memset(out, 0, (size_t)n * 256 * sizeof(float)); return; }
    int p = 0;
    for (int t = 0; t < T; t++)
        for (int f = 0; f < F; f++, p++) {
            coords[(size_t)p * 2] = (float)t;
            coords[(size_t)p * 2 + 1] = (float)f;
        }
    pe_job j = { w, b, 2, 256, m0w, m0b, m2w, m2b, coords, out, n, 512, 0 };
    posemb_run(tk, &j);
    free(coords);
}

void tkc_posemb_events(tkc_t *tk, int T, float *out /*[T*90][256]*/) {
    if (!tk || !out || T <= 0) return;
    if ((long long)T * TKC_NSYM > INT_MAX) return;
    const float *w  = posemb_w(tk, "posEmbedBuilderAttnTE.proj", "weight", (uint32_t[]){256,2}, 2);
    const float *b  = posemb_w(tk, "posEmbedBuilderAttnTE.proj", "bias", (uint32_t[]){256}, 1);
    const float *m0w= posemb_w(tk, "posEmbedBuilderAttnTE.mlp.0", "weight", (uint32_t[]){1024,256}, 2);
    const float *m0b= posemb_w(tk, "posEmbedBuilderAttnTE.mlp.0", "bias", (uint32_t[]){1024}, 1);
    const float *m2w= posemb_w(tk, "posEmbedBuilderAttnTE.mlp.3", "weight", (uint32_t[]){256,1024}, 2);
    const float *m2b= posemb_w(tk, "posEmbedBuilderAttnTE.mlp.3", "bias", (uint32_t[]){256}, 1);
    if (!w || !b || !m0w || !m0b || !m2w || !m2b) { memset(out, 0, (size_t)T * TKC_NSYM * 256 * sizeof(float)); return; }
    int n = T * TKC_NSYM;
    float *coords = (float*)malloc((size_t)n * 2 * sizeof(float));
    if (!coords) { memset(out, 0, (size_t)n * 256 * sizeof(float)); return; }
    int p = 0;
    for (int t = 0; t < T; t++)
        for (int s = 0; s < TKC_NSYM; s++, p++) {
            coords[(size_t)p * 2] = (float)t;
            coords[(size_t)p * 2 + 1] = (float)tkc_symbols[s];
        }
    pe_job j = { w, b, 2, 256, m0w, m0b, m2w, m2b, coords, out, n, 512, 0 };
    posemb_run(tk, &j);
    free(coords);
}
