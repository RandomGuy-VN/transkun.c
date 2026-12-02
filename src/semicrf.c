/* semicrf.c - per-track interval scoring + Viterbi (verified vs CRF/NeuralSemiCRFInterval.py).
 *
 * Upstream:
 *   q, k, diag = scorer(ctx); q /= sqrt(256)
 *   S[end, begin] = |end-begin| * <q_end, k_begin> + diag[end] * 1[end==begin]
 *   viterbiBackward(score=S)
 * The backtracking interval is (begin, end), so the C score matrix is stored as
 * S[begin][end] to make the DP layout natural:
 *   S[b][e] = (e-b) * <q_e, k_b>  (e >= b)
 * which is exactly K @ Q^T (K rows are begin positions, Q rows are end positions).
 *
 * Skip/noise score == 0 exactly (upstream b = diag*0.0).  DP:
 *   q[T-1] = diag(T-1) if >0 else 0
 *   q[e]   = max(q[e+1] + 0, max_{b=e+1..T-1} q[b] + S[e][b])
 *            + diag(e) * 1[diag(e) > 0]
 * Ties go to skip (torch.max first index).  Up to `max_intervals` are emitted;
 * decoding fails cleanly instead of overflowing the caller's buffer.
 */
#include "tkc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int tkc_viterbi_backward_capped(const float *score, int T, int forced_start,
                                int *iv, int *n_iv, int max_iv) {
    if (n_iv) *n_iv = 0;
    if (!score || !iv || !n_iv || T <= 0 || max_iv < 0) return TKC_ERR_ARG;
    if (forced_start < 0) forced_start = 0;
    if (forced_start >= T) forced_start = T - 1;
    if ((size_t)T > SIZE_MAX / sizeof(float)) return TKC_ERR_MEM;

    float *q = (float*)malloc((size_t)T * sizeof(float));
    int *ptr = (int*)malloc((size_t)T * sizeof(int));
    if (!q || !ptr) { free(q); free(ptr); return TKC_ERR_MEM; }

    q[T-1] = score[(size_t)(T-1) * T + (T-1)] > 0
             ? score[(size_t)(T-1) * T + (T-1)] : 0.f;
    ptr[T-1] = -1;
    for (int e = T-2; e >= 0; e--) {
        float best = q[e+1];           /* skip (noise = 0) */
        int bp = -1;
        const float *srow = score + (size_t)e * T;
        for (int b = e+1; b < T; b++) {
            float cand = q[b] + srow[b];
            if (cand > best) { best = cand; bp = b; }   /* strict > : tie -> skip */
        }
        float diag = score[(size_t)e * T + e];
        q[e] = best + (diag > 0.f ? diag : 0.f);
        ptr[e] = bp;
    }

    int j = forced_start, n = 0, rc = TKC_OK;
    while (j < T-1) {
        if (score[(size_t)j * T + j] > 0) {
            if (n >= max_iv) { rc = TKC_ERR_MEM; goto done; }
            iv[2*n] = j; iv[2*n+1] = j; n++;
        }
        int sel = ptr[j];
        if (sel < 0) j++;
        else {
            if (n >= max_iv) { rc = TKC_ERR_MEM; goto done; }
            iv[2*n] = j; iv[2*n+1] = sel; n++; j = sel;
        }
    }
    if (score[(size_t)(T-1) * T + (T-1)] > 0) {
        if (n >= max_iv) { rc = TKC_ERR_MEM; goto done; }
        iv[2*n] = T-1; iv[2*n+1] = T-1; n++;
    }
    *n_iv = n;
done:
    free(q); free(ptr);
    return rc;
}

void tkc_viterbi_backward(const float *score, int T, int forced_start, int *iv, int *n_iv) {
    if (n_iv) *n_iv = 0;
    if (!score || !iv || !n_iv || T <= 0) return;
    (void)tkc_viterbi_backward_capped(score, T, forced_start, iv, n_iv, T);
}

typedef struct {
    tkc_t *tk;
    const float *q, *k, *diag;
    int T;
    const int *forced_start;
    int *out_iv;                 /* [90][2*max_iv] */
    int *out_niv;                /* [90] */
    int max_iv;
    int *err;                    /* [90] */
} decode_job;

static void decode_one(int p, void *user) {
    decode_job *job = (decode_job*)user;
    const int T = job->T;
    const size_t stride = (size_t)job->max_iv * 2;
    if ((size_t)T > SIZE_MAX / (size_t)T ||
        (size_t)T * (size_t)T > SIZE_MAX / sizeof(float) ||
        stride > SIZE_MAX / sizeof(int)) {
        job->err[p] = TKC_ERR_MEM;
        return;
    }
    float *S = (float*)malloc((size_t)T * (size_t)T * sizeof(float));
    int *iv = (int*)malloc(stride * sizeof(int));
    if (!S || !iv) { free(S); free(iv); job->err[p] = TKC_ERR_MEM; return; }

    const float *qp = job->q + (size_t)p * T * 256;
    const float *kp = job->k + (size_t)p * T * 256;
    /* S[begin][end] = <k_begin, q_end>; only end >= begin is used. */
    tkc_gemm('N', 'T', T, T, 256, 1.0f, kp, 256, qp, 256, 0.f, S, T);
    for (int e = 0; e < T; e++) {
        float *row = S + (size_t)e * T;
        for (int b = e; b < T; b++)
            row[b] = (float)(b - e) * row[b];
        row[e] += job->diag[(size_t)p * T + e];   /* singleton bonus */
    }

    int fs = job->forced_start ? job->forced_start[p] : 0;
    if (fs < 0) fs = 0;
    if (fs >= T) fs = T - 1;
    int n = 0;
    int rc = tkc_viterbi_backward_capped(S, T, fs, iv, &n, job->max_iv);
    if (rc == TKC_OK)
        memcpy(job->out_iv + (size_t)p * stride, iv, (size_t)n * 2 * sizeof(int));
    job->out_niv[p] = (rc == TKC_OK) ? n : 0;
    job->err[p] = rc;
    free(S);
    free(iv);
}

int tkc_semicrf_decode(tkc_t *tk, const float *q, const float *k, const float *diag,
                       int T, const int *forced_start,
                       int *out_intervals, int *out_niv, int max_intervals) {
    if (!tk || !q || !k || !diag || !out_intervals || !out_niv || T <= 0 ||
        max_intervals <= 0) return TKC_ERR_ARG;
    if ((size_t)max_intervals > SIZE_MAX / (2 * sizeof(int))) return TKC_ERR_ARG;
    if ((size_t)TKC_NSYM * (size_t)max_intervals > SIZE_MAX / (2 * sizeof(int)))
        return TKC_ERR_ARG;

    int err[TKC_NSYM];
    decode_job job = { tk, q, k, diag, T, forced_start,
                       out_intervals, out_niv, max_intervals, err };
    for (int p = 0; p < TKC_NSYM; p++) err[p] = TKC_OK;

    if (tk->pool && tk->cfg.threads > 1)
        tkc_pool_for(tk->pool, TKC_NSYM, decode_one, &job);
    else
        for (int p = 0; p < TKC_NSYM; p++) decode_one(p, &job);

    for (int p = 0; p < TKC_NSYM; p++)
        if (err[p] != TKC_OK) return err[p];
    return TKC_OK;
}
