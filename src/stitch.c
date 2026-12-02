/* stitch.c - segment loop, event merge, resolveOverlapping (verified
 * ModelTransformer.transcribe + Data.resolveOverlapping) and the segment-level
 * transcribeFrames equivalent (notes + lastP for forcedStartPos).
 */
#include "tkc.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- helpers ---------------- */

static int symbol_index(int pitch) {
    for (int s = 0; s < TKC_NSYM; s++)
        if (tkc_symbols[s] == pitch) return s;
    return -1;
}

static int note_cmp(const void *a, const void *b) {
    const tkc_note *x = (const tkc_note*)a, *y = (const tkc_note*)b;
    if (x->start != y->start) return x->start < y->start ? -1 : 1;
    if (x->end != y->end) return x->end < y->end ? -1 : 1;
    if (x->pitch != y->pitch) return x->pitch < y->pitch ? -1 : 1;
    return 0;
}

/* Stable sort by (start,end,pitch) incl. insertion index, matching Python's
 * stable list.sort.  Falls back to plain qsort only if the temp allocation
 * fails (the sort key order is still correct, ties may differ). */
typedef struct { tkc_note note; size_t idx; } note_aug;

static int note_aug_cmp(const void *a, const void *b) {
    const note_aug *x = (const note_aug*)a, *y = (const note_aug*)b;
    int c = note_cmp(&x->note, &y->note);
    if (c) return c;
    if (x->idx != y->idx) return x->idx < y->idx ? -1 : 1;
    return 0;
}

static void stable_sort_notes(tkc_note *notes, int n, note_aug *tmp) {
    if (n <= 1) return;
    if (!tmp) {
        qsort(notes, (size_t)n, sizeof(tkc_note), note_cmp);
        return;
    }
    for (int i = 0; i < n; i++) { tmp[i].note = notes[i]; tmp[i].idx = (size_t)i; }
    qsort(tmp, (size_t)n, sizeof(note_aug), note_aug_cmp);
    for (int i = 0; i < n; i++) notes[i] = tmp[i].note;
}

/* ---------------- one segment ---------------- */

/* segment-relative notes + lastP.  Verified: start=(b+of_on)*hop/fs,
 * end=(e+of_off)*hop/fs, start=max(start,lastEnd), end=max(end,start+1e-8);
 * hasOnset = b>0 || presence_on; hasOffset = e<lastFrameIdx || presence_off. */
static int transcribe_segment_channels(tkc_t *tk, const float *seg_pcm, int64_t seg_len,
                                       int ch, const int *forced_start, int last_frame_idx,
                                       tkc_note **notes_out, int *n_notes, int *last_p) {
    if (!tk || !notes_out || !n_notes || !last_p) return TKC_ERR_ARG;
    if (seg_len < 0 || ch < 1 || (seg_len > 0 && !seg_pcm)) return TKC_ERR_ARG;
    if ((uint64_t)ch > SIZE_MAX / sizeof(float) ||
        (uint64_t)seg_len > SIZE_MAX / (uint64_t)ch / sizeof(float)) return TKC_ERR_ARG;
    *notes_out = NULL;
    *n_notes = 0;
    if (seg_len > (int64_t)(INT32_MAX - 2) * TKC_HOP) return TKC_ERR_ARG;

    size_t mark;
    tkc_arena_mark(tk, &mark);
    int T = (int)((seg_len + TKC_HOP - 1) / TKC_HOP) + 1;
    if (T <= 0 || T > INT_MAX / 2) { tkc_arena_restore(tk, mark); return TKC_ERR_ARG; }

    /* 2*T is a safe upper bound on the number of decoded intervals. */
    if ((size_t)T > (SIZE_MAX / sizeof(int) - 1) / 2) {
        tkc_arena_restore(tk, mark);
        return TKC_ERR_MEM;
    }
    int max_iv = 2 * T;

    size_t mel_bytes = (size_t)T * TKC_NMEL * TKC_NWIN * sizeof(float);
    size_t ctx_bytes = (size_t)TKC_NSYM * (size_t)T * 256 * sizeof(float);
    size_t iv_bytes = (size_t)TKC_NSYM * (size_t)max_iv * 2 * sizeof(int);
    size_t niv_bytes = (size_t)TKC_NSYM * sizeof(int);
    size_t attr_bytes = (size_t)TKC_NSYM * (size_t)max_iv * sizeof(int);
    size_t ofv_bytes = (size_t)TKC_NSYM * (size_t)max_iv * 2 * sizeof(float);
    size_t ofp_bytes = (size_t)TKC_NSYM * (size_t)max_iv * 2;
    if (mel_bytes / sizeof(float) / TKC_NMEL / TKC_NWIN != (size_t)T ||
        ctx_bytes / sizeof(float) / 256 / (size_t)T != TKC_NSYM ||
        iv_bytes / (2 * sizeof(int)) / (size_t)max_iv != TKC_NSYM) {
        tkc_arena_restore(tk, mark);
        return TKC_ERR_MEM;
    }

    float *mel = (float*)tkc_arena_alloc(tk, mel_bytes);
    float *ctx = (float*)tkc_arena_alloc(tk, ctx_bytes);
    int *iv = (int*)tkc_arena_alloc(tk, iv_bytes);
    int *niv = (int*)tkc_arena_alloc(tk, niv_bytes);
    int *vel = (int*)tkc_arena_alloc(tk, attr_bytes);
    float *ofv = (float*)tkc_arena_alloc(tk, ofv_bytes);
    int8_t *ofp = (int8_t*)tkc_arena_alloc(tk, ofp_bytes);
    if (!mel || !ctx || !iv || !niv || !vel || !ofv || !ofp) {
        tkc_arena_restore(tk, mark);
        return TKC_ERR_MEM;
    }

    int rc = tkc_frontend(tk, seg_pcm, seg_len, TKC_FS, ch, mel, &T);
    if (rc != TKC_OK) { tkc_arena_restore(tk, mark); return rc; }
    rc = tkc_backbone(tk, mel, T, ctx);
    if (rc != TKC_OK) { tkc_arena_restore(tk, mark); return rc; }
    float *q = NULL, *k = NULL, *dg = NULL;
    rc = tkc_scorer(tk, ctx, T, &q, &k, &dg);
    if (rc != TKC_OK) { tkc_arena_restore(tk, mark); return rc; }
    rc = tkc_semicrf_decode(tk, q, k, dg, T, forced_start, iv, niv, max_iv);
    if (rc != TKC_OK) { tkc_arena_restore(tk, mark); return rc; }
    int total = tkc_attributes(tk, ctx, T, iv, niv, max_iv, vel, ofv, ofp);
    if (total < 0) { tkc_arena_restore(tk, mark); return total; }

    tkc_note *notes = (tkc_note*)malloc((size_t)(total > 0 ? total : 1) * sizeof(tkc_note));
    note_aug *sorttmp = NULL;
    if (total > 1)
        sorttmp = (note_aug*)malloc((size_t)total * sizeof(note_aug));
    if (!notes) {
        free(sorttmp);
        tkc_arena_restore(tk, mark);
        return TKC_ERR_MEM;
    }

    const double frame_dur = (double)TKC_HOP / TKC_FS;
    int cnt = 0, idx = 0;
    for (int p = 0; p < TKC_NSYM; p++) {
        int block_start = cnt;
        double lastEnd = 0;
        int curLastP = 0;
        for (int m = 0; m < niv[p]; m++) {
            if (idx >= total) { free(notes); free(sorttmp); tkc_arena_restore(tk, mark); return TKC_ERR_STATE; }
            const int *pair = iv + ((size_t)p * max_iv + m) * 2;
            int b = pair[0], e = pair[1];
            double start = (b + ofv[2*idx]) * frame_dur;
            double end = (e + ofv[2*idx+1]) * frame_dur;
            int has_onset = (b > 0) || ofp[2*idx];
            int has_offset = (e < last_frame_idx) || ofp[2*idx+1];
            if (start < lastEnd) start = lastEnd;
            if (end < start + 1e-8) end = start + 1e-8;
            lastEnd = end;
            notes[cnt].start = start;
            notes[cnt].end = end;
            notes[cnt].pitch = tkc_symbols[p];
            notes[cnt].velocity = (int16_t)vel[idx];
            notes[cnt].has_onset = (int8_t)has_onset;
            notes[cnt].has_offset = (int8_t)has_offset;
            cnt++;
            if (has_offset) curLastP = e;
            idx++;
        }
        /* upstream sorts each symbol's notes by (start,end,pitch) */
        stable_sort_notes(notes + block_start, cnt - block_start, sorttmp);
        last_p[p] = curLastP;
    }
    free(sorttmp);
    if (idx != total) { free(notes); tkc_arena_restore(tk, mark); return TKC_ERR_STATE; }
    tkc_arena_restore(tk, mark);
    *notes_out = notes;
    *n_notes = cnt;
    return TKC_OK;
}

int tkc_transcribe_segment(tkc_t *tk, const float *seg_pcm, int64_t seg_len,
                           const int *forced_start, int last_frame_idx,
                           tkc_note **notes_out, int *n_notes, int *last_p) {
    return transcribe_segment_channels(tk, seg_pcm, seg_len, 1, forced_start,
                                       last_frame_idx, notes_out, n_notes, last_p);
}

/* ---------------- overlap resolution ---------------- */

/* Data.resolveOverlapping: stable sort (start,end,pitch); per pitch truncate
 * the previous end to the current start; stable re-sort; drop start>=end. */
void tkc_resolve_overlapping(tkc_note *notes, int *n) {
    if (!notes || !n || *n <= 0) return;
    int cnt = *n;
    note_aug *tmp = (note_aug*)malloc((size_t)cnt * sizeof(note_aug));
    stable_sort_notes(notes, cnt, tmp);

    int last_idx[TKC_NSYM];
    for (int i = 0; i < TKC_NSYM; i++) last_idx[i] = -1;
    for (int i = 0; i < cnt; i++) {
        int sym = symbol_index(notes[i].pitch);
        if (sym >= 0) {
            if (last_idx[sym] >= 0) {
                tkc_note *prev = &notes[last_idx[sym]];
                if (prev->end > notes[i].start) prev->end = notes[i].start;
            }
            last_idx[sym] = i;
        }
    }
    stable_sort_notes(notes, cnt, tmp);
    free(tmp);

    int w = 0;
    for (int i = 0; i < cnt; i++)
        if (notes[i].start < notes[i].end) notes[w++] = notes[i];
    *n = w;
}

/* ---------------- full transcribe ---------------- */

typedef struct { tkc_note *v; int n, cap; } nlist;

static int nlist_push(nlist *l, const tkc_note *e) {
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 64;
        if (cap < l->cap || (size_t)cap > SIZE_MAX / sizeof(tkc_note)) return TKC_ERR_MEM;
        tkc_note *v = (tkc_note*)realloc(l->v, (size_t)cap * sizeof(tkc_note));
        if (!v) return TKC_ERR_MEM;
        l->v = v;
        l->cap = cap;
    }
    l->v[l->n++] = *e;
    return TKC_OK;
}

int tkc_stitch_and_write(tkc_t *tk, const float *pcm, int64_t n, int sr, int ch,
                         const char *midi_path) {
    if (!tk || !midi_path || n < 0 || sr != TKC_FS || ch < 1) return TKC_ERR_ARG;
    if (n > 0 && !pcm) return TKC_ERR_ARG;

    if ((uint64_t)ch > SIZE_MAX / sizeof(float) ||
        (uint64_t)n > SIZE_MAX / (uint64_t)ch / sizeof(float)) return TKC_ERR_ARG;

    const double seg_s = tk->cfg.segment_s;
    const double hop_s = tk->cfg.segment_hop_s;
    if (!isfinite(seg_s) || !isfinite(hop_s) || !(seg_s > hop_s) || hop_s <= 0.0 ||
        seg_s * TKC_FS > (double)(INT32_MAX - 2) * TKC_HOP) return TKC_ERR_ARG;

    int rc = TKC_ERR_MEM;
    long long pad = (long long)ceil((seg_s - hop_s) * TKC_FS);
    long long segmentSize = (long long)ceil(seg_s * TKC_FS);
    long long stepSize = (long long)ceil(hop_s * TKC_FS / TKC_HOP) * TKC_HOP;
    int startFrameIdx = (int)floor((seg_s - hop_s) * TKC_FS / TKC_HOP);
    int lastFrameIdx = (int)llround((double)segmentSize / TKC_HOP);
    long long step_frames_ll = stepSize / TKC_HOP;
    if (pad < 0 || segmentSize <= 0 || stepSize <= 0 || step_frames_ll <= 0 ||
        step_frames_ll > INT_MAX) return TKC_ERR_ARG;
    int step_frames = (int)step_frames_ll;
    if (n > LLONG_MAX - 2 * pad - segmentSize) return TKC_ERR_ARG;
    long long nSample = n + 2 * pad;
    if ((uint64_t)segmentSize > SIZE_MAX / (uint64_t)ch / sizeof(float)) return TKC_ERR_ARG;

    int *forced = (int*)malloc(TKC_NSYM * sizeof(int));
    nlist *byType = (nlist*)calloc(TKC_NSYM, sizeof(nlist));
    float *segbuf = (float*)malloc((size_t)segmentSize * (size_t)ch * sizeof(float));
    if (!forced || !byType || !segbuf) { rc = TKC_ERR_MEM; goto cleanup; }
    for (int s = 0; s < TKC_NSYM; s++) forced[s] = startFrameIdx;

    for (long long i = 0; i < nSample; ) {
        double beginTime = (double)i / TKC_FS - (seg_s - hop_s);
        memset(segbuf, 0, (size_t)segmentSize * (size_t)ch * sizeof(float));
        long long src = i - pad;
        long long dst = src < 0 ? -src : 0;
        if (src < 0) src = 0;
        long long count = n - src;
        if (count > segmentSize - dst) count = segmentSize - dst;
        if (count > 0)
            memcpy(segbuf + (size_t)dst * (size_t)ch, pcm + (size_t)src * (size_t)ch,
                   (size_t)count * (size_t)ch * sizeof(float));
        tkc_note *seg_notes = NULL;
        int n_seg = 0, last_p[TKC_NSYM];
        rc = transcribe_segment_channels(tk, segbuf, segmentSize, ch, forced, lastFrameIdx,
                                         &seg_notes, &n_seg, last_p);
        if (rc != TKC_OK) { free(seg_notes); goto cleanup; }

        for (int s = 0; s < TKC_NSYM; s++) {
            int np = last_p[s] - step_frames;
            forced[s] = np > 0 ? np : 0;
        }
        for (int m = 0; m < n_seg; m++) {
            tkc_note e = seg_notes[m];
            e.start += beginTime;
            e.end += beginTime;
            if (e.start < 0) e.start = 0;
            if (e.end < e.start) e.end = e.start;
            int sym = symbol_index(e.pitch);
            if (sym < 0) continue;
            nlist *L = &byType[sym];
            if (L->n > 0 && e.start < L->v[L->n-1].end) {
                if (e.has_onset) {
                    L->v[L->n-1] = e;                       /* replace */
                } else {
                    L->v[L->n-1].has_offset = e.has_offset;  /* merge */
                    if (e.end > L->v[L->n-1].end) L->v[L->n-1].end = e.end;
                }
                continue;
            }
            if (e.has_onset) {
                rc = nlist_push(L, &e);
                if (rc != TKC_OK) { free(seg_notes); goto cleanup; }
            }
        }
        free(seg_notes);

        if (i > nSample - stepSize) break;
        i += stepSize;
    }

    /* Incomplete events in the last segment get an offset. */
    int n_fin = 0;
    for (int s = 0; s < TKC_NSYM; s++) {
        if (byType[s].n > 0) byType[s].v[byType[s].n-1].has_offset = 1;
        if (byType[s].n > INT_MAX - n_fin) { rc = TKC_ERR_MEM; goto cleanup; }
        n_fin += byType[s].n;
    }
    tkc_note *fin = (tkc_note*)malloc((size_t)(n_fin > 0 ? n_fin : 1) * sizeof(tkc_note));
    if (!fin) { rc = TKC_ERR_MEM; goto cleanup; }
    {
        int k = 0;
        for (int s = 0; s < TKC_NSYM; s++)
            for (int m = 0; m < byType[s].n; m++)
                if (byType[s].v[m].has_offset) fin[k++] = byType[s].v[m];
        n_fin = k;
    }
    tkc_resolve_overlapping(fin, &n_fin);
    rc = tkc_write_midi(fin, n_fin, midi_path, 960);
    free(fin);

cleanup:
    if (byType) for (int s = 0; s < TKC_NSYM; s++) free(byType[s].v);
    free(byType);
    free(segbuf);
    free(forced);
    return rc;
}

/* Interleaved PCM entry point: preserve channels through resampling and FFT. */
int tkc_transcribe_pcm(tkc_t *tk, const float *pcm_interleaved,
                       int64_t n_samples, int sample_rate, int n_channels,
                       const char *out_midi_path) {
    if (!tk || !out_midi_path || n_samples < 0 || sample_rate <= 0 || n_channels < 1)
        return TKC_ERR_ARG;
    if (n_samples > 0 && !pcm_interleaved) return TKC_ERR_ARG;

    if ((uint64_t)n_channels > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_samples > SIZE_MAX / (uint64_t)n_channels / sizeof(float)) return TKC_ERR_ARG;
    if (sample_rate == TKC_FS || n_samples == 0)
        return tkc_stitch_and_write(tk, pcm_interleaved, n_samples, TKC_FS, n_channels,
                                    out_midi_path);

    float *resampled = NULL;
    int64_t resampled_n = 0;
    int rc = tkc_resample_interleaved(pcm_interleaved, n_samples, sample_rate, n_channels,
                                     &resampled, &resampled_n);
    if (rc != TKC_OK) return rc;
    rc = tkc_stitch_and_write(tk, resampled, resampled_n, TKC_FS, n_channels, out_midi_path);
    free(resampled);
    return rc;
}
