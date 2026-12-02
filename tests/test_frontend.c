/* Stereo/frontend/scorer regressions; no checkpoint or Python required. */
#define _POSIX_C_SOURCE 200809L
#include "tkc.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;
#define CHECK(ok, ...) do { if (!(ok)) { \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); failures++; \
} } while (0)

static tkc_t *context(int threads) {
    tkc_t *tk = NULL;
    tkc_config cfg = {0};
    cfg.threads = threads;
    CHECK(tkc_create(&tk, &cfg) == TKC_OK, "create context");
    return tk;
}

static float max_error(const float *a, const float *b, size_t n) {
    float err = 0.f;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        err = fmaxf(err, fabsf(a[i] - b[i]));
    }
    return err;
}

/* Explicit [channel][T][4096] frames, global unbiased normalization, dense mel. */
static int reference_frontend(tkc_t *tk, const float *pcm, int n, int ch, float *out) {
    int T = (n + TKC_HOP - 1) / TKC_HOP + 1;
    size_t count = (size_t)ch * T * TKC_WIN;
    float *frames = (float*)calloc(count, sizeof(float));
    float *power = (float*)calloc((size_t)T * TKC_NWIN * TKC_NFREQ, sizeof(float));
    float windowed[TKC_WIN], spec[2 * TKC_NFREQ];
    if (!frames || !power) { free(frames); free(power); return 0; }
    for (int c = 0; c < ch; c++)
        for (int t = 0; t < T; t++)
            for (int x = 0; x < TKC_WIN; x++) {
                int idx = t * TKC_HOP - TKC_WIN / 2 + x;
                if (idx >= 0 && idx < n)
                    frames[((size_t)c * T + t) * TKC_WIN + x] = pcm[(size_t)idx * ch + c];
            }
    double sum = 0.0, sumsq = 0.0;
    for (size_t i = 0; i < count; i++) { sum += frames[i]; sumsq += (double)frames[i] * frames[i]; }
    float mean = (float)(sum / count);
    double var = sumsq / count - (double)mean * mean;
    float std = (float)sqrt(fmax(0.0, var) * count / (count - 1));
    for (size_t i = 0; i < count; i++) frames[i] = (frames[i] - mean) / (std + 1e-8f);
    for (int c = 0; c < ch; c++)
        for (int t = 0; t < T; t++)
            for (int w = 0; w < TKC_NWIN; w++) {
                const float *win = w == 0 ? tk->hann : tk->gauss[w - 1];
                const float *frame = frames + ((size_t)c * T + t) * TKC_WIN;
                for (int x = 0; x < TKC_WIN; x++) windowed[x] = frame[x] * win[x];
                tkc_fft_rfft_ortho(tk, windowed, 1, 0, spec);
                float *pw = power + ((size_t)t * TKC_NWIN + w) * TKC_NFREQ;
                for (int f = 0; f < TKC_NFREQ; f++)
                    pw[f] += spec[2*f] * spec[2*f] + spec[2*f+1] * spec[2*f+1];
            }
    memset(out, 0, (size_t)T * TKC_NMEL * TKC_NWIN * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int w = 0; w < TKC_NWIN; w++)
            for (int f = 0; f < TKC_NFREQ; f++) {
                float pw = power[((size_t)t * TKC_NWIN + w) * TKC_NFREQ + f] * (1.f / ch);
                for (int m = 0; m < TKC_NMEL; m++)
                    out[((size_t)t * TKC_NMEL + m) * TKC_NWIN + w] +=
                        pw * tk->freq2mels[(size_t)f * TKC_NMEL + m];
            }
    tkc_mel_lognorm(out, (long long)T * TKC_NMEL * TKC_NWIN, TKC_MEL_EPS);
    free(frames); free(power);
    return 1;
}

static void compare_frontend(tkc_t *serial, tkc_t *pooled, const float *pcm,
                             int n, int ch, const char *name) {
    int T = (n + TKC_HOP - 1) / TKC_HOP + 1, ts = 0, tp = 0;
    size_t count = (size_t)T * TKC_NMEL * TKC_NWIN;
    float *a = (float*)malloc((count + 1) * sizeof(float));
    float *b = (float*)malloc((count + 1) * sizeof(float));
    float *ref = (float*)malloc(count * sizeof(float));
    CHECK(a && b && ref, "frontend allocations");
    if (!a || !b || !ref) goto done;
    a[count] = b[count] = 123.f;
    CHECK(tkc_frontend(serial, pcm, n, TKC_FS, ch, a, &ts) == TKC_OK, "%s serial", name);
    CHECK(tkc_frontend(pooled, pcm, n, TKC_FS, ch, b, &tp) == TKC_OK, "%s pooled", name);
    CHECK(ts == T && tp == T, "%s frame counts %d %d", name, ts, tp);
    CHECK(a[count] == 123.f && b[count] == 123.f, "%s output guard", name);
    CHECK(memcmp(a, b, count * sizeof(float)) == 0, "%s pooled bit mismatch", name);
    if (reference_frontend(serial, pcm, n, ch, ref))
        CHECK(max_error(a, ref, count) < 4e-6f, "%s dense reference error %g", name,
              max_error(a, ref, count));
    else CHECK(0, "reference allocation");
done:
    free(a); free(b); free(ref);
}

static int install_filterbank(tkc_t *tk, const float *fb) {
    tkc_tensor tensor = {0};
    snprintf(tensor.name, sizeof tensor.name, "framewiseFeatureExtractor.freq2mels");
    tensor.ndim = 2; tensor.dims[0] = TKC_NFREQ; tensor.dims[1] = TKC_NMEL;
    tensor.nbytes = (uint64_t)TKC_NFREQ * TKC_NMEL * sizeof(float); tensor.data = fb;
    tk->tensors = &tensor; tk->n_tensors = 1;
    int rc = tkc_build_mel_fbanks(tk);
    tk->tensors = NULL; tk->n_tensors = 0;
    return rc;
}

static void test_frontend_stereo(void) {
    enum { N = 3587, T = 5 };
    tkc_t *serial = context(1), *pooled = context(4);
    float *mono = (float*)malloc(N * sizeof(float));
    float *stereo = (float*)malloc(2 * N * sizeof(float));
    float *mixed = (float*)malloc(3 * N * sizeof(float));
    size_t count = (size_t)T * TKC_NMEL * TKC_NWIN;
    float *a = (float*)malloc(count * sizeof(float)), *b = (float*)malloc(count * sizeof(float));
    float *fb = (float*)calloc((size_t)TKC_NFREQ * TKC_NMEL, sizeof(float));
    CHECK(serial && pooled && mono && stereo && mixed && a && b && fb, "stereo allocations");
    if (!serial || !pooled || !mono || !stereo || !mixed || !a || !b || !fb) goto done;
    for (int i = 0; i < N; i++) {
        mono[i] = 0.3f * sinf((float)i * 0.031f) + 0.1f * cosf((float)i * 0.137f);
        stereo[2*i] = stereo[2*i+1] = mono[i];
        mixed[3*i] = 0.02f + mono[i];
        mixed[3*i+1] = -0.4f + 0.7f * cosf((float)i * 0.057f);
        mixed[3*i+2] = 0.8f + 0.03f * sinf((float)i * 0.107f);
    }
    compare_frontend(serial, pooled, mono, N, 1, "mono");
    compare_frontend(serial, pooled, stereo, N, 2, "identical stereo");
    compare_frontend(serial, pooled, mixed, N, 3, "different channels/global stats");
    int frames = 0;
    CHECK(tkc_frontend(serial, mono, N, TKC_FS, 1, a, &frames) == TKC_OK, "mono features");
    CHECK(tkc_frontend(serial, stereo, N, TKC_FS, 2, b, &frames) == TKC_OK, "stereo features");
    /* Duplicating channels changes torch.std's unbiased sample-count correction. */
    CHECK(max_error(a, b, count) < 2e-5f, "identical stereo/mono error %g", max_error(a, b, count));
    for (int i = 0; i < N; i++) stereo[2*i+1] = -stereo[2*i];
    compare_frontend(serial, pooled, stereo, N, 2, "anti-phase stereo");
    CHECK(tkc_frontend(serial, stereo, N, TKC_FS, 2, a, &frames) == TKC_OK, "anti-phase features");
    float peak = 0.f;
    for (size_t i = 0; i < count; i++) peak = fmaxf(peak, a[i]);
    CHECK(peak > 0.5f, "anti-phase spectrum vanished: %g", peak);
    memset(mono, 0, N * sizeof(float));
    CHECK(tkc_frontend(serial, mono, N, TKC_FS, 1, b, &frames) == TKC_OK, "folded silence");
    for (size_t i = 0; i < count; i++) CHECK(b[i] == 0.f, "silence at %zu", i);

    /* Reloaded arbitrary banks include holes, negative and tiny nonzero weights. */
    for (int f = 0; f < TKC_NFREQ; f++) {
        fb[(size_t)f * TKC_NMEL + 1] = (f % 5 == 0) ? 0.125f : 0.f;
        fb[(size_t)f * TKC_NMEL + 67] = 1e-9f;
        fb[(size_t)f * TKC_NMEL + 180] = -0.125f;
        fb[(size_t)f * TKC_NMEL + 228] = (f % 7 == 0) ? 0.75f : 0.f;
    }
    CHECK(install_filterbank(serial, fb) == TKC_OK && install_filterbank(pooled, fb) == TKC_OK,
          "load nontriangular bank");
    compare_frontend(serial, pooled, mixed, N, 3, "nontriangular bank/holes/tiny weights");
    memset(fb, 0, (size_t)TKC_NFREQ * TKC_NMEL * sizeof(float));
    CHECK(install_filterbank(serial, fb) == TKC_OK && install_filterbank(pooled, fb) == TKC_OK,
          "load zero bank");
    compare_frontend(serial, pooled, mixed, N, 3, "all-zero bank");
    CHECK(tkc_frontend(serial, mixed, N, TKC_FS, 3, a, &frames) == TKC_OK, "zero bank features");
    for (size_t i = 0; i < count; i++) CHECK(a[i] == 0.f, "zero filterbank at %zu", i);
    compare_frontend(serial, pooled, NULL, 0, 2, "empty stereo");

    size_t mark = serial->arena_used, size = serial->arena_size;
    serial->arena_size = mark;
    frames = -1; a[0] = 123.f;
    CHECK(tkc_frontend(serial, mixed, N, TKC_FS, 3, a, &frames) == TKC_ERR_MEM &&
          serial->arena_used == mark && a[0] == 123.f && frames == -1, "frontend allocation failure");
    serial->arena_size = size;
    CHECK(tkc_frontend(serial, mono, INT64_MAX, TKC_FS, 2, a, &frames) == TKC_ERR_ARG,
          "frontend frame overflow");
    CHECK(tkc_frontend(serial, mono, (INT64_C(1) << 40), TKC_FS, INT_MAX, a, &frames) == TKC_ERR_ARG,
          "frontend interleaved byte overflow");
    CHECK(tkc_stitch_and_write(serial, mono, INT64_MAX, TKC_FS, 2, "/tmp/unused.mid") == TKC_ERR_ARG,
          "stitch layout overflow");
    CHECK(tkc_transcribe_pcm(serial, mono, INT64_MAX, TKC_FS, 2, "/tmp/unused.mid") == TKC_ERR_ARG,
          "PCM layout overflow");
    puts("[ok] stereo frontend/global normalization/sparse banks/pool/failures");
done:
    free(mono); free(stereo); free(mixed); free(a); free(b); free(fb);
    tkc_free(serial); tkc_free(pooled);
}

static void put_u32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8*i));
}

static void test_wav_interleaved(void) {
    char path[] = "/tmp/tkc_frontend_wav_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "temporary WAV");
    if (fd < 0) return;
    uint8_t wav[60] = {0};
    memcpy(wav, "RIFF", 4); put_u32(wav + 4, sizeof wav - 8); memcpy(wav + 8, "WAVEfmt ", 8);
    put_u32(wav + 16, 16); wav[20] = 1; wav[22] = 2;
    put_u32(wav + 24, 48000); put_u32(wav + 28, 48000 * 4); wav[32] = 4; wav[34] = 16;
    memcpy(wav + 36, "data", 4); put_u32(wav + 40, 16);
    const int16_t samples[8] = {8192, -8192, 16384, -16384, -4096, 4096, 0, 0};
    for (int i = 0; i < 8; i++) {
        wav[44 + 2*i] = (uint8_t)samples[i];
        wav[45 + 2*i] = (uint8_t)((uint16_t)samples[i] >> 8);
    }
    CHECK(write(fd, wav, sizeof wav) == sizeof wav, "write stereo WAV");
    close(fd);
    float *pcm = NULL; int64_t n = 0; int sr = 0, ch = 0;
    int rc = tkc_wav_read_interleaved(path, &pcm, &n, &sr, &ch);
    CHECK(rc == TKC_OK && n == 4 && sr == 48000 && ch == 2, "interleaved WAV metadata");
    if (rc == TKC_OK)
        for (int i = 0; i < 8; i++) CHECK(pcm[i] == samples[i] / 32768.f, "WAV channel sample %d", i);
    free(pcm); pcm = NULL;
    rc = tkc_wav_read(path, &pcm, &n, &sr, &ch);
    CHECK(rc == TKC_OK && n == 4 && ch == 1, "legacy WAV mono contract");
    if (rc == TKC_OK) for (int i = 0; i < 4; i++) CHECK(pcm[i] == 0.f, "legacy anti-phase fold");
    free(pcm); pcm = NULL;
    CHECK(tkc_wav_read_interleaved(NULL, &pcm, &n, &sr, &ch) == TKC_ERR_ARG, "WAV null path");
    CHECK(tkc_wav_read_interleaved(path, NULL, &n, &sr, &ch) == TKC_ERR_ARG, "WAV null output");
    unlink(path);
    puts("[ok] interleaved WAV and mono compatibility");
}

static void test_resample_channels(void) {
    enum { N = 137, CH = 3 };
    float in[N * CH], channel[N];
    for (int i = 0; i < N; i++) {
        in[CH*i] = sinf((float)i * 0.123f);
        in[CH*i+1] = -in[CH*i];
        in[CH*i+2] = 0.25f + cosf((float)i * 0.031f);
    }
    in[CH*17+2] = NAN;
    const int rates[] = {44100, 22050, 48000};
    for (size_t r = 0; r < sizeof rates / sizeof rates[0]; r++) {
        float *out = NULL; int64_t n = 0;
        int rc = tkc_resample_interleaved(in, N, rates[r], CH, &out, &n);
        CHECK(rc == TKC_OK && out && n == (int64_t)ceil((double)N * TKC_FS / rates[r]),
              "interleaved resample %d", rates[r]);
        if (rc != TKC_OK || !out) continue;
        for (int c = 0; c < CH; c++) {
            for (int i = 0; i < N; i++) channel[i] = in[CH*i+c];
            float *ref = NULL; int64_t rn = 0;
            CHECK(tkc_resample_mono(channel, N, rates[r], 1, &ref, &rn) == TKC_OK && rn == n,
                  "per-channel reference");
            if (ref && rn == n)
                for (int64_t i = 0; i < n; i++)
                    CHECK(out[(size_t)i * CH + c] == ref[i], "resample channel %d/%d sample %lld",
                          c, rates[r], (long long)i);
            free(ref);
        }
        for (int64_t i = 0; i < n; i++) CHECK(out[CH*i] == -out[CH*i+1], "anti-phase preserved");
        free(out);
    }
    float *out = (float*)1; int64_t n = -1;
    CHECK(tkc_resample_interleaved(NULL, 0, 48000, CH, &out, &n) == TKC_OK && !out && n == 0,
          "empty interleaved resample");
    CHECK(tkc_resample_interleaved(in, INT64_MAX, 44100, CH, &out, &n) == TKC_ERR_ARG && !out && n == 0,
          "resample layout overflow");
    CHECK(tkc_resample_interleaved(in, N, 48000, 0, &out, &n) == TKC_ERR_ARG, "resample channels");
    CHECK(tkc_resample_interleaved(NULL, N, 48000, CH, &out, &n) == TKC_ERR_ARG, "resample null");
    puts("[ok] interleaved resample equals independent mono channels");
}

static int install_scorer(tkc_t *tk, float *w, float *b) {
    tkc_tensor *ts = (tkc_tensor*)calloc(2, sizeof(tkc_tensor));
    if (!ts) return 0;
    snprintf(ts[0].name, sizeof ts[0].name, "scorer.map.0.weight");
    ts[0].ndim = 2; ts[0].dims[0] = 513; ts[0].dims[1] = 256;
    ts[0].nbytes = 513 * 256 * sizeof(float); ts[0].data = w;
    snprintf(ts[1].name, sizeof ts[1].name, "scorer.map.0.bias");
    ts[1].ndim = 1; ts[1].dims[0] = 513; ts[1].nbytes = 513 * sizeof(float); ts[1].data = b;
    tk->tensors = ts; tk->n_tensors = 2;
    return 1;
}

static void test_scorer_tiles(void) {
    enum { T = 27, ROWS = TKC_NSYM * T };
    size_t vectors = (size_t)ROWS * 256;
    tkc_t *serial = context(1), *pooled = context(4);
    float *ctx = (float*)malloc(vectors * sizeof(float));
    float *w = (float*)malloc(513 * 256 * sizeof(float)), *b = (float*)malloc(513 * sizeof(float));
    float *ref = (float*)malloc((2 * vectors + ROWS) * sizeof(float));
    CHECK(serial && pooled && ctx && w && b && ref, "scorer allocations");
    if (!serial || !pooled || !ctx || !w || !b || !ref) goto done;
    for (size_t i = 0; i < vectors; i++) ctx[i] = (float)((int)(i % 127) - 63) / 71.f;
    for (int i = 0; i < 513 * 256; i++) w[i] = (float)((i * 17 % 211) - 105) / 193.f;
    for (int i = 0; i < 513; i++) b[i] = (float)(i - 256) / 313.f;
    CHECK(install_scorer(serial, w, b) && install_scorer(pooled, w, b), "install scorer");
    float *q = NULL, *k = NULL, *diag = NULL, *pq = NULL, *pk = NULL, *pd = NULL;
    int rc = tkc_scorer(serial, ctx, T, &q, &k, &diag);
    int prc = tkc_scorer(pooled, ctx, T, &pq, &pk, &pd);
    CHECK(rc == TKC_OK && prc == TKC_OK, "scorer return %d %d", rc, prc);
    if (rc != TKC_OK || prc != TKC_OK) goto done;
    CHECK(memcmp(q, pq, vectors * sizeof(float)) == 0 && memcmp(k, pk, vectors * sizeof(float)) == 0 &&
          memcmp(diag, pd, ROWS * sizeof(float)) == 0, "scorer pooled bit mismatch");
    float *rq = ref, *rk = ref + vectors, *rd = rk + vectors;
    tkc_gemm('N', 'T', ROWS, 256, 256, 1.f, ctx, 256, w, 256, 0.f, rq, 256);
    tkc_gemm('N', 'T', ROWS, 256, 256, 1.f, ctx, 256, w + 256 * 256, 256, 0.f, rk, 256);
    tkc_gemm('N', 'T', ROWS, 1, 256, 1.f, ctx, 256, w + 512 * 256, 256, 0.f, rd, 1);
    for (int r = 0; r < ROWS; r++) {
        for (int d = 0; d < 256; d++) {
            rq[(size_t)r * 256 + d] = (rq[(size_t)r * 256 + d] + b[d]) * (1.f / 16.f);
            rk[(size_t)r * 256 + d] += b[256 + d];
        }
        rd[r] += b[512];
    }
    CHECK(memcmp(q, rq, vectors * sizeof(float)) == 0 && memcmp(k, rk, vectors * sizeof(float)) == 0 &&
          memcmp(diag, rd, ROWS * sizeof(float)) == 0, "scorer differs from untiled GEMMs");
    const int sample_rows[] = {0, 26, 27, 767, 768, ROWS - 1};
    for (size_t i = 0; i < sizeof sample_rows / sizeof sample_rows[0]; i++) {
        int r = sample_rows[i];
        for (int d = 0; d < 513; d++) {
            double sum = 0.0;
            for (int x = 0; x < 256; x++) sum += (double)ctx[(size_t)r * 256 + x] * w[d * 256 + x];
            double want = sum + b[d];
            float got;
            if (d < 256) { want /= 16.0; got = q[(size_t)r * 256 + d]; }
            else if (d < 512) got = k[(size_t)r * 256 + d - 256];
            else got = diag[r];
            CHECK(fabs(got - want) < 3e-5 * (1.0 + fabs(want)), "scorer reference r=%d d=%d", r, d);
        }
    }
    tkc_arena_reset(serial);
    size_t saved = serial->arena_size;
    serial->arena_size = 64;
    q = k = diag = NULL;
    CHECK(tkc_scorer(serial, ctx, T, &q, &k, &diag) == TKC_ERR_MEM && serial->arena_used == 0 &&
          !q && !k && !diag, "scorer allocation failure");
    serial->arena_size = saved;
    CHECK(tkc_scorer(serial, ctx, INT_MAX, &q, &k, &diag) == TKC_ERR_ARG, "scorer row overflow");
    puts("[ok] scorer tiles/q-k-diag layout/bias/scale/pool/failures");
done:
    tkc_free(serial); tkc_free(pooled);
    free(ctx); free(w); free(b); free(ref);
}

int main(void) {
    test_wav_interleaved();
    test_resample_channels();
    test_frontend_stereo();
    test_scorer_tiles();
    printf(failures ? "%d FAILURE(S)\n" : "ALL FRONTEND/STEREO/SCORER TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
