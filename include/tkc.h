/* tkc.h - TransKun v2 pure-C inference engine (audio -> MIDI).
 * Verified against github.com/Yujia-Yan/Transkun @ 2.0.1 (see SPEC.md).
 * Zero dependencies beyond libc/libm. pthread optional (compile-out).
 */
#ifndef TKC_H
#define TKC_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* error codes (never exit/abort from library) */
#define TKC_OK              0
#define TKC_ERR_ARG        -1
#define TKC_ERR_MEM        -2
#define TKC_ERR_FILE       -3
#define TKC_ERR_FORMAT     -4   /* malformed wav / tkw */
#define TKC_ERR_WEIGHTS    -5   /* missing/shape-mismatched tensor */
#define TKC_ERR_THREAD     -6
#define TKC_ERR_STATE      -7

/* profiles */
#define TKC_PROFILE_EXACT  0    /* fp32 end-to-end */
#define TKC_PROFILE_FAST   1    /* reserved Phase 3 (falls back to exact) */
#define TKC_PROFILE_TINY   2    /* reserved Phase 3 */

typedef struct tkc_config {
    int      profile;        /* TKC_PROFILE_* */
    int      threads;        /* 1 = no threading; invalid values are clamped to [1,64] */
    int      verbose;
    double   segment_s;      /* 16.0 (verified default); invalid values fall back to 16 */
    double   segment_hop_s;  /* 8.0  (verified default); must be < segment_s */
} tkc_config;

typedef struct tkc_ctx tkc_t;

/* lifecycle */
int tkc_create(tkc_t **out, const tkc_config *cfg);
int tkc_load_weights(tkc_t *tk, const char *path);   /* .tkw (mmap, zero-copy) */
int tkc_transcribe_pcm(tkc_t *tk, const float *pcm_interleaved,
                       int64_t n_samples, int sample_rate, int n_channels,
                       const char *out_midi_path);
int tkc_free(tkc_t *tk);
const char *tkc_strerror(int err);

/* ---- internal shared definitions (visible to src/ and tests) ---- */
#define TKC_FS          44100
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define TKC_HOP         1024
#define TKC_WIN         4096
#define TKC_NFREQ       2049          /* WIN/2+1 */
#define TKC_NMEL        229
#define TKC_NWIN        6             /* 1 hann + 5 learnable gauss (verified) */
#define TKC_BASE        64            /* baseSize (checkpoint 2.0.conf) */
#define TKC_EMB         256           /* baseSize*4 = transformer embed */
#define TKC_NLAYER      6
#define TKC_NHEAD       8
#define TKC_HEAD_DIM    32
#define TKC_NSYM        90            /* 88 keys + 2 pedals */
#define TKC_SCORER_DIM  256           /* baseSize*scoringExpansionFactor */
#define TKC_ATTR_IN     768           /* 3*EMB */
#define TKC_FFN_HIDDEN  1024          /* EMB*hiddenFactor(4) */
#define TKC_POSEMB_HIDDEN 1024        /* posemb MLP hidden (4*64 or 4*256) */
#define TKC_VEL_HIDDEN  512
#define TKC_MEL_EPS     1e-5f
#define TKC_RMS_EPS     1e-6f
#define TKC_ALIGN       64

/* symbol table: [-64, -67] + [21..108] */
extern const int16_t tkc_symbols[TKC_NSYM];

/* tensor descriptor for .tkw */
typedef struct tkc_tensor {
    char     name[64];
    uint32_t dtype;            /* 0 = f32 */
    uint32_t ndim;
    uint32_t dims[8];
    uint64_t offset;           /* byte offset in file */
    uint64_t nbytes;
    const void *data;          /* resolved pointer (mmap) */
} tkc_tensor;

struct tkc_ctx {
    tkc_config cfg;

    /* weights (mmap'd) */
    void       *wmap;
    size_t      wmap_size;
    tkc_tensor *tensors;
    int32_t     n_tensors;

    /* precomputed front-end tables */
    float *hann;               /* [4096] periodic hann (verified torch hann_window) */
    float *gauss[5];           /* [4096] x5 learnable windows (fallback synth) */
    float *freq2mels;          /* [2049*229] torchaudio melscale_fbanks htk,norm=None */
    float *fft_twiddle;        /* packed twiddles for rfft4096 */
    int32_t *fft_rev;          /* bit-reversal [2048] (complex half) */

    /* arena: one bump allocator for all per-segment intermediates */
    uint8_t *arena;
    size_t   arena_size, arena_used, arena_peak;

    /* thread pool (optional) */
    void *pool;

    /* optional device backend; kept last so CPU-only builds need no CUDA headers */
    void *cuda;
};

/* arena */
void *tkc_arena_alloc(tkc_t *tk, size_t sz);
void  tkc_arena_reset(tkc_t *tk);
void  tkc_arena_mark(tkc_t *tk, size_t *mark);
void  tkc_arena_restore(tkc_t *tk, size_t mark);

/* tensor lookup: exact name match, dims verified against expect (NULL dims = skip check).
 * n_expect dimensions are checked; extra trailing dimensions are ignored.
 * returns NULL if missing; if expect_dim given and mismatch -> also NULL. */
const float *tkc_w(tkc_t *tk, const char *name, const uint32_t *expect_dim, int n_expect, uint64_t *n_out);

/* front-end */
void tkc_fft_rfft_ortho(const tkc_t *tk, const float *x, int n_frames,
                        int frame_stride, float *out_spec); /* out [n_frames][2049] complex interleaved re,im */
int  tkc_build_windows(tkc_t *tk);       /* rebuild hann + 5 gaussian windows from loaded weights */
int  tkc_build_mel_fbanks(tkc_t *tk);    /* rebuild the owned [2049][229] filterbank */
void tkc_mel_lognorm(float *mel, long long n, float eps);

/* math kernels */
void tkc_gemm(const char transa, const char transb,
              int M, int N, int K, float alpha,
              const float *A, int lda,
              const float *B, int ldb,
              float beta, float *C, int ldc);
/* B is an immutable model weight; AVX2 may retain a packed copy across calls. */
void tkc_gemm_const(const char transa, const char transb,
                    int M, int N, int K, float alpha,
                    const float *A, int lda,
                    const float *B, int ldb,
                    float beta, float *C, int ldc);
void tkc_gemm_cache_clear(void);
float tkc_gelu(float x);
void  tkc_vec_gelu(float *x, long long n);
void  tkc_rmsnorm(float *out, const float *x, const float *scale /*nullable*/, long long n, int rows);
/* NCHW: x/out [N][C][HW] */
void  tkc_groupnorm(float *x, float *out, const float *w, const float *b,
                    int N, int C, int HW, int groups);
/* NHWC: x/out [N][HW][C] (used by the conv stack) */
void  tkc_groupnorm_nhwc(float *x, float *out, const float *w, const float *b,
                         int N, int HW, int C, int groups);
void  tkc_groupnorm_nhwc_pooled(tkc_t *tk, float *x, float *out, const float *w, const float *b,
                                int N, int HW, int C, int groups);
void  tkc_conv3x3(const float *in, int N, int T, int F, int Cin,
                  const float *w, const float *bias,
                  float *out, int Cout, int st, int sf,
                  int *T_out, int *F_out);
void  tkc_conv3x3_pooled(tkc_t *tk, const float *in, int N, int T, int F, int Cin,
                         const float *w, const float *bias,
                         float *out, int Cout, int st, int sf,
                         int *T_out, int *F_out);
void  tkc_upconv_k8s8(const float *in, int n_rows, int Cin, const float *w, const float *bias,
                      float *out, int Cout, int T_out);
void  tkc_upconv_k8s8_n(tkc_t *tk, const float *in, int n_sym, int n_rows, int Cin,
                        const float *w, const float *bias,
                        float *out, int Cout, int T_out);
/* internal: run a synchronous parallel-for on tk's pool (serial without a pool) */
void  tkc_parallel_for(tkc_t *tk, int total, void (*fn)(int, void *), void *user);

/* notes */
typedef struct tkc_note {
    double  start, end;
    int16_t pitch;      /* >0 midi key, -64 sustain cc, -67 soft cc */
    int16_t velocity;
    int8_t  has_onset, has_offset;
} tkc_note;

/* model stages (model.c) */
int  tkc_frontend(tkc_t *tk, const float *pcm, int64_t n_samples, int sr, int ch,
                  float *mel_out /*[T*229*6]*/, int *T_out);
int  tkc_backbone(tkc_t *tk, const float *mel /*[T][229][6]*/, int T,
                  float *ctx /*[90*T*256]*/);
int  tkc_scorer(tkc_t *tk, const float *ctx, int T,
                float **q, float **k, float **diag);
int  tkc_semicrf_decode(tkc_t *tk, const float *q, const float *k, const float *diag,
                        int T, const int *forced_start /*[90] or NULL*/,
                        int *out_intervals /*[90][2*max_iv]*/, int *out_niv /*[90]*/,
                        int max_intervals);
/* returns number of intervals (>=0) or a negative TKC_ERR_* on bad input/weights */
int  tkc_attributes(tkc_t *tk, const float *ctx, int T,
                    const int *iv, const int *niv, int max_iv,
                    int *velocity, float *of_value, int8_t *of_presence);
int  tkc_transcribe_segment(tkc_t *tk, const float *seg_pcm, int64_t seg_len,
                            const int *forced_start, int last_frame_idx,
                            tkc_note **notes_out, int *n_notes, int *last_p);
int  tkc_stitch_and_write(tkc_t *tk, const float *pcm, int64_t n, int sr, int ch,
                          const char *midi_path);

/* notes */
/* posemb (posemb.c) */
void tkc_posemb_input(tkc_t *tk, int n_freq, float *out);
void tkc_posemb_grid(tkc_t *tk, int T, int F, float *out);
void tkc_posemb_events(tkc_t *tk, int T, float *out);

/* semi-CRF helpers exposed for tests.
 * score is [T*T], row=begin, col=end. Returns TKC_OK, or TKC_ERR_MEM if the
 * decoded path needs more than max_iv intervals (output is left unchanged). */
int tkc_viterbi_backward_capped(const float *score, int T, int forced_start,
                               int *iv, int *n_iv, int max_iv);
void tkc_viterbi_backward(const float *score, int T, int forced_start, int *iv, int *n_iv);

/* midi writer */
int tkc_write_midi(const tkc_note *notes, int n, const char *path, int resolution);

/* attention block weights (shared with model.c) */
typedef struct {
    const float *wq, *wk, *wv, *wo, *bo, *scale;   /* MHA: q/k/v=x@W no bias; out Linear */
    const float *f0w, *f0b, *f2w, *f2b, *fscale;   /* FFN Linear(256->1024)->GELU->Linear */
} tkc_block_mod;

void tkc_basic_block(tkc_t *tk, float *h, int T, int F,
                     const tkc_block_mod *mF, const tkc_block_mod *mT,
                     float *scratch);

/* wav: decoded to interleaved float32; n counts sample frames, not channel values. */
int tkc_wav_read_interleaved(const char *path, float **pcm, int64_t *n, int *sr, int *ch);
/* Compatibility API: channels are averaged; *ch is always set to 1. */
int tkc_wav_read(const char *path, float **pcm, int64_t *n, int *sr, int *ch);
/* Resample each interleaved channel to 44100; always returns an owned buffer. */
int tkc_resample_interleaved(const float *in, int64_t n, int sr, int ch,
                            float **out, int64_t *n_out);
/* resample to 44100 mono (windowed-sinc; see SPEC [A1]); always returns an owned buffer. */
int tkc_resample_mono(const float *in, int64_t n, int sr, int ch,
                      float **out, int64_t *n_out);

/* cpu dispatch */
typedef struct tkc_cpuinfo { int avx2, fma, f16c, avx512f, neon, has_threads; } tkc_cpuinfo;
void tkc_cpu_detect(tkc_cpuinfo *ci);

/* thread pool (threadpool.c). tkc_pool_for is synchronous and not reentrant:
 * all `total` tasks complete (and all workers are idle) before it returns. */
void *tkc_pool_create(int nthreads);
void  tkc_pool_for(void *pool, int total, void (*fn)(int, void *), void *user);
void  tkc_pool_destroy(void *pool);

#ifdef TKC_CUDA
int   tkc_cuda_init(tkc_t *tk);
void  tkc_cuda_free(tkc_t *tk);
int   tkc_cuda_info(char *name, size_t capacity);
int   tkc_cuda_transformer(tkc_t *tk, float *h, int T, int F);
int   tkc_cuda_scorer(tkc_t *tk, const float *ctx, int T,
                       float **q, float **k, float **diag);
#endif

/* internal shared (fft.c / mel.c / stitch.c) */
int   tkc_fft_init_tables(tkc_t *tk);
void  tkc_resolve_overlapping(tkc_note *notes, int *n);

#ifdef __cplusplus
}
#endif
#endif /* TKC_H */
