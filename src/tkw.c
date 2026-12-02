/* tkw.c - .tkw weights container (mmap-able) + context lifecycle + tensor lookup.
 *
 * Layout (version 2):
 *   [header 16B][tensor table n*120B][padding to 64B][blob, each tensor 64B-aligned]
 *   header: magic "TKW1" | version=2 | n_tensors | reserved
 *   entry : name[64] | dtype u32 | ndim u32 | dims[8] u32 | offset u64 | nbytes u64
 *
 * Version 1 used a 96-byte entry by mistake (it omitted the two u64 fields in
 * sizeof arithmetic), so v1 files are rejected with a clear error.  Generated
 * files must be produced by tools/convert_weights.py or gen_random_weights.py.
 */
#define _POSIX_C_SOURCE 200809L
#include "tkc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#if defined(_WIN32)
#include <malloc.h>
#endif

/* The bump allocator only rounds allocation sizes, so the arena base itself
 * must be TKC_ALIGN aligned for tkc_arena_alloc to honor its contract. */
static uint8_t *alloc_arena(size_t sz) {
#if defined(_WIN32)
    return (uint8_t*)_aligned_malloc(sz, TKC_ALIGN);
#else
    void *p = NULL;
    if (posix_memalign(&p, TKC_ALIGN, sz) != 0) return NULL;
    return (uint8_t*)p;
#endif
}
static void free_arena(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#define TKW_VERSION 2u
#define TKW_ENTRY_SIZE 120u

const char *tkc_strerror(int err) {
    switch (err) {
        case TKC_OK: return "ok";
        case TKC_ERR_ARG: return "invalid argument";
        case TKC_ERR_MEM: return "out of memory";
        case TKC_ERR_FILE: return "file error";
        case TKC_ERR_FORMAT: return "format error";
        case TKC_ERR_WEIGHTS: return "weights missing or shape mismatch";
        case TKC_ERR_THREAD: return "thread error";
        case TKC_ERR_STATE: return "bad state (weights not loaded?)";
    }
    return "unknown";
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}

/* ---------------- expected tensor table ----------------
 * Every tensor present in the official 2.0.1 checkpoint.  Names use the
 * Sequential indices from the real state_dict (MLP/FFN second Linear is at
 * index 3, not 2).  Shapes are verified exactly before anything is installed.
 */
static int expect_tensor(const tkc_tensor *ts, uint32_t n, const char *name,
                         uint32_t nd, const uint32_t *dims) {
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(ts[i].name, name) != 0) continue;
        if (ts[i].dtype != 0 || ts[i].ndim != nd) {
            fprintf(stderr, "tkw: tensor '%s' has dtype/ndim mismatch\n", name);
            return TKC_ERR_WEIGHTS;
        }
        for (uint32_t d = 0; d < nd; d++) {
            if (ts[i].dims[d] != dims[d]) {
                fprintf(stderr, "tkw: tensor '%s' shape mismatch at dim %u\n", name, d);
                return TKC_ERR_WEIGHTS;
            }
        }
        return TKC_OK;
    }
    fprintf(stderr, "tkw: missing tensor '%s'\n", name);
    return TKC_ERR_WEIGHTS;
}

#define EXPECT(name_lit, ...) do { \
    const uint32_t _d[] = { __VA_ARGS__ }; \
    int _rc = expect_tensor(ts, n, name_lit, (uint32_t)(sizeof(_d)/sizeof(_d[0])), _d); \
    if (_rc != TKC_OK) return _rc; \
} while (0)

static int validate_expected(const tkc_tensor *ts, uint32_t n) {
    char name[96];
    EXPECT("framewiseFeatureExtractor.freq2mels", 2049u, 229u);
    EXPECT("framewiseFeatureExtractor.spectrogramExtractor.win", 4096u);
    EXPECT("framewiseFeatureExtractor.spectrogramExtractor.winGen.sigma", 5u);
    EXPECT("framewiseFeatureExtractor.spectrogramExtractor.winGen.center", 5u);

    EXPECT("scorer.map.0.weight", 513u, 256u);
    EXPECT("scorer.map.0.bias", 513u);

    EXPECT("velocityPredictor.0.weight", 512u, 768u);
    EXPECT("velocityPredictor.0.bias", 512u);
    EXPECT("velocityPredictor.3.weight", 128u, 512u);
    EXPECT("velocityPredictor.3.bias", 128u);

    EXPECT("refinedOFPredictor.0.weight", 512u, 768u);
    EXPECT("refinedOFPredictor.0.bias", 512u);
    EXPECT("refinedOFPredictor.3.weight", 4u, 512u);
    EXPECT("refinedOFPredictor.3.bias", 4u);

    EXPECT("backbone.posEmbedBuilder.proj.weight", 64u, 1u);
    EXPECT("backbone.posEmbedBuilder.proj.bias", 64u);
    EXPECT("backbone.posEmbedBuilder.mlp.0.weight", 256u, 64u);
    EXPECT("backbone.posEmbedBuilder.mlp.0.bias", 256u);
    EXPECT("backbone.posEmbedBuilder.mlp.3.weight", 64u, 256u);
    EXPECT("backbone.posEmbedBuilder.mlp.3.bias", 64u);

    for (int b = 0; b < 2; b++) {
        const char *base = b ? "backbone.posEmbedBuilderAttnTE"
                             : "backbone.posEmbedBuilderAttnTF";
        snprintf(name, sizeof name, "%s.proj.weight", base);
        EXPECT(name, 256u, 2u);
        snprintf(name, sizeof name, "%s.proj.bias", base);
        EXPECT(name, 256u);
        snprintf(name, sizeof name, "%s.mlp.0.weight", base);
        EXPECT(name, 1024u, 256u);
        snprintf(name, sizeof name, "%s.mlp.0.bias", base);
        EXPECT(name, 1024u);
        snprintf(name, sizeof name, "%s.mlp.3.weight", base);
        EXPECT(name, 256u, 1024u);
        snprintf(name, sizeof name, "%s.mlp.3.bias", base);
        EXPECT(name, 256u);
    }

    EXPECT("backbone.inputConv.weight", 64u, 6u, 3u, 3u);
    EXPECT("backbone.inputConv.bias", 64u);

    static const int conv_idx[4] = { 1, 5, 9, 13 };
    static const int gn_idx[4]   = { 2, 6, 10, 14 };
    static const uint32_t cin[4]  = { 64u, 128u, 256u, 256u };
    static const uint32_t cout[4] = { 128u, 256u, 256u, 256u };
    for (int s = 0; s < 4; s++) {
        snprintf(name, sizeof name, "backbone.downConv.%d.weight", conv_idx[s]);
        EXPECT(name, cout[s], cin[s], 3u, 3u);
        snprintf(name, sizeof name, "backbone.downConv.%d.bias", conv_idx[s]);
        EXPECT(name, cout[s]);
        snprintf(name, sizeof name, "backbone.downConv.%d.weight", gn_idx[s]);
        EXPECT(name, cout[s]);
        snprintf(name, sizeof name, "backbone.downConv.%d.bias", gn_idx[s]);
        EXPECT(name, cout[s]);
    }

    EXPECT("backbone.upConv1dSkip.weight", 256u, 256u, 8u);
    EXPECT("backbone.upConv1dSkip.bias", 256u);

    for (int l = 0; l < TKC_NLAYER; l++) {
        for (int a = 0; a < 2; a++) {
            const char *ax = a ? "T" : "F";
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.mhaBlock%s.scale", l, ax);
            EXPECT(name, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.mhaBlock%s.module.q_proj_weight", l, ax);
            EXPECT(name, 256u, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.mhaBlock%s.module.k_proj_weight", l, ax);
            EXPECT(name, 256u, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.mhaBlock%s.module.v_proj_weight", l, ax);
            EXPECT(name, 256u, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.mhaBlock%s.module.out_proj.weight", l, ax);
            EXPECT(name, 256u, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.mhaBlock%s.module.out_proj.bias", l, ax);
            EXPECT(name, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.fnnBlock%s.scale", l, ax);
            EXPECT(name, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.fnnBlock%s.module.0.weight", l, ax);
            EXPECT(name, 1024u, 256u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.fnnBlock%s.module.0.bias", l, ax);
            EXPECT(name, 1024u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.fnnBlock%s.module.3.weight", l, ax);
            EXPECT(name, 256u, 1024u);
            snprintf(name, sizeof name, "backbone.encoderLayers.%d.fnnBlock%s.module.3.bias", l, ax);
            EXPECT(name, 256u);
        }
    }
    return TKC_OK;
}
#undef EXPECT

/* ---------------- container parsing ---------------- */
static int parse_and_validate(const uint8_t *base, size_t size,
                              tkc_tensor **out_ts, uint32_t *out_n) {
    if (size < 16) return TKC_ERR_FORMAT;
    if (memcmp(base, "TKW1", 4) != 0) return TKC_ERR_FORMAT;
    uint32_t version = rd_u32(base + 4);
    uint32_t n = rd_u32(base + 8);
    if (version != TKW_VERSION) {
        fprintf(stderr, "tkw: unsupported container version %u (expected %u; "
                        "regenerate with tools/convert_weights.py)\n", version, TKW_VERSION);
        return TKC_ERR_FORMAT;
    }
    if (n == 0 || n > (1u << 20)) return TKC_ERR_FORMAT;
    uint64_t table_end = 16ull + (uint64_t)n * TKW_ENTRY_SIZE;
    if (table_end > size) return TKC_ERR_FORMAT;
    uint64_t blob_off = (table_end + 63ull) & ~63ull;
    if (blob_off > size) return TKC_ERR_FORMAT;

    tkc_tensor *ts = (tkc_tensor*)calloc(n, sizeof(tkc_tensor));
    if (!ts) return TKC_ERR_MEM;
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *e = base + 16 + (size_t)i * TKW_ENTRY_SIZE;
        memcpy(ts[i].name, e, 64);
        if (memchr(ts[i].name, '\0', 64) == NULL) { free(ts); return TKC_ERR_FORMAT; }
        ts[i].name[63] = '\0';
        ts[i].dtype = rd_u32(e + 64);
        ts[i].ndim = rd_u32(e + 68);
        for (int d = 0; d < 8; d++) ts[i].dims[d] = rd_u32(e + 72 + 4*d);
        ts[i].offset = rd_u64(e + 104);
        ts[i].nbytes = rd_u64(e + 112);
    }

    for (uint32_t i = 0; i < n; i++) {
        tkc_tensor *t = &ts[i];
        if (t->name[0] == '\0' || t->dtype != 0 || t->ndim < 1 || t->ndim > 8) {
            free(ts); return TKC_ERR_FORMAT;
        }
        uint64_t count = 1;
        for (uint32_t d = 0; d < t->ndim; d++) {
            if (t->dims[d] == 0) { free(ts); return TKC_ERR_FORMAT; }
            if (count > UINT64_MAX / t->dims[d]) { free(ts); return TKC_ERR_FORMAT; }
            count *= t->dims[d];
        }
        if (count > UINT64_MAX / 4ull || t->nbytes != count * 4ull) {
            free(ts); return TKC_ERR_FORMAT;
        }
        if ((t->offset & 63ull) != 0 || t->offset < blob_off ||
            t->offset > size || t->nbytes > (uint64_t)size - t->offset) {
            free(ts); return TKC_ERR_FORMAT;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (strcmp(ts[j].name, t->name) == 0) { free(ts); return TKC_ERR_FORMAT; }
            uint64_t a0 = ts[j].offset, a1 = a0 + ts[j].nbytes;
            uint64_t b0 = t->offset, b1 = b0 + t->nbytes;
            if (a0 < b1 && b0 < a1) { free(ts); return TKC_ERR_FORMAT; }
        }
    }

    int rc = validate_expected(ts, n);
    if (rc != TKC_OK) { free(ts); return rc; }
    *out_ts = ts;
    *out_n = n;
    return TKC_OK;
}

static void unload_weights(tkc_t *tk) {
    if (!tk) return;
#ifdef TKC_CUDA
    tkc_cuda_free(tk);
#endif
    if (tk->wmap) {
#ifdef _WIN32
        free(tk->wmap);
#else
        munmap(tk->wmap, tk->wmap_size);
#endif
    }
    tk->wmap = NULL;
    tk->wmap_size = 0;
    free(tk->tensors);
    tk->tensors = NULL;
    tk->n_tensors = 0;
}

/* ---------------- lifecycle ---------------- */
int tkc_create(tkc_t **out, const tkc_config *cfg) {
    if (!out) return TKC_ERR_ARG;
    *out = NULL;
    /* Packed immutable-weight panels are thread-local; a fresh context marks
     * the beginning of a new weight lifetime and prevents allocator address
     * reuse from colliding with an old cache key. */
    tkc_gemm_cache_clear();
    tkc_t *tk = (tkc_t*)calloc(1, sizeof(tkc_t));
    if (!tk) return TKC_ERR_MEM;

    tk->cfg = cfg ? *cfg : (tkc_config){ TKC_PROFILE_EXACT, 1, 0, 16.0, 8.0 };
    if (tk->cfg.threads < 1) tk->cfg.threads = 1;
    if (tk->cfg.threads > 64) tk->cfg.threads = 64;
    if (!isfinite(tk->cfg.segment_s) || tk->cfg.segment_s < 1.0)
        tk->cfg.segment_s = 16.0;
    if (tk->cfg.segment_s > 60.0) tk->cfg.segment_s = 60.0;
    if (!isfinite(tk->cfg.segment_hop_s) || tk->cfg.segment_hop_s <= 0.0)
        tk->cfg.segment_hop_s = 8.0;
    if (tk->cfg.segment_hop_s >= tk->cfg.segment_s)
        tk->cfg.segment_hop_s = tk->cfg.segment_s * 0.5;
    if (tk->cfg.segment_hop_s < 0.1) tk->cfg.segment_hop_s = 0.1;
    if (tk->cfg.profile != TKC_PROFILE_EXACT) tk->cfg.profile = TKC_PROFILE_EXACT;

    const size_t ARENA = (size_t)384 << 20;   /* exact-profile peak ~300 MB; see SPEC */
    tk->arena = alloc_arena(ARENA);
    if (!tk->arena) { free(tk); return TKC_ERR_MEM; }
    tk->arena_size = ARENA;

    int rc = tkc_fft_init_tables(tk);
    if (rc == TKC_OK) rc = tkc_build_windows(tk);
    if (rc == TKC_OK) rc = tkc_build_mel_fbanks(tk);
    if (rc != TKC_OK) {
        tkc_free(tk);
        return rc;
    }

    if (tk->cfg.threads > 1) {
        tk->pool = tkc_pool_create(tk->cfg.threads);
        if (!tk->pool) {
            tk->cfg.threads = 1;   /* degrade to serial, never fail creation */
            if (tk->cfg.verbose)
                fprintf(stderr, "tkc: thread pool unavailable, using 1 thread\n");
        }
    }

    *out = tk;
    return TKC_OK;
}

int tkc_free(tkc_t *tk) {
    if (!tk) return TKC_OK;
    tkc_pool_destroy(tk->pool);
    tkc_gemm_cache_clear();
    unload_weights(tk);
    free(tk->fft_rev);
    free(tk->fft_twiddle);
    free(tk->hann);
    for (int i = 0; i < 5; i++) free(tk->gauss[i]);
    free(tk->freq2mels);
    free_arena(tk->arena);
    free(tk);
    return TKC_OK;
}

const float *tkc_w(tkc_t *tk, const char *name, const uint32_t *expect_dim,
                   int n_expect, uint64_t *n_out) {
    if (!tk || !name) return NULL;
    for (int32_t i = 0; i < tk->n_tensors; i++) {
        if (strcmp(tk->tensors[i].name, name) != 0) continue;
        if (expect_dim && n_expect > 0) {
            if ((int)tk->tensors[i].ndim < n_expect) return NULL;
            for (int d = 0; d < n_expect; d++)
                if (tk->tensors[i].dims[d] != expect_dim[d]) return NULL;
        }
        if (n_out) *n_out = tk->tensors[i].nbytes / 4;
        return (const float*)tk->tensors[i].data;
    }
    return NULL;
}

int tkc_load_weights(tkc_t *tk, const char *path) {
    if (!tk || !path) return TKC_ERR_ARG;

    uint8_t *base = NULL;
    size_t size = 0;
#ifdef _WIN32
    FILE *f = fopen(path, "rb");
    if (!f) return TKC_ERR_FILE;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return TKC_ERR_FILE; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return TKC_ERR_FORMAT; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return TKC_ERR_FILE; }
    base = (uint8_t*)malloc((size_t)sz);
    if (!base) { fclose(f); return TKC_ERR_MEM; }
    if (fread(base, 1, (size_t)sz, f) != (size_t)sz) {
        free(base); fclose(f); return TKC_ERR_FILE;
    }
    fclose(f);
    size = (size_t)sz;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return TKC_ERR_FILE;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return TKC_ERR_FORMAT; }
    if ((uint64_t)st.st_size > SIZE_MAX) { close(fd); return TKC_ERR_MEM; }
    size = (size_t)st.st_size;
    void *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return TKC_ERR_FILE;
    base = (uint8_t*)map;
#endif

    tkc_tensor *ts = NULL;
    uint32_t n = 0;
    int rc = parse_and_validate(base, size, &ts, &n);
    if (rc != TKC_OK) {
#ifdef _WIN32
        free(base);
#else
        munmap(base, size);
#endif
        return rc;
    }

    /* install the new mapping, then rebuild derived tables */
    unload_weights(tk);
    tk->wmap = base;
    tk->wmap_size = size;
    tk->tensors = ts;
    tk->n_tensors = (int32_t)n;
    for (uint32_t i = 0; i < n; i++)
        ts[i].data = (const uint8_t*)base + ts[i].offset;

    rc = tkc_build_windows(tk);
    if (rc == TKC_OK) rc = tkc_build_mel_fbanks(tk);
    if (rc != TKC_OK) {
        unload_weights(tk);   /* context stays usable for a later retry */
        return rc;
    }
    return TKC_OK;
}
