/* main.c - CLI: tkc in.wav out.mid [--weights f.tkw] [--threads N] [--device cpu|cuda] */
#define _POSIX_C_SOURCE 200809L
#include "tkc.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void usage(FILE *f) {
    fprintf(f, "usage: tkc in.wav out.mid [--weights f.tkw] [--threads N] "
               "[--device cpu|cuda] [--profile 0|1|2] [--info] [--cuda-info]\n"
               "       tkc --worker [--weights f.tkw] [--threads N] [--device cpu|cuda]\n");
}

static int worker_set_threads(tkc_t *tk, int threads) {
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (threads == tk->cfg.threads) return TKC_OK;

    tkc_pool_destroy(tk->pool);
    tk->pool = NULL;
    tk->cfg.threads = threads;
    if (threads > 1) {
        tk->pool = tkc_pool_create(threads);
        if (!tk->pool) tk->cfg.threads = 1;
    }
    return TKC_OK;
}

/* Keep one model/context alive for the playground. Requests are tab-separated
 * device, thread count, input WAV path and output MIDI path. */
static int worker_loop(tkc_t *tk, const char *initial_device) {
    void *cuda_state = NULL;
#ifdef TKC_CUDA
    if (!strcmp(initial_device, "cuda")) {
        int rc = tkc_cuda_init(tk);
        if (rc != TKC_OK) return rc;
        cuda_state = tk->cuda;
    }
#else
    (void)initial_device;
#endif

    puts("READY");
    fflush(stdout);
    char *line = NULL;
    size_t capacity = 0;
    while (getline(&line, &capacity, stdin) >= 0) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char *device = line;
        char *threads_text = strchr(device, '\t');
        char *input = threads_text ? strchr(threads_text + 1, '\t') : NULL;
        char *output = input ? strchr(input + 1, '\t') : NULL;
        if (!threads_text || !input || !output) {
            puts("ERR -1"); fflush(stdout); continue;
        }
        *threads_text++ = '\0';
        *input++ = '\0';
        *output++ = '\0';
        char *end = NULL;
        long threads = strtol(threads_text, &end, 10);
        if ((strcmp(device, "cpu") && strcmp(device, "cuda")) ||
            !*threads_text || !end || *end || threads < 1 || threads > 64 ||
            !*input || !*output) {
            puts("ERR -1"); fflush(stdout); continue;
        }
        worker_set_threads(tk, (int)threads);

        int rc = TKC_OK;
        if (!strcmp(device, "cuda")) {
#ifdef TKC_CUDA
            if (!cuda_state) {
                tk->cuda = NULL;
                rc = tkc_cuda_init(tk);
                if (rc == TKC_OK) cuda_state = tk->cuda;
            } else {
                tk->cuda = cuda_state;
            }
#else
            rc = TKC_ERR_STATE;
#endif
        } else {
            tk->cuda = NULL;
        }

        float *pcm = NULL;
        int64_t n = 0;
        int sr = 0, ch = 0;
        if (rc == TKC_OK) rc = tkc_wav_read_interleaved(input, &pcm, &n, &sr, &ch);
        double elapsed = 0.0;
        if (rc == TKC_OK) {
            double t0 = now_s();
            rc = tkc_transcribe_pcm(tk, pcm, n, sr, ch, output);
            elapsed = now_s() - t0;
            if (rc == TKC_OK) {
                double duration = sr > 0 ? (double)n / sr : 0.0;
                fprintf(stderr, "audio %.2fs  process %.2fs  RTF %.3f  arena peak %.1f MB\n",
                        duration, elapsed, duration > 0.0 ? elapsed / duration : 0.0,
                        tk->arena_peak / 1048576.0);
            }
        }
        free(pcm);
        tk->cuda = cuda_state;
        if (rc == TKC_OK) {
            double duration = sr > 0 ? (double)n / sr : 0.0;
            printf("OK\taudio %.2fs · model %.2fs · RTF %.3f\n", duration, elapsed,
                   duration > 0.0 ? elapsed / duration : 0.0);
        }
        else printf("ERR %d\n", rc);
        fflush(stdout);
    }
    free(line);
    tk->cuda = cuda_state;
    return TKC_OK;
}

int main(int argc, char **argv) {
    const char *in = NULL, *out = NULL, *weights = "transkun-v2.tkw";
    const char *device = "cpu";
    tkc_config cfg = { TKC_PROFILE_EXACT, 1, 0, 16.0, 8.0 };
    int info = 0, cuda_info = 0, worker = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) {
            weights = argv[++i];
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            cfg.threads = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            device = argv[++i];
        } else if (!strcmp(argv[i], "--profile") && i + 1 < argc) {
            cfg.profile = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--info")) {
            info = 1;
        } else if (!strcmp(argv[i], "--cuda-info")) {
            cuda_info = 1;
        } else if (!strcmp(argv[i], "--worker")) {
            worker = 1;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage(stdout);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(stderr);
            return 1;
        } else if (!in) {
            in = argv[i];
        } else if (!out) {
            out = argv[i];
        } else {
            fprintf(stderr, "unexpected argument: %s\n", argv[i]);
            usage(stderr);
            return 1;
        }
    }

    if (strcmp(device, "cpu") && strcmp(device, "cuda")) {
        fprintf(stderr, "unsupported device: %s\n", device);
        return 1;
    }
    if (cuda_info) {
#ifdef TKC_CUDA
        char name[256];
        int rc = tkc_cuda_info(name, sizeof name);
        if (rc != TKC_OK) return 1;
        printf("%s\n", name);
        return 0;
#else
        fprintf(stderr, "CUDA support requires make CUDA=1\n");
        return 1;
#endif
    }
#ifndef TKC_CUDA
    if (!strcmp(device, "cuda")) {
        fprintf(stderr, "CUDA support requires make CUDA=1\n");
        return 1;
    }
#endif

    tkc_cpuinfo ci;
    tkc_cpu_detect(&ci);
    if (info) {
        printf("cpu: avx2=%d fma=%d f16c=%d avx512=%d neon=%d threads=%d\n",
               ci.avx2, ci.fma, ci.f16c, ci.avx512f, ci.neon, ci.has_threads);
        printf("profile=%d threads=%d segment=%.3gs hop=%.3gs\n",
               cfg.profile, cfg.threads, cfg.segment_s, cfg.segment_hop_s);
        return 0;
    }
    if (worker) {
        tkc_t *tk = NULL;
        int rc = tkc_create(&tk, &cfg);
        if (rc != TKC_OK) {
            fprintf(stderr, "create: %s\n", tkc_strerror(rc));
            return 1;
        }
        rc = tkc_load_weights(tk, weights);
        if (rc != TKC_OK) {
            fprintf(stderr, "weights: %s (%s)\n", tkc_strerror(rc), weights);
            tkc_free(tk);
            return 1;
        }
        rc = worker_loop(tk, device);
        if (rc != TKC_OK) fprintf(stderr, "worker: %s\n", tkc_strerror(rc));
        tkc_free(tk);
        return rc == TKC_OK ? 0 : 1;
    }
    if (!in || !out) {
        usage(stderr);
        return 1;
    }

    tkc_t *tk = NULL;
    int rc = tkc_create(&tk, &cfg);
    if (rc != TKC_OK) {
        fprintf(stderr, "create: %s\n", tkc_strerror(rc));
        return 1;
    }
    rc = tkc_load_weights(tk, weights);
    if (rc != TKC_OK) {
        fprintf(stderr, "weights: %s (%s)\n", tkc_strerror(rc), weights);
        tkc_free(tk);
        return 1;
    }

#ifdef TKC_CUDA
    if (!strcmp(device, "cuda")) {
        rc = tkc_cuda_init(tk);
        if (rc != TKC_OK) {
            fprintf(stderr, "cuda: %s\n", tkc_strerror(rc));
            tkc_free(tk);
            return 1;
        }
    }
#endif

    float *pcm = NULL;
    int64_t n = 0;
    int sr = 0, ch = 0;
    rc = tkc_wav_read_interleaved(in, &pcm, &n, &sr, &ch);
    if (rc != TKC_OK) {
        fprintf(stderr, "wav: %s (%s)\n", tkc_strerror(rc), in);
        tkc_free(tk);
        return 1;
    }

    double t0 = now_s();
    rc = tkc_transcribe_pcm(tk, pcm, n, sr, ch, out);
    double t1 = now_s();
    if (rc != TKC_OK) {
        fprintf(stderr, "transcribe: %s\n", tkc_strerror(rc));
        free(pcm);
        tkc_free(tk);
        return 1;
    }
    double dur = (double)n / sr;
    if (dur > 0.0)
        fprintf(stderr, "audio %.2fs  process %.2fs  RTF %.3f  arena peak %.1f MB\n",
                dur, t1 - t0, (t1 - t0) / dur, tk->arena_peak / 1048576.0);
    else
        fprintf(stderr, "audio 0.00s  process %.2fs  arena peak %.1f MB\n",
                t1 - t0, tk->arena_peak / 1048576.0);

    free(pcm);
    tkc_free(tk);
    return 0;
}
