/* Native FP32 CUDA transformer + scorer. The front-end, convolutions, posemb,
 * upsampling, semi-CRF and attributes retain the verified CPU implementation.
 * GPU weights remain resident for the context lifetime. Each transformer call
 * uploads/downloads its input/output once for all six blocks. */
#include "tkc.h"
#include <cuda.h>
#include <cublas_v2.h>
#include <nvrtc.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include "cuda_kernels.h"

enum { RMS, TRANSPOSE, PACK, SOFTMAX, RESIDUAL, GELU, SPLIT, NKERNELS };
static const char *kernel_names[NKERNELS] = {
    "rmsnorm", "transpose", "pack_heads", "softmax", "residual", "gelu_bias", "split_scorer"
};
typedef struct {
    CUcontext context;
    CUdevice device;
    int retained;
    CUmodule module;
    CUfunction kernels[NKERNELS];
    cublasHandle_t blas;
    CUdeviceptr *weights;
    int nweights;
} cuda_state;

static int cu_error(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return 0;
    const char *message = NULL;
    cuGetErrorString(result, &message);
    fprintf(stderr, "cuda: %s: %s\n", what, message ? message : "unknown CUDA error");
    return 1;
}

static int blas_error(cublasStatus_t result, const char *what) {
    if (result == CUBLAS_STATUS_SUCCESS) return 0;
    fprintf(stderr, "cuda: %s: cuBLAS error %d\n", what, (int)result);
    return 1;
}

#define CU(call) do { if (cu_error((call), #call)) goto fail; } while (0)
#define BLAS(call) do { if (blas_error((call), #call)) goto fail; } while (0)
#define PTR(p) ((float *)(uintptr_t)(p))

static int compile_kernels(cuda_state *s) {
    nvrtcProgram program = NULL;
    nvrtcResult result = nvrtcCreateProgram(&program, tkc_cuda_source, "tkc.cu", 0, NULL, NULL);
    if (result != NVRTC_SUCCESS) {
        fprintf(stderr, "cuda: nvrtcCreateProgram: %s\n", nvrtcGetErrorString(result));
        return TKC_ERR_STATE;
    }
    int major = 0, minor = 0;
    if (cu_error(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, s->device), "compute capability") ||
        cu_error(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, s->device), "compute capability")) {
        nvrtcDestroyProgram(&program);
        return TKC_ERR_STATE;
    }
    char architecture[64];
    snprintf(architecture, sizeof architecture, "--gpu-architecture=compute_%d%d", major, minor);
    const char *options[] = { architecture, "--std=c++11", "--fmad=false" };
    result = nvrtcCompileProgram(program, 3, options);
    if (result != NVRTC_SUCCESS) {
        size_t size = 0;
        nvrtcGetProgramLogSize(program, &size);
        char *log = (char*)calloc(size + 1, 1);
        if (log) { nvrtcGetProgramLog(program, log); fprintf(stderr, "cuda: %s\n", log); free(log); }
        nvrtcDestroyProgram(&program);
        return TKC_ERR_STATE;
    }
    size_t size = 0;
    result = nvrtcGetPTXSize(program, &size);
    char *ptx = result == NVRTC_SUCCESS ? (char*)malloc(size) : NULL;
    if (!ptx) { nvrtcDestroyProgram(&program); return TKC_ERR_MEM; }
    result = nvrtcGetPTX(program, ptx);
    nvrtcDestroyProgram(&program);
    int failed = result != NVRTC_SUCCESS;
    if (!failed) failed = cu_error(cuModuleLoadData(&s->module, ptx), "cuModuleLoadData");
    free(ptx);
    if (failed) return TKC_ERR_STATE;
    for (int i = 0; i < NKERNELS; i++)
        if (cu_error(cuModuleGetFunction(&s->kernels[i], s->module, kernel_names[i]), kernel_names[i]))
            return TKC_ERR_STATE;
    return TKC_OK;
}

void tkc_cuda_free(tkc_t *tk) {
    if (!tk || !tk->cuda) return;
    cuda_state *s = (cuda_state*)tk->cuda;
    if (s->context && cuCtxPushCurrent(s->context) == CUDA_SUCCESS) {
        if (s->weights) for (int i = 0; i < s->nweights; i++)
            if (s->weights[i]) cuMemFree(s->weights[i]);
        if (s->blas) cublasDestroy(s->blas);
        if (s->module) cuModuleUnload(s->module);
        CUcontext previous;
        cuCtxPopCurrent(&previous);
    }
    if (s->retained) cuDevicePrimaryCtxRelease(s->device);
    free(s->weights);
    free(s);
    tk->cuda = NULL;
}

int tkc_cuda_init(tkc_t *tk) {
    if (!tk) return TKC_ERR_ARG;
    if (tk->cuda) return TKC_OK;
    cuda_state *s = (cuda_state*)calloc(1, sizeof(*s));
    if (!s) return TKC_ERR_MEM;
    tk->cuda = s;
    int pushed = 0;
    CU(cuInit(0));
    CU(cuDeviceGet(&s->device, 0));
    CU(cuDevicePrimaryCtxRetain(&s->context, s->device));
    s->retained = 1;
    CU(cuCtxPushCurrent(s->context));
    pushed = 1;
    BLAS(cublasCreate(&s->blas));
    /* Full FP32, deliberately no TF32/Tensor-Core reduced-precision path. */
    BLAS(cublasSetMathMode(s->blas, CUBLAS_PEDANTIC_MATH));
    if (compile_kernels(s) != TKC_OK) goto fail;
    s->nweights = tk->n_tensors;
    if (s->nweights) {
        s->weights = (CUdeviceptr*)calloc((size_t)s->nweights, sizeof(CUdeviceptr));
        if (!s->weights) goto fail;
        for (int i = 0; i < s->nweights; i++) {
            const tkc_tensor *w = &tk->tensors[i];
            CU(cuMemAlloc(&s->weights[i], (size_t)w->nbytes));
            CU(cuMemcpyHtoD(s->weights[i], w->data, (size_t)w->nbytes));
        }
    }
    { CUcontext previous; CU(cuCtxPopCurrent(&previous)); }
    return TKC_OK;
fail:
    if (pushed) { CUcontext previous; cuCtxPopCurrent(&previous); }
    tkc_cuda_free(tk);
    return TKC_ERR_STATE;
}

int tkc_cuda_info(char *name, size_t capacity) {
    if (!name || capacity < 2 || capacity > INT_MAX) return TKC_ERR_ARG;
    tkc_t probe = {0};
    int rc = tkc_cuda_init(&probe);
    if (rc != TKC_OK) return rc;
    cuda_state *s = (cuda_state*)probe.cuda;
    rc = cu_error(cuDeviceGetName(name, (int)capacity, s->device), "cuDeviceGetName")
        ? TKC_ERR_STATE : TKC_OK;
    name[capacity - 1] = '\0';
    tkc_cuda_free(&probe);
    return rc;
}

static CUdeviceptr weight(tkc_t *tk, const char *name) {
    cuda_state *s = (cuda_state*)tk->cuda;
    for (int i = 0; i < tk->n_tensors; i++)
        if (!strcmp(tk->tensors[i].name, name)) return s->weights[i];
    fprintf(stderr, "cuda: missing weight %s\n", name);
    return 0;
}

static int launch(cuda_state *s, int kernel, int blocks, void **args) {
    return cu_error(cuLaunchKernel(s->kernels[kernel], (unsigned)blocks, 1, 1,
                                   256, 1, 1, 0, NULL, args, NULL), kernel_names[kernel]);
}

/* Row-major C = A @ B[or B^T], mapped to column-major C^T = B^T @ A^T. */
static int gemm(cuda_state *s, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c,
                int m, int n, int k, int transpose_b) {
    const float alpha = 1.f, beta = 0.f;
    return blas_error(cublasSgemm(s->blas,
        transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
        n, m, k, &alpha, PTR(b), transpose_b ? k : n,
        PTR(a), k, &beta, PTR(c), n), "gemm");
}

static int batch_gemm(cuda_state *s, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c,
                      int m, int n, int k, int transpose_b, int batches, float alpha) {
    const float beta = 0.f;
    return blas_error(cublasSgemmStridedBatched(s->blas,
        transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
        n, m, k, &alpha, PTR(b), transpose_b ? k : n, (long long)k * n,
        PTR(a), k, (long long)m * k, &beta, PTR(c), n, (long long)m * n, batches),
        "batched attention");
}

/* A scoped allocation list cleans up even after a partial allocation/launch. */
typedef struct { CUdeviceptr items[24]; int count; } allocations;
static CUdeviceptr allocate(allocations *pool, size_t floats) {
    CUdeviceptr p = 0;
    if (pool->count >= 24 || floats > SIZE_MAX / sizeof(float) ||
        cu_error(cuMemAlloc(&p, floats * sizeof(float)), "workspace allocation")) return 0;
    pool->items[pool->count++] = p;
    return p;
}
static void release(allocations *pool) {
    while (pool->count) cuMemFree(pool->items[--pool->count]);
}

typedef struct {
    CUdeviceptr norm, q, k, v, pq, pk, pv, attention, av, out, ffn, scores;
} workspace;

static int axis(tkc_t *tk, CUdeviceptr h, CUdeviceptr memory, int groups, int tokens,
                int layer, char axis_name, const workspace *w) {
    cuda_state *s = (cuda_state*)tk->cuda;
    char name[128];
    CUdeviceptr weights[11];
    const char *parts[] = {
        "module.q_proj_weight", "module.k_proj_weight", "module.v_proj_weight",
        "module.out_proj.weight", "module.out_proj.bias", "scale",
        "module.0.weight", "module.0.bias", "module.3.weight", "module.3.bias", "scale"
    };
    for (int i = 0; i < 11; i++) {
        snprintf(name, sizeof name, "backbone.encoderLayers.%d.%sBlock%c.%s",
                 layer, i < 6 ? "mha" : "fnn", axis_name, parts[i]);
        weights[i] = weight(tk, name);
        if (!weights[i]) return 1;
    }
    int rows = groups * tokens, count = rows * 256, unpack = 0;
    void *norm_args[] = { (void*)&w->norm, &h, &rows };
    if (launch(s, RMS, rows, norm_args)) return 1;
    if (gemm(s, w->norm, weights[0], w->q, rows, 256, 256, 0) ||
        gemm(s, memory, weights[1], w->k, rows, 256, 256, 0) ||
        gemm(s, memory, weights[2], w->v, rows, 256, 256, 0)) return 1;
    void *q_args[] = { (void*)&w->pq, (void*)&w->q, &groups, &tokens, &unpack };
    void *k_args[] = { (void*)&w->pk, (void*)&w->k, &groups, &tokens, &unpack };
    void *v_args[] = { (void*)&w->pv, (void*)&w->v, &groups, &tokens, &unpack };
    if (launch(s, PACK, (count + 255) / 256, q_args) ||
        launch(s, PACK, (count + 255) / 256, k_args) ||
        launch(s, PACK, (count + 255) / 256, v_args)) return 1;
    if (batch_gemm(s, w->pq, w->pk, w->scores, tokens, tokens, 32, 1,
                   groups * 8, 0.1767766952966369f)) return 1;
    void *softmax_args[] = { (void*)&w->scores, &tokens };
    if (launch(s, SOFTMAX, groups * 8 * tokens, softmax_args)) return 1;
    if (batch_gemm(s, w->scores, w->pv, w->attention, tokens, 32, tokens, 0,
                   groups * 8, 1.f)) return 1;
    unpack = 1;
    void *unpack_args[] = { (void*)&w->av, (void*)&w->attention, &groups, &tokens, &unpack };
    if (launch(s, PACK, (count + 255) / 256, unpack_args)) return 1;
    if (gemm(s, w->av, weights[3], w->out, rows, 256, 256, 1)) return 1;
    void *residual_args[] = { &h, (void*)&w->out, &weights[4], &weights[5], &count };
    if (launch(s, RESIDUAL, (count + 255) / 256, residual_args)) return 1;
    if (launch(s, RMS, rows, norm_args)) return 1;
    if (gemm(s, w->norm, weights[6], w->ffn, rows, 1024, 256, 1)) return 1;
    int hidden_count = rows * 1024;
    void *gelu_args[] = { (void*)&w->ffn, &weights[7], &hidden_count };
    if (launch(s, GELU, (hidden_count + 255) / 256, gelu_args)) return 1;
    if (gemm(s, w->ffn, weights[8], w->out, rows, 256, 1024, 1)) return 1;
    void *ffn_args[] = { &h, (void*)&w->out, &weights[9], &weights[10], &count };
    return launch(s, RESIDUAL, (count + 255) / 256, ffn_args);
}

int tkc_cuda_transformer(tkc_t *tk, float *h, int T, int F) {
    if (!tk || !tk->cuda || !h || T <= 0 || F <= 0 ||
        (int64_t)T * F > INT_MAX / 1024) return TKC_ERR_ARG;
    cuda_state *s = (cuda_state*)tk->cuda;
    if (cu_error(cuCtxPushCurrent(s->context), "enter CUDA context")) return TKC_ERR_STATE;
    allocations pool = {0};
    size_t count = (size_t)T * F * 256;
    CUdeviceptr input = allocate(&pool, count);
    CUdeviceptr time_h = allocate(&pool, count);
    CUdeviceptr memory_t = allocate(&pool, count);
    workspace w = {0};
    CUdeviceptr *buffers[] = { &w.norm, &w.q, &w.k, &w.v, &w.pq, &w.pk,
                              &w.pv, &w.attention, &w.av, &w.out };
    int rc = TKC_ERR_MEM;
    if (!input || !time_h || !memory_t) goto fail;
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; i++) {
        *buffers[i] = allocate(&pool, count);
        if (!*buffers[i]) goto fail;
    }
    w.ffn = allocate(&pool, count * 4);
    w.scores = allocate(&pool, (size_t)T * F * (T > F ? T : F) * 8);
    if (!w.ffn || !w.scores) goto fail;
    rc = TKC_ERR_STATE;
    CU(cuMemcpyHtoD(input, h, count * sizeof(float)));
    for (int layer = 0; layer < TKC_NLAYER; layer++) {
        void *memory_args[] = { &memory_t, &input, &T, &F };
        if (launch(s, TRANSPOSE, (int)((count + 255) / 256), memory_args)) goto fail;
        if (axis(tk, input, input, T, F, layer, 'F', &w)) goto fail;
        void *time_args[] = { &time_h, &input, &T, &F };
        if (launch(s, TRANSPOSE, (int)((count + 255) / 256), time_args)) goto fail;
        if (axis(tk, time_h, memory_t, F, T, layer, 'T', &w)) goto fail;
        void *back_args[] = { &input, &time_h, &F, &T };
        if (launch(s, TRANSPOSE, (int)((count + 255) / 256), back_args)) goto fail;
    }
    CU(cuMemcpyDtoH(h, input, count * sizeof(float)));
    rc = TKC_OK;
fail:
    cuCtxSynchronize();
    release(&pool);
    { CUcontext previous; cuCtxPopCurrent(&previous); }
    return rc;
}

int tkc_cuda_scorer(tkc_t *tk, const float *ctx, int T, float **q, float **k, float **diag) {
    if (!tk || !tk->cuda || !ctx || !q || !k || !diag || T <= 0 ||
        (int64_t)TKC_NSYM * T > INT_MAX / 513) return TKC_ERR_ARG;
    cuda_state *s = (cuda_state*)tk->cuda;
    size_t mark; tkc_arena_mark(tk, &mark);
    int rows = TKC_NSYM * T;
    size_t count = (size_t)rows * 256;
    float *Q = (float*)tkc_arena_alloc(tk, count * sizeof(float));
    float *K = (float*)tkc_arena_alloc(tk, count * sizeof(float));
    float *DG = (float*)tkc_arena_alloc(tk, (size_t)rows * sizeof(float));
    if (!Q || !K || !DG) { tkc_arena_restore(tk, mark); return TKC_ERR_MEM; }
    if (cu_error(cuCtxPushCurrent(s->context), "enter CUDA context")) {
        tkc_arena_restore(tk, mark); return TKC_ERR_STATE;
    }
    allocations pool = {0};
    CUdeviceptr input = allocate(&pool, count);
    CUdeviceptr projected = allocate(&pool, (size_t)rows * 513);
    CUdeviceptr dq = allocate(&pool, count), dk = allocate(&pool, count);
    CUdeviceptr dd = allocate(&pool, (size_t)rows);
    int rc = TKC_ERR_MEM;
    if (!input || !projected || !dq || !dk || !dd) goto fail;
    rc = TKC_ERR_WEIGHTS;
    CUdeviceptr W = weight(tk, "scorer.map.0.weight"), B = weight(tk, "scorer.map.0.bias");
    if (!W || !B) goto fail;
    rc = TKC_ERR_STATE;
    CU(cuMemcpyHtoD(input, ctx, count * sizeof(float)));
    if (gemm(s, input, W, projected, rows, 513, 256, 1)) goto fail;
    void *args[] = { &dq, &dk, &dd, &projected, &B, &rows };
    if (launch(s, SPLIT, (int)((count + 255) / 256), args)) goto fail;
    CU(cuMemcpyDtoH(Q, dq, count * sizeof(float)));
    CU(cuMemcpyDtoH(K, dk, count * sizeof(float)));
    CU(cuMemcpyDtoH(DG, dd, (size_t)rows * sizeof(float)));
    *q = Q; *k = K; *diag = DG;
    rc = TKC_OK;
fail:
    cuCtxSynchronize();
    release(&pool);
    { CUcontext previous; cuCtxPopCurrent(&previous); }
    if (rc != TKC_OK) tkc_arena_restore(tk, mark);
    return rc;
}
