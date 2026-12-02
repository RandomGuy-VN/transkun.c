/* Explicit GPU regression suite; run with make test-cuda WEIGHTS=model.tkw. */
#include "tkc.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float *w(tkc_t *tk, int layer, char axis, const char *block, const char *part) {
    char name[128];
    snprintf(name, sizeof name, "backbone.encoderLayers.%d.%sBlock%c.%s", layer, block, axis, part);
    const float *p = tkc_w(tk, name, NULL, 0, NULL);
    assert(p);
    return p;
}

static tkc_block_mod block(tkc_t *tk, int layer, char axis) {
    tkc_block_mod m = {
        w(tk, layer, axis, "mha", "module.q_proj_weight"),
        w(tk, layer, axis, "mha", "module.k_proj_weight"),
        w(tk, layer, axis, "mha", "module.v_proj_weight"),
        w(tk, layer, axis, "mha", "module.out_proj.weight"),
        w(tk, layer, axis, "mha", "module.out_proj.bias"),
        w(tk, layer, axis, "mha", "scale"),
        w(tk, layer, axis, "fnn", "module.0.weight"),
        w(tk, layer, axis, "fnn", "module.0.bias"),
        w(tk, layer, axis, "fnn", "module.3.weight"),
        w(tk, layer, axis, "fnn", "module.3.bias"),
        w(tk, layer, axis, "fnn", "scale")
    };
    return m;
}

static void compare(const char *label, const float *a, const float *b, size_t n) {
    double error = 0, energy = 0;
    float maximum = 0;
    for (size_t i = 0; i < n; i++) {
        assert(isfinite(a[i]) && isfinite(b[i]));
        double delta = (double)a[i] - b[i];
        error += delta * delta;
        energy += (double)a[i] * a[i];
        if (fabs(delta) > maximum) maximum = (float)fabs(delta);
    }
    double relative = sqrt(error / (energy + 1e-20));
    printf("[cuda] %s: relative=%g max_abs=%g\n", label, relative, maximum);
    assert(relative < 2e-4);
}

static void transformer(tkc_t *tk, int T, int F) {
    size_t count = (size_t)T * F * 256;
    float *cpu = (float*)malloc(count * sizeof(float));
    float *gpu = (float*)malloc(count * sizeof(float));
    size_t G = (size_t)(T > F ? T : F);
    size_t per = 6 * G * 256 + G * G + G * 1024;
    float *scratch = (float*)calloc(per + 2 * count, sizeof(float));
    assert(cpu && gpu && scratch);
    for (size_t i = 0; i < count; i++) cpu[i] = .2f * sinf((float)i * .013f);
    memcpy(gpu, cpu, count * sizeof(float));
    for (int layer = 0; layer < TKC_NLAYER; layer++) {
        tkc_block_mod f = block(tk, layer, 'F'), t = block(tk, layer, 'T');
        tkc_basic_block(tk, cpu, T, F, &f, &t, scratch);
    }
    assert(tkc_cuda_transformer(tk, gpu, T, F) == TKC_OK);
    compare("six-block transformer", cpu, gpu, count);
    free(cpu); free(gpu); free(scratch);
}

static void scorer(tkc_t *tk) {
    enum { T = 5, ROWS = TKC_NSYM * T };
    size_t count = (size_t)ROWS * 256;
    float *input = (float*)malloc(count * sizeof(float));
    assert(input);
    for (size_t i = 0; i < count; i++) input[i] = .15f * cosf((float)i * .017f);
    float *cq, *ck, *cd, *gq, *gk, *gd;
    void *gpu = tk->cuda;
    tk->cuda = NULL;
    assert(tkc_scorer(tk, input, T, &cq, &ck, &cd) == TKC_OK);
    tk->cuda = gpu;
    assert(tkc_scorer(tk, input, T, &gq, &gk, &gd) == TKC_OK);
    compare("scorer q", cq, gq, count);
    compare("scorer k", ck, gk, count);
    compare("scorer diag", cd, gd, ROWS);
    tkc_arena_reset(tk);
    free(input);
}

int main(int argc, char **argv) {
    const char *weights = argc > 1 ? argv[1] : "transkun-v2.tkw";
    tkc_config cfg = { TKC_PROFILE_EXACT, 1, 0, 16., 8. };
    tkc_t *tk = NULL;
    assert(tkc_create(&tk, &cfg) == TKC_OK);
    assert(tkc_load_weights(tk, weights) == TKC_OK);
    assert(tkc_cuda_init(tk) == TKC_OK);
    assert(tkc_cuda_init(tk) == TKC_OK);  /* idempotent */
    transformer(tk, 1, 1);
    transformer(tk, 2, 3);
    transformer(tk, 7, 5);
    scorer(tk);
    tkc_cuda_free(tk);
    tkc_cuda_free(tk);  /* idempotent */
    assert(!tk->cuda);
    assert(tkc_cuda_init(tk) == TKC_OK);  /* init after teardown */
    transformer(tk, 3, 2);
    assert(tkc_free(tk) == TKC_OK);
    puts("ALL CUDA TESTS PASSED");
    return 0;
}
