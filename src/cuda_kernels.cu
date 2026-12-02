// Compiled with NVRTC for the current GPU. No CUDA toolkit headers required here.
extern "C" __global__ void rmsnorm(float *out, const float *in, int rows) {
    int row = blockIdx.x, d = threadIdx.x;
    if (row >= rows) return;
    __shared__ double sums[256];
    float value = in[row * 256 + d];
    sums[d] = (double)value * value;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (d < offset) sums[d] += sums[d + offset];
        __syncthreads();
    }
    out[row * 256 + d] = value / sqrtf((float)(sums[0] / 256.0) + 1e-6f);
}

extern "C" __global__ void transpose(float *out, const float *in, int A, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= A * B * 256) return;
    int d = i % 256, b = (i / 256) % B, a = i / (B * 256);
    out[(b * A + a) * 256 + d] = in[i];
}

extern "C" __global__ void pack_heads(float *out, const float *in, int groups, int tokens,
                                      int unpack) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups * tokens * 256) return;
    int d = i % 32, t = (i / 32) % tokens;
    int head = (i / (32 * tokens)) % 8, group = i / (32 * tokens * 8);
    int original = (group * tokens + t) * 256 + head * 32 + d;
    if (unpack) out[original] = in[i];
    else out[i] = in[original];
}

extern "C" __global__ void softmax(float *scores, int tokens) {
    int lane = threadIdx.x;
    float *row = scores + blockIdx.x * tokens;
    __shared__ float values[256];
    float maximum = -3.402823466e+38f;
    for (int i = lane; i < tokens; i += 256) maximum = fmaxf(maximum, row[i]);
    values[lane] = maximum;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset) values[lane] = fmaxf(values[lane], values[lane + offset]);
        __syncthreads();
    }
    maximum = values[0];
    float sum = 0;
    for (int i = lane; i < tokens; i += 256) {
        row[i] = expf(row[i] - maximum);
        sum += row[i];
    }
    values[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset) values[lane] += values[lane + offset];
        __syncthreads();
    }
    sum = values[0];
    for (int i = lane; i < tokens; i += 256) row[i] /= sum;
}

extern "C" __global__ void residual(float *h, const float *out, const float *bias,
                                    const float *scale, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) h[i] += scale[i % 256] * (out[i] + bias[i % 256]);
}

extern "C" __global__ void gelu_bias(float *h, const float *bias, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = h[i] + bias[i % 1024];
        h[i] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
    }
}

extern "C" __global__ void split_scorer(float *q, float *k, float *diag,
                                       const float *projected, const float *bias, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 256) return;
    int row = i / 256, d = i % 256;
    q[i] = (projected[row * 513 + d] + bias[d]) / 16.0f;
    k[i] = projected[row * 513 + d + 256] + bias[d + 256];
    if (d == 0) diag[row] = projected[row * 513 + 512] + bias[512];
}
