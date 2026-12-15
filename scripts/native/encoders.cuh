// E1-600M and ESM-C 6B use BF16 linear projections and split-half rotary
// embedding. Keep the residual in FP32 for ESM-C and in BF16 for E1.
#pragma once
#include <cuda_bf16.h>

namespace sf2 {
using BF = __nv_bfloat16;
__device__ float round_bf(float x) { return __bfloat162float(__float2bfloat16(x)); }

__global__ void as_bf(BF *out, const float *x, int len) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < len) out[i] = __float2bfloat16(x[i]);
}

__global__ void from_bf(float *out, const BF *x, int len) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < len) out[i] = __bfloat162float(x[i]);
}

__global__ void rms_norm(float *out, const float *x, int width, const float *w, float eps) {
    int offset = blockIdx.x * width;
    float ss = 0.f;
    for (int j = threadIdx.x; j < width; j += BLOCK) {
        float v = x[offset + j];
        ss += v * v;
    }
    float factor = rsqrtf(reduce(ss) / width + eps);
    for (int j = threadIdx.x; j < width; j += BLOCK)
        out[offset + j] = round_bf((x[offset + j] * factor) * w[j]);
}

__global__ void plm_add(float *x, const float *branch, int len, float scale, bool e1) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < len) {
        float y = x[i] + round_bf(branch[i] / scale);
        x[i] = e1 ? round_bf(y) : y;
    }
}

__global__ void plm_mlp(float *out, const float *a, const float *b, int count, int d, bool packed) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= count) return;
    int j = packed ? (i / d) * 2 * d + i % d : i;
    float x = a[j];
    out[i] = round_bf(x / (1.f + expf(-x))) * b[j];
}

__global__ void split_qkv(float *dst, const float *src, int width, float clip, bool norm, const float *weight,
                          int which, const float *trig) {
    int row = blockIdx.x;
    const float *x = src + row * (norm ? 3 * width : width);
    float *out = dst + (row * 3 + which) * width;
    float mean = 0.f, inv = 1.f;
    if (norm) {
        float sum = 0.f;
        for (int j = threadIdx.x; j < width; j += BLOCK) sum += x[j];
        mean = reduce(sum) / width;
        sum = 0.f;
        for (int j = threadIdx.x; j < width; j += BLOCK) sum += (x[j] - mean) * (x[j] - mean);
        inv = rsqrtf(reduce(sum) / width + 1.e-5f);
    }
    for (int i = threadIdx.x; i < width / 2; i += BLOCK) {
        int j = (i / 32) * 64 + i % 32;
        float a = x[j], b = x[j + 32];
        if (norm) {
            a = round_bf((a - mean) * inv * weight[j]);
            b = round_bf((b - mean) * inv * weight[j + 32]);
        } else if (clip > 0.f) {
            a = fminf(clip, fmaxf(-clip, a));
            b = fminf(clip, fmaxf(-clip, b));
        }
        if (which < 2) {
            int pos = row * 64 + i % 32;
            float c = trig[pos], s = trig[pos + 32];
            out[j] = round_bf(round_bf(a * c) - round_bf(b * s));
            out[j + 32] = round_bf(round_bf(a * s) + round_bf(b * c));
        } else {
            out[j] = a;
            out[j + 32] = b;
        }
    }
}

__global__ void gather_states(float *dst, const float *x, int len, int d, const int *gather) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < len) dst[i] = x[gather[i / d] * d + i % d];
}
} // namespace sf2
