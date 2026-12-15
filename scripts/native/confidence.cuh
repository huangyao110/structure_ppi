// Pair track of Apple's SimpleFold2-Confidence. Triangle contractions use one
// batched GEMM per direction, with channels as the batch dimension.
#pragma once
namespace sf2 {
__global__ void pair_init(float *z, const float *a, const float *b, const float *xyz, const float *bins,
                          const float *embedding, int nb, int n, int c) {
    int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= n * n * c) return;
    int i = p / (n * c), j = (p / c) % n, k = p % c;
    float d2 = 0.f;
    for (int axis = 0; axis < 3; ++axis) {
        float delta = xyz[3 * i + axis] - xyz[3 * j + axis];
        d2 += delta * delta;
    }
    float d = sqrtf(d2);
    int bin = 0;
    while (bin < nb && d > bins[bin]) ++bin;
    z[p] = a[i * c + k] + b[j * c + k] + embedding[k * (nb + 1) + bin];
}

__global__ void outer_update(float *z, const float *ab, int n, int c) {
    int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p < n * n * c) {
        int i = p / (n * c), j = (p / c) % n, k = p % c;
        z[p] = (z[p] + ab[2 * i * c + k]) + ab[(2 * j + 1) * c + k];
    }
}

__global__ void gate_transpose(float *dst, const float *x, const float *gate, int pairs, int c) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < pairs * c) dst[(i % c) * pairs + i / c] = x[i] / (1.f + expf(-gate[i]));
}

__global__ void ungather(float *dst, const float *x, int pairs, int c) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < pairs * c) dst[i] = x[(i % c) * pairs + i / c];
}

__global__ void gate_add(float *dst, const float *x, const float *gate, int len) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < len) dst[i] += x[i] / (1.f + expf(-gate[i]));
}

__global__ void relu(float *x, int len) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < len) x[i] = fmaxf(x[i], 0.f);
}

__global__ void symmetrize(float *dst, const float *src, int n, int width) {
    int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p < n * n * width) {
        int i = p / (n * width), j = (p / width) % n;
        dst[p] = src[p] + src[(j * n + i) * width + p % width];
    }
}

__global__ void atom_logits(float *out, const float *s, const float *w, const int *tokens, const int *slots,
                            int atoms, int dim, int bins) {
    int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p < atoms * bins) {
        int atom = p / bins;
        const float *x = s + tokens[atom] * dim, *weight = w + slots[atom] * dim * bins + p % bins;
        float sum = 0.f;
        for (int i = 0; i < dim; ++i) sum += x[i] * weight[i * bins];
        out[p] = sum;
    }
}
} // namespace sf2
