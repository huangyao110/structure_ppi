// CUDA operations for SimpleFold2. Row-major, one complex, head width 64.
// All positions and arithmetic in the structure network are FP32.
#pragma once
#include <cuda_runtime.h>

namespace sf2 {
constexpr int WIDTH = 64;
constexpr int BLOCK = 256;
inline int grid(int n) { return (n + BLOCK - 1) / BLOCK; }

__device__ float warp_sum(float x) {
    for (int delta = 16; delta; delta /= 2) x += __shfl_xor_sync(0xffffffffu, x, delta);
    return x;
}

__device__ float reduce(float x) {
    __shared__ float sums[BLOCK / 32];
    int tid = threadIdx.x;
    x = warp_sum(x);
    __syncthreads();
    if ((tid & 31) == 0) sums[tid / 32] = x;
    __syncthreads();
    return warp_sum((tid & 31) < BLOCK / 32 ? sums[tid & 31] : 0.f);
}

__global__ void layer_norm(float *out, const float *x, int width, float eps, const float *w, const float *bias,
                           const float *mod) {
    int row = blockIdx.x * width;
    float sum = 0;
    for (int j = threadIdx.x; j < width; j += BLOCK) sum += x[row + j];
    float mean = reduce(sum) / width;
    float sq = 0;
    for (int j = threadIdx.x; j < width; j += BLOCK) {
        float d = x[row + j] - mean;
        sq += d * d;
    }
    float scale = rsqrtf(reduce(sq) / width + eps);
    for (int j = threadIdx.x; j < width; j += BLOCK) {
        float v = (x[row + j] - mean) * scale;
        if (w) v = v * w[j] + (bias ? bias[j] : 0.f);
        if (mod) v = v * (1.f + mod[width + j]) + mod[j];
        out[row + j] = v;
    }
}

__global__ void add_bias(float *x, int count, int width, const float *bias) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < count) x[i] += bias[i % width];
}

// Bit 0 indicates a nonzero reference, bit 1 a mismatch or nonfinite value.
// Reject uninformative all-zero calibration tensors.
__global__ void compare_projection(const float *ref, const float *trial, int count, int *flags) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    bool valid = i < count;
    bool mismatch = valid && (!isfinite(ref[i]) || __float_as_uint(ref[i]) != __float_as_uint(trial[i]));
    int signal = __syncthreads_or(valid && ref[i] != 0.f);
    int different = __syncthreads_or(mismatch);
    if (!threadIdx.x) atomicOr(flags, signal | (different << 1));
}

__global__ void residual(float *x, const float *branch, int count, int width, const float *gate,
                         const float *bias = nullptr) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= count) return;
    float v = bias ? __fadd_rn(branch[i], bias[i % width]) : branch[i];
    x[i] += v * (gate ? gate[i % width] : 1.f);
}

// Round the bias additions at the same point as the standalone add_bias
// kernel, including when this is followed by a multiply or a fused FMA.
__global__ void silu(float *out, const float *a, int count, const float *b, int width = 1,
                     const float *left_bias = nullptr, const float *right_bias = nullptr) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= count) return;
    float left = left_bias ? __fadd_rn(a[i], left_bias[i % width]) : a[i];
    float right = b ? b[i] : 1.f;
    if (right_bias) right = __fadd_rn(right, right_bias[i % width]);
    out[i] = (left / (1.f + expf(-left))) * right;
}

// One warp handles a rotary head. RoPE precedes Q/K RMS normalization.
// For structure attention, the K warp also packs V. A head's entire key
// window is contiguous and each lane can fetch four of its channels at once.
template<int lanes>
__global__ void rope_norm(float *qkv, int rows, int heads, const float2 *table, const float *qw,
                          const float *kw, float *packed) {
    int idx = blockIdx.x * (BLOCK / 32) + threadIdx.x / 32;
    int row = idx / (heads * 2), h = idx % (heads * 2), lane = threadIdx.x % 32;
    if (row >= rows) return;
    float *p = qkv + (row * heads * 3 + h) * WIDTH + 2 * lane;
    float2 r = table[row * 32 + lane];
    float a = p[0] * r.x - p[1] * r.y;
    float b = p[0] * r.y + p[1] * r.x;
    float norm = sqrtf(warp_sum(a * a + b * b)) * 0.125f + 1e-8f;
    const float *w = h < heads ? qw : kw;
    float k0 = w[2 * lane] * (a / norm), k1 = w[2 * lane + 1] * (b / norm);
    if constexpr (lanes != 0) {
        if (h >= heads) {
            // [head, row, K/V, channel group, lane, 4]. The adjacent
            // channels of this rotary pair belong to consecutive float4s.
            int j = lane * 2, group = j / (4 * lanes);
            int offset = (group * lanes + j % lanes) * 4 + (j / lanes) % 4;
            float *dst = packed + ((h - heads) * rows + row) * (2 * WIDTH) + offset;
            dst[0] = k0;
            dst[4] = k1;
            dst[WIDTH] = p[heads * WIDTH];
            dst[WIDTH + 4] = p[heads * WIDTH + 1];
            return;
        }
    }
    p[0] = k0;
    p[1] = k1;
}

// Stable online softmax. Adjacent warps reuse K/V in L1. Atom queries only
// visit their 128-key window, so no atom-by-atom matrix is materialized.
__global__ void attention(const float *qkv, float *out, int rows, int heads, bool local, const float *bias,
                          const int *ranges = nullptr) {
    int q = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, h = blockIdx.y;
    if (q >= rows) return;
    int width = heads * WIDTH, idx = h * WIDTH + lane;
    const float *query = qkv + q * 3 * width + idx;
    float q0 = query[0], q1 = query[32];
    int base = (q / 32) * 32;
    int first = local ? max(0, base - 48) : 0;
    int end = local ? min(rows, base + 80) : rows;
    if (ranges) {
        first = ranges[2 * q];
        end = ranges[2 * q + 1];
    }
    float peak = -INFINITY, denom = 0.f, v0 = 0.f, v1 = 0.f;
    for (int k = first; k < end; ++k) {
        const float *key = qkv + (k * 3 + 1) * width + idx;
        float s = warp_sum(q0 * key[0] + q1 * key[32]) * 0.125f;
        if (bias) s += bias[(q * rows + k) * heads + h];
        float next = fmaxf(peak, s);
        float prev = __expf(peak - next), w = __expf(s - next);
        denom = denom * prev + w;
        v0 = v0 * prev + w * key[width];
        v1 = v1 * prev + w * key[width + 32];
        peak = next;
    }
    out[q * width + idx] = v0 / denom;
    out[q * width + idx + 32] = v1 / denom;
}

// Neighboring queries reuse the same packed K/V vectors. Keep the score
// reduction tree and online softmax order identical to the 32-lane path.
template<int lanes>
__global__ void structure_attention(const float *__restrict__ qkv, const float4 *__restrict__ packed,
                                    float *__restrict__ out, int rows, int heads, bool local) {
    static_assert(lanes == 4 || lanes == 8);
    constexpr int items = WIDTH / lanes;
    constexpr int unroll = lanes == 8 ? 4 : 1;
    int q = (blockIdx.x * blockDim.x + threadIdx.x) / lanes, lane = threadIdx.x % lanes, h = blockIdx.y;
    if (q >= rows) return;
    int width = heads * WIDTH, idx = h * WIDTH + lane;
    const float *query = qkv + q * 3 * width + idx;
    float x[items], result[items] = {};
    #pragma unroll
    for (int j = 0; j < items; ++j) x[j] = query[j * lanes];
    int base = (q / 32) * 32;
    int first = local ? max(0, base - 48) : 0;
    int end = local ? min(rows, base + 80) : rows;
    float peak = -INFINITY, denom = 0.f;
    #pragma unroll unroll
    for (int k = first; k < end; ++k) {
        float kv[items * 2];
        #pragma unroll
        for (int j = 0; j < items * 2; j += 4) {
            float4 v = packed[(h * rows + k) * (2 * WIDTH / 4) + (j / 4) * lanes + lane];
            kv[j] = v.x;
            kv[j + 1] = v.y;
            kv[j + 2] = v.z;
            kv[j + 3] = v.w;
        }
        float dot[items / 2];
        #pragma unroll
        for (int j = 0; j < items / 2; ++j)
            dot[j] = x[j] * kv[j] + x[j + items / 2] * kv[j + items / 2];
        #pragma unroll
        for (int delta = items / 4; delta > 0; delta /= 2) {
            #pragma unroll
            for (int j = 0; j < delta; ++j) dot[j] += dot[j + delta];
        }
        float s = dot[0];
        #pragma unroll
        for (int delta = lanes / 2; delta; delta /= 2)
            s += __shfl_xor_sync(0xffffffffu, s, delta, lanes);
        s *= 0.125f;
        float next = fmaxf(peak, s);
        float prev = __expf(peak - next), w = __expf(s - next);
        denom = denom * prev + w;
        #pragma unroll
        for (int j = 0; j < items; ++j) result[j] = result[j] * prev + w * kv[items + j];
        peak = next;
    }
    #pragma unroll
    for (int j = 0; j < items; ++j) out[q * width + idx + j * lanes] = result[j] / denom;
}

__global__ void fourier(float *out, const float *xyz, int rows, int axes, const float *freq, int bands,
                        int stride, const int *gather, const float *enabled) {
    int i = blockIdx.x * BLOCK + threadIdx.x, row = i / (axes * bands);
    if (row >= rows) return;
    int axis = (i / bands) % axes, band = i % bands;
    int offset = row * stride + axis * 2 * bands + band;
    if (enabled && *enabled == 0.f) {
        out[offset] = out[offset + bands] = 0.f;
        return;
    }
    int pos = gather ? gather[row] : row;
    sincosf(xyz[pos * axes + axis] * freq[band], out + offset, out + offset + bands);
}

__global__ void pool(float *out, const float *atom, int tokens, int width, const int *offsets,
                     const int *indices, int stride) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= tokens * width) return;
    int t = i / width, j = i % width;
    float sum = 0.f;
    for (int a = offsets[t]; a < offsets[t + 1]; ++a) sum += atom[indices[a] * width + j];
    out[t * stride + j] = sum / (float(offsets[t + 1] - offsets[t]) + 1e-6f);
}

__global__ void unpool(float *atom, const float *token, int count, int width, const int *map) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < count) atom[i] += token[map[i / width] * width + i % width];
}

__global__ void join(float *out, const float *a, const float *b, int total, int width) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < total) out[i] = ((i / width) & 1 ? b : a)[i / (2 * width) * width + i % width];
}

// The whole update is captured once. Only the step counter changes on replay.
// Schedule rows hold sigma_hat, noise amplitude, step size, flow time and the
// self-conditioning flag. Noise is drawn upfront in the caller's RNG order.
__global__ void prepare_step(float *x, float *noisy, float *y, float *time, float *enabled,
                             const float *schedule, const float *noise, const int *index, int atoms,
                             float initial_scale, bool center) {
    int step = *index, axis = blockIdx.x;
    const float *p = schedule + 5 * step;
    float sum = 0.f;
    for (int j = threadIdx.x; j < atoms; j += BLOCK) {
        int i = 3 * j + axis;
        if (!step) x[i] = initial_scale * noise[i];
        sum += x[i];
    }
    float mean = reduce(sum) / atoms;
    if (!axis && !threadIdx.x) {
        *time = p[3];
        *enabled = p[4];
    }
    for (int j = threadIdx.x; j < atoms; j += BLOCK) {
        int i = 3 * j + axis;
        noisy[i] = (x[i] - (center ? mean : 0.f)) + p[1] * noise[(step + 1) * 3 * atoms + i];
        y[i] = p[3] * noisy[i];
    }
}

__global__ void update_step(float *x, float *estimate, const float *noisy, const float *y,
                            const float *velocity, const float *schedule, const int *index, int atoms) {
    const float *p = schedule + 5 * (*index);
    int axis = blockIdx.x;
    float sum = 0.f;
    for (int j = threadIdx.x; j < atoms; j += BLOCK) {
        int i = 3 * j + axis;
        float clean = y[i] + (1.f - p[3]) * velocity[i];
        estimate[i] = clean;
        sum += clean;
        x[i] = noisy[i] + p[2] * ((noisy[i] - clean) / p[0]);
    }
    float mean = reduce(sum) / atoms;
    for (int j = threadIdx.x; j < atoms; j += BLOCK) estimate[j * 3 + axis] -= mean;
}

__global__ void next_step(int *index) { ++*index; }
} // namespace sf2
