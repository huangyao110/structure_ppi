// Native SimpleFold2 structure network. The ABI only exchanges contiguous
// device buffers, so the model has no dependency on libtorch or Python.
// Architecture reference: Apple ml-simplefold 68e4228 (see LICENSE.apple).
#include <cmath>
#include <climits>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "kernels.cuh"
#include "confidence.cuh"
#include "encoders.cuh"

namespace sf2 {
using std::string;
using Ptr = float *;
#ifdef SF2_BASELINE
constexpr bool optimize_structure = false;
#else
constexpr bool optimize_structure = true;
#endif

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status " + std::to_string(int(e)));
}
void require(bool ok, const string &msg) {
    if (!ok) throw std::invalid_argument(msg);
}

struct Tensor {
    const char *key;
    void *ptr;
    int rows, cols;
    int bf16;
};
struct Matrix {
    Ptr data;
    int rows, cols;
    int count() const { return rows * cols; }
};

struct Arena {
    Ptr base;
    size_t capacity, used = 0;
    Matrix take(int rows, int cols) {
        const size_t elements = size_t(rows) * cols;
        size_t next = used + ((elements + 63) & ~size_t(63));
        if (!rows || !cols || next > capacity || elements > INT_MAX)
            throw std::runtime_error("SimpleFold2 CUDA workspace exhausted");
        Ptr data = base + used;
        used = next;
        return {data, rows, cols};
    }
    // A graph only needs the temporaries alive until their final consumer.
    struct Scope {
        Arena &arena;
        size_t mark;
        explicit Scope(Arena &a) : arena(a), mark(a.used) {}
        ~Scope() { arena.used = mark; }
    };
};

struct Execution {
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    bool capturing = false;
    void start(cudaStream_t producer) {
        check(cudaStreamSynchronize(producer));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cublasCreate(&handle));
        check(cublasSetStream(handle, stream));
    }
    ~Execution() {
        if (capturing) cudaStreamEndCapture(stream, &graph);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
    }
};

// Plans live for exactly one trajectory. Only the warm-up iteration may
// benchmark kernels. The captured iteration contains just the chosen GEMMs.
struct ProjectionPlans {
    struct Plan {
        cublasLtMatmulDescOpaque_t op{};
        cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
        cublasLtMatmulAlgo_t algo{};
        bool selected = false;

        int candidates(cublasLtHandle_t lt, int m, int n, int k, cublasLtMatmulHeuristicResult_t *results,
                       int limit) {
            cublasOperation_t trans = CUBLAS_OP_T;
            cublasLtMatmulPreferenceOpaque_t pref{};
            int count = 0;
            // Same column-major TN operation as linear_into. The default
            // preference requires zero additional cuBLASLt workspace.
            if (cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) ||
                cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) ||
                cublasLtMatrixLayoutInit(&a, CUDA_R_32F, k, m, k) ||
                cublasLtMatrixLayoutInit(&b, CUDA_R_32F, k, n, k) ||
                cublasLtMatrixLayoutInit(&c, CUDA_R_32F, m, n, m) || cublasLtMatmulPreferenceInit(&pref) ||
                cublasLtMatmulAlgoGetHeuristic(lt, &op, &a, &b, &c, &c, &pref, limit, results, &count))
                return 0;
            return count;
        }
    };
    std::map<std::tuple<int, int, int>, Plan> plans;
    cublasLtHandle_t lt = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;

    void enable() {
        cublasLtHandle_t handle;
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return;
        lt = handle;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
    }
    ~ProjectionPlans() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (lt) cublasLtDestroy(lt);
    }
    static bool eligible(const cublasLtMatmulHeuristicResult_t &result) {
        int splits;
        uint64_t flags;
        size_t written;
        // Splitting K changes summation order even for otherwise identical TF32 tiles.
        constexpr uint64_t tf32 = CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA |
                                  CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32 |
                                  CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F;
        return result.state == CUBLAS_STATUS_SUCCESS && !result.workspaceSize &&
               !cublasLtMatmulAlgoConfigGetAttribute(&result.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                     &splits, sizeof(splits), &written) && splits == 1 &&
               !cublasLtMatmulAlgoCapGetAttribute(&result.algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                                  &flags, sizeof(flags), &written) && flags == tf32;
    }
    template<typename DefaultGemm>
    void run(Execution &gpu, Arena &mem, Matrix x, Matrix w, Matrix out, DefaultGemm standard) {
        if (!lt || x.rows < 128 || x.cols < 512 || w.rows < 512 || x.cols % 64 || w.rows % 64)
            return standard();
        // Match the default Lt preference even for offset views supplied via the C ABI.
        auto aligned = [](Ptr p) { return reinterpret_cast<uintptr_t>(p) % 256 == 0; };
        if (!aligned(x.data) || !aligned(w.data) || !aligned(out.data) || !aligned(mem.base))
            return standard();
        const auto key = std::make_tuple(w.rows, x.rows, x.cols);
        auto [it, fresh] = plans.try_emplace(key);
        auto &p = it->second;
        auto stream = gpu.stream;
        auto launch = [&](const cublasLtMatmulAlgo_t &algo, Ptr dest) {
            const float alpha = 1, beta = 0;
            return cublasLtMatmul(lt, &p.op, &alpha, w.data, &p.a, x.data, &p.b, &beta, dest, &p.c,
                                  dest, &p.c, &algo, nullptr, 0, stream);
        };
        if (p.selected) {
            check(launch(p.algo, out.data));
            return;
        }
        // Always keep the original output for the first call, including when
        // a candidate cannot run, fails validation, or no spare space remains.
        standard();
        if (!fresh || gpu.capturing || mem.capacity - mem.used <= size_t(out.count())) return;
        cublasLtMatmulHeuristicResult_t choices[8];
        int count = p.candidates(lt, w.rows, x.rows, x.cols, choices, 8);
        if (!count) return;
        Ptr trial = mem.base + mem.used;
        int *flags = reinterpret_cast<int *>(trial + out.count());
        auto measure = [&](auto fn) {
            check(cudaEventRecord(start, stream));
            for (int j = 0; j < 3; ++j) fn();
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            return ms;
        };
        float best = measure(standard) * 0.95f;
        for (int i = 0; i < count; ++i) {
            auto &candidate = choices[i];
            if (!eligible(candidate) || launch(candidate.algo, trial) != CUBLAS_STATUS_SUCCESS) continue;
            float ms = measure([&] { check(launch(candidate.algo, trial)); });
            if (ms >= best) continue;
            check(cudaMemsetAsync(flags, 0, sizeof(int), stream));
            compare_projection<<<grid(out.count()), BLOCK, 0, stream>>>(out.data, trial, out.count(), flags);
            int result;
            check(cudaMemcpyAsync(&result, flags, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (result == 1) {
                p.algo = candidate.algo;
                p.selected = true;
                best = ms;
            }
        }
    }
};

__global__ void select_row(Ptr row, const float *table, int width, const int *index) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < width) row[i] = table[*index * width + i];
}

class Network {
    Execution &gpu;
    ProjectionPlans projections;
    cudaStream_t stream;
    Arena mem;
    std::unordered_set<string> bf16;
    std::unordered_map<string, Matrix> dict;
    cublasComputeType_t precision;
    int *step;
    int tokens, atoms, hidden, atom_dim, nsteps;
    Matrix residue, atom_in, encoding, flow, time_mod;
    const float2 *token_rope, *atom_rope;
    const int *offsets, *indices, *map, *rep;
    std::unordered_map<string, Matrix> modulations;

    Matrix get(const string &key, int rows = 0, int cols = 0, bool packed = false) const {
        auto it = dict.find(key);
        require(it != dict.end(), "Missing tensor " + key);
        require(bool(bf16.count(key)) == packed, "Unexpected dtype for " + key);
        Matrix m = it->second;
        require((!rows || m.rows == rows) && (!cols || m.cols == cols), "Unexpected shape for " + key);
        return m;
    }
    const int *ints(const string &name, int n) const {
        return reinterpret_cast<const int *>(get(name, 1, n).data);
    }
    Ptr weight(const string &name, int size) const { return get(name, 1, size).data; }

    // Consumers which can apply a bias while reading the projection avoid
    // another full read/write of the intermediate activation.
    Ptr linear_into(Matrix x, const string &name, Matrix out, bool defer_bias = false) {
        auto w = get(name + ".weight", out.cols, x.cols);
        require(out.rows == x.rows, "Invalid linear output: " + name);
        const float alpha = 1, beta = 0;
        projections.run(gpu, mem, x, w, out, [&] {
            check(cublasGemmEx(gpu.handle, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, x.rows, x.cols, &alpha, w.data,
                               CUDA_R_32F, x.cols, x.data, CUDA_R_32F, x.cols, &beta, out.data, CUDA_R_32F,
                               out.cols, precision, CUBLAS_GEMM_DEFAULT));
        });
        string b = name + ".bias";
        if (!dict.count(b)) return nullptr;
        Ptr bias = weight(b, out.cols);
        if (optimize_structure && defer_bias) return bias;
        add_bias<<<grid(out.count()), BLOCK, 0, stream>>>(out.data, out.count(), out.cols, bias);
        return nullptr;
    }
    Matrix linear(Matrix x, const string &name) {
        Matrix out = mem.take(x.rows, get(name + ".weight").rows);
        linear_into(x, name, out);
        return out;
    }
    void norm(Matrix m, const string &name) {
        layer_norm<<<m.rows, BLOCK, 0, stream>>>(m.data, m.data, m.cols, 1.e-5f,
                                                 weight(name + ".weight", m.cols),
                                                 weight(name + ".bias", m.cols), nullptr);
    }
    Matrix project(Matrix x, const string &name, int width) {
        Matrix y = mem.take(x.rows, width);
        linear_into(x, name + ".proj", y);
        norm(y, name + ".norm");
        return y;
    }
    Matrix activate(Matrix m) {
        silu<<<grid(m.count()), BLOCK, 0, stream>>>(m.data, m.data, m.count(), nullptr);
        return m;
    }
    // The times and the sequence length are known before the first step.
    // Evaluate every AdaLN projection as a single GEMM over all time steps.
    void condition(Matrix c, const string &name, int depth) {
        c = activate(c);
        for (int i = 0; i < depth; ++i) {
            string p = name + ".blocks." + std::to_string(i);
            auto v = mem.take(nsteps, c.cols * 6);
            linear_into(c, p + ".adaLN_modulation.adaLN_modulation.1", v);
            modulations.emplace(p, v);
        }
    }
    void prepare_time(Matrix times, Matrix length, const int *depth) {
        Matrix t = mem.take(nsteps, 256);
        fourier<<<grid(128 * nsteps), BLOCK, 0, stream>>>(
            t.data, times.data, nsteps, 1, weight("time_embedder.freqs", 128), 128, 256, nullptr, nullptr);
        Matrix c = mem.take(nsteps, hidden);
        linear_into(t, "time_embedder.mlp.0", c);
        norm(c, "time_embedder.mlp.1");
        auto len = project(length, "length_embedder", hidden);
        add_bias<<<grid(c.count()), BLOCK, 0, stream>>>(c.data, c.count(), hidden, len.data);
        condition(project(c, "atom_encoder_c_proj", atom_dim), "atom_encoder", depth[1]);
        condition(project(c, "atom_decoder_c_proj", atom_dim), "atom_decoder", depth[3]);
        condition(c, "flow_trunk", depth[2]);
        time_mod = mem.take(nsteps, 2 * atom_dim);
        linear_into(c, "velocity_module.adaLN_modulation.1", time_mod);
    }

    Ptr current(Matrix table) {
        auto row = mem.take(1, table.cols);
        select_row<<<grid(row.cols), BLOCK, 0, stream>>>(row.data, table.data, row.cols, step);
        return row.data;
    }
    template<int lanes>
    void attend(Matrix qkv, Matrix out, Ptr packed, bool local, const float *bias, const float *qw,
                const float *kw) {
        int n = out.rows, heads = out.cols / WIDTH;
        rope_norm<lanes><<<grid(n * heads * 2 * 32), BLOCK, 0, stream>>>(
            qkv.data, n, heads, local ? atom_rope : token_rope, qw, kw, packed);
        if constexpr (lanes == 0) {
            attention<<<dim3((n + 3) / 4, heads), 128, 0, stream>>>(qkv.data, out.data, n, heads, local, bias);
        } else {
            constexpr int queries = 128 / lanes;
            structure_attention<lanes><<<dim3((n + queries - 1) / queries, heads), 128, 0, stream>>>(
                qkv.data, reinterpret_cast<const float4 *>(packed), out.data, n, heads, local);
        }
    }
    void block(Matrix x, const string &name, bool local, bool dit, const float *bias = nullptr) {
        Arena::Scope frame(mem);
        int n = x.rows, d = x.cols, heads = d / WIDTH;
        auto mod = dit ? current(modulations.at(name)) : nullptr;
        // Neither buffer is live between the QKV and output projections.
        // Reuse their combined space for packed K/V without growing the arena.
        Ptr scratch = mem.take(n, 2 * d).data;
        Matrix input{scratch, n, d}, branch{scratch + n * d, n, d};
        for (int part = 0; part < 2; ++part) {
            Arena::Scope layer(mem);
            auto params = mod ? mod + part * 3 * d : nullptr;
            layer_norm<<<n, BLOCK, 0, stream>>>(input.data, x.data, d, 1.e-6f, nullptr, nullptr, params);
            Ptr branch_bias;
            if (part == 0) {
                auto qkv = mem.take(n, 3 * d);
                bool pack = optimize_structure && !bias && n * heads >= 2048;
                linear_into(input, name + ".attn.qkv", qkv);
                auto attended = mem.take(n, d);
                auto qw = weight(name + ".attn.q_norm.scale", WIDTH);
                auto kw = weight(name + ".attn.k_norm.scale", WIDTH);
                if (!pack)
                    attend<0>(qkv, attended, nullptr, local, bias, qw, kw);
                else if (!local && n * heads >= 24576)
                    attend<4>(qkv, attended, scratch, local, nullptr, qw, kw);
                else
                    attend<8>(qkv, attended, scratch, local, nullptr, qw, kw);
                branch_bias = linear_into(attended, name + ".attn.proj", branch, true);
            } else {
                auto left = mem.take(n, get(name + ".mlp.w1.weight").rows);
                auto lb = linear_into(input, name + ".mlp.w1", left, true);
                auto right = mem.take(n, left.cols);
                auto rb = linear_into(input, name + ".mlp.w3", right, true);
                silu<<<grid(left.count()), BLOCK, 0, stream>>>(left.data, left.data, left.count(), right.data,
                                                              left.cols, lb, rb);
                branch_bias = linear_into(left, name + ".mlp.w2", branch, true);
            }
            residual<<<grid(x.count()), BLOCK, 0, stream>>>(x.data, branch.data, x.count(), d,
                                                            params ? params + 2 * d : nullptr, branch_bias);
        }
    }
    void trunk(Matrix x, const string &name, int depth, bool local, bool dit = true) {
        for (int i = 0; i < depth; ++i) block(x, name + ".blocks." + std::to_string(i), local, dit);
    }
    void denoise(Matrix y, Matrix self, Ptr enabled, Matrix velocity, const int *depth) {
        Arena::Scope frame(mem);
        auto freq = weight("coord_embedder.freqs", 128);
        fourier<<<grid(atoms * 384), BLOCK, 0, stream>>>(atom_in.data + 768, y.data, atoms, 3, freq, 128,
                                                         atom_in.cols, nullptr, nullptr);
        auto atoms_up = mem.take(atoms, hidden);
        {
            Arena::Scope encoder(mem);
            auto a = project(atom_in, "atom_input_proj", hidden);
            auto z = project(a, "atom_encoder_down_proj", atom_dim);
            trunk(z, "atom_encoder", depth[1], true);
            linear_into(z, "atom_encoder_up_proj.proj", atoms_up);
            norm(atoms_up, "atom_encoder_up_proj.norm");
        }
        {
            Arena::Scope pool_frame(mem);
            auto sc = mem.take(tokens, hidden + 768);
            pool<<<grid(tokens * hidden), BLOCK, 0, stream>>>(sc.data, atoms_up.data, tokens, hidden, offsets,
                                                              indices, sc.cols);
            fourier<<<grid(tokens * 384), BLOCK, 0, stream>>>(sc.data + hidden, self.data, tokens, 3, freq, 128,
                                                              sc.cols, rep, enabled);
            auto pooled = mem.take(tokens, hidden);
            linear_into(sc, "sc_concat_proj", pooled);
            auto both = mem.take(tokens, hidden * 2);
            join<<<grid(both.count()), BLOCK, 0, stream>>>(both.data, pooled.data, encoding.data, both.count(),
                                                           hidden);
            linear_into(both, "flow_latent_project.proj", flow);
            norm(flow, "flow_latent_project.norm");
        }
        trunk(flow, "flow_trunk", depth[2], false);
        if (!velocity.data) return; // Confidence uses only the two token representations.
        unpool<<<grid(atoms_up.count()), BLOCK, 0, stream>>>(atoms_up.data, flow.data, atoms_up.count(), hidden,
                                                             map);
        auto z = project(atoms_up, "atom_decoder_down_proj", atom_dim);
        trunk(z, "atom_decoder", depth[3], true);
        layer_norm<<<atoms, BLOCK, 0, stream>>>(z.data, z.data, atom_dim, 1.e-6f, nullptr, nullptr,
                                                current(time_mod));
        linear_into(z, "velocity_module.linear", velocity);
    }

public:
    Network(Execution &context, const Tensor *tensors, int count, Ptr workspace, size_t floats, bool tf32)
        : gpu(context), stream(context.stream), mem{workspace, floats},
          precision(tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F) {
        for (int i = 0; i < count; ++i) {
            const Tensor &t = tensors[i];
            require(t.ptr && t.rows > 0 && t.cols > 0 && size_t(t.rows) * t.cols <= INT_MAX,
                    "Invalid input buffer");
            if (t.bf16) bf16.emplace(t.key);
            require(dict.emplace(t.key, Matrix{static_cast<Ptr>(t.ptr), t.rows, t.cols}).second,
                    "Duplicate input");
        }
    }
    Matrix normalized(Matrix x, const string &name) {
        auto out = mem.take(x.rows, x.cols);
        layer_norm<<<x.rows, BLOCK, 0, stream>>>(out.data, x.data, x.cols, 1.e-5f,
                                                 weight(name + ".weight", x.cols),
                                                 weight(name + ".bias", x.cols), nullptr);
        return out;
    }
    void triangle(Matrix z, const string &name, bool outgoing) {
        Arena::Scope layer(mem);
        int n = tokens, pairs = z.rows, c = z.cols;
        Matrix input = normalized(z, name + ".norm_in");
        auto out = mem.take(pairs, c);
        {
            Arena::Scope contract(mem);
            auto gate = [&](const string &side) {
                auto dst = mem.take(pairs, c);
                Arena::Scope tmp(mem);
                auto x = mem.take(pairs, c), g = mem.take(pairs, c);
                linear_into(input, name + ".proj_" + side, x);
                linear_into(input, name + ".gate_" + side, g);
                gate_transpose<<<grid(z.count()), BLOCK, 0, stream>>>(dst.data, x.data, g.data, pairs, c);
                return dst;
            };
            auto a = gate("a"), b = gate("b"), product = mem.take(pairs, c);
            const float one = 1, zero = 0;
            check(cublasSgemmStridedBatched(gpu.handle, outgoing ? CUBLAS_OP_T : CUBLAS_OP_N,
                                            outgoing ? CUBLAS_OP_N : CUBLAS_OP_T, n, n, n, &one, b.data, n,
                                            pairs, a.data, n, pairs, &zero, product.data, n, pairs, c));
            ungather<<<grid(z.count()), BLOCK, 0, stream>>>(out.data, product.data, pairs, c);
        }
        norm(out, name + ".norm_out");
        auto branch = mem.take(pairs, c), g = mem.take(pairs, c);
        linear_into(out, name + ".proj_out", branch);
        linear_into(input, name + ".gate_out", g);
        gate_add<<<grid(z.count()), BLOCK, 0, stream>>>(z.data, branch.data, g.data, z.count());
    }
    void confidence(int depth) {
        Matrix enc = get("encoding");
        int n = tokens = enc.rows, d = hidden = enc.cols;
        int c = get("pair_sum_a.weight").rows;
        require(n <= 4096 && c == 64 && d % 64 == 0 && d <= 4096, "Unsupported confidence dimensions");
        token_rope = reinterpret_cast<float2 *>(get("token_rope", n, 64).data);
        auto s = mem.take(n, d), z = mem.take(n * n, c);
        {
            Arena::Scope init(mem);
            auto a = normalized(enc, "s_trunk_ln");
            auto b = normalized(get("flow", n, d), "flow_latent_ln");
            auto both = mem.take(n, 2 * d);
            join<<<grid(both.count()), BLOCK, 0, stream>>>(both.data, a.data, b.data, both.count(), d);
            linear_into(both, "s_combine_proj", s);
            auto l = mem.take(n, c), r = mem.take(n, c);
            linear_into(s, "pair_sum_a", l);
            linear_into(s, "pair_sum_b", r);
            auto bins = get("distance_bins", 1);
            auto distances = get("distance_proj.weight", c, bins.cols + 1);
            pair_init<<<grid(z.count()), BLOCK, 0, stream>>>(z.data, l.data, r.data, get("xyz", n, 3).data,
                                                             bins.data, distances.data, bins.cols, n, c);
        }
        for (int i = 0; i < depth; ++i) {
            string id = std::to_string(i);
            {
                Arena::Scope update(mem);
                auto bias = mem.take(n * n, d / 64);
                linear_into(normalized(z, "pair_to_bias_lns." + id), "pair_to_bias_projs." + id, bias);
                block(s, "blocks." + id, false, false, bias.data);
                auto ab = mem.take(n, c * 2);
                linear_into(normalized(s, "pair_update_lns." + id), "pair_update_projs." + id, ab);
                outer_update<<<grid(z.count()), BLOCK, 0, stream>>>(z.data, ab.data, n, c);
            }
            triangle(z, "tri_mul_out." + id, true);
            triangle(z, "tri_mul_in." + id, false);
            Arena::Scope transition(mem);
            string p = "pair_transitions." + id;
            auto v = linear(normalized(z, p + ".0"), p + ".1");
            relu<<<grid(v.count()), BLOCK, 0, stream>>>(v.data, v.count());
            auto shift = mem.take(n * n, c);
            linear_into(v, p + ".3", shift);
            residual<<<grid(z.count()), BLOCK, 0, stream>>>(z.data, shift.data, z.count(), c, nullptr);
        }
        for (string name : {"pae", "pde", "distogram"}) {
            Arena::Scope logits(mem);
            auto out = get(name, n * n, 64);
            Matrix x = z;
            if (name == "pde") {
                x = mem.take(n * n, c);
                symmetrize<<<grid(z.count()), BLOCK, 0, stream>>>(x.data, z.data, n, c);
            }
            auto y = name == "distogram" ? mem.take(n * n, 64) : out;
            linear_into(normalized(x, name + "_ln"), name + "_head", y);
            if (name == "distogram")
                symmetrize<<<grid(out.count()), BLOCK, 0, stream>>>(out.data, y.data, n, out.cols);
        }
        norm(s, "plddt_ln");
        auto out = get("plddt", 0, 50);
        auto w = get("plddt_weight", 24 * d, 50);
        atom_logits<<<grid(out.count()), BLOCK, 0, stream>>>(out.data, s.data, w.data, ints("map", out.rows),
                                                             ints("slots", out.rows), out.rows, d, 50);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }
    void plm_linear(Matrix x, const string &name, Matrix out) {
        Arena::Scope temporary(mem);
        auto w = get(name + ".weight", out.cols, x.cols, true);
        require(x.rows == out.rows, "Invalid projection " + name);
        auto a = reinterpret_cast<BF *>(mem.take(x.rows, (x.cols + 1) / 2).data);
        auto b = reinterpret_cast<BF *>(mem.take(out.rows, (out.cols + 1) / 2).data);
        as_bf<<<grid(x.count()), BLOCK, 0, stream>>>(a, x.data, x.count());
        const float one = 1, zero = 0;
        check(cublasGemmEx(gpu.handle, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, x.rows, x.cols, &one, w.data,
                           CUDA_R_16BF, x.cols, a, CUDA_R_16BF, x.cols, &zero, b, CUDA_R_16BF, out.cols,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        from_bf<<<grid(out.count()), BLOCK, 0, stream>>>(out.data, b, out.count());
    }
    void encode(bool e1, int depth, int every, float eps, float clip) {
        Matrix x = get("input");
        int n = x.rows, d = x.cols;
        require(d % 64 == 0 && d <= 4096 && n <= 131072 && depth >= 1 && depth <= 128, "Invalid encoder size");
        int heads = d / 64;
        float scale = e1 ? 1.f : sqrtf(depth / 36.f);
        auto gather = get("gather", 1);
        int g = gather.cols;
        auto states = get("states", g * (depth + 1), d);
        auto save = [&](int layer) {
            gather_states<<<grid(g * d), BLOCK, 0, stream>>>(states.data + size_t(layer) * g * d, x.data, g * d,
                                                             d, reinterpret_cast<const int *>(gather.data));
        };
        auto y = mem.take(n, d);
        auto normalize = [&](const string &name) {
            auto w = weight(name + ".weight", d);
            if (e1)
                rms_norm<<<n, BLOCK, 0, stream>>>(y.data, x.data, d, w, eps);
            else {
                auto b = dict.count(name + ".bias") ? weight(name + ".bias", d) : nullptr;
                layer_norm<<<n, BLOCK, 0, stream>>>(y.data, x.data, d, 1.e-5f, w, b, nullptr);
            }
        };
        auto skip = [&](Matrix result) {
            plm_add<<<grid(x.count()), BLOCK, 0, stream>>>(x.data, result.data, x.count(), scale, e1);
        };
        for (int i = 0; i < depth; ++i) {
            string p = (e1 ? "layers." : "transformer.blocks.") + std::to_string(i) + ".";
            bool global = e1 && every > 0 && (i + 1) % every == 0;
            auto ranges = ints(global ? "global_ranges" : "ranges", 2 * n);
            auto trig = get(global ? "global_rotary" : "rotary", n, 64).data;
            if (e1) save(i);
            {
                Arena::Scope attention_frame(mem);
                auto qkv = mem.take(n, d * 3);
                if (e1) {
                    normalize(p + "norm_attn_norm.input_layernorm");
                    auto proj = mem.take(n, d);
                    for (int axis = 0; axis < 3; ++axis) {
                        string key = p + "norm_attn_norm.self_attn." + "qkv"[axis] + "_proj";
                        plm_linear(y, key, proj);
                        split_qkv<<<n, BLOCK, 0, stream>>>(qkv.data, proj.data, d, clip, false, nullptr, axis,
                                                           trig);
                    }
                } else {
                    normalize(p + "attn.layernorm_qkv.0");
                    plm_linear(y, p + "attn.layernorm_qkv.1", qkv);
                    for (int axis = 0; axis < 2; ++axis) {
                        auto w = weight(p + "attn." + "qk"[axis] + "_ln.weight", d);
                        split_qkv<<<n, BLOCK, 0, stream>>>(qkv.data, qkv.data + axis * d, d, 0.f, true, w, axis,
                                                           trig);
                    }
                }
                auto a = mem.take(n, d);
                attention<<<dim3((n + 3) / 4, heads), 128, 0, stream>>>(qkv.data, a.data, n, heads, false,
                                                                        nullptr, ranges);
                plm_linear(a, p + (e1 ? "norm_attn_norm.self_attn.o_proj" : "attn.out_proj"), y);
                skip(y);
            }
            {
                Arena::Scope ffn_frame(mem);
                normalize(p + (e1 ? "norm_attn_norm.post_attention_layernorm" : "ffn.0"));
                int width = get(p + (e1 ? "ffn.mlp.w2.weight" : "ffn.3.weight"), d, 0, true).cols;
                auto gate = mem.take(n, width);
                if (e1) {
                    auto a = mem.take(n, width), b = mem.take(n, width);
                    plm_linear(y, p + "ffn.mlp.w1", a);
                    plm_linear(y, p + "ffn.mlp.w3", b);
                    plm_mlp<<<grid(gate.count()), BLOCK, 0, stream>>>(gate.data, a.data, b.data, gate.count(),
                                                                      width, false);
                } else {
                    auto ab = mem.take(n, 2 * width);
                    plm_linear(y, p + "ffn.1", ab);
                    plm_mlp<<<grid(gate.count()), BLOCK, 0, stream>>>(gate.data, ab.data, ab.data + width,
                                                                      gate.count(), width, true);
                }
                plm_linear(gate, p + (e1 ? "ffn.mlp.w2" : "ffn.3"), y);
                skip(y);
            }
            if (!e1) save(i);
        }
        normalize(e1 ? "norm" : "transformer.norm");
        x = y;
        save(depth);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }
    void run(const int *depth, int steps, float initial_scale, bool center) {
        if (steps == -1) return confidence(depth[0]);
        residue = get("residue");
        atom_in = get("atoms", 0, 2217);
        tokens = residue.rows;
        atoms = atom_in.rows;
        hidden = get("residue_input_proj.proj.weight").rows;
        atom_dim = get("atom_encoder_down_proj.proj.weight").rows;
        require(hidden % 64 == 0 && atom_dim % 64 == 0 && hidden <= 4096 && atom_dim <= 1024 &&
                    atoms <= 100000 && tokens <= 16384 && steps >= 0 && steps <= 4096,
                "Unsupported SimpleFold2 dimensions");
        nsteps = steps ? steps : 1;
        token_rope = reinterpret_cast<float2 *>(get("token_rope", tokens, 64).data);
        atom_rope = reinterpret_cast<float2 *>(get("atom_rope", atoms, 64).data);
        offsets = ints("offsets", tokens + 1);
        indices = ints("indices", atoms);
        map = ints("map", atoms);
        rep = ints("representatives", tokens);
        step = reinterpret_cast<int *>(mem.take(1, 1).data);
        check(cudaMemsetAsync(step, 0, sizeof(int), stream));
        encoding = get("encoding", tokens, hidden);
        flow = get("flow", tokens, hidden);
        linear_into(residue, "residue_input_proj.proj", encoding);
        norm(encoding, "residue_input_proj.norm");
        trunk(encoding, "encoding_trunk", depth[0], false, false);
        prepare_time(get("times", nsteps, 1), get("log_length", 1, 1), depth);
        if (!steps) {
            Matrix velocity{};
            if (dict.count("velocity")) velocity = get("velocity", atoms, 3);
            denoise(get("positions", atoms, 3), get("self", atoms, 3), weight("enabled", 1), velocity, depth);
        } else {
            auto x = get("coords", atoms, 3), noise = get("noise", (steps + 1) * atoms, 3);
            auto schedule = get("schedule", steps, 5);
            auto noisy = mem.take(atoms, 3), y = mem.take(atoms, 3), self = mem.take(atoms, 3);
            auto velocity = mem.take(atoms, 3), flag = mem.take(1, 2);
            auto iteration = [&] {
                prepare_step<<<3, BLOCK, 0, stream>>>(x.data, noisy.data, y.data, flag.data, flag.data + 1,
                                                      schedule.data, noise.data, step, atoms, initial_scale,
                                                      center);
                denoise(y, self, flag.data + 1, velocity, depth);
                update_step<<<3, BLOCK, 0, stream>>>(x.data, self.data, noisy.data, y.data, velocity.data,
                                                     schedule.data, step, atoms);
                next_step<<<1, 1, 0, stream>>>(step);
            };
            // Amortize plan selection only over long TF32 sampling runs.
            if (optimize_structure && steps >= 16 && precision == CUBLAS_COMPUTE_32F_FAST_TF32)
                projections.enable();
            // First pass checks every weight shape and warms up cuBLAS before capture.
            iteration();
            if (steps > 1) {
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                gpu.capturing = true;
                iteration();
                auto status = cudaStreamEndCapture(stream, &gpu.graph);
                gpu.capturing = false;
                check(status);
                check(cudaGraphInstantiate(&gpu.executable, gpu.graph, 0));
                for (int i = 1; i < steps; ++i) check(cudaGraphLaunch(gpu.executable, stream));
            }
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }
};
} // namespace sf2

extern "C" const char *sf2_forward(const sf2::Tensor *buffers, int count, float *workspace, size_t floats,
                                   const int *depth, int steps, float initial_scale, int center, int tf32,
                                   cudaStream_t producer, float clip) {
    static thread_local std::string error;
    try {
        sf2::Execution gpu;
        gpu.start(producer);
        sf2::Network net(gpu, buffers, count, workspace, floats, tf32);
        if (steps == -2 || steps == -3)
            net.encode(steps == -3, depth[0], depth[1], initial_scale, clip);
        else
            net.run(depth, steps, initial_scale, center);
        return nullptr;
    } catch (const std::exception &e) {
        error = e.what();
        return error.c_str();
    }
}
