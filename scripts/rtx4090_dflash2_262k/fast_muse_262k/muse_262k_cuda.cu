// Long-context, single-request SM89 verifier. Projection, normalization,
// embedding, shortlist and output kernels come from fast_muse_spec_decode/
// muse_spec_cuda.cu (f99c5c6a). No dependency on the old DLL or its caches.
// This translation unit is compiled once by nvcc for the kernels and
// once by cl /DMUSE_BINDINGS for the PyTorch entry points. The engine supplies
// all storage. Launches use the current PyTorch stream, including at capture.
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifdef MUSE_BINDINGS
#pragma warning(push)
// PyTorch's optional<int32_t> and compiled_autograd headers narrow size_t.
#pragma warning(disable: 4267)
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#pragma warning(pop)
#else
#include <math_constants.h>
#include <cuda_pipeline.h>
#endif

namespace spec {
using bf = __nv_bfloat16;
using fp16 = __half;
constexpr int D = 6656, FF = 19968, VOCAB = 202048, Q = 4096, HEAD = 128;
constexpr int NORM_THREADS = 512, RMS_CHAINS = 128;
constexpr int DOWN_HALF = FF / 256 / 2;
constexpr int GATE = Q + 4 * HEAD, QKVG = GATE + Q;
constexpr int TILE = 32, PART = 132;  // max, mass, two pad floats, numerator[128]
constexpr int LAYERS = 52;
struct Quant {
    int8_t* codes;
    fp16* scale;
    int* ag;
};
struct Weights {
    const uint8_t* q;
    const fp16* sc;
    const fp16* off;
};

constexpr int WINDOW = 2048, STAGE = 32, STRIDE = WINDOW + STAGE;
constexpr int CANDIDATES = 16;  // narrow stage size and SWA query pass
constexpr int GLOBAL_BATCH = 12;  // two warps per candidate in the wide CTA
constexpr int SPLITS = 128, GTILE = 32;
constexpr int RESIDENT = HEAD / 16;  // one float4 per 16 dimensions and eight heads
constexpr int MAX_CARRY_BYTES = 0;    // retained for the Python API
constexpr int WIDE_GLOBAL_BYTES = 56320;
struct Cache {
    bf *k, *v;                    // BF16 ring or prefix, then STAGE attention rows
    uint4 *kq, *km, *vq, *vm;     // global only, 4 code vectors and one meta vector
    int cap, window, archive;     // logical capacity, BF16 rows, physical Q4 pitch
    bf *ring_k, *ring_v;          // only combined commit kernels need both banks
};
struct Path {
    const int* pos;
    const int* depth;
    const uint32_t* mask;
    const uint16_t* legacy;
};
struct Slots { uint8_t node[STAGE]; };
struct Attention {
    const bf *q, *og;
    Cache kv;
    Path path;
    Quant out;
};
void embed(cudaStream_t, int, const int64_t*, Weights, const float*, bf*, Quant);
void gemm(cudaStream_t, int, Quant, Weights, bf*, int, int, float*);
void set_imma_small_n_warps(int);
int get_imma_small_n_warps();
void set_imma_down_warps(int);
int get_imma_down_warps();
struct ImmaConfig { bool prefetch_w; int large_n_warps, down_split_k; };
void set_imma_v6_config(ImmaConfig);
ImmaConfig get_imma_v6_config();
void residual(cudaStream_t, int, bf*, const bf*, const float*, const float*, Quant, bf*, int);
void swiglu(cudaStream_t, int, const bf*, Quant);
void head(cudaStream_t, int, const bf*, float*, int64_t*, const int*, const int*, bool);

void qkv(cudaStream_t, int, const bf*, const float*, const float*, Cache, bf*, bf*, int);
cudaError_t attend(cudaStream_t, int, Attention, float*, bf*, int);
void commit(cudaStream_t, Cache, const int*, Slots, int);
void commit_gpu(cudaStream_t, Cache, int*, const int*, const int*, int, bool);
void prefill_write(cudaStream_t, Cache, int, int, const bf*, const bf*);
void gather(cudaStream_t, Cache, int, int, int, Path, int, bf*, bf*, int);

#ifndef MUSE_BINDINGS
// Dispatch on the host. No device reads or recompilation on replay.
#define DISPATCH_M(F, ...) \
    switch (m) { \
        case 1: F(1, __VA_ARGS__); break; \
        case 2: F(2, __VA_ARGS__); break; \
        case 4: F(4, __VA_ARGS__); break; \
        case 6: F(6, __VA_ARGS__); break; \
        case 8: F(8, __VA_ARGS__); break; \
        case 12: F(12, __VA_ARGS__); break; \
        case 16: F(16, __VA_ARGS__); break; \
        case 24: F(24, __VA_ARGS__); break; \
        case 32: F(32, __VA_ARGS__); break; \
    }

template<int K>
__device__ __forceinline__ Quant row_at(Quant a, int row) {
    return {a.codes + row * K, a.scale + row, a.ag + row * (K / 256)};
}

constexpr unsigned FULL = 0xffffffffu;
constexpr float MIN_SCALE = 0x1p-24f;

__device__ __forceinline__ float rb(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float rh(float x) {
    return __half2float(__float2half_rn(x));
}
struct alignas(8) B4 {
    bf v[4];
};
__device__ __forceinline__ B4 load4(const bf* p, int i) {
    return reinterpret_cast<const B4*>(p)[i];
}
__device__ __forceinline__ void store4(bf* p, int i, B4 x) {
    reinterpret_cast<B4*>(p)[i] = x;
}
__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

// All lanes get the result. The order for sums is the PyTorch vectorized
// float RMSNorm tree (four adjacent values, 128 threads, 4 warp subtotals).
template<bool Max, int W = 32>
__device__ __forceinline__ float tree(float a) {
    #pragma unroll
    for (int delta = W / 2; delta; delta /= 2) {
        float b = __shfl_xor_sync(FULL, a, delta);
        a = Max ? fmaxf(a, b) : a + b;
    }
    return a;
}

template<int Threads, bool Max>
__device__ __forceinline__ float block_reduce(float x) {
    constexpr int Warps = Threads / 32;
    __shared__ float sums[Warps];
    int lane = threadIdx.x & 31;
    x = tree<Max>(x);
    if (!lane) sums[threadIdx.x >> 5] = x;
    __syncthreads();
    x = sums[lane & (Warps - 1)];
    // Quantization is the only caller and reduces the row maximum once.
    // Its integer warp subtotals use a separate array.
    return tree<Max, Warps>(x);
}

template<int N, int Threads, int Vectors>
__device__ __forceinline__ void quantize(const float (&v)[Vectors][4], Quant dst) {
    // Each warp writes 128 adjacent codes. Two warp sums make one AG.
    static_assert(N % 256 == 0 && Threads % 64 == 0);
    static_assert(Vectors == (N + 4 * Threads - 1) / (4 * Threads));
    __shared__ int sums[N / 128];
    int t = threadIdx.x;
    float a = 0.f;
    #pragma unroll
    for (int j = 0; j < Vectors; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(v[j][i]));
    }
    a = block_reduce<Threads, true>(a);
    fp16 s = __float2half_rn(fmaxf(a * (1.f / 127.f), MIN_SCALE));
    if (t == 0) dst.scale[0] = s;
    // Match Triton's div.full.f32 followed by mul and round-to-nearest-even.
    float inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(1.f), "f"(__half2float(s)));
    #pragma unroll
    for (int j = 0; j < Vectors; ++j) {
        int idx = t + j * Threads;
        if (idx < N / 4) {
            unsigned packed = 0;
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int q = max(-127, min(127, __float2int_rn(v[j][i] * inv)));
                packed |= (unsigned(q) & 255u) << (8 * i);
                sum += q;
            }
            reinterpret_cast<unsigned*>(dst.codes)[idx] = packed;
            sum = __reduce_add_sync(FULL, sum);
            if (!(t & 31)) sums[idx / 32] = sum;
        }
    }
    __syncthreads();
    if (t < N / 256) dst.ag[t] = sums[t * 2] + sums[t * 2 + 1];
}

constexpr int NV = (D/4 + NORM_THREADS - 1) / NORM_THREADS;
static_assert(NV == 4 && D/4 == 13 * RMS_CHAINS);
using Row = B4[NV];

__device__ __forceinline__ float inv_rms(const Row& row, float eps) {
    // Changing the number of FMA chains changes FP32 rounding. Redistribute
    // the original BF16 bits through shared memory for the two RMS reductions.
    // All 16 warps still handle global loads, transforms and quantization.
    __shared__ B4 input[D/4];
    __shared__ float sums[RMS_CHAINS/32];
    int t = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = t + j * NORM_THREADS;
        if (k < D/4) input[k] = row[j];
    }
    __syncthreads();
    if (t < RMS_CHAINS) {
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < D/4/RMS_CHAINS; ++j) {
            B4 src = input[t + j * RMS_CHAINS];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = __bfloat162float(src.v[i]);
                s = fmaf(v, v, s);
            }
        }
        s = tree<false>(s);
        if (!(t & 31)) sums[t >> 5] = s;
    }
    __syncthreads();
    float total = tree<false, RMS_CHAINS/32>(sums[t & 3]);
    // torch 2.10 vectorized RMSNorm divides the reduced sum before adding
    // eps, then uses c10::cuda::compat::rsqrt (rsqrtf for float).
    float mean = __fdiv_rn(total, float(D));
    return rsqrtf(__fadd_rn(mean, eps));
}

__device__ __forceinline__ float4 norm_weight4(const float* weight, int k) {
    if (!(uintptr_t(weight) & 15)) return reinterpret_cast<const float4*>(weight)[k];
    // Legacy callers can pass a dense FP32 slice with a non-vector offset.
    const float* p = weight + k*4;
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void norm_quant(const Row& row, const float* weight, Quant out) {
    // Issue all four independent vector loads ahead of the second RMS tree.
    float4 weights[NV];
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = int(threadIdx.x) + j * NORM_THREADS;
        if (k < D/4) weights[j] = norm_weight4(weight, k);
    }
    float inv = inv_rms(row, 1e-5f);
    float scaled[NV][4] = {};  // the last pass has just four live warps
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = int(threadIdx.x) + j * NORM_THREADS;
        if (k >= D/4) continue;
        float4 w = weights[j];
        float v[] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            scaled[j][i] = rb((__bfloat162float(row[j].v[i]) * inv) * v[i]);
    }
    quantize<D, NORM_THREADS>(scaled, out);
}

template<int M>
__global__ void embedding_kernel(const int64_t* token, Weights w, const float* first,
                                 bf* x, Quant out) {
    int m = blockIdx.x;
    x += m * D;
    out = row_at<D>(out, m);
    int64_t id = token[m];
    if (uint64_t(id) >= VOCAB) return;
    int t = threadIdx.x;
    Row row;
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = t + j * NORM_THREADS;
        if (k >= D/4) continue;
        int group = int(id) * (D / 256) + k / 64;
        unsigned bits = reinterpret_cast<const uint16_t*>(w.q)[int(id) * (D / 4) + k];
        float sc = __half2float(w.sc[group]), off = __half2float(w.off[group]);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            row[j].v[i] = __float2bfloat16_rn((float((bits >> (4 * i)) & 15) + off) * sc);
    }
    float inv = inv_rms(row, 1e-5f);
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = t + j * NORM_THREADS;
        if (k >= D/4) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            row[j].v[i] = __float2bfloat16_rn(__bfloat162float(row[j].v[i]) * inv);
        store4(x, k, row[j]);
    }
    norm_quant(row, first, out);
}

template<int M, bool Capture>
__global__ void residual_kernel(bf* x, const bf* y, const float* post, const float* pre,
                                Quant out, bf* tap, int stride) {
    int m = blockIdx.x;
    x += m * D;
    y += m * D;
    out = row_at<D>(out, m);
    int t = threadIdx.x;
    Row row, skip;
    float4 weights[NV];
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = t + j * NORM_THREADS;
        if (k >= D/4) continue;
        row[j] = load4(y, k);
        skip[j] = load4(x, k);
        weights[j] = norm_weight4(post, k);
    }
    float inv = inv_rms(row, 1e-8f);
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        int k = t + j * NORM_THREADS;
        if (k >= D/4) continue;
        B4 r = skip[j];
        float4 w = weights[j];
        float v[] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = rb((__bfloat162float(row[j].v[i]) * inv) * v[i]);
            r.v[i] = __float2bfloat16_rn(__bfloat162float(r.v[i]) + a);
        }
        row[j] = r;
        store4(x, k, r);
        if constexpr (Capture) store4(tap + m * stride, k, r);
    }
    norm_quant(row, pre, out);
}

template<int M>
__global__ __launch_bounds__(1024) void swiglu_kernel(const bf* gu, Quant out) {
    gu += blockIdx.x * (2 * FF);
    out = row_at<FF>(out, blockIdx.x);
    float row[5][4];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        int k = threadIdx.x + j * 1024;
        if (k < FF / 4) {
            B4 gate = load4(gu, k), up = load4(gu + FF, k);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float g = __bfloat162float(gate.v[i]);
                row[j][i] = rb((g * sigmoid(g)) * __bfloat162float(up.v[i]));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) row[j][i] = 0.f;
        }
    }
    quantize<FF, 1024>(row, out);
}

__device__ __forceinline__ uint4 stream_load(const uint4* p) {
    uint4 r;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ int dot4(unsigned q, unsigned a, int d) {
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(q), "r"(a), "r"(d));
    return d;
}
__device__ __forceinline__ int dot32(uint4 w, uint4 lo, uint4 hi) {
    constexpr unsigned mask = 0x0f0f0f0fu;
    int a = dot4(w.x & mask, lo.x, 0);
    int b = dot4((w.x >> 4) & mask, hi.x, 0);
    a = dot4(w.y & mask, lo.y, a);
    b = dot4((w.y >> 4) & mask, hi.y, b);
    a = dot4(w.z & mask, lo.z, a);
    b = dot4((w.z >> 4) & mask, hi.z, b);
    a = dot4(w.w & mask, lo.w, a);
    b = dot4((w.w >> 4) & mask, hi.w, b);
    return a + b;
}

// Four 8-lane subgroups own adjacent PAIRS of 256-element groups. Each
// subgroup still reads a full aligned 128-byte line per issue. Load both
// weight lines up front and reuse each pair of X vectors across output rows.
template<int Pairs, int Rows, int G>
__device__ __forceinline__ void group_pairs(
        int base, const uint4* q, const __half2* scales, const __half2* offsets,
        const uint4* x, const int2* ag, float (&acc)[Rows]) {
    static_assert(Pairs > 0 && Pairs <= 4 && G % 2 == 0);
    int lane = threadIdx.x & 31, sub = lane >> 3;
    int pair = base + sub;
    int wi = pair * 16 + (lane & 7);
    int xi = pair * 32 + (lane & 7);
    uint4 weights[2][Rows];
    float2 sc[Rows], off[Rows];
    int2 sums;
    if (sub < Pairs) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            weights[0][r] = stream_load(q + r * G * 8 + wi);
            weights[1][r] = stream_load(q + r * G * 8 + wi + 8);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            sc[r] = __half22float2(scales[r * (G / 2) + pair]);
            off[r] = __half22float2(offsets[r * (G / 2) + pair]);
        }
        sums = ag[pair];
    }

    float corrected[2][Rows] = {}, scale[2][Rows] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 lo, hi;
        if (sub < Pairs) {
            const uint4* p = x + xi + j * 16;
            lo = __ldg(p);
            hi = __ldg(p + 8);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int d = sub < Pairs ? dot32(weights[j][r], lo, hi) : 0;
            #pragma unroll
            for (int i = 4; i; i /= 2)
                d += __shfl_down_sync(FULL, d, i, 8);
            if (sub < Pairs) {
                float o = j ? off[r].y : off[r].x;
                corrected[j][r] = fmaf(o, float(j ? sums.y : sums.x), float(d));
                scale[j][r] = j ? sc[r].y : sc[r].x;
            }
        }
    }
    // Triton performs two ordered FMAs per group. The subgroups compute
    // independently but lane zero must visit groups 0,1,2,... in that order.
    #pragma unroll
    for (int g = 0; g < 2 * Pairs; ++g) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float d = corrected[g & 1][r], s = scale[g & 1][r];
            if (g >= 2) {
                d = __shfl_sync(FULL, d, (g >> 1) * 8);
                s = __shfl_sync(FULL, s, (g >> 1) * 8);
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
    }
}

template<int K, int Warps, int Rows>
__global__ __launch_bounds__(Warps * 32) void gemv_kernel(
        const uint4* __restrict__ codes, const fp16* __restrict__ a_sc_ptr,
        const int2* __restrict__ ag, const uint4* __restrict__ q4,
        const __half2* __restrict__ scale, const __half2* __restrict__ offset,
        bf* __restrict__ y) {
    constexpr int G = K / 256, Pairs = G / 2, Main = Pairs / 4 * 4;
    int t = threadIdx.x, row = (blockIdx.x * Warps + (t >> 5)) * Rows;
    float as = __half2float(a_sc_ptr[0]);
    const uint4* w = q4 + row * (K / 32);
    const __half2* sc = scale + row * Pairs;
    const __half2* off = offset + row * Pairs;
    const uint4* x = codes;
    const int2* sums = ag;
    float acc[Rows] = {};
    constexpr int Unroll = K == FF ? 2 : 3;
    #pragma unroll Unroll
    for (int pair = 0; pair < Main; pair += 4)
        group_pairs<4, Rows, G>(pair, w, sc, off, x, sums, acc);
    if constexpr (Pairs > Main)
        group_pairs<Pairs - Main, Rows, G>(Main, w, sc, off, x, sums, acc);
    if (!(t & 31)) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            y[row + r] = __float2bfloat16_rn(acc[r] * as);
    }
}

template<int K, int Warps, int Rows>
static void launch_gemv(cudaStream_t stream, Quant a, Weights w, bf* y, int n) {
    gemv_kernel<K, Warps, Rows><<<n / (Warps * Rows), Warps * 32, 0, stream>>>(
        reinterpret_cast<const uint4*>(a.codes), a.scale, reinterpret_cast<const int2*>(a.ag),
        reinterpret_cast<const uint4*>(w.q), reinterpret_cast<const __half2*>(w.sc),
        reinterpret_cast<const __half2*>(w.off), y);
}

// A subgroup of eight lanes owns one N row. Adjacent subgroups read the
// same activation vectors, so a warp needs only two distinct X lines per
// candidate. Each lane issues exactly one 16-byte streaming load per group.
// A butterfly both reduces the 8 partial dots and distributes the M outputs:
// lane i finishes token i. Only M=2,4,6 use this path.
template<int Count>
__device__ __forceinline__ int distribute(int (&d)[8], int lane) {
    #pragma unroll
    for (int stride = 4; stride; stride >>= 1) {
        #pragma unroll
        for (int i = 0; i < stride && i < Count; ++i) {
            int local = d[i], send = local;
            if (i + stride < Count) {
                int other = d[i + stride];
                send = (lane & stride) ? local : other;
                local = (lane & stride) ? other : local;
            }
            d[i] = local + __shfl_xor_sync(FULL, send, stride, 8);
        }
    }
    return d[0];
}

// One copy of the next pair of activation groups per CTA. Each warp
// transfers an entire candidate's 512 codes, in four aligned 128-byte lines.
template<int M>
struct ActivationPair {
    uint4 codes[M][2][16];
    int2 sums[M];
};

template<int K, int M>
__device__ __forceinline__ void stage_pair(ActivationPair<M>& tile, int g,
        const uint4* codes, const int* ag) {
    unsigned t = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < M; i += 4) {
        unsigned row = i + (t >> 5);
        if (i + 4 <= M || row < M) {
            // Keep the power-of-two row stride as a constant displacement.
            // For D and FF a single multiply-add uses fewer address registers.
            const uint4* src;
            if constexpr (K == Q)
                src = codes + (t >> 5) * (K / 16) + 16 * g + (t & 31) + i * (K / 16);
            else
                src = codes + row * (K / 16) + 16 * g + (t & 31);
            __pipeline_memcpy_async(&tile.codes[row][(t >> 4) & 1][t & 15], src, 16);
        }
    }
    if (t < M)
        __pipeline_memcpy_async(&tile.sums[t], ag + t * (K / 256) + g, 8);
    __pipeline_commit();
}

template<int J, int M>
__device__ __forceinline__ float group_dot(uint4 w, int lane, float sc, float off,
        const ActivationPair<M>& tile, float acc) {
    constexpr unsigned mask = 0x0f0f0f0fu;
    uint4 lo = make_uint4(w.x & mask, w.y & mask, w.z & mask, w.w & mask);
    uint4 hi = make_uint4((w.x >> 4) & mask, (w.y >> 4) & mask,
                          (w.z >> 4) & mask, (w.w >> 4) & mask);
    int d[8] = {};
    int2 sums = tile.sums[lane < M ? lane : 0];
    int sum = J ? sums.y : sums.x;
    #pragma unroll
    for (int i = 0; i < M; ++i) {
        const uint4* x = tile.codes[i][J] + lane;
        uint4 a = x[0], b = x[8];
        int dot = dot4(lo.x, a.x, 0);
        dot = dot4(lo.y, a.y, dot);
        dot = dot4(lo.z, a.z, dot);
        dot = dot4(lo.w, a.w, dot);
        dot = dot4(hi.x, b.x, dot);
        dot = dot4(hi.y, b.y, dot);
        dot = dot4(hi.z, b.z, dot);
        d[i] = dot4(hi.w, b.w, dot);
    }
    int result = distribute<M>(d, lane);
    float corrected = fmaf(off, float(sum), float(result));
    return fmaf(sc, corrected, acc);
}

template<int K, int M>
__global__ __launch_bounds__(128, 8) void gemm_kernel(
        const uint4* __restrict__ codes, const fp16* __restrict__ a_sc,
        const int* __restrict__ ag, const uint4* __restrict__ q4,
        const __half2* __restrict__ scale, const __half2* __restrict__ offset,
        bf* __restrict__ y, int n) {
    static_assert(M == 2 || M == 4 || M == 6);
    constexpr int G = K / 256;
    __shared__ ActivationPair<M> tiles[2];
    __shared__ float results[M][20];
    int lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    float acc = 0.f;
    stage_pair<K>(tiles[0], 0, codes, ag);
    #pragma unroll 1
    for (int g = 0; g < G; g += 2) {
        int buf = (g >> 1) & 1;
        int idx = row * G + g;
        uint4 w0 = stream_load(q4 + idx * 8 + lane);
        uint4 w1 = stream_load(q4 + idx * 8 + lane + 8);
        float2 sc = __half22float2(scale[idx / 2]);
        float2 off = __half22float2(offset[idx / 2]);
        __pipeline_wait_prior(0);
        // Publish this pair and retire all reads of the previous one.
        __syncthreads();
        if (g + 2 < G) stage_pair<K>(tiles[buf ^ 1], g + 2, codes, ag);
        acc = group_dot<0>(w0, lane, sc.x, off.x, tiles[buf], acc);
        acc = group_dot<1>(w1, lane, sc.y, off.y, tiles[buf], acc);
    }
    // A stride of 20 maps the warp's 8 candidates x 4 rows to 32 banks.
    if (lane < M) results[lane][threadIdx.x >> 3] = acc * __half2float(a_sc[lane]);
    __syncthreads();
    int m = threadIdx.x >> 4, r = threadIdx.x & 15;
    if (m < M) y[m * n + blockIdx.x * 16 + r] = __float2bfloat16_rn(results[m][r]);
}

// A = 16 tokens, B = 8 output rows. This orientation bounds each lane
// at two int4 and two float4 accumulators even for 32 tokens. All warps
// share the same code tile. The xor places adjacent tokens in disjoint
// sets of 16 banks for each eight-lane LDS.128 transaction.
template<int M>
struct ActivationGroup {
    uint4 codes[M][16];
    int sums[M];
};

template<int K, int Warps, int M>
__device__ __forceinline__ void stage_group(ActivationGroup<M>& tile, unsigned g,
        const uint4* codes, const int* ag) {
    constexpr unsigned Step = Warps * 2;
    unsigned t = threadIdx.x, col = t & 15;
    unsigned start = (t >> 4) * (K / 16) + 16*g + col;
    #pragma unroll
    for (unsigned i = 0; i < M; i += Step) {
        unsigned m = i + (t >> 4);
        if (i + Step <= M || m < M)
            __pipeline_memcpy_async(&tile.codes[m][col ^ ((m & 1) << 2)],
                                    codes + (start + i * (K / 16)), 16);
    }
    if (t < M) __pipeline_memcpy_async(&tile.sums[t], ag + (t * (K / 256) + g), 4);
    __pipeline_commit();
}

__device__ __forceinline__ unsigned center4(unsigned w) {
    // Each byte is at most 0x87 before the xor. No cross-byte carries.
    return ((w & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ void imma32(int4& d, unsigned x0, unsigned x1,
        unsigned x2, unsigned x3, unsigned w0, unsigned w1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(w0), "r"(w1));
}

__device__ __forceinline__ float corrected(int d, int sum, float off) {
    int exact = d + 8 * sum;
    return fmaf(off, float(sum), float(exact));
}

// Split-K cannot add two independently rounded partial sums. Slice zero
// holds the prefix accumulator. The remaining slices hold the corrected
// operands for the suffix, in order, before their outer FMA. Each warp
// writes adjacent pairs in [slice, N/8, M, 8] order.
template<int M>
__device__ __forceinline__ void save_pair(float* scratch, int slice, int first, int m, int c,
                                           float x, float y) {
    int pair = ((slice * (D/8) + first/8) * M + m) * 4 + c;
    reinterpret_cast<float2*>(scratch)[pair] = make_float2(x, y);
}

template<int M>
__global__ __launch_bounds__(256) void finish_down_kernel(
        const float2* __restrict__ scratch, const fp16* __restrict__ scale,
        const fp16* __restrict__ a_sc, bf* __restrict__ y) {
    constexpr int G = FF / 256, Pairs = M * D / 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Pairs) return;
    int m = (i / 4) % M, col = (i / (4*M)) * 8 + (i & 3) * 2;
    float2 a = scratch[i];
    #pragma unroll 3
    for (int j = 0; j < DOWN_HALF; ++j) {
        float2 x = scratch[(1 + j) * Pairs + i];
        int k = col * G + DOWN_HALF + j;
        a.x = fmaf(float(scale[k]), x.x, a.x);
        a.y = fmaf(float(scale[k + G]), x.y, a.y);
    }
    float sc = float(a_sc[m]);
    *reinterpret_cast<__nv_bfloat162*>(y + m * D + col) = __floats2bfloat162_rn(a.x * sc, a.y * sc);
}

struct WeightGroup { uint4 lo, hi; };
__device__ __forceinline__ WeightGroup read_weights(const uint4* src) {
    return {stream_load(src), stream_load(src + 4)};
}

// Preserve the original 64-register budget for plain IMMA. Two candidate
// passes need more room for lookahead or the ordered suffix workspace.
template<int K, int M, int Warps, bool Prefetch, bool Split>
__global__ __maxnreg__((!Prefetch && !Split) ? 64 : M > 16 ? 80 : (Prefetch && Split) ? 72 : 64)
void imma_gemm_kernel(
        const uint4* __restrict__ codes, const fp16* __restrict__ a_sc,
        const int* __restrict__ ag, const uint4* __restrict__ q4,
        const fp16* __restrict__ scale, const fp16* __restrict__ offset,
        bf* __restrict__ y, int n, float* __restrict__ scratch) {
    constexpr int G = K / 256, Passes = (M + 15) / 16;
    static_assert(!Split || (K == FF && G == 2 * DOWN_HALF));
    constexpr int Groups = Split ? DOWN_HALF : G;
    int begin = Split ? blockIdx.y * Groups : 0;
    __shared__ ActivationGroup<M> tiles[2];
    int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    int first = (blockIdx.x * Warps + (threadIdx.x >> 5)) * 8;
    // The public API also accepts odd multiples of 16 output rows.
    // Tail warps participate in staging and barriers, but never store.
    int row = first < n ? first : 0;
    float4 acc[Passes] = {};
    stage_group<K, Warps>(tiles[0], begin, codes, ag);
    [[maybe_unused]] WeightGroup pending;
    if constexpr (Prefetch) pending = read_weights(q4 + ((row + r)*G + begin)*8 + c);
    #pragma unroll 1
    for (int step = 0; step < Groups; ++step) {
        int g = begin + step;
        const uint4* src = q4 + ((row + r)*G + g)*8 + c;
        WeightGroup w;
        if constexpr (Prefetch) {
            w = pending;
            if (step + 1 < Groups) pending = read_weights(src + 8);
        } else {
            w = read_weights(src);
        }
        int j = (row + 2*c)*G + g;
        float sc0 = float(scale[j]), sc1 = float(scale[j + G]);
        float off0 = float(offset[j]), off1 = float(offset[j + G]);
        int buf = step & 1;
        __pipeline_wait_prior(0);
        __syncthreads();
        if (step + 1 < Groups) stage_group<K, Warps>(tiles[buf ^ 1], g + 1, codes, ag);
        const auto& tile = tiles[buf];
        int4 d[Passes] = {};
        // A common K permutation avoids a transpose. Four lanes each
        // consume 16 contiguous bytes, in two k32 steps. The two loads
        // cover [0,128) and the high nibbles encode [128,256).
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int shift = (h >> 1) * 4;
            uint4 v = (h & 1) ? w.hi : w.lo;
            unsigned b0 = center4(v.x >> shift), b1 = center4(v.y >> shift);
            unsigned b2 = center4(v.z >> shift), b3 = center4(v.w >> shift);
            int col = (4*h + c) ^ ((r & 1) << 2);
            #pragma unroll
            for (int i = 0; i < Passes; ++i) {
                int m = 16*i + r;
                uint4 a = tile.codes[m][col];
                // Incomplete fragments duplicate a live row. Its extra
                // results are independent and suppressed in the epilogue.
                uint4 b = tile.codes[m + 8 < M ? m + 8 : m][col];
                imma32(d[i], a.x, b.x, a.y, b.y, b0, b1);
                imma32(d[i], a.z, b.z, a.w, b.w, b2, b3);
            }
        }
        #pragma unroll
        for (int i = 0; i < Passes; ++i) {
            int m = 16*i + r;
            int a = tile.sums[m], b = tile.sums[m + 8 < M ? m + 8 : m];
            if constexpr (Split) {
                if (begin) {
                    save_pair<M>(scratch, step + 1, first, m, c,
                                 corrected(d[i].x, a, off0), corrected(d[i].y, a, off1));
                    if (m + 8 < M) save_pair<M>(scratch, step + 1, first, m + 8, c,
                                                 corrected(d[i].z, b, off0), corrected(d[i].w, b, off1));
                    continue;
                }
            }
            acc[i].x = fmaf(sc0, corrected(d[i].x, a, off0), acc[i].x);
            acc[i].y = fmaf(sc1, corrected(d[i].y, a, off1), acc[i].y);
            if (16*i + 8 < M) {
                acc[i].z = fmaf(sc0, corrected(d[i].z, b, off0), acc[i].z);
                acc[i].w = fmaf(sc1, corrected(d[i].w, b, off1), acc[i].w);
            }
        }
    }
    if (first >= n) return;
    if constexpr (Split) {
        // D is divisible by every supported CTA width, so no tail warps.
        static_assert(D % (Warps * 8) == 0);
        if (!begin) {
            #pragma unroll
            for (int i = 0; i < Passes; ++i) {
                int m = 16*i + r;
                save_pair<M>(scratch, 0, first, m, c, acc[i].x, acc[i].y);
                if (m + 8 < M) save_pair<M>(scratch, 0, first, m + 8, c, acc[i].z, acc[i].w);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < Passes; ++i) {
            int m = 16*i + r;
            auto* dst = reinterpret_cast<__nv_bfloat162*>(y + m*n + first + 2*c);
            float a = float(a_sc[m]);
            *dst = __floats2bfloat162_rn(acc[i].x * a, acc[i].y * a);
            if (m + 8 < M) {
                float b = float(a_sc[m + 8]);
                dst[4*n] = __floats2bfloat162_rn(acc[i].z * b, acc[i].w * b);
            }
        }
    }
}

// Host dispatch only. Pybind holds the GIL. Graphs retain the selected
// specialization until recaptured.
static int small_n_warps = 4;
static int down_warps = 0;  // 0 inherits the small-N selector
static ImmaConfig config{true, 4, 1};
void set_imma_small_n_warps(int count) { small_n_warps = count; }
int get_imma_small_n_warps() { return small_n_warps; }
void set_imma_down_warps(int count) { down_warps = count; }
int get_imma_down_warps() { return down_warps; }
void set_imma_v6_config(ImmaConfig value) { config = value; }
ImmaConfig get_imma_v6_config() { return config; }

template<int K, int M, int Warps, bool Split>
static void launch_imma_variant(cudaStream_t s, Quant a, Weights w, bf* y, int n, float* scratch) {
    constexpr int Rows = 8 * Warps;
    dim3 grid((n + Rows - 1) / Rows, Split ? 2 : 1);
    const auto* codes = reinterpret_cast<const uint4*>(a.codes);
    const auto* q = reinterpret_cast<const uint4*>(w.q);
    if (config.prefetch_w)
        imma_gemm_kernel<K, M, Warps, true, Split><<<grid, Warps*32, 0, s>>>(
            codes, a.scale, a.ag, q, w.sc, w.off, y, n, scratch);
    else
        imma_gemm_kernel<K, M, Warps, false, Split><<<grid, Warps*32, 0, s>>>(
            codes, a.scale, a.ag, q, w.sc, w.off, y, n, scratch);
    if constexpr (Split) {
        finish_down_kernel<M><<<(M*D/2 + 255)/256, 256, 0, s>>>(
            reinterpret_cast<const float2*>(scratch), w.sc, a.scale, y);
    }
}

template<int K, int M, int Warps>
static void launch_imma(cudaStream_t s, Quant a, Weights w, bf* y, int n, float* scratch) {
    if constexpr (K == FF) {
        if (n == D && scratch && config.down_split_k == 2)
            return launch_imma_variant<K, M, Warps, true>(s, a, w, y, n, scratch);
    }
    launch_imma_variant<K, M, Warps, false>(s, a, w, y, n, nullptr);
}

template<int M, int K>
static void launch_gemm(cudaStream_t s, Quant a, Weights w, bf* y, int n, float* scratch) {
    if constexpr (M == 1) {
        // Tuned M=1 dispatch, including the D-wide, pre-gathered draft head.
        if constexpr (K == Q) launch_gemv<Q, 8, 2>(s, a, w, y, n);
        else if (K == D && n == FF * 2) launch_gemv<D, 4, 1>(s, a, w, y, n);
        else launch_gemv<K, 8, 1>(s, a, w, y, n);
    } else if constexpr (M >= 8) {
        if constexpr (K == D) {
            if (n > QKVG && config.large_n_warps == 8)
                return launch_imma<K, M, 8>(s, a, w, y, n, nullptr);
        }
        int warps = n <= QKVG ? small_n_warps : 4;
        if constexpr (K == FF) {
            if (n == D && down_warps) warps = down_warps;
        }
        switch (warps) {
            case 1: launch_imma<K, M, 1>(s, a, w, y, n, scratch); break;
            case 2: launch_imma<K, M, 2>(s, a, w, y, n, scratch); break;
            default: launch_imma<K, M, 4>(s, a, w, y, n, scratch); break;
        }
    } else {
        gemm_kernel<K, M><<<n / 16, 128, 0, s>>>(
            reinterpret_cast<const uint4*>(a.codes), a.scale, a.ag,
            reinterpret_cast<const uint4*>(w.q), reinterpret_cast<const __half2*>(w.sc),
            reinterpret_cast<const __half2*>(w.off), y, n);
    }
}

template<int M>
static void dispatch_k(cudaStream_t s, Quant a, Weights w, bf* y, int n, int k, float* scratch) {
    if (k == D) launch_gemm<M, D>(s, a, w, y, n, scratch);
    else if (k == Q) launch_gemm<M, Q>(s, a, w, y, n, scratch);
    else launch_gemm<M, FF>(s, a, w, y, n, scratch);
}

void gemm(cudaStream_t s, int m, Quant a, Weights w, bf* y, int n, int k, float* scratch) {
#define GEMM(M, ...) dispatch_k<M>(__VA_ARGS__)
    DISPATCH_M(GEMM, s, a, w, y, n, k, scratch);
#undef GEMM
}


// Each lane owns four adjacent values. Eight lanes agree on one FP16
// scale/offset pair, which is rounded BEFORE computing the integer codes.
// Codes use the canonical even-low, odd-high format (not the linear weights').
struct Encoded4 {
    unsigned word;
    float sc, off;
};
__device__ __forceinline__ Encoded4 encode4(B4 data) {
    float a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = float(data.v[i]);
    float low = fminf(fminf(a[0], a[1]), fminf(a[2], a[3]));
    float high = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
    low = -tree<true, 8>(-low);
    high = tree<true, 8>(high);
    float span = high > low ? high - low : fabsf(high);
    float sc = rh(fmaxf(span * (1.f / 15.f), MIN_SCALE));
    float off = rh(__fdiv_rn(low, sc));
    unsigned word = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float code = fminf(15.f, fmaxf(0.f, rintf(__fdiv_rn(a[i], sc) - off)));
        word |= unsigned(code) << (4 * i);
    }
    return {word, sc, off};
}

__device__ __forceinline__ Encoded4 pack32(B4 data, uint4* q, uint4* meta, int row) {
    Encoded4 enc = encode4(data);
    int lane = threadIdx.x & 31;
    reinterpret_cast<uint16_t*>(q)[row * 32 + lane] = uint16_t(enc.word);
    if ((lane & 7) == 0) {
        fp16* z = reinterpret_cast<fp16*>(meta + row) + (lane >> 3);
        z[0] = __float2half_rn(enc.sc);
        z[4] = __float2half_rn(enc.off);
    }
    return enc;
}

__device__ __forceinline__ B4 unpack4(unsigned word, float sc, float off) {
    B4 out;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        out.v[i] = __float2bfloat16_rn((float((word >> (4*i)) & 15u) + off) * sc);
    return out;
}

// Only hybrid staging needs a separate archived view for strict ancestors.
__device__ __forceinline__ B4 committed4(B4 data) {
    Encoded4 enc = encode4(data);
    return unpack4(enc.word, enc.sc, enc.off);
}

// cos/sin are [M,64] prepared once from GPU position + logical depths.
// Verification never writes to a live prefix, even at full capacity.
template<bool Global>
__global__ void qkv_cache_262k_m_b1_kernel(const bf* qkvg, const float* cos, const float* sin,
                                            Cache kv, bf* q, bf* og, int og_stride = Q) {
    int m = blockIdx.y, slot = kv.window + m;
    qkvg += m * QKVG;
    int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    B4 data = load4(qkvg, h * 32 + lane);
    if (h >= 36) {
        store4(og + m * og_stride, (h - 36) * 32 + lane, data);
        return;
    }
    float a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = __bfloat162float(data.v[i]);
    if (h < 34) {
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) ss = fmaf(a[i], a[i], ss);
        float inv = rsqrtf(__fadd_rn(__fdiv_rn(tree<false>(ss), float(HEAD)), 1e-5f));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = rb(a[i] * inv);
            if (h < 32) a[i] = rb(a[i] * 3.87f);
        }
        if constexpr (!Global) {
            // The reference materializes both products before its add/subtract.
            int base = m * 64 + (lane & 15) * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float other = __shfl_xor_sync(FULL, a[i], 16);
                float co = cos[base + i], si = sin[base + i];
                float c = __fmul_rn(a[i], co);
                float s = __fmul_rn(other, si);
                a[i] = lane < 16 ? c - s : c + s;
            }
        }
    }
    int row = (h & 1) * (kv.window + STAGE) + slot;
    #pragma unroll
    for (int i = 0; i < 4; ++i) data.v[i] = __float2bfloat16_rn(a[i]);
    if (h < 32) {
        store4(q + m * Q, h * 32 + lane, data);
        return;
    }
    bool value = h >= 34;
    if constexpr (Global) {
        if (kv.window == 0) {
            // Keep the original encoding for commit. BF16 rounding can change
            // the group extrema, so repacking the attention row is lossy.
            int packed = (h & 1) * kv.archive + kv.cap + m;
            Encoded4 enc = pack32(data, value ? kv.vq : kv.kq, value ? kv.vm : kv.km, packed);
            data = unpack4(enc.word, enc.sc, enc.off);
        }
    }
    store4(value ? kv.v : kv.k, row * 32 + lane, data);
}
void qkv(cudaStream_t s, int m, const bf* r, const float* c, const float* sn,
         Cache kv, bf* q, bf* og, int og_stride) {
    dim3 grid(og ? 17 : 9, m);
    if (kv.kq) qkv_cache_262k_m_b1_kernel<true><<<grid, 128, 0, s>>>(r, c, sn, kv, q, og, og_stride);
    else qkv_cache_262k_m_b1_kernel<false><<<grid, 128, 0, s>>>(r, c, sn, kv, q, og, og_stride);
}

__device__ __forceinline__ void confirm_global(Cache kv, int bank, int pos, bool value, B4 data) {
    if (pos < kv.window) {
        int row = bank * (kv.window + STAGE) + pos;
        store4(value ? kv.v : kv.k, row * 32 + (threadIdx.x & 31), data);
    } else {
        int row = bank * kv.archive + (pos - kv.window);
        pack32(data, value ? kv.vq : kv.kq, value ? kv.vm : kv.km, row);
    }
}

__global__ void prefill_write_q4_kv_b1_kernel(Cache kv, int p, int n, const bf* k, const bf* v) {
    int i = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n) return;
    int h = blockIdx.y;
    bool value = blockIdx.z;
    B4 data = load4(value ? v : k, (h * n + i) * 32 + lane);
    if (kv.kq) {
        confirm_global(kv, h, p+i, value, data);
    } else {
        // Do this only after the chunk has consumed the previous window.
        store4(value ? kv.v : kv.k, (h * STRIDE + ((p+i) & 2047)) * 32 + lane, data);
    }
}

void prefill_write(cudaStream_t s, Cache kv, int p, int n, const bf* k, const bf* v) {
    prefill_write_q4_kv_b1_kernel<<<dim3((n+3)/4, 2, 2), 128, 0, s>>>(kv, p, n, k, v);
}

// Each block owns one layer/head/bank. Confirmed and staged ranges
// are disjoint even across a wrap and a full 32-slot commit.
__device__ __forceinline__ void copy_slot(Cache kv, int p, int dst, int src) {
    int lane = threadIdx.x & 31;
    int bank = blockIdx.x;
    bool value = blockIdx.y;
    if (bank < 39 * 2) {
        bf* data = (value ? kv.ring_v : kv.ring_k) + bank * STRIDE * HEAD;
        store4(data, ((p + dst) & 2047) * 32 + lane, load4(data, (WINDOW + src) * 32 + lane));
    } else {
        int h = bank - 39 * 2;
        if (kv.window == 0) {
            // Four code vectors and one metadata vector per accepted K or V.
            int from = h * kv.archive + kv.cap + src;
            int to = h * kv.archive + p + dst;
            uint4* q = value ? kv.vq : kv.kq;
            uint4* meta = value ? kv.vm : kv.km;
            if (lane < 4) q[to * 4 + lane] = q[from * 4 + lane];
            if (lane == 0) meta[to] = meta[from];
            return;
        }
        int from = h * (kv.window + STAGE) + kv.window + src;
        confirm_global(kv, h, p + dst, value, load4(value ? kv.v : kv.k, from * 32 + lane));
    }
}
__global__ void kv_commit_262k_b1_kernel(Cache kv, const int* pos,
        const __grid_constant__ Slots slots, int count) {
    int p = *pos, dst = threadIdx.x >> 5;
    if (dst < count && p >= 0 && p <= kv.cap - count)
        copy_slot(kv, p, dst, slots.node[dst]);
}
void commit(cudaStream_t s, Cache kv, const int* pos, Slots slots, int n) {
    kv_commit_262k_b1_kernel<<<dim3(LAYERS*2, 2), 32*n, 0, s>>>(kv, pos, slots, n);
}

// The slot vector is a trusted path. Reject the entire operation on a
// bounds error, including in the final warp that advances the position.
__device__ __forceinline__ bool valid_commit(int p, int cap, const int* slots, int count, int size) {
    if (count <= 0 || count > size || count > STAGE || p < 0 || p > cap - count) return false;
    int t = threadIdx.x;
    return !__syncthreads_or(t < count && unsigned(slots[t]) >= STAGE);
}
__global__ void kv_commit_262k_gpu_b1_kernel(Cache kv, const int* pos,
        const int* slots, const int* count_ptr, int size) {
    int p = *pos, count = *count_ptr, dst = threadIdx.x >> 5;
    if (valid_commit(p, kv.cap, slots, count, size) && dst < count)
        copy_slot(kv, p, dst, slots[dst]);
}
__global__ void advance_position_kernel(int* pos, int cap, const int* slots,
        const int* count_ptr, int size) {
    int p = *pos, count = *count_ptr;
    if (valid_commit(p, cap, slots, count, size) && !threadIdx.x) *pos = p + count;
}
void commit_gpu(cudaStream_t s, Cache kv, int* pos, const int* slots,
        const int* count, int size, bool advance) {
    if (!size) return;
    kv_commit_262k_gpu_b1_kernel<<<dim3(LAYERS*2, 2), 32*size, 0, s>>>(kv, pos, slots, count, size);
    // A separate same-stream launch orders the write after *every* bank.
    if (advance) advance_position_kernel<<<1, 32, 0, s>>>(pos, kv.cap, slots, count, size);
}

__device__ __forceinline__ unsigned path_bits(Path path, int row) {
    return path.legacy ? unsigned(path.legacy[row]) : path.mask[row];
}

__device__ __forceinline__ int path_slot(Path path, int m, int logical, int p, int count, Cache kv) {
    if (logical < p) return kv.kq ? logical : (logical & 2047);
    int lane = threadIdx.x & 31;
    bool member = lane < count && ((path_bits(path, m) >> lane) & 1u);
    int depth = member ? path.depth[lane] : -1;
    unsigned selected = __ballot_sync(FULL, depth == logical - p);
    return selected ? kv.window + __ffs(selected) - 1 : -1;
}

// Bounded contiguous gather for eager SDPA and packed-cache diagnostics.
// Positions older than the ring read as zero and are masked by the caller.
__global__ void gather_kernel(Cache kv, int start, int n, int p, Path path, int m,
                              bf* k, bf* v, int count) {
    int i = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n) return;
    int logical = start + i;
    int slot = path_slot(path, m, logical, p, count, kv);
    int h = blockIdx.y;
    bool value = blockIdx.z;
    B4 data{{bf(0.f), bf(0.f), bf(0.f), bf(0.f)}};
    if (kv.kq && logical < p && logical >= kv.window) {
        int row = h * kv.archive + logical - kv.window;
        unsigned word = reinterpret_cast<const uint16_t*>(value ? kv.vq : kv.kq)[row*32+lane];
        const fp16* z = reinterpret_cast<const fp16*>((value ? kv.vm : kv.km) + row) + (lane >> 3);
        data = unpack4(word, float(z[0]), float(z[4]));
    } else if (slot >= 0 && (kv.kq || logical >= p - WINDOW)) {
        int row = h * (kv.window + STAGE) + slot;
        data = load4(value ? kv.v : kv.k, row * 32 + lane);
        if (kv.kq && kv.window > 0 && logical >= kv.window && logical >= p && logical < p + path.depth[m])
            data = committed4(data);
    }
    store4(value ? v : k, (h * n + i) * 32 + lane, data);
}
void gather(cudaStream_t s, Cache kv, int start, int n, int p, Path path, int m,
            bf* k, bf* v, int count) {
    gather_kernel<<<dim3((n+3)/4, 2, 2), 128, 0, s>>>(kv, start, n, p, path, m, k, v, count);
}

// Global splits stripe absolute 32-token tiles. SWA split s always owns
// ring slots [32*s,32*s+32). Committing an ancestor changes its source
// address, never its MMA operand, reduction group or position in the merge.
constexpr int SWA_SPLITS = WINDOW / TILE;
static_assert(GTILE == 32 && TILE == 32 && STAGE == 2 * CANDIDATES);
template<bool Global, int MaxStage>
struct Tile {
    static constexpr int Rows = Global ? GTILE : TILE;
    static constexpr int Staging = Global ? 2 * Rows : Rows;
    // A 16-byte skew gives each of the 8 rows of an LDSM its own four banks.
    uint4 k[Staging + MaxStage][17], v[Staging + MaxStage][17];
    int path[MaxStage][MaxStage];
};
static_assert(sizeof(Tile<true, 16>) == 44544 && sizeof(Tile<true, 32>) == WIDE_GLOBAL_BYTES);
static_assert(sizeof(Tile<false, 16>) == 27136 && sizeof(Tile<false, 32>) == 38912);

__device__ __forceinline__ uint4 unpack8(unsigned bits, float sc, float off) {
    uint4 out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = (float((bits >> (8*i)) & 15u) + off) * sc;
        float y = (float((bits >> (8*i+4)) & 15u) + off) * sc;
        reinterpret_cast<__nv_bfloat162*>(&out)[i] = __floats2bfloat162_rn(x, y);
    }
    return out;
}

// One lane streams a full 32-element quantization group. Four lanes
// coalesce the code row and read the same 16-byte scale/offset sector.
struct PackedGroup {
    uint4 codes;
    float scale, offset;
};
__device__ __forceinline__ PackedGroup read_group(Cache kv, int row, bool value, int group) {
    uint4 codes = stream_load((value ? kv.vq : kv.kq) + row * 4 + group);
    uint4 meta = stream_load((value ? kv.vm : kv.km) + row);
    unsigned sc = group & 2 ? meta.y : meta.x;
    unsigned off = group & 2 ? meta.w : meta.z;
    int shift = (group & 1) * 16;
    return {codes, float(__ushort_as_half(sc >> shift)), float(__ushort_as_half(off >> shift))};
}

__device__ __forceinline__ void decode_group(uint4* dst, PackedGroup data, bool value) {
    // Reorder K pairs to match a single contiguous uint2 query load per
    // head and lane. Within each 16 columns both operands use 0,2,4,6,
    // 1,3,5,7 in units of BF16 pairs. V keeps the original channel order.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned x = j ? data.codes.z : data.codes.x;
        unsigned y = j ? data.codes.w : data.codes.y;
        dst[j*2] = unpack8(value ? x : __byte_perm(x, y, 0x6420), data.scale, data.offset);
        dst[j*2+1] = unpack8(value ? y : __byte_perm(x, y, 0x7531), data.scale, data.offset);
    }
}

// Match decode_group's BF16 pair permutation without any floating point math.
__device__ __forceinline__ void store_node(uint4* dst, B4 data, bool value, int lane) {
    if (value) {
        reinterpret_cast<B4*>(dst)[lane] = data;
    } else {
        unsigned* pairs = reinterpret_cast<unsigned*>(dst) + (lane >> 2) * 8 + (lane & 3);
        uint2 bits = *reinterpret_cast<uint2*>(&data);
        pairs[0] = bits.x;
        pairs[4] = bits.y;
    }
}

template<bool Global, int MaxStage>
__device__ __forceinline__ void stage_nodes(Tile<Global, MaxStage>& tile, Attention a,
                                            int p, int m, int split) {
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    constexpr int Splits = Global ? SPLITS : SWA_SPLITS;
    int first = (p / TILE) % Splits;
    if (split != first && split != ((p + m - 1) / TILE) % Splits) return;
    // Map logical depth to an absolute shared row. Both query passes can
    // refer to a node anywhere in the full tree, including bit 31.
    int warps = blockDim.x >> 5;
    for (int candidate = warp; candidate < m; candidate += warps) {
        if (lane < m) tile.path[candidate][lane] = tile.Staging + candidate;
        __syncwarp();
        if (lane < m && (path_bits(a.path, candidate) & (1u << lane))) {
            int d = a.path.depth[lane];
            bool archived = Global && a.kv.window > 0 && lane != candidate && p + d >= a.kv.window;
            if (unsigned(d) < unsigned(m))
                tile.path[candidate][d] = (archived ? GTILE : tile.Staging) + lane;
        }
    }
    if constexpr (Global) {
        for (int i = warp; i < m * 2; i += warps) {
            int node = i >> 1, d = a.path.depth[node];
            if (((p + d) / GTILE) % SPLITS != split) continue;
            bool value = i & 1;
            int row = blockIdx.y * (a.kv.window + STAGE) + a.kv.window + node;
            B4 data = load4(value ? a.kv.v : a.kv.k, row * 32 + lane);
            auto rows = value ? tile.v : tile.k;
            store_node(rows[tile.Staging + node], data, value, lane);
            // Pure Q4 uses the same decoded staging row for self and ancestors.
            if (a.kv.window > 0 && p + d >= a.kv.window && d + 1 < m)
                store_node(rows[GTILE + node], committed4(data), value, lane);
        }
    } else {
        for (int node = warp; node < m; node += warps) {
            if (((p + a.path.depth[node]) / TILE) % SWA_SPLITS != split) continue;
            bool value = lane & 16;
            int row = blockIdx.y * STRIDE + WINDOW + node;
            uint4* dst = value ? tile.v[TILE + node] : tile.k[TILE + node];
            dst[lane & 15] = stream_load(reinterpret_cast<const uint4*>(value ? a.kv.v : a.kv.k)
                                          + row * 16 + (lane & 15));
        }
    }
}

// Eight producer warps decode one K/V tile. Publishing it also retires the
// preceding buffer. Staged nodes have separate rows, including on the last tile.
template<int MaxStage>
__device__ __forceinline__ void read_tile(Tile<true, MaxStage>& tile, Cache kv, int base, int p, int buf) {
    // Materialize the producer index here so the K/V base pointers do
    // not stay live through both MMA loops at 1024 threads per block.
    unsigned t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    if (base < kv.window) {
        for (unsigned i = t; i < 512; i += blockDim.x) {
            int row = i >> 4, col = (i & 7) * 2;
            if (base + row >= p) continue;
            bool value = i & 8;
            int r = blockIdx.y * (kv.window + STAGE) + base + row;
            auto src = reinterpret_cast<const uint4*>(value ? kv.v : kv.k) + r * 16 + col;
            uint4 x = stream_load(src), y = stream_load(src + 1);
            if (value) {
                tile.v[buf + row][col] = x;
                tile.v[buf + row][col+1] = y;
            } else {
                tile.k[buf + row][col] = make_uint4(x.x, x.z, y.x, y.z);
                tile.k[buf + row][col+1] = make_uint4(x.y, x.w, y.y, y.w);
            }
        }
    } else {
        int row = (t >> 2) & 31, group = t & 3;
        bool value = t & 128;
        if (t < 256 && base + row < p) {
            int r = blockIdx.y * kv.archive + (base - kv.window) + row;
            PackedGroup data = read_group(kv, r, value, group);
            decode_group((value ? tile.v[buf + row] : tile.k[buf + row]) + group * 4, data, value);
        }
    }
}

// K is loaded in blocks of eight rows of eight BF16 values. Transposing V
// with LDSM makes its reduction dimension run over tokens instead.
template<bool Transpose>
__device__ __forceinline__ uint4 matrix4(const uint4* row) {
    unsigned addr = unsigned(__cvta_generic_to_shared(row));
    uint4 x;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(addr) : "memory");
    }
    return x;
}

__device__ __forceinline__ void mma16(float4& d, uint4 a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned bf_pair(float x, float y) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bits) : "f"(x), "f"(y));
    return bits;
}

template<bool Global, int MaxStage>
__device__ __forceinline__ int tile_row(const Tile<Global, MaxStage>& tile, int j, int remaining,
                                        int m, int depth, int buf) {
    int d = j - remaining;
    // At slot (p+d) mod WINDOW the old entry is p+d-WINDOW. It expires
    // exactly when d <= depth, when the corresponding ancestor replaces it.
    if constexpr (!Global) d &= WINDOW - 1;
    if (unsigned(d) <= unsigned(depth)) return tile.path[m][d];
    // Masked lanes still participate in both MMAs. Never feed stale NaNs
    // through a zero probability. The candidate is in this partial tile.
    return j > remaining + depth ? tile.Staging + m : buf + j;
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

struct Normalizer {
    float top[2], mass[2];
};

// Each SWA warp owns all 16 query heads of one candidate and KV bank. Group g
// produces rows g,g+8, with lane c computing token pairs 2c,2c+1.
// All four octets share one softmax.
template<int MaxStage>
__device__ __forceinline__ void consume_tile(const Tile<false, MaxStage>& tile, const bf* query, int remaining,
        int candidate, int depth, Normalizer& norm, float* parts) {
    int lane = threadIdx.x & 31, c = lane & 3, g = lane >> 2;
    int row0 = lane & 15;
    int row1 = row0 + 16;
    // The SWA tile can contain staged slots only if p mod WINDOW is in
    // [base - MaxStage + 1, base + 31] mod WINDOW, including a wrap into split zero.
    if (unsigned(TILE - 1 - remaining) % WINDOW < TILE + MaxStage - 1) {
        row0 = tile_row<false>(tile, row0, remaining, candidate, depth, 0);
        row1 = tile_row<false>(tile, row1, remaining, candidate, depth, 0);
    }
    constexpr int Groups = TILE / 8;
    float4 score[Groups] = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned* q = reinterpret_cast<const unsigned*>(query) + g * 64 + c;
        uint4 a = make_uint4(__ldg(q + 8*j), __ldg(q + 8*j + 512),
                             __ldg(q + 8*j + 4), __ldg(q + 8*j + 516));
        int col = j * 2 + (lane >> 4);
        uint4 b = matrix4<false>(tile.k[row0] + col);
        mma16(score[0], a, b.x, b.z);
        mma16(score[1], a, b.y, b.w);
        b = matrix4<false>(tile.k[row1] + col);
        mma16(score[2], a, b.x, b.z);
        mma16(score[3], a, b.y, b.w);
    }
    if (remaining + depth < tile.Rows - 1) {
        #pragma unroll
        for (int j = 0; j < Groups; ++j) {
            if (j*8 + c*2 > remaining + depth) score[j].x = score[j].z = -CUDART_INF_F;
            if (j*8 + c*2 + 1 > remaining + depth) score[j].y = score[j].w = -CUDART_INF_F;
        }
    }
    uint4 prob[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float hi = norm.top[r];
        #pragma unroll
        for (int j = 0; j < Groups; ++j) {
            float x = r ? score[j].z : score[j].x;
            float y = r ? score[j].w : score[j].y;
            hi = fmaxf(hi, fmaxf(x,y));
        }
        hi = tree<true,4>(hi);
        // Maxima are kept in unscaled dot-product units. Only the
        // differences need the scale and base-2 conversion.
        constexpr float Scale = 0.08838834764831845f * 1.4426950408889634f;
        norm.top[r] = hi;
        float sum = 0.f;
        unsigned pair[Groups];
        #pragma unroll
        for (int j = 0; j < Groups; ++j) {
            float x = fast_exp2(((r ? score[j].z : score[j].x) - hi) * Scale);
            float y = fast_exp2(((r ? score[j].w : score[j].y) - hi) * Scale);
            sum += x + y;
            pair[j] = bf_pair(x, y);
        }
        norm.mass[r] += tree<false,4>(sum);
        (r ? prob[0].y : prob[0].x) = pair[0];
        (r ? prob[0].w : prob[0].z) = pair[1];
        (r ? prob[1].y : prob[1].x) = pair[2];
        (r ? prob[1].w : prob[1].z) = pair[3];
    }
    #pragma unroll
    for (int j = 0; j < HEAD / 8; j += 2) {
        float4 x{}, y{};
        int col = j + (lane >> 4);
        uint4 v = matrix4<true>(tile.v[row0] + col);
        mma16(x, prob[0], v.x, v.y);
        mma16(y, prob[0], v.z, v.w);
        v = matrix4<true>(tile.v[row1] + col);
        mma16(x, prob[1], v.x, v.y);
        mma16(y, prob[1], v.z, v.w);
        // SWA has just one tile per split, so PV streams straight out.
        int ix = j*8 + 2*c + 4;
        reinterpret_cast<float2*>(parts + ix)[0] = make_float2(x.x, x.y);
        reinterpret_cast<float2*>(parts + ix + 8)[0] = make_float2(y.x, y.y);
        reinterpret_cast<float2*>(parts + ix + 8*SWA_SPLITS*PART)[0] = make_float2(x.z, x.w);
        reinterpret_cast<float2*>(parts + ix + 8*SWA_SPLITS*PART + 8)[0] = make_float2(y.z, y.w);
    }
}

template<int Splits>
__device__ __forceinline__ void store_norm(float* out, const Normalizer& norm) {
    if (!(threadIdx.x & 3)) {
        *reinterpret_cast<float2*>(out) = make_float2(norm.top[0] * 0.08838834764831845f, norm.mass[0]);
        *reinterpret_cast<float2*>(out + 8*Splits*PART) =
            make_float2(norm.top[1] * 0.08838834764831845f, norm.mass[1]);
    }
}

// Each head pair occupies lanes c, c+4, ..., c+28. Reduce the eight
// token groups in a fixed order independent of candidate count and depth.
template<bool Max>
__device__ __forceinline__ float global_reduce(float x) {
    #pragma unroll
    for (int delta = 16; delta >= 4; delta >>= 1) {
        float y = __shfl_xor_sync(FULL, x, delta);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// QK's D fragment contains two adjacent heads at one token per word
// after BF16 packing. MOVM transposes the 8x8 across the warp, giving
// two adjacent tokens of a single head in the PV B fragment.
__device__ __forceinline__ unsigned transpose_prob(float x, float y) {
    unsigned b;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b) : "r"(bf_pair(x, y)));
    return b;
}

template<int MaxStage>
__device__ __forceinline__ void global_tile(const Tile<true, MaxStage>& tile, const bf* query,
        int remaining, int candidate, int depth, int buf, Normalizer& norm, float4 (&acc)[RESIDENT]) {
    int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    auto rows = [&](int row) {
        if (remaining >= GTILE) return make_int2(buf + row, buf + row + 16);
        return make_int2(tile_row<true>(tile, row, remaining, candidate, depth, buf),
                         tile_row<true>(tile, row + 16, remaining, candidate, depth, buf));
    };
    int2 krow = rows(lane & 15);

    // K @ Q^T. Issue two query loads together and reuse both across the
    // two token halves. This keeps the existing 8-byte query alignment.
    float4 lo{}, hi{};
    #pragma unroll
    for (int j = 0; j < HEAD / 16; j += 2) {
        int col = 2*j + (lane >> 4);
        const uint2* qp = reinterpret_cast<const uint2*>(query) + g*32 + c + 4*j;
        uint2 q0 = __ldg(qp), q1 = __ldg(qp + 4);
        mma16(lo, matrix4<false>(tile.k[krow.x] + col), q0.x, q0.y);
        mma16(hi, matrix4<false>(tile.k[krow.y] + col), q0.x, q0.y);
        mma16(lo, matrix4<false>(tile.k[krow.x] + col + 2), q1.x, q1.y);
        mma16(hi, matrix4<false>(tile.k[krow.y] + col + 2), q1.x, q1.y);
    }
    int last = remaining + depth;
    if (last < GTILE - 1) {
        if (g > last) lo.x = lo.y = -CUDART_INF_F;
        if (g + 8 > last) lo.z = lo.w = -CUDART_INF_F;
        if (g + 16 > last) hi.x = hi.y = -CUDART_INF_F;
        if (g + 24 > last) hi.z = hi.w = -CUDART_INF_F;
    }
    constexpr float Scale = 0.08838834764831845f * 1.4426950408889634f;
    float alpha[2] = {1.f, 1.f};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float& x = r ? lo.y : lo.x;
        float& y = r ? lo.w : lo.z;
        float& z = r ? hi.y : hi.x;
        float& w = r ? hi.w : hi.z;
        float top = global_reduce<true>(fmaxf(fmaxf(x,y), fmaxf(z,w)));
        if (top > norm.top[r]) {
            alpha[r] = fast_exp2((norm.top[r] - top) * Scale);
            norm.mass[r] *= alpha[r];
            norm.top[r] = top;
        }
        x = fast_exp2((x - norm.top[r]) * Scale);
        y = fast_exp2((y - norm.top[r]) * Scale);
        z = fast_exp2((z - norm.top[r]) * Scale);
        w = fast_exp2((w - norm.top[r]) * Scale);
        norm.mass[r] += global_reduce<false>((x + y) + (z + w));
    }
    if (alpha[0] != 1.f || alpha[1] != 1.f) {
        #pragma unroll
        for (int j = 0; j < RESIDENT; ++j) {
            acc[j].x *= alpha[0];
            acc[j].y *= alpha[1];
            acc[j].z *= alpha[0];
            acc[j].w *= alpha[1];
        }
    }

    // V^T @ P. Exchange the middle two LDSM quadrants in the addresses:
    // lane bit 3 selects the upper eight dimensions, bit 4 the upper tokens.
    int2 vrow = rows((lane & 7) + (lane >> 4)*8);
    // Transpose each probability fragment just once for all 128 dimensions.
    unsigned b0 = transpose_prob(lo.x, lo.y), b1 = transpose_prob(lo.z, lo.w);
    unsigned b2 = transpose_prob(hi.x, hi.y), b3 = transpose_prob(hi.z, hi.w);
    #pragma unroll
    for (int j = 0; j < RESIDENT; ++j) {
        int col = 2*j + ((lane >> 3) & 1);
        uint4 v = matrix4<true>(tile.v[vrow.x] + col);
        mma16(acc[j], v, b0, b1);
        v = matrix4<true>(tile.v[vrow.y] + col);
        mma16(acc[j], v, b2, b3);
    }
}

template<int MaxStage>
__device__ __forceinline__ Tile<true, MaxStage>& global_storage() {
    if constexpr (MaxStage == CANDIDATES) {
        __shared__ Tile<true, MaxStage> tile;
        return tile;
    } else {
        extern __shared__ uint4 storage[];
        return *reinterpret_cast<Tile<true, MaxStage>*>(storage);
    }
}

template<bool Load>
__device__ __forceinline__ void global_partial(float* partial, int h, bool final,
                                              Normalizer& norm, float4 (&acc)[RESIDENT]) {
    int lane = threadIdx.x & 31, split = blockIdx.x;
    int g = lane >> 2, c = lane & 3;
    float* out = partial + ((h + 2*c) * SPLITS + split) * PART;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float* dst = out + r*SPLITS*PART;
        if constexpr (Load) {
            float2 state = *reinterpret_cast<const float2*>(dst);
            norm.top[r] = state.x;
            norm.mass[r] = state.y;
        } else if (!g) {
            float top = final ? norm.top[r] * 0.08838834764831845f : norm.top[r];
            *reinterpret_cast<float2*>(dst) = make_float2(top, norm.mass[r]);
        }
        #pragma unroll
        for (int j = 0; j < RESIDENT; ++j) {
            float& x = r ? acc[j].y : acc[j].x;
            float& y = r ? acc[j].w : acc[j].z;
            if constexpr (Load) {
                x = dst[4 + 16*j + g];
                y = dst[4 + 16*j + g + 8];
            } else {
                dst[4 + 16*j + g] = x;
                dst[4 + 16*j + g + 8] = y;
            }
        }
    }
}

template<int MaxStage>
__global__ __launch_bounds__(MaxStage == CANDIDATES ? 1024 : GLOBAL_BATCH * 64)
void attention_global_q4_tree_m_b1_kernel(
        Attention att, int m, float* __restrict__ partial) {
    auto& tile = global_storage<MaxStage>();
    constexpr int Stride = GTILE * SPLITS;
    int p = *att.path.pos, split = blockIdx.x, start = split * GTILE;
    if (unsigned(p) > unsigned(att.kv.cap) || start >= p + m) return;
    bool proposals = split == (p / GTILE) % SPLITS || split == ((p + m - 1) / GTILE) % SPLITS;
    bool history = att.kv.window > 0 && m > 1 && proposals && p + m - 1 > att.kv.window;
    int warp = threadIdx.x >> 5;
    Normalizer norm{{-CUDART_INF_F, -CUDART_INF_F}, {}};
    float4 acc[RESIDENT] = {};
    if constexpr (MaxStage == CANDIDATES) {
        int candidate = warp >> 1;
        int depth = candidate < m ? min(m - 1, max(0, att.path.depth[candidate])) : -1;
        int h = candidate * 32 + blockIdx.y * 16 + (warp & 1) * 8;
        if (proposals) stage_nodes(tile, att, p, m, split);
        for (int base = start; base < p + m; base += Stride) {
            // Only a hybrid split with Q4 ancestors needs the alternate buffer
            // for a second view of staging. Other splits ping-pong as usual.
            int buf = history ? 0 : ((unsigned(base) / Stride) & 1) * GTILE;
            if (history && base != start) __syncthreads();
            read_tile(tile, att.kv, base, p, buf);
            __syncthreads();
            if (candidate < m && base <= p + depth)
                global_tile(tile, att.q + h * HEAD, p - base, candidate, depth, buf, norm, acc);
        }
        if (candidate < m && start <= p + depth)
            global_partial<false>(partial, h, true, norm, acc);
    } else {
        // 32 warps is already the SM89 block limit at 16 candidates.
        // Publish up to three decoded tiles once for all query groups.
        // Reverse pass order to retain the last group's 32 FP32 values
        // in registers into the next batch. Other groups resume from
        // their existing split output, with the unscaled maximum intact.
        int last = (m - 1) / GLOBAL_BATCH;
        int direction = -1, group = last;
        for (int base = start; base < p + m; ) {
            int left = (p + m - base + Stride - 1) / Stride;
            int count = min(3, left);
            int limit = history ? 1 : proposals ? 2 : 3;
            if (left <= 3 && left > limit) --count;
            bool final = left == count;
            if (final && proposals) stage_nodes(tile, att, p, m, split);
            #pragma unroll 1
            for (int j = 0; j < count; ++j)
                read_tile(tile, att.kv, base + j * Stride, p, j * GTILE);
            __syncthreads();
            #pragma unroll 1
            for (int pass = 0; pass <= last; ++pass) {
                if (pass) group += direction;
                int candidate = group * GLOBAL_BATCH + (warp >> 1);
                if (candidate >= m) continue;
                int depth = min(m - 1, max(0, att.path.depth[candidate]));
                if (start > p + depth) continue;
                int h = candidate * 32 + blockIdx.y * 16 + (warp & 1) * 8;
                if (pass) {
                    if (base != start) global_partial<true>(partial, h, false, norm, acc);
                    else {
                        norm = Normalizer{{-CUDART_INF_F, -CUDART_INF_F}, {}};
                        #pragma unroll
                        for (int j = 0; j < RESIDENT; ++j) acc[j] = {};
                    }
                }
                #pragma unroll 1
                for (int j = 0; j < count; ++j) {
                    int remaining = p - (base + j * Stride);
                    if (remaining + depth >= 0)
                        global_tile(tile, att.q + h * HEAD, remaining, candidate, depth,
                                    j * GTILE, norm, acc);
                }
                if (pass < last || final) global_partial<false>(partial, h, final, norm, acc);
            }
            direction = -direction;
            base += count * Stride;
            if (!final) __syncthreads();
        }
    }
}

template<int MaxStage>
__global__ __maxnreg__(80) void attention_swa_ring_tree_m_b1_kernel(
        Attention att, int m, float* __restrict__ partial) {
    __shared__ Tile<false, MaxStage> tile;
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int p = *att.path.pos, bank = blockIdx.y, split = blockIdx.x;
    if (unsigned(p) > 1048576) return;
    // For a short prefix the upper half of the grid is idle. Use it for
    // the second 16 candidates without changing physical split order or
    // capturing position-specific graphs. Both CTAs stage the full tree.
    int step = CANDIDATES;
    if constexpr (MaxStage == STAGE) {
        if (p + m <= WINDOW/2) {
            warp += (split / (SWA_SPLITS/2)) * CANDIDATES;
            split %= SWA_SPLITS/2;
            step = STAGE;
        }
    }
    int base = split * TILE;
    if (base >= p + m) return;
    stage_nodes(tile, att, p, m, split);
    for (int i = t; i < TILE * 16; i += blockDim.x) {
        int row = i / 16, col = i % 16;
        if (base + row < p) {
            int ix = (bank * STRIDE + base) * 16 + i;
            tile.k[row][col] = stream_load(reinterpret_cast<const uint4*>(att.kv.k) + ix);
            tile.v[row][col] = stream_load(reinterpret_cast<const uint4*>(att.kv.v) + ix);
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int candidate = warp; candidate < m; candidate += step) {
        int depth = min(m - 1, max(0, att.path.depth[candidate]));
        if (base > p + depth) continue;
        int h = candidate * 32 + bank * 16;
        float* out = partial + ((h + (lane >> 2)) * SWA_SPLITS + split) * PART;
        Normalizer norm{{-CUDART_INF_F, -CUDART_INF_F}, {}};
        consume_tile(tile, att.q + h * HEAD, p - base, candidate, depth, norm, out);
        store_norm<SWA_SPLITS>(out, norm);
        if constexpr (MaxStage == CANDIDATES) break;
    }
}

// One lane owns four contiguous channels. Preserve the four independent
// split sequences of the old four-warp merge, including its final add tree.
__device__ __forceinline__ B4 merge_head(const float* parts, int nt, int lane) {
    float2 first = make_float2(-CUDART_INF_F, 0.f);
    if (lane < nt) first = *reinterpret_cast<const float2*>(parts + lane * PART);
    float high = first.x;
    #pragma unroll
    for (int j = 32; j < SPLITS; j += 32)
        if (j + lane < nt) high = fmaxf(high, parts[(j + lane) * PART]);
    high = tree<true>(high);
    float sum[4] = {};
    float4 a[4] = {};
    // Evaluate each exp only once per head and broadcast to all channels.
    // No reads from unused split storage, which can contain old graph data.
    #pragma unroll 1
    for (int base = 0; base < nt; base += 32) {
        int count = min(nt - base, 32);
        float2 state = first;
        if (base && lane < count)
            state = *reinterpret_cast<const float2*>(parts + (base + lane) * PART);
        float weight = lane >= count || state.x == -CUDART_INF_F ? -1.f : expf(state.x - high);
        #pragma unroll 1
        for (int j = 0; j < count; j += 4) {
            float weights[4], masses[4];
            float4 vectors[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                weights[i] = __shfl_sync(FULL, weight, j + i);
                masses[i] = __shfl_sync(FULL, state.y, j + i);
                const float* r = parts + (base + j + i) * PART;
                if (weights[i] >= 0.f) vectors[i] = reinterpret_cast<const float4*>(r + 4)[lane];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float w = weights[i];
                if (!(w >= 0.f)) continue;
                float4 b = vectors[i];
                sum[i] = fmaf(w, masses[i], sum[i]);
                a[i].x = fmaf(w, b.x, a[i].x);
                a[i].y = fmaf(w, b.y, a[i].y);
                a[i].z = fmaf(w, b.z, a[i].z);
                a[i].w = fmaf(w, b.w, a[i].w);
            }
        }
    }
    float inv = 1.f / ((sum[0] + sum[2]) + (sum[1] + sum[3]));
    float y[] = {(a[0].x + a[2].x) + (a[1].x + a[3].x),
                 (a[0].y + a[2].y) + (a[1].y + a[3].y),
                 (a[0].z + a[2].z) + (a[1].z + a[3].z),
                 (a[0].w + a[2].w) + (a[1].w + a[3].w)};
    B4 result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) result.v[i] = __float2bfloat16_rn(y[i] * inv);
    return result;
}

template<bool SaveValues>
__global__ __launch_bounds__(1024) void merge_gated_quant_kernel(
        const float* __restrict__ partial, int stride, Attention att, int og_stride, bf* values) {
    int m = blockIdx.x, t = threadIdx.x;
    int last = *att.path.pos + att.path.depth[m];
    if (unsigned(last) >= 1048576u + STAGE) return;
    static_assert(GTILE == TILE && SWA_SPLITS * TILE == WINDOW);
    int nt = min(stride, last / TILE + 1);
    int h = m * 32 + (t >> 5);
    B4 g = load4(att.og + m * og_stride, t);
    B4 v = merge_head(partial + h * stride * PART, nt, t & 31);
    if constexpr (SaveValues) store4(values + m * Q, t, v);  // diagnostic only
    float a[1][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[0][i] = rb(float(v.v[i]) * sigmoid(float(g.v[i])));
    quantize<Q, 1024>(a, row_at<Q>(att.out, m));
}

cudaError_t attend(cudaStream_t s, int m, Attention att, float* parts, bf* values, int og_stride) {
    int splits = att.kv.kq ? SPLITS : SWA_SPLITS;
    if (att.kv.kq && m > CANDIDATES) {
        constexpr int bytes = sizeof(Tile<true, STAGE>);
        cudaError_t status = cudaFuncSetAttribute(attention_global_q4_tree_m_b1_kernel<STAGE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (status != cudaSuccess) return status;
        attention_global_q4_tree_m_b1_kernel<STAGE><<<dim3(SPLITS, 2), GLOBAL_BATCH*64, bytes, s>>>(att, m, parts);
    } else if (att.kv.kq) {
        int warps = m < 4 ? 8 : 2*m;  // at least one producer per Q4 group
        attention_global_q4_tree_m_b1_kernel<16><<<dim3(SPLITS, 2), warps*32, MAX_CARRY_BYTES, s>>>(att, m, parts);
    } else if (m > CANDIDATES) {
        attention_swa_ring_tree_m_b1_kernel<STAGE><<<dim3(SWA_SPLITS, 2), 512, 0, s>>>(att, m, parts);
    } else {
        attention_swa_ring_tree_m_b1_kernel<16><<<dim3(SWA_SPLITS, 2), (m < 4 ? 4 : m)*32, 0, s>>>(att, m, parts);
    }
    if (values)
        merge_gated_quant_kernel<true><<<m, 1024, 0, s>>>(parts, splits, att, og_stride, values);
    else
        merge_gated_quant_kernel<false><<<m, 1024, 0, s>>>(parts, splits, att, og_stride, nullptr);
    return cudaSuccess;
}

#endif  // !MUSE_BINDINGS

// The host diagnostic uses one scalar worker over already softcapped scores.
// It shares the counter, comparison, histogram refinement and CDF with SM89.
struct Best {
    float score;
    int idx;
};
__device__ __forceinline__ Best better(Best a, Best b) {
    // torch.argmax selects the first NaN. Also keep a valid index when
    // nonfinite logits are being diagnosed in the numerical verifier.
    if (isnan(b.score)) return (!isnan(a.score) || b.idx < a.idx) ? b : a;
    if (b.score > a.score || (b.score == a.score && b.idx < a.idx)) return b;
    return a;
}

struct SampleRng {
    uint32_t lo, hi, pos, row, prefill;

    __device__ __forceinline__ uint4 operator()(uint32_t j) const {
        uint4 c = make_uint4(pos, row, j, prefill);
        uint32_t a = lo, b = hi;
        constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
#ifndef MUSE_BINDINGS
        #pragma unroll
#endif
        for (int round = 0; round < 10; ++round) {
#ifdef MUSE_BINDINGS
            uint32_t h0 = uint32_t((uint64_t(M0) * c.x) >> 32);
            uint32_t h1 = uint32_t((uint64_t(M1) * c.z) >> 32);
#else
            uint32_t h0 = __umulhi(M0, c.x), h1 = __umulhi(M1, c.z);
#endif
            c = make_uint4(h1 ^ c.y ^ a, M1 * c.z, h0 ^ c.w ^ b, M0 * c.x);
            a += 0x9E3779B9u;
            b += 0xBB67AE85u;
        }
        return c;
    }
};

__device__ __forceinline__ float gumbel(uint32_t r) {
    // The top midpoints round to 1 in FP32. Evaluate log(1 - tail) from
    // the complementary word there, retaining all the extreme order statistics.
    if (r >= 0xfff00000u) {
        float tail = fmaf(float(~r), 0x1p-32f, 0x1p-33f);
        return -logf(-log1pf(-tail));
    }
    float u = fmaf(float(r), 0x1p-32f, 0x1p-33f);
    return -logf(-logf(u));
}

struct Noisy {
    Best token;
    float noise;
};

__device__ __forceinline__ Noisy better_noisy(Noisy a, Noisy b, float inv) {
    // Compare y/T + G by differences. At very small T, materializing y/T
    // first would erase the random tie break or even overflow both scores.
    float d = fmaf(b.token.score - a.token.score, inv, b.noise - a.noise);
    if (isnan(b.token.score)) return (!isnan(a.token.score) || b.token.idx < a.token.idx) ? b : a;
    return (d > 0.f || (d == 0.f && b.token.idx < a.token.idx)) ? b : a;
}

__device__ __forceinline__ bool in_prefix(float y, int i, Best cut) {
    return y > cut.score || (y == cut.score && i <= cut.idx);
}

__device__ __forceinline__ int score_bin(float y) {
    int b = int((y + 20.f) * (2047.f / 40.f));
    return b < 0 ? 0 : (b > 2047 ? 2047 : b);
}

// Scores in one coarse bin need not tie. Bisect in FP32 key space to
// bound refinement even for subnormals. Treat both signed zeros alike.
__device__ __forceinline__ unsigned score_key(float y) {
    unsigned bits;
    memcpy(&bits, &y, sizeof(bits));
    return y < 0.f ? ~bits : (bits | 0x80000000u);
}

#ifdef MUSE_BINDINGS
constexpr int SAMPLE_THREADS = 1;
__forceinline int worker() { return 0; }
__forceinline void barrier() {}
template<class T> T accumulate_bin(T* dst, T value) {
    T old = *dst;
    *dst += value;
    return old;
}
struct SampleRow {
    const float* data;
    int size;
    float operator[](int i) const { return data[i]; }
};
#else
constexpr int SAMPLE_THREADS = 1024;
__device__ __forceinline__ int worker() { return threadIdx.x; }
__device__ __forceinline__ void barrier() { __syncthreads(); }
template<class T> __device__ __forceinline__ T accumulate_bin(T* dst, T value) {
    return atomicAdd(dst, value);
}
__device__ __forceinline__ float softcap(bf v) {
    // Rereads must see precisely the stored FP32 value. Contracting the
    // final multiply into y - peak would even change the maximum's weight.
    return __fmul_rn(tanhf(float(v) * float(0.19611613513818404 / 20.0)), 20.f);
}
struct SampleRow {
    const bf* data;
    static constexpr int size = VOCAB;
    __device__ __forceinline__ float operator[](int i) const { return softcap(data[i]); }
};
#endif

struct SampleBlock {
    uint32_t hist[2048];
    float bin_mass[2048];
    Best sorted[512];
    double partial[32];
    int cut, count;
    unsigned next;

    // Only fixed-order reductions decide membership. Unordered FP32 atomic
    // sums are a search hint, never a probability or a final threshold.
    template<bool Max = false>
    __device__ __forceinline__ double reduce(double x) {
#ifndef MUSE_BINDINGS
        int lane = worker() & 31;
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            double b = __shfl_xor_sync(FULL, x, d);
            x = Max ? fmax(x, b) : x + b;
        }
        if (!lane) partial[worker() >> 5] = x;
        barrier();
        x = partial[lane];
        barrier();
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            double b = __shfl_xor_sync(FULL, x, d);
            x = Max ? fmax(x, b) : x + b;
        }
#endif
        return x;
    }

    __device__ __forceinline__ void sort_prefix(int n) {
        int width = 1;
        while (width < n) width <<= 1;
        for (int i = n + worker(); i < width; i += SAMPLE_THREADS)
            sorted[i] = {-FLT_MAX, VOCAB};
        barrier();
        // One thread owns both ends of a compare/exchange pair.
        for (int k = 2; k <= width; k <<= 1) {
            for (int d = k >> 1; d; d >>= 1) {
                for (int t = worker(); t < width / 2; t += SAMPLE_THREADS) {
                    int i = 2 * t - (t & (d - 1));
                    Best a = sorted[i], b = sorted[i+d];
                    bool swap = b.score > a.score || (b.score == a.score && b.idx < a.idx);
                    if (swap != bool(i & k)) {
                        sorted[i] = b;
                        sorted[i+d] = a;
                    }
                }
                barrier();
            }
        }
    }
};
static_assert(sizeof(SampleBlock) + 32 * (sizeof(Best) + sizeof(Noisy)) <= 24 * 1024);

// Select the exact last member of an oversized prefix. First isolate a
// distinct score, then select the required occurrence in vocabulary order.
__device__ __forceinline__ Best refine_cut(SampleBlock& s, SampleRow row, float lo, float hi,
                                            float peak, float inv, bool by_count, double target) {
    int t = worker();
    while (lo < hi) {
        unsigned low = score_key(lo), mid = low + ((score_key(hi) - low) >> 1);
        float upper = FLT_MAX, lower = -FLT_MAX;
        double above = 0;
        for (int i = t; i < row.size; i += SAMPLE_THREADS) {
            float y = row[i];
            if (score_key(y) > mid) {
                upper = fminf(upper, y);
                above += by_count ? 1.f : expf((y - peak) * inv);
            } else {
                lower = fmaxf(lower, y);
            }
        }
        if (s.reduce(above) >= target) lo = -float(s.reduce<true>(-upper));
        else hi = float(s.reduce<true>(lower));
    }

    for (int i = t; i < 2048; i += SAMPLE_THREADS) s.hist[i] = 0;
    barrier();
    double above = 0;
    for (int i = t; i < row.size; i += SAMPLE_THREADS) {
        float y = row[i];
        if (y == lo) accumulate_bin(&s.hist[i >> 7], 1u);
        if (y > lo) above += by_count ? 1.f : expf((y - peak) * inv);
    }
    above = s.reduce(above);
    if (!t) {
        double weight = by_count ? 1.f : expf((lo - peak) * inv);
        // Find the group of 128 IDs containing the last retained tie.
        unsigned ties = 0;
        s.cut = row.size - 1;
        for (int g = 0; g * 128 < row.size; ++g) {
            if (above + (ties + s.hist[g]) * weight >= target) {
                for (int i = g * 128; i < (g + 1) * 128 && i < row.size; ++i) {
                    if (row[i] == lo && above + (++ties) * weight >= target) {
                        s.cut = i;
                        break;
                    }
                }
                break;
            }
            ties += s.hist[g];
        }
    }
    barrier();
    return {lo, s.cut};
}

// Return true with a final CDF sample, or false with the exact inclusive
// cutoff for a restricted Gumbel draw. No vocabulary-sized FP32 allocation.
__device__ __forceinline__ bool filter_row(SampleBlock& s, SampleRow row, float peak, float inv,
                                           int k, float p, SampleRng rng, Best& result) {
    int t = worker();
    double target = k;
    if (!k) {
        double total = 0;
        for (int i = t; i < row.size; i += SAMPLE_THREADS) {
            float y = row[i], w = expf((y - peak) * inv);
            accumulate_bin(&s.bin_mass[score_bin(y)], w);
            total += w;
        }
        target = s.reduce(total) * p;
    }
    if (!t) {
        double sum = 0;
        s.next = 0;
        s.count = 0;
        for (int b = 2047; b >= 0; --b) {
            s.count += s.hist[b];
            sum += k ? float(s.hist[b]) : s.bin_mass[b];
            if (sum >= target || b == 0) {
                s.cut = b;
                break;
            }
        }
    }
    barrier();
    int bin = s.cut, n = s.count;
    Best limit{-FLT_MAX, 0};
    if (!k || n > 512) {
        // Check the mass on BOTH sides of the hint. This corrects even a
        // rounded atomic sum exactly on a nucleus boundary. Count selection
        // already knows its bin and only needs extrema for crowded bins.
        int first = 0, last = 2047;
        float lo, hi;
        for (;;) {
            double above = 0, included = 0;
            lo = FLT_MAX;
            hi = -FLT_MAX;
            int count = 0;
            for (int i = t; i < row.size; i += SAMPLE_THREADS) {
                float y = row[i];
                int b = score_bin(y);
                if (b >= bin) {
                    ++count;
                    double w = k ? 1.f : expf((y - peak) * inv);
                    included += w;
                    if (b > bin) above += w;
                    else {
                        lo = fminf(lo, y);
                        hi = fmaxf(hi, y);
                    }
                }
            }
            if (k) break;
            if (s.reduce(above) >= target) first = bin + 1;
            else if (s.reduce(included) < target) last = bin - 1;
            else {
                n = int(s.reduce(count));
                break;
            }
            bin = (first + last) / 2;
        }
        if (n > 512) {
            lo = -float(s.reduce<true>(-lo));
            hi = float(s.reduce<true>(hi));
            limit = refine_cut(s, row, lo, hi, peak, inv, k != 0, target);
            if (!k) {
                result = limit;
                return false;
            }
        }
    }
    for (int i = t; i < row.size; i += SAMPLE_THREADS) {
        float y = row[i];
        if (n > 512 ? in_prefix(y, i, limit) : score_bin(y) >= bin) {
            unsigned slot = accumulate_bin(&s.next, 1u);
            if (slot < 512) s.sorted[slot] = {y, i};
        }
    }
    barrier();
    s.sort_prefix(n > 512 ? k : n);
    if (k) n = k;
    for (int i = t; i < n; i += SAMPLE_THREADS)
        s.bin_mass[i] = expf((s.sorted[i].score - peak) * inv);
    barrier();
    if (!t) {
        // With top-k, top-p is relative to the truncated distribution.
        // Otherwise target refers to the full row, including omitted bins.
        if (k) {
            double total = 0;
            for (int i = 0; i < n; ++i) total += s.bin_mass[i];
            target = total * p;
        }
        int keep = 1;
        double mass = s.bin_mass[0];
        while (keep < n && mass < target) mass += s.bin_mass[keep++];
        double draw = (double(rng(0xffffffffu).x) + 0.5) * 0x1p-32 * mass;
        int i = 0;
        double cumulative = s.bin_mass[0];
        while (i + 1 < keep && cumulative < draw) cumulative += s.bin_mass[++i];
        result = s.sorted[i];
    }
    return true;
}

#ifndef MUSE_BINDINGS
__device__ __forceinline__ Best warp_best(Best a) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        Best b{__shfl_down_sync(FULL, a.score, d), __shfl_down_sync(FULL, a.idx, d)};
        a = better(a, b);
    }
    return a;
}

__device__ __forceinline__ Noisy warp_noisy(Noisy a, float inv) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        Noisy b{{__shfl_down_sync(FULL, a.token.score, d), __shfl_down_sync(FULL, a.token.idx, d)},
                 __shfl_down_sync(FULL, a.noise, d)};
        a = better_noisy(a, b, inv);
    }
    return a;
}

// Untruncated sampling reads each B4 once and uses all four Philox words.
// On the large-nucleus path the first pass already saved the clean logits.
template<bool SaveLogits, bool Restricted>
__device__ __forceinline__ Best noisy_max(const bf* raw, float* logits, float inv, SampleRng rng,
                                         Best cut, Best* winners) {
    int t = threadIdx.x;
    Noisy best{{-CUDART_INF_F, VOCAB}, 0.f};
    #pragma unroll 1
    for (int j = t; j < VOCAB / 4; j += 1024) {
        int src = blockIdx.x * (VOCAB / 4) + j;
        B4 r = load4(raw, src);
        uint4 c = rng(j);
        uint32_t words[4] = {c.x, c.y, c.z, c.w};
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int id = 4 * j + i;
            y[i] = softcap(r.v[i]);
            if (!Restricted || in_prefix(y[i], id, cut))
                best = better_noisy(best, {{y[i], id}, gumbel(words[i])}, inv);
        }
        if constexpr (SaveLogits && !Restricted)
            reinterpret_cast<float4*>(logits)[src] = make_float4(y[0], y[1], y[2], y[3]);
    }
    __shared__ float noise[32];
    best = warp_noisy(best, inv);
    if (!(t & 31)) {
        winners[t >> 5] = best.token;
        noise[t >> 5] = best.noise;
    }
    __syncthreads();
    if (t < 32) best = warp_noisy({winners[t], noise[t]}, inv);
    return best.token;
}

// One CTA owns the entire row, so the final reduction needs no atomic
// initialization or second launch. Ties are broken on the softcapped FP32
// value (different raw values can saturate to the same score).
template<int M, bool SaveLogits>
__global__ __launch_bounds__(1024) void softcap_kernel(
        const bf* raw, float* logits, int64_t* ids, const int* sample_state,
        const int* pos_buf, bool is_prefill) {
    int t = threadIdx.x, m = blockIdx.x;
    __shared__ Best winners[32];
    Best best{-CUDART_INF_F, VOCAB};
    float inv = sample_state ? __int_as_float(sample_state[0]) : 0.f;
    if (!(inv > 0.f) || !isfinite(inv)) {
        // v6.1 greedy loop and reduction, including ties and NaN ordering.
        #pragma unroll 2
        for (int j = t; j < VOCAB / 4; j += 1024) {
            int src = m * (VOCAB / 4) + j;
            B4 r = load4(raw, src);
            float y[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[i] = tanhf(float(r.v[i]) * float(0.19611613513818404 / 20.0)) * 20.f;
                best = better(best, {y[i], j * 4 + i});
            }
            if constexpr (SaveLogits)
                reinterpret_cast<float4*>(logits)[src] = make_float4(y[0], y[1], y[2], y[3]);
        }
        best = warp_best(best);
        if (!(t & 31)) winners[t >> 5] = best;
        __syncthreads();
        if (t < 32) best = warp_best(winners[t]);
    } else {
        float p = __int_as_float(sample_state[1]);
        // Raw binding callers can bypass set_sampling. Never start a
        // positive-mass search with an invalid target.
        if (!(p > 0.f && p <= 1.f)) p = 1.f;
        int k = min(256, max(0, sample_state[2]));
        uint32_t pos = is_prefill ? uint32_t(sample_state[5]) : (pos_buf ? uint32_t(*pos_buf) : 0u);
        SampleRng rng{uint32_t(sample_state[3]), uint32_t(sample_state[4]), pos, uint32_t(m),
                      uint32_t(is_prefill)};
        if (!k && p >= 1.f) {
            best = noisy_max<SaveLogits, false>(raw, logits, inv, rng, best, winners);
        } else {
            __shared__ SampleBlock s;
            s.hist[t] = s.hist[t+1024] = 0;
            if (!k) s.bin_mass[t] = s.bin_mass[t+1024] = 0.f;
            __syncthreads();
            #pragma unroll 1
            for (int j = t; j < VOCAB / 4; j += 1024) {
                int src = m * (VOCAB / 4) + j;
                B4 r = load4(raw, src);
                float y[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    y[i] = softcap(r.v[i]);
                    atomicAdd(&s.hist[score_bin(y[i])], 1u);
                    best = better(best, {y[i], 4 * j + i});
                }
                if constexpr (SaveLogits)
                    reinterpret_cast<float4*>(logits)[src] = make_float4(y[0], y[1], y[2], y[3]);
            }
            best = warp_best(best);
            if (!(t & 31)) winners[t >> 5] = best;
            __syncthreads();
            if (t < 32) {
                best = warp_best(winners[t]);
                if (!t) winners[0] = best;
            }
            __syncthreads();
            best = winners[0];
            if (!isnan(best.score) &&
                !filter_row(s, {raw + m * VOCAB}, best.score, inv, k, p, rng, best))
                best = noisy_max<false, true>(raw, nullptr, inv, rng, best, winners);
        }
    }
    if (!t) ids[m] = best.idx;
}

void embed(cudaStream_t s, int m, const int64_t* tok, Weights w, const float* first, bf* x, Quant a) {
#define EMBED(M, ...) embedding_kernel<M><<<M, NORM_THREADS, 0, s>>>(__VA_ARGS__)
    DISPATCH_M(EMBED, tok, w, first, x, a);
#undef EMBED
}
void residual(cudaStream_t s, int m, bf* x, const bf* y, const float* post, const float* pre,
              Quant a, bf* tap, int stride) {
#define RESIDUAL(M, C) residual_kernel<M, C><<<M, NORM_THREADS, 0, s>>>(x, y, post, pre, a, tap, stride)
    if (tap) { DISPATCH_M(RESIDUAL, true); }
    else { DISPATCH_M(RESIDUAL, false); }
#undef RESIDUAL
}
void swiglu(cudaStream_t s, int m, const bf* gu, Quant a) {
#define SWIGLU(M, ...) swiglu_kernel<M><<<M, 1024, 0, s>>>(__VA_ARGS__)
    DISPATCH_M(SWIGLU, gu, a);
#undef SWIGLU
}
void head(cudaStream_t s, int m, const bf* raw, float* logits, int64_t* ids,
          const int* state, const int* pos, bool prefill) {
#define HEAD_KERNEL(M, Save) softcap_kernel<M, Save><<<M, 1024, 0, s>>>(raw, logits, ids, state, pos, prefill)
    if (logits) { DISPATCH_M(HEAD_KERNEL, true); }
    else { DISPATCH_M(HEAD_KERNEL, false); }
#undef HEAD_KERNEL
}
#undef DISPATCH_M

#else  // MUSE_BINDINGS
using T = const at::Tensor&;
using Optional = std::optional<at::Tensor>;

int check_m(int64_t m) {
    TORCH_CHECK(m == 1 || m == 2 || m == 4 || m == 6 || m == 8 || m == 12 ||
                m == 16 || m == 24 || m == 32, "expected 1, 2, 4, 6, 8, 12, 16, 24 or 32 rows");
    return int(m);
}

int rows(T x, int width) {
    TORCH_CHECK(x.numel() % width == 0, "invalid candidate row size, expected ", width);
    return check_m(x.numel() / width);
}

// All validation runs on the host during warm-up/capture, never on replay.
// Validate device, shape, type and the alignment of vectorized accesses before
// taking any raw pointer. No parameter is read back from device memory.
class Args {
    c10::Device device;
    static c10::Device cuda_device(T ref) {
        TORCH_CHECK(ref.is_cuda(), "expected a CUDA tensor");
        return ref.device();
    }
    c10::cuda::CUDAGuard guard;
public:
    cudaStream_t stream;
    explicit Args(T ref) : device(cuda_device(ref)), guard(device),
        stream(c10::cuda::getCurrentCUDAStream(device.index()).stream()) {}

    void check(T t, at::ScalarType dtype, int64_t n, int alignment = 1) const {
        TORCH_CHECK(t.device() == device && t.is_contiguous() && t.scalar_type() == dtype &&
                    t.numel() >= n && uintptr_t(t.data_ptr()) % alignment == 0,
                    "expected contiguous aligned ", dtype, " storage on ", device, " with >= ",
                    n, " elements, got ", t.scalar_type(), " ", t.sizes(), " on ", t.device());
    }
    bf* bf16(T t, int n) const {
        check(t, at::kBFloat16, n, 8);
        return static_cast<bf*>(t.data_ptr());
    }
    bf* gate(T t, int m, int& stride) const {
        // Single-row slices can also report is_contiguous() with a wide pitch.
        if (((t.dim() == 2 && t.size(1) == Q) ||
             (t.dim() == 3 && t.size(1) == 32 && t.size(2) == HEAD && t.stride(1) == HEAD))
                && t.size(0) >= m && t.stride(0) == QKVG && t.stride(-1) == 1) {
            TORCH_CHECK(t.device() == device && t.scalar_type() == at::kBFloat16 &&
                        uintptr_t(t.data_ptr()) % 8 == 0, "invalid QKVG output gate view");
            stride = QKVG;
            return static_cast<bf*>(t.data_ptr());
        }
        stride = Q;
        return bf16(t, m * Q);
    }
    float* f32(T t, int64_t n, int alignment = 4) const {
        check(t, at::kFloat, n, alignment);
        return static_cast<float*>(t.data_ptr());
    }
    int* pos(T p) const {
        check(p, at::kInt, 1, 4);
        return p.data_ptr<int>();
    }
    Path path(T mask, T depth, int m) const {
        check(depth, at::kInt, m, 4);
        Path result{nullptr, depth.data_ptr<int>(), nullptr, nullptr};
        if (mask.scalar_type() == at::kUInt16 && m <= 16) {
            check(mask, at::kUInt16, m, 2);
            result.legacy = mask.data_ptr<uint16_t>();
        } else {
            check(mask, at::kInt, m, 4);
            result.mask = reinterpret_cast<const uint32_t*>(mask.data_ptr<int>());
        }
        return result;
    }
    Quant quant(T codes, T scale, T ag, int m, int k) const {
        check(codes, at::kChar, m * k, 16);
        check(scale, at::kHalf, m, 2);
        check(ag, at::kInt, m * (k / 256), 8);
        TORCH_CHECK(codes.numel() == m * k && ag.numel() == m * (k / 256),
                    "expected dense [M,K] codes and [M,K/256] group sums");
        return {codes.data_ptr<int8_t>(), static_cast<fp16*>(scale.data_ptr()), ag.data_ptr<int>()};
    }
    Weights weights(T q, T sc, T off, int n, int k) const {
        TORCH_CHECK(q.dim() == 2 && q.size(0) == n && q.size(1) == k / 2 &&
                    sc.dim() == 2 && sc.size(0) == n && sc.size(1) == k / 256 &&
                    off.sizes() == sc.sizes(), "invalid packed weight or scale/offset shape");
        check(q, at::kByte, 1, 16);
        check(sc, at::kHalf, 1, 4);
        check(off, at::kHalf, 1, 4);
        return {q.data_ptr<uint8_t>(), static_cast<const fp16*>(sc.data_ptr()),
                static_cast<const fp16*>(off.data_ptr())};
    }
};

void embed_tok_norm_m_b1(T tok, T packed, T scale, T offset, T x, T codes, T a_sc, T ag, T first) {
    Args a(tok);
    int m = check_m(tok.numel());
    a.check(tok, at::kLong, m, 8);
    embed(a.stream, m, tok.data_ptr<int64_t>(), a.weights(packed, scale, offset, VOCAB, D),
          a.f32(first, D), a.bf16(x, m * D), a.quant(codes, a_sc, ag, m, D));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a8_dp4a_gemm_m_b1(T codes, T a_sc, T ag, T q, T scale, T offset, T y,
                          Optional workspace = std::nullopt) {
    Args a(q);
    TORCH_CHECK(q.dim() == 2, "q_lin must be rank 2");
    int64_t n = q.size(0), k = q.size(1) * 2;
    TORCH_CHECK((k == D || k == Q || k == FF) && n > 0 && n <= VOCAB && n % 16 == 0,
                "unsupported W4A8 matrix ", n, "x", k);
    int m = rows(codes, int(k));
    float* scratch = nullptr;
    if (k == FF && n == D && m >= 8 && get_imma_v6_config().down_split_k == 2) {
        int size = (DOWN_HALF + 1) * m * D;
        // The engine passes its dormant FP32 arena. Honor the selector in
        // standalone, seven-argument projection calls (including the timer).
        if (!workspace) workspace = at::empty({size}, q.options().dtype(at::kFloat));
        scratch = a.f32(*workspace, size, 8);
    }
    gemm(a.stream, m, a.quant(codes, a_sc, ag, m, int(k)),
         a.weights(q, scale, offset, int(n), int(k)), a.bf16(y, m * int(n)), int(n), int(k), scratch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a8_dp4a_gemv_shortlist(T codes, T a_sc, T ag, T q, T scale, T offset, T y) {
    TORCH_CHECK(codes.numel() == D && q.dim() == 2 && q.size(1) == D / 2,
                "expected one D=6656 row and a pre-gathered packed head");
    w4a8_dp4a_gemm_m_b1(codes, a_sc, ag, q, scale, offset, y);
}

// The last STAGE rows of a pure Q4 archive are private proposal slots.
using Bank = const std::vector<at::Tensor>&;
Cache bank_args(const Args& a, Bank bank, bool stack = false) {
    TORCH_CHECK(bank.size() == 2 || bank.size() == 6, "expected two ring tensors or six Global tensors");
    bool global = bank.size() == 6;
    T first = bank[0];
    int rank = stack ? 4 : 3;
    TORCH_CHECK(first.dim() == rank, "invalid cache rank");
    int64_t width = first.size(-2);
    TORCH_CHECK(global ? (width >= STAGE && width <= 1048576 + STAGE) : width == STRIDE,
                "cache pitch must include 32 staging slots");
    int64_t archive = global ? bank[2].size(-2) : 0;
    int64_t confirmed = archive - (width == STAGE ? STAGE : 0);
    if (global) {
        TORCH_CHECK(confirmed >= 1 && confirmed <= 1048576 &&
                    (archive == 1 || ((width - STAGE) % GTILE == 0 && width - STAGE + confirmed <= 1048576)),
                    "invalid BF16 window or archive capacity");
    }
    for (int i = 0; i < int(bank.size()); ++i) {
        T t = bank[i];
        int cols = i < 2 ? HEAD : ((i & 1) ? 8 : 64);
        TORCH_CHECK(t.dim() == rank && (!stack || t.size(0) == (global ? 13 : 39)) &&
                    t.size(-3) == 2 && t.size(-2) == (i < 2 ? width : archive) && t.size(-1) == cols,
                    "invalid KV layout");
        a.check(t, i < 2 ? at::kBFloat16 : ((i & 1) ? at::kHalf : at::kByte), 1, 16);
    }
    Cache c{};
    c.window = int(width) - STAGE;
    c.archive = int(archive);
    c.cap = c.window + (c.window % GTILE || c.window == 1048576 ? 0 : int(confirmed));
    c.k = a.bf16(bank[0], 1);
    c.v = a.bf16(bank[1], 1);
    if (global) {
        c.kq = static_cast<uint4*>(bank[2].data_ptr());
        c.km = static_cast<uint4*>(bank[3].data_ptr());
        c.vq = static_cast<uint4*>(bank[4].data_ptr());
        c.vm = static_cast<uint4*>(bank[5].data_ptr());
    }
    return c;
}

void qkv_cache_262k_m_b1(T raw, Bank bank, T q, Optional og, T cos, T sin) {
    Args a(raw);
    int m = rows(raw, QKVG), stride = Q;
    bf* src = a.bf16(raw, m * QKVG);
    bf* dst = og ? a.gate(*og, m, stride) : nullptr;
    if (dst == src + GATE && (stride == QKVG || m == 1)) dst = nullptr;
    qkv(a.stream, m, src, a.f32(cos, m * 64), a.f32(sin, m * 64),
        bank_args(a, bank), a.bf16(q, m * Q), dst, stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool Global>
void attention_262k(T q, T og, Bank bank, T pos, T mask, T depth,
                     T codes, T a_sc, T ag, T scratch, Optional values) {
    Args a(q);
    int m = rows(q, Q);
    Cache c = bank_args(a, bank);
    TORCH_CHECK(bool(c.kq) == Global, "wrong attention cache layout");
    a.check(scratch, at::kFloat, m * 32 * (Global ? SPLITS : WINDOW / TILE) * PART, 16);
    Path path = a.path(mask, depth, m);
    path.pos = a.pos(pos);
    int stride;
    bf* gate = a.gate(og, m, stride);
    bf* output = values ? a.bf16(*values, m * Q) : nullptr;
    // The legacy isolated timer passes the entire work buffer as scratch.
    // Its QKVG gate aliases this storage and must survive all repetitions.
    if (output && stride == QKVG && values->numel() >= m * QKVG && output + GATE == gate)
        output = nullptr;
    Attention att{a.bf16(q, m * Q), gate, c, path, a.quant(codes, a_sc, ag, m, Q)};
    C10_CUDA_CHECK(attend(a.stream, m, att, a.f32(scratch, 1), output, stride));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Cache commit_banks(const Args& a, Bank ring, Bank packed) {
    Cache c = bank_args(a, packed, true), r = bank_args(a, ring, true);
    TORCH_CHECK(c.kq && !r.kq, "invalid KV commit");
    c.ring_k = r.k;
    c.ring_v = r.v;
    return c;
}

void kv_commit_262k_b1(Bank ring, Bank packed, T pos, const std::vector<int>& slots) {
    Args a(pos);
    Cache c = commit_banks(a, ring, packed);
    TORCH_CHECK(slots.size() <= STAGE && slots.size() <= size_t(c.cap), "invalid KV commit");
    // Pass 32 bytes by value without a device allocation or explicit copy.
    Slots path{};
    for (size_t i = 0; i < slots.size(); ++i) {
        TORCH_CHECK(unsigned(slots[i]) < STAGE, "invalid accepted node");
        path.node[i] = uint8_t(slots[i]);
    }
    if (!slots.empty()) commit(a.stream, c, a.pos(pos), path, int(slots.size()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kv_commit_262k_gpu_b1(Bank ring, Bank packed, T pos, T slots, T count, bool advance, int capacity) {
    Args a(pos);
    Cache c = commit_banks(a, ring, packed);
    // A single physical Q4 row may be a dummy. Device-owned counts must
    // respect the engine's logical limit, including a full BF16-only cache.
    if (capacity != -1) {
        TORCH_CHECK(capacity == c.cap || (capacity == c.window && c.archive == 1),
                    "commit capacity disagrees with Global tensors");
        c.cap = capacity;
    }
    TORCH_CHECK(slots.dim() == 1 && slots.numel() <= STAGE && count.numel() == 1,
                "expected <=32 slot indices and one count");
    a.check(slots, at::kInt, slots.numel(), 4);
    a.check(count, at::kInt, 1, 4);
    int* p = a.pos(pos);
    auto* src = slots.data_ptr<int>();
    TORCH_CHECK(p != count.data_ptr<int>() && (uintptr_t(p) - uintptr_t(src)) >= slots.nbytes(),
                "position must not alias GPU commit inputs");
    commit_gpu(a.stream, c, p, src, count.data_ptr<int>(), int(slots.numel()), advance);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int kv_chunk(const Args& a, T k, T v) {
    TORCH_CHECK(k.dim() == 3 && k.size(0) == 2 && k.size(1) > 0 && k.size(1) <= 1048576 &&
                k.size(2) == HEAD && k.sizes() == v.sizes(), "expected matching [2,T,128] tensors");
    a.check(k, at::kBFloat16, 1, 8);
    a.check(v, at::kBFloat16, 1, 8);
    return int(k.size(1));
}

void prefill_write_q4_kv_b1(Bank bank, int p, T k, T v) {
    Args a(k);
    Cache c = bank_args(a, bank);
    int n = kv_chunk(a, k, v);
    TORCH_CHECK(p >= 0 && p <= (c.kq ? c.cap : 1048576) - n && n <= c.cap, "invalid prefill range");
    prefill_write(a.stream, c, p, n, a.bf16(k, 1), a.bf16(v, 1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_262k_b1(Bank bank, int start, int p, T k, T v, Optional mask, Optional depth, int row) {
    Args a(k);
    Cache c = bank_args(a, bank);
    int n = kv_chunk(a, k, v);
    TORCH_CHECK(start >= 0 && start <= p && p <= (c.kq ? c.cap : 1048576), "invalid gather range");
    Path path{};
    int m = 0;
    if (mask && depth) {
        TORCH_CHECK(mask->numel() >= 1 && mask->numel() <= STAGE, "invalid path length");
        m = int(mask->numel());
        TORCH_CHECK(row >= 0 && row < m, "invalid candidate index");
        path = a.path(*mask, *depth, m);
    }
    TORCH_CHECK(start + n <= p + m, "invalid gather length");
    gather(a.stream, c, start, n, p, path, row, a.bf16(k, 1), a.bf16(v, 1), m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void residual_norm_quant_m_b1(T x, T y, T post, T pre, T codes, T a_sc, T ag, Optional tap) {
    Args a(x);
    int m = rows(x, D);
    bf* capture = nullptr;
    int stride = D;
    if (tap) {
        // Dense [M,D] or one column of [M,num_taps,D].
        TORCH_CHECK(tap->device() == x.device() && tap->scalar_type() == at::kBFloat16 &&
                    tap->dim() == 2 && tap->size(0) == m && tap->size(1) == D &&
                    tap->stride(1) == 1 && tap->stride(0) >= D && tap->stride(0) <= LAYERS * D &&
                    tap->stride(0) % D == 0 &&
                    uintptr_t(tap->data_ptr()) % 8 == 0, "invalid BF16 capture_out [M,6656]");
        capture = static_cast<bf*>(tap->data_ptr());
        stride = int(tap->stride(0));
    }
    residual(a.stream, m, a.bf16(x, m * D), a.bf16(y, m * D), a.f32(post, D), a.f32(pre, D),
             a.quant(codes, a_sc, ag, m, D), capture, stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swiglu_quant_m_b1(T gu, T codes, T a_sc, T ag) {
    Args a(gu);
    int m = rows(gu, 2 * FF);
    swiglu(a.stream, m, a.bf16(gu, m * 2 * FF), a.quant(codes, a_sc, ag, m, FF));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void softcap_argmax_m_b1(T raw, Optional logits, T ids, Optional state, Optional pos, bool prefill) {
    Args a(raw);
    int m = rows(raw, VOCAB);
    a.check(ids, at::kLong, m, 8);
    if (logits) a.check(*logits, at::kFloat, m * VOCAB, 16);
    if (state) {
        a.check(*state, at::kInt, 8, 4);
        TORCH_CHECK(state->dim() == 1 && state->numel() == 8, "expected sample_state int32[8]");
    }
    head(a.stream, m, a.bf16(raw, m * VOCAB),
         logits ? logits->data_ptr<float>() : nullptr, ids.data_ptr<int64_t>(),
         state ? state->data_ptr<int>() : nullptr, pos ? a.pos(*pos) : nullptr, prefill);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Scalar version for diagnostic prefill heads and CPU distribution tests.
int sample_cpu(T logits, T state, uint32_t pos, uint32_t row, bool prefill) {
    TORCH_CHECK(logits.device().is_cpu() && logits.is_contiguous() && logits.scalar_type() == at::kFloat
                && logits.numel() > 0 && logits.numel() <= VOCAB, "expected one CPU float row");
    TORCH_CHECK(state.device().is_cpu() && state.is_contiguous() && state.scalar_type() == at::kInt
                && state.numel() == 8, "expected CPU int32[8] sample_state");
    const int* ctrl = state.data_ptr<int>();
    float inv, p;
    memcpy(&inv, ctrl, 4);
    memcpy(&p, ctrl + 1, 4);
    TORCH_CHECK(std::isfinite(inv) && inv >= 0.f && p > 0.f && p <= 1.f &&
                ctrl[2] >= 0 && ctrl[2] <= 256, "invalid sampling controls");
    SampleRng rng{uint32_t(ctrl[3]), uint32_t(ctrl[4]), prefill ? uint32_t(ctrl[5]) : pos,
                  row, uint32_t(prefill)};
    SampleRow scores{logits.data_ptr<float>(), int(logits.numel())};
    int k = std::min(ctrl[2], scores.size);
    Best limit{-INFINITY, VOCAB};
    if (!inv || k || p < 1.f) {
        SampleBlock s{};
        Best peak = limit;
        for (int i = 0; i < scores.size; ++i) {
            float y = scores[i];
            TORCH_CHECK(std::isfinite(y), "expected finite softcapped logits");
            ++s.hist[score_bin(y)];
            peak = better(peak, {y, i});
        }
        if (!inv) return peak.idx;
        if (filter_row(s, scores, peak.score, inv, k, p, rng, limit)) return limit.idx;
    }
    Noisy best{{-INFINITY, VOCAB}, 0.f};
    for (int i = 0; i < scores.size; i += 4) {
        uint4 c = rng(i / 4);
        uint32_t words[4] = {c.x, c.y, c.z, c.w};
        for (int j = 0; j < 4 && i + j < scores.size; ++j) {
            float y = scores[i+j];
            if (in_prefix(y, i+j, limit))
                best = better_noisy(best, {{y, i+j}, gumbel(words[j])}, inv);
        }
    }
    return best.token.idx;
}

#endif
} // namespace spec

#ifdef MUSE_BINDINGS
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace spec;
    using py::arg;
    m.doc() = "SM89 Muse ring SWA and hybrid BF16 / fractional Q4 verifier.";
    m.attr("SPLITS") = SPLITS;
    m.attr("GTILE") = GTILE;
    m.attr("GLOBAL_BATCH") = GLOBAL_BATCH;
    m.attr("MAX_CARRY_BYTES") = MAX_CARRY_BYTES;
    m.attr("WIDE_GLOBAL_BYTES") = WIDE_GLOBAL_BYTES;
    m.attr("STAGE") = STAGE;
    m.attr("PART") = PART;
    m.attr("NORM_THREADS") = NORM_THREADS;
    m.attr("RMS_CHAINS") = RMS_CHAINS;
    m.attr("STRIDE") = STRIDE;
    m.def("set_imma_small_n_warps", [](int warps) {
        if (warps != 1 && warps != 2 && warps != 4)
            throw py::value_error("IMMA warps must be 1, 2 or 4");
        set_imma_small_n_warps(warps);
    }, arg("warps"));
    m.def("get_imma_small_n_warps", &get_imma_small_n_warps);
    m.def("set_imma_down_warps", [](int warps) {
        if (warps != 0 && warps != 1 && warps != 2 && warps != 4)
            throw py::value_error("down warps must be 0 (inherit), 1, 2 or 4");
        set_imma_down_warps(warps);
    }, arg("warps") = 0);
    m.def("get_imma_down_warps", &get_imma_down_warps);
    m.def("set_imma_v6_config", [](bool prefetch_w, int large_n_warps, int down_split_k) {
        if (large_n_warps != 4 && large_n_warps != 8)
            throw py::value_error("large_n_warps must be 4 or 8");
        if (down_split_k != 1 && down_split_k != 2)
            throw py::value_error("down_split_k must be 1 or 2");
        set_imma_v6_config({prefetch_w, large_n_warps, down_split_k});
    }, arg("prefetch_w").noconvert() = true, arg("large_n_warps") = 4, arg("down_split_k") = 1);
    m.def("get_imma_v6_config", []() {
        auto c = get_imma_v6_config();
        return py::make_tuple(c.prefetch_w, c.large_n_warps, c.down_split_k);
    });
    m.def("w4a8_dp4a_gemm_m_b1", &w4a8_dp4a_gemm_m_b1, arg("codes"), arg("a_sc"), arg("ag"),
          arg("q_lin"), arg("scale"), arg("offset"), arg("y"), arg("workspace") = py::none());
    m.def("w4a8_dp4a_gemv_shortlist", &w4a8_dp4a_gemv_shortlist, arg("codes"), arg("a_sc"),
          arg("ag"), arg("q_lin"), arg("scale"), arg("offset"), arg("y"));
    m.def("embed_tok_norm_m_b1", &embed_tok_norm_m_b1, arg("tok_ids"), arg("emb_packed"),
          arg("emb_scale"), arg("emb_offset"), arg("x_out"), arg("codes"), arg("a_sc"),
          arg("ag"), arg("ln0_w"));
    m.def("qkv_cache_262k_m_b1", &qkv_cache_262k_m_b1);
    m.def("attention_swa_ring_tree_m_b1", &attention_262k<false>);
    m.def("attention_global_q4_tree_m_b1", &attention_262k<true>);
    m.def("kv_commit_262k_b1", &kv_commit_262k_b1);
    m.def("kv_commit_262k_gpu_b1", &kv_commit_262k_gpu_b1, arg("ring"), arg("packed"),
          arg("pos_buf"), arg("slots_i32_gpu"), arg("count_i32_gpu"), arg("advance_pos"),
          arg("capacity") = -1);
    m.def("prefill_write_q4_kv_b1", &prefill_write_q4_kv_b1);
    m.def("gather_262k_b1", &gather_262k_b1, arg("bank"), arg("start"), arg("pos"),
          arg("k_out"), arg("v_out"), arg("mask") = py::none(), arg("depth") = py::none(),
          arg("row") = 0);
    m.def("residual_norm_quant_m_b1", &residual_norm_quant_m_b1, arg("x"), arg("y"), arg("post"),
          arg("pre"), arg("codes"), arg("a_sc"), arg("ag"), arg("capture_out") = py::none());
    m.def("swiglu_quant_m_b1", &swiglu_quant_m_b1, arg("gu"), arg("codes"), arg("a_sc"), arg("ag"));
    m.def("softcap_argmax_m_b1", &softcap_argmax_m_b1,
          arg("raw"), arg("logits"), arg("argmax_out"),
          arg("sample_state") = py::none(), arg("pos_buf") = py::none(), arg("is_prefill") = false);
    m.def("_sample_cpu", &sample_cpu, arg("logits"), arg("sample_state"), arg("pos") = 0,
          arg("row") = 0, arg("is_prefill") = false);
    m.def("_philox4x32_10", [](uint64_t seed, uint32_t pos, uint32_t row, uint32_t j, uint32_t domain) {
        uint4 c = SampleRng{uint32_t(seed), uint32_t(seed >> 32), pos, row, domain}(j);
        return py::make_tuple(c.x, c.y, c.z, c.w);
    });
}
#endif
