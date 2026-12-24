// SM89 DFlash-2. All workspaces and graph input/output addresses belong to the caller.
// Build the CUDA and PyTorch halves of this translation unit separately.
#include <cstdint>
#include <climits>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifdef MUSE_DFLASH2_BINDINGS
#include <optional>
#include <cstring>
#include <vector>
#pragma warning(push)
#pragma warning(disable: 4267) // PyTorch compiled_autograd headers
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#pragma warning(pop)
#else
#include <cuda_pipeline.h>
#include <math_constants.h>
#endif

namespace df {
using bf = __nv_bfloat16;
using fp16 = __half;
using U = unsigned;
constexpr int D = 6656, F = 19968, V = 202048, W = 2048, STEPS = 15;
constexpr int NODES = 32, GRAFT = 8, BLOCK = STEPS + 1;
constexpr int PATH = 32, MIN_TIP_DEPTH = 12;
constexpr int HIST_CAP = 16384, TIP_THREADS = 256;
static_assert((HIST_CAP & (HIST_CAP-1))==0 && HIST_CAP+PATH < (1<<16));
static_assert(PATH == NODES && PATH == 2 * BLOCK);
static_assert(GRAFT < MIN_TIP_DEPTH);
static_assert(NODES==sizeof(U)*CHAR_BIT && GRAFT<=STEPS, "tree must fit one mask and graft one path");
constexpr int GROUPS = D / 16, Q = 4096, KV = 1024, WIDTH = Q + 2 * KV;
constexpr int SPLITS = 17, PART = 132, PARTIAL = SPLITS * 16 * 32 * PART;
constexpr int TOP_SCRATCH = STEPS * 16 * 16;
static_assert(PARTIAL == 1148928 && TOP_SCRATCH == 3840);
struct Weights { const uint8_t* q; const fp16 *scale, *offset; };
struct Ring { bf *k, *v; };
struct Candidates { int64_t* ids; float* values; };
struct Tree { int64_t* tokens; void* masks; int *depths, *parents; bool narrow; };
struct Graft { const int64_t* tokens; const int* length; int cap; };
struct History { int32_t *tokens, *len; };
// [commit count, absolute end, EOS count, IDs...]. Negative EOS count
// selects a bitset instead of an arbitrarily long per-lane search.
constexpr int STOP_WORDS = 3 + (V+31)/32;
static_assert(STOP_WORDS >= 3+PATH, "space for the short EOS list");
// The caller owns the packed data. One to four 16-ID spines are followed by
// (node, depth) pairs and one FP32 gap. The original 136-byte query omits depth.
struct TipQuery {
    int64_t* spines;
    int min_depth, count;
    __host__ __device__ bool legacy() const { return min_depth==STEPS && count==1; }
};

struct TipPolicy {
    int min_match, min_low, protect;
    float high_gap, full_gap, root_gap;
    bool root;

    __host__ __device__ int minimum(float gap) const {
        return gap<high_gap && min_low>min_match ? min_low : min_match;
    }
    __host__ __device__ int reserved(float gap) const {
        return gap>=full_gap ? 0 : protect;
    }
};

// Virtual positions count from the oldest retained token. The last history
// token is spine[0], so the first speculative position reads spine[1].
// The offline test hook runs this same per-thread search on CPU.
struct TipWindow {
    const int32_t *ring, *spine;
    int start, size;

    __host__ __device__ inline int get(int pos) const {
        return pos<size ? ring[(start+pos)&(HIST_CAP-1)] : spine[1+pos-size];
    }
    __host__ __device__ inline uint64_t score(int pos, int end, int minimum,
                                             int k1, int k2, int k3, int k4, int k5) const {
        if (pos<minimum-1 || pos>=end || get(pos-1)!=k1 || get(pos-2)!=k2) return 0;
        int n=3;
        if (pos>=3 && get(pos-3)==k3) {
            n=4;
            if (pos>=4 && get(pos-4)==k4)
                n=pos>=5 && get(pos-5)==k5 ? 6 : 5;
        }
        return n>=minimum ? (uint64_t(n)<<32) | uint64_t(pos) : 0;
    }
    __host__ __device__ inline uint64_t best(int t, int depth, int minimum) const {
        // For a root lookup use the last six committed IDs, ending at the
        // anchor. No speculative IDs participate in a depth-zero search.
        int end=size+depth-1;
        if (end<minimum) return 0;
        int k0=get(end), k1=get(end-1), k2=get(end-2);
        int k3=get(end-3), k4=end>=4 ? get(end-4) : -1, k5=end>=5 ? get(end-5) : -1;
        uint64_t winner=0;
        // Screen four physical ring entries per load. Map only matching
        // ends back to logical positions, including across the wrap.
        int bulk=(uintptr_t(ring)&15) ? 0 : size&~3;
        for (int base=t*4; base<bulk; base+=4*TIP_THREADS) {
            int4 v=reinterpret_cast<const int4*>(ring)[base/4];
            U bits=U(v.x==k0) | (U(v.y==k0)<<1) | (U(v.z==k0)<<2) | (U(v.w==k0)<<3);
            while (bits) {
                int i=(bits&1) ? 0 : (bits&2) ? 1 : (bits&4) ? 2 : 3;
                bits&=bits-1;
                int pos=(base+i-start)&(HIST_CAP-1);
                uint64_t value=score(pos,end,minimum,k1,k2,k3,k4,k5);
                if (value>winner) winner=value;
            }
        }
        // A partial ring starts at zero. Check its last 0..3 IDs and the
        // speculative spine here. Also supports unaligned external slices.
        for (int pos=bulk+t; pos<end; pos+=TIP_THREADS) {
            if (get(pos)!=k0) continue;
            uint64_t value=score(pos,end,minimum,k1,k2,k3,k4,k5);
            if (value>winner) winner=value;
        }
        return winner;
    }
};

// Compile the same scalar policy into the offline CPU test hook and the selector.
__host__ __device__ inline float effective_tau(float tau, float tau_high_conf,
                                               float gap_lo, float gap_hi, float mean_gap) {
    if (tau_high_conf<=0.f) return tau;
    float t=gap_hi>gap_lo ? fminf(fmaxf((mean_gap-gap_lo)/(gap_hi-gap_lo),0.f),1.f)
                          : (mean_gap>=gap_hi ? 1.f : 0.f);
    return tau+t*(tau_high_conf-tau);
}

struct Accepted {
    bf* taps;
    int* slots;
    int64_t* emitted;
    int* count;
    int64_t* anchor;
    int *start, *context;
};

void gemm(cudaStream_t, int, int, int, const bf*, Weights, bf*);
void projection(cudaStream_t, int, int, const bf*, const bf*, bf*);
void embed(cudaStream_t, int, const int64_t*, int, Weights, bf*);
void normalize(cudaStream_t, int, const bf*, const float*, bf*, float);
void prepare(cudaStream_t, const bf*, const bf*, const bf*, bf*);
void finish(cudaStream_t, const bf*, const bf*, const bf*, bf*, const float*, bf*, float);
void swiglu(cudaStream_t, const bf*, bf*);
void scatter(cudaStream_t, int, const bf*, const float*, Ring, const int*, const int*, int, int);
void attention(cudaStream_t, const bf*, const float*, const float*, Ring, const int*, bf*, float*);
void topk(cudaStream_t, const bf*, Candidates, U*, int, const int64_t*);
void select_tree(cudaStream_t, const bf*, const bf*, const bf*, Candidates, const int64_t*,
                 Tree, int, float, int, bool, Graft, TipQuery, float, float, float);
void apply_tip(cudaStream_t, int64_t*, int*, int*, int*, const int*, const int*, int, int, int);
void gpu_tip31(cudaStream_t, TipQuery, History, Tree, int, int, float, const int*, int, int*, TipPolicy);
void match(cudaStream_t, const int64_t*, const int64_t*, const int*, const bf*, Accepted, int, int, History, int*);

#ifndef MUSE_DFLASH2_BINDINGS
constexpr U ALL = 0xffffffffu;
#define DEV __device__ __forceinline__
DEV uint4 stream128(const void* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DEV U pair_bf(float x, float y) {
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return __bfloat16_as_ushort(r.x) | (U(__bfloat16_as_ushort(r.y)) << 16);
}
DEV float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEV void mma(float4& d, U a, U b, U c, U e, U v, U w) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(v), "r"(w));
}
template<int Size = 32>
DEV float sum_warp(float a) {
    #pragma unroll
    for (int i = Size / 2; i; i /= 2) a += __shfl_xor_sync(ALL, a, i);
    return a;
}
template<int Size>
DEV float max_warp(float a) {
    #pragma unroll
    for (int i = Size / 2; i; i /= 2) a = fmaxf(a, __shfl_xor_sync(ALL, a, i));
    return a;
}

// One async copy per 8 BF16s. The odd rows swap adjacent vectors so each
// quartet of lanes reads 4 distinct banks of vectors per row, even at K=256.
template<int NT>
DEV void stage_x(uint4* dst, const bf* x, int rows, int k, int group) {
    #pragma unroll
    for (int j=0; j<512/NT; ++j) {
        int i = threadIdx.x + j*NT;
        int r = i >> 5, v = i & 31;
        // Redirect the tail to a valid row. MMA rows are independent and
        // the two stores below are masked, including the M=1 case.
        const bf* src = x + size_t(r < rows ? r : 0) * k + group * 256 + v * 8;
        __pipeline_memcpy_async(dst + (i ^ (r & 1)), src, 16);
    }
    __pipeline_commit();
}

// Each byte represents two weights 128 channels apart. A warp quartet owns
// four consecutive 16-byte chunks, with the identical K permutation on X.
// Only the BF16 conversion rounds the fractional-zero-point dequantization.
template<int Bit>
DEV float deq(U u, float scale, float off) {
    return (float((u >> Bit) & 15u) + off) * scale;
}
template<int Bit>
DEV void q4_mma(float4& a, U x0, U x1, U x2, U x3, U codes, float s, float off) {
    U lo = pair_bf(deq<Bit>(codes, s, off), deq<Bit+8>(codes, s, off));
    U hi = pair_bf(deq<Bit+16>(codes, s, off), deq<Bit+24>(codes, s, off));
    mma(a, x0, x1, x2, x3, lo, hi);
}
template<int Bit>
DEV void q4_eight(float4& a, const uint4* tile, U u, U v, float s, float off) {
    uint4 x = tile[0], y = tile[8 * 32];
    q4_mma<Bit>(a, x.x, y.x, x.y, y.y, u, s, off);
    q4_mma<Bit>(a, x.z, y.z, x.w, y.w, v, s, off);
}
template<int NT>
__global__ __launch_bounds__(NT, 768 / NT) void w4a16_q4_gemm_kernel(
        const bf* __restrict__ x, Weights w, bf* __restrict__ y, int m, int n, int k) {
    __shared__ union {
        uint4 ab[2][512];
        float4 halves[NT / 2];
    } sm;
    int t = threadIdx.x, warp = t >> 5, r = (t >> 2) & 7, lane = t & 3;
    int m0 = blockIdx.y * 16, rows = m - m0;
    int n0 = blockIdx.x * (NT / 8) + (warp >> 1) * 8;
    int split = warp & 1;
    int vec = split * 8 + lane * 2;
    int groups = k / 256;
    x += size_t(m0) * k;
    const uint8_t* code = w.q + size_t(n0 + r) * (k / 2) + vec * 8;
    size_t meta = size_t(n0 + r) * groups;
    stage_x<NT>(sm.ab[0], x, rows, k, 0);
    uint4 u = stream128(code);
    fp16 s = w.scale[meta], off = w.offset[meta];
    float4 a = make_float4(0,0,0,0);
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        uint4 word = u;
        float scale = float(s), zero = float(off);
        // Wait for this buffer before issuing the next set of async copies.
        // This same barrier also releases the previous buffer for reuse.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (g + 1 < groups) {
            u = stream128(code + 128 * (g + 1));
            s = w.scale[meta + g + 1];
            off = w.offset[meta + g + 1];
            stage_x<NT>(sm.ab[(g + 1) & 1], x, rows, k, g + 1);
        }
        const uint4* tile = sm.ab[g & 1] + r * 32 + vec;
        q4_eight<0>(a, tile + (r & 1), word.x, word.y, scale, zero);
        q4_eight<0>(a, tile + 1 - (r & 1), word.z, word.w, scale, zero);
        q4_eight<4>(a, tile + 16 + (r & 1), word.x, word.y, scale, zero);
        q4_eight<4>(a, tile + 17 - (r & 1), word.z, word.w, scale, zero);
    }
    __syncthreads();
    int i = (warp >> 1) * 32 + (t & 31);
    if (split) sm.halves[i] = a;
    __syncthreads();
    if (!split) {
        float4 b = sm.halves[i];
        size_t dst = size_t(m0 + r) * n + n0 + lane * 2;
        if (r < rows) *reinterpret_cast<U*>(y + dst) = pair_bf(a.x+b.x, a.y+b.y);
        if (r+8 < rows) *reinterpret_cast<U*>(y + dst + size_t(8)*n) = pair_bf(a.z+b.z, a.w+b.w);
    }
}

void gemm(cudaStream_t stream, int m, int n, int k, const bf* x, Weights w, bf* out) {
    int tiles = (m + 15) / 16;
    if (n % 32 == 0 && (n >= 4096 || tiles > 1))
        w4a16_q4_gemm_kernel<256><<<dim3(n/32, tiles),256,0,stream>>>(x,w,out,m,n,k);
    else
        w4a16_q4_gemm_kernel<128><<<dim3(n/16, tiles),128,0,stream>>>(x,w,out,m,n,k);
}

// The dynamic convolution and selector projections are BF16 in the file.
// Reduce eight independent K stripes without a cuBLAS workspace or split-K
// BF16 rounding. Each lane owns a vector of eight channels from X and W.
__global__ __launch_bounds__(256,4) void bf16_projection_kernel(
        const bf* x, const bf* weight, bf* out, int m, int n) {
    __shared__ float4 tmp[7][32];
    int t=threadIdx.x, warp=t>>5, lane=t&31, r=lane>>2, c=lane&3;
    int col=8*blockIdx.x, k0=warp*32+c*8;
    const bf* w=weight+(col+r)*D+k0;
    const bf* u=x+r*D+k0;
    // The selector has only 15 rows. Reuse a valid row for its discarded
    // high fragment so every warp can issue both X loads unconditionally.
    const bf* upper=u+(r+8<m ? 8*D : 0);
    float4 a{};
    #pragma unroll 2
    for (int i=0; i<D; i+=256) {
        uint4 v=stream128(w+i), lo=*reinterpret_cast<const uint4*>(u+i);
        uint4 hi=*reinterpret_cast<const uint4*>(upper+i);
        mma(a,lo.x,hi.x,lo.y,hi.y,v.x,v.y);
        mma(a,lo.z,hi.z,lo.w,hi.w,v.z,v.w);
    }
    if (warp) tmp[warp-1][lane]=a;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int i=0; i<7; ++i) {
            float4 b=tmp[i][lane];
            a.x+=b.x; a.y+=b.y; a.z+=b.z; a.w+=b.w;
        }
        int dst=r*n+col+2*c;
        *reinterpret_cast<U*>(out+dst)=pair_bf(a.x,a.y);
        if (r+8<m) *reinterpret_cast<U*>(out+dst+8*n)=pair_bf(a.z,a.w);
    }
}
void projection(cudaStream_t s, int m, int n, const bf* x, const bf* w, bf* out) {
    bf16_projection_kernel<<<n/8,256,0,s>>>(x,w,out,m,n);
}

__global__ void embed_kernel(const int64_t* ids, int mask, Weights w, bf* out) {
    int row = blockIdx.y, b = blockIdx.x * 256 + threadIdx.x;
    int64_t id = mask >= 0 && row ? mask : ids[mask >= 0 ? 0 : row];
    if (id < 0 || id >= V) id = 0;
    int g = int(id) * 26 + (b >> 7);
    float sc = float(w.scale[g]), off = float(w.offset[g]);
    U v = w.q[int(id) * (D/2) + b];
    reinterpret_cast<U*>(out)[row*(D/2)+b] = pair_bf(deq<0>(v, sc, off), deq<4>(v, sc, off));
}
void embed(cudaStream_t s, int m, const int64_t* ids, int mask, Weights w, bf* out) {
    embed_kernel<<<dim3(13,m),256,0,s>>>(ids,mask,w,out);
}

DEV float conv_value(float x, float prev, float b0, float b1, float d0, float d1, int row) {
    float a=__fmul_rn(b0+d0,x);
    return row ? __fadd_rn(a,__fmul_rn(b1+d1,prev)) : a;
}
DEV float low_bf(U v) { return __uint_as_float(v<<16); }
DEV float high_bf(U v) { return __uint_as_float(v&0xffff0000u); }
DEV U conv_pair(U x, U prev, U b0, U b1, float d0, float d1, int row) {
    return pair_bf(conv_value(low_bf(x),low_bf(prev),low_bf(b0),low_bf(b1),d0,d1,row),
                   conv_value(high_bf(x),high_bf(prev),high_bf(b0),high_bf(b1),d0,d1,row));
}
// Each 128-bit channel vector stays within one 16-channel dynamic group.
__global__ void grouped_conv_prepare_kernel(const bf* x, const bf* dyn, const bf* base, bf* out) {
    int v=blockIdx.x*64+threadIdx.x, t=blockIdx.y, k=t*(D/8)+v;
    const bf* d=dyn+t*4*GROUPS+(v>>1);
    float d0=float(d[0]), d1=float(d[GROUPS]);
    uint4 cur=*reinterpret_cast<const uint4*>(x+8*k);
    uint4 prev=t ? *reinterpret_cast<const uint4*>(x+8*k-D) : make_uint4(0,0,0,0);
    uint4 a=*reinterpret_cast<const uint4*>(base+8*v);
    uint4 b=*reinterpret_cast<const uint4*>(base+8*v+D);
    reinterpret_cast<uint4*>(out)[k]=make_uint4(
        conv_pair(cur.x,prev.x,a.x,b.x,d0,d1,t), conv_pair(cur.y,prev.y,a.y,b.y,d0,d1,t),
        conv_pair(cur.z,prev.z,a.z,b.z,d0,d1,t), conv_pair(cur.w,prev.w,a.w,b.w,d0,d1,t));
}
void prepare(cudaStream_t s, const bf* x, const bf* dyn, const bf* base, bf* out) {
    grouped_conv_prepare_kernel<<<dim3(D/(8*64),16),64,0,s>>>(x,dyn,base,out);
}

// Fuse the second convolution, BF16 residual add and next layer's RMSNorm.
// Keep the separate BF16 rounding points of the reference forward pass.
template<bool Finish>
__global__ __launch_bounds__(512) void rms_kernel(const bf* x, const bf* dyn, const bf* base,
        bf* residual, const float* weight, bf* out, float eps) {
    int row = blockIdx.x, i = threadIdx.x;
    __shared__ float partial[16];
    // One packed BF16 pair in the fused case, one FP32 value otherwise.
    U values[13];
    float2 sum{};
    #pragma unroll
    for (int j=0; j<13; ++j) {
        if constexpr (Finish) {
            int c=2*i+j*512, k=row*D+c;
            const bf* d=dyn+(row*4+2)*GROUPS+(c>>4);
            U y=conv_pair(*reinterpret_cast<const U*>(x+k),
                          row ? *reinterpret_cast<const U*>(x+k-D) : 0u,
                          *reinterpret_cast<const U*>(base+2*D+c),
                          *reinterpret_cast<const U*>(base+3*D+c),float(d[0]),float(d[GROUPS]),row);
            U& r=*reinterpret_cast<U*>(residual+k);
            U z=pair_bf(low_bf(r)+low_bf(y),high_bf(r)+high_bf(y));
            r=z;
            values[j]=z;
            sum.x=fmaf(low_bf(z),low_bf(z),sum.x);
            sum.y=fmaf(high_bf(z),high_bf(z),sum.y);
        } else {
            float z=float(x[size_t(row)*D+i+j*512]);
            values[j]=__float_as_uint(z);
            sum.x=fmaf(z,z,sum.x);
        }
    }
    if constexpr (Finish) {
        // Adjacent channels share loads. The two 16-lane reductions
        // reproduce old XOR strides 16,8,4,2 before the final even+odd.
        float total=sum_warp<16>(sum.x)+sum_warp<16>(sum.y);
        if (!(i&15)) partial[i>>4]=total;
    } else {
        float total=sum_warp(sum.x);
        if (!(i&31)) partial[i>>5]=total;
    }
    __syncthreads();
    float inv = rsqrtf(sum_warp<16>(partial[i & 15]) / D + eps);
    #pragma unroll
    for (int j=0; j<13; ++j) {
        if constexpr (Finish) {
            int c=2*i+j*512;
            *reinterpret_cast<U*>(out+row*D+c)=pair_bf(low_bf(values[j])*inv*weight[c],
                                                       high_bf(values[j])*inv*weight[c+1]);
        } else {
            int c=i+j*512;
            out[size_t(row)*D+c]=__float2bfloat16_rn(__uint_as_float(values[j])*inv*weight[c]);
        }
    }
}
void normalize(cudaStream_t s, int m, const bf* x, const float* w, bf* out, float eps) {
    rms_kernel<false><<<m,512,0,s>>>(x,nullptr,nullptr,nullptr,w,out,eps);
}
void finish(cudaStream_t s, const bf* y, const bf* dyn, const bf* base, bf* res,
            const float* w, bf* out, float eps) {
    rms_kernel<true><<<16,256,0,s>>>(y,dyn,base,res,w,out,eps);
}
__global__ void swiglu_kernel(const bf* gu, bf* out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = i + (i / F) * F;
    float x = float(gu[j]);
    out[i] = __float2bfloat16_rn(x * (1.f / (1.f + expf(-x))) * float(gu[j+F]));
}
void swiglu(cudaStream_t s, const bf* gu, bf* out) {
    swiglu_kernel<<<16*F/256,256,0,s>>>(gu,out);
}


// A warp normalizes one head. Lanes own the same two columns of each
// half, so RoPE needs no transpose or cross-lane exchange.
struct Phase { float s0, s1, c0, c1; };
DEV Phase phase(int pos) {
    int j=2*(threadIdx.x&31);
    Phase a;
    sincosf(float(pos)*powf(500000.f,-float(j)/64.f), &a.s0, &a.c0);
    sincosf(float(pos)*powf(500000.f,-float(j+1)/64.f), &a.s1, &a.c1);
    return a;
}
template<bool Cached=false>
DEV void norm_rotate(const bf* x, const float* w, int pos, U& lo, U& hi, Phase angle={}) {
    int j = 2 * (threadIdx.x & 31);
    float a = float(x[j]), b = float(x[j+1]), c = float(x[64+j]), d = float(x[65+j]);
    float inv = rsqrtf(sum_warp((a*a + b*b) + (c*c + d*d)) * (1.f/128.f) + 1.e-5f);
    a = rb(a * inv * w[j]);
    b = rb(b * inv * w[j+1]);
    c = rb(c * inv * w[64+j]);
    d = rb(d * inv * w[65+j]);
    if constexpr (!Cached) angle=phase(pos);
    float s0=angle.s0, s1=angle.s1, c0=angle.c0, c1=angle.c1;
    lo = pair_bf(__fmul_rn(a,c0) - __fmul_rn(c,s0), __fmul_rn(b,c1) - __fmul_rn(d,s1));
    hi = pair_bf(__fmul_rn(c,c0) + __fmul_rn(a,s0), __fmul_rn(d,c1) + __fmul_rn(b,s1));
}
__global__ __launch_bounds__(32) void inject_kv_scatter_kernel(const bf* raw, const float* weight, Ring ring,
        const int* start, const int* count, int pos, int n) {
    int t = blockIdx.y, lane = threadIdx.x;
    if (t >= (count ? *count : n)) return;
    pos = (start ? *start : pos) + t;
    // Group adjacent heads to keep the libdevice range reduction off the stack.
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int h = blockIdx.x*2+i, dst = (h*W + (pos & (W-1)))*128;
        const bf* x = raw + t*2048 + h*128;
        U lo, hi;
        norm_rotate(x, weight, pos, lo, hi);
        U* k = reinterpret_cast<U*>(ring.k + dst);
        k[lane] = lo;
        k[lane+32] = hi;
        reinterpret_cast<uint2*>(ring.v + dst)[lane] = reinterpret_cast<const uint2*>(x+KV)[lane];
    }
}
void scatter(cudaStream_t s, int cap, const bf* raw, const float* weight, Ring ring,
        const int* start, const int* count, int pos, int n) {
    inject_kv_scatter_kernel<<<dim3(4,cap),32,0,s>>>(raw,weight,ring,start,count,pos,n);
}

// One CTA per KV head and 128-key split. Four query heads share all global
// reads. Split 16 holds the full, bidirectional draft block. Logical key
// order in the other splits is newest first, independent of the ring seam.
template<bool Transpose>
DEV uint4 matrix4(const uint4* ptr) {
    U addr = U(__cvta_generic_to_shared(ptr));
    uint4 v;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    }
    return v;
}
template<bool Cached=false>
DEV void write_rotated(uint4* dst, int row, const bf* x, const float* weight, int pos, Phase angle={}) {
    int lane = threadIdx.x & 31;
    U lo, hi;
    norm_rotate<Cached>(x,weight,pos,lo,hi,angle);
    U* words = reinterpret_cast<U*>(dst + 16*row);
    int k = lane ^ ((row & 7)*4);
    words[k] = lo;
    words[k+32] = hi;
}
DEV float* part_ptr(float* p, int row, int head, int split) {
    return p + ((row*32+head)*SPLITS+split)*PART;
}
constexpr float ATTN_SCALE = 0.08838834764831845f;
struct AttnTile {
    union {
        uint4 q[64*16];
        // A warp reads eight rows from four stripes. Stride 24 maps
        // those groups to distinct banks without increasing the union.
        float reduce[2][16][24];
        uint4 v[128*8];
    };
    union {
        uint4 k[128*16];
        uint4 p[2][4][8][32];  // high and residual BF16, grouped for MMA
    };
};
static_assert(sizeof(AttnTile) == 48*1024);
DEV void attend_scores(AttnTile& sm, int split, int ctx, float* partial) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = warp >> 2, stripe = warp & 3, r = lane >> 2, c = lane & 3;
    int qr = g*16 + (lane & 15), kr = stripe*32 + (lane & 15);
    float4 z[4] = {};
    #pragma unroll 2
    for (int j=0; j<8; ++j) {
        int col = (j*2 + (lane >> 4)) ^ (lane & 7);
        uint4 a = matrix4<false>(sm.q + qr*16 + col);
        uint4 b = matrix4<false>(sm.k + kr*16 + col);
        mma(z[0],a.x,a.y,a.z,a.w,b.x,b.z);
        mma(z[1],a.x,a.y,a.z,a.w,b.y,b.w);
        b = matrix4<false>(sm.k + (kr+16)*16 + col);
        mma(z[2],a.x,a.y,a.z,a.w,b.x,b.z);
        mma(z[3],a.x,a.y,a.z,a.w,b.y,b.w);
    }
    __syncthreads(); // last reads of Q and K before the shared unions change roles
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int row = r + 8*i;
        // Distance = query row + (split*128 + key_in_split) + 1.
        int end = split == 16 ? 16 : min(ctx,W-1-row) - split*128;
        float top = -CUDART_INF_F;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int key = stripe*32 + j*8 + 2*c;
            float& a = i ? z[j].z : z[j].x;
            float& b = i ? z[j].w : z[j].y;
            a = key < end ? a*ATTN_SCALE : -CUDART_INF_F;
            b = key+1 < end ? b*ATTN_SCALE : -CUDART_INF_F;
            top = fmaxf(top, fmaxf(a,b));
        }
        top = max_warp<4>(top);
        if (!c) sm.reduce[0][warp][row] = top;
    }
    __syncthreads();
    float tops[2];
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int row = r + i*8;
        float top = max_warp<4>(sm.reduce[0][g*4+c][row]);
        tops[i] = top;
        float mass = 0.f;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            float& a = i ? z[j].z : z[j].x;
            float& b = i ? z[j].w : z[j].y;
            a = __expf(a-top);
            b = __expf(b-top);
            mass += a+b;
        }
        mass = sum_warp<4>(mass);
        if (!c) sm.reduce[1][warp][row] = mass;
    }
    // Softmax mass stays FP32. Preserve ~16 mantissa bits of P for PV,
    // including for a short prompt where a single value can dominate.
    #pragma unroll
    for (int j=0; j<2; ++j) {
        float4 a=z[j*2], b=z[j*2+1];
        int col=stripe*2+j;
        sm.p[0][g][col][lane] = make_uint4(pair_bf(a.x,a.y),pair_bf(a.z,a.w),
                                           pair_bf(b.x,b.y),pair_bf(b.z,b.w));
        sm.p[1][g][col][lane] = make_uint4(pair_bf(a.x-rb(a.x),a.y-rb(a.y)),
                                           pair_bf(a.z-rb(a.z),a.w-rb(a.w)),
                                           pair_bf(b.x-rb(b.x),b.y-rb(b.y)),
                                           pair_bf(b.z-rb(b.z),b.w-rb(b.w)));
    }
    __syncthreads();
    if (stripe == 0) {
        #pragma unroll
        for (int i=0; i<2; ++i) {
            int row = r+i*8;
            float mass = sum_warp<4>(sm.reduce[1][g*4+c][row]);
            if (!c) {
                float* dest=part_ptr(partial,row,blockIdx.x*4+g,split);
                *reinterpret_cast<float2*>(dest) = make_float2(tops[i],mass);
            }
        }
    }
}

__global__ __launch_bounds__(512,1) void dflash2_swa_bidir_attn_kernel(
        const bf* raw, const float* qw, const float* kw, Ring ring, const int* context, float* parts) {
    __shared__ AttnTile sm;
    int h=blockIdx.x, split=blockIdx.y, ctx=*context;
    int t=threadIdx.x, warp=t>>5, lane=t&31, g=warp>>2, stripe=warp&3;
    int newest = ctx-1-split*128;
    if (split != 16 && newest < 0) return; // merge skips these splits
    // One position per warp. Share its phase across all four Q heads.
    Phase angle=phase(ctx+warp);
    #pragma unroll 1
    for (int j=0; j<4; ++j) {
        write_rotated<true>(sm.q,j*16+warp,raw+warp*WIDTH+(h*4+j)*128,qw,ctx+warp,angle);
    }
    if (split == 16) {
        write_rotated(sm.k,warp,raw+warp*WIDTH+Q+h*128,kw,ctx+warp);
        for (int i=256+t; i<2048; i+=512) sm.k[i]=make_uint4(0,0,0,0);
    } else {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int i=j*512+t;
            int row=i>>4, pos=newest-row;
            sm.k[i ^ (row&7)] = pos >= 0
                ? stream128(ring.k + (h*W+(pos&(W-1)))*128 + (i&15)*8)
                : make_uint4(0,0,0,0);
        }
    }
    __syncthreads();
    attend_scores(sm,split,ctx,parts);

    // Stream the two channel halves of V once each, reusing Q's 16 KiB.
    #pragma unroll 1
    for (int half_idx=0; half_idx<2; ++half_idx) {
        __syncthreads();
        #pragma unroll
        for (int j=0; j<2; ++j) {
            int i=j*512+t;
            int row=i>>3, pos=newest-row, channel=half_idx*64+(i&7)*8;
            uint4 v=make_uint4(0,0,0,0);
            if (split==16) {
                if (row<16) v=stream128(raw + row*WIDTH+Q+KV+h*128+channel);
            } else if (pos>=0) v=stream128(ring.v+(h*W+(pos&(W-1)))*128+channel);
            sm.v[i ^ (row&7)] = v;
        }
        __syncthreads();
        float4 x{}, y{};
        #pragma unroll 2
        for (int j=0; j<8; ++j) {
            int col=(stripe*2+(lane>>4))^(lane&7);
            uint4 v=matrix4<true>(sm.v+(j*16+(lane&15))*8+col);
            #pragma unroll
            for (int k=0; k<2; ++k) {
                uint4 p=sm.p[k][g][j][lane];
                mma(x,p.x,p.y,p.z,p.w,v.x,v.y);
                mma(y,p.x,p.y,p.z,p.w,v.z,v.w);
            }
        }
        float* dst = part_ptr(parts,lane>>2,h*4+g,split)+4+half_idx*64+stripe*16+(lane&3)*2;
        *reinterpret_cast<float2*>(dst) = make_float2(x.x,x.y);
        *reinterpret_cast<float2*>(dst+8) = make_float2(y.x,y.y);
        dst += 8*32*SPLITS*PART;
        *reinterpret_cast<float2*>(dst) = make_float2(x.z,x.w);
        *reinterpret_cast<float2*>(dst+8) = make_float2(y.z,y.w);
    }
}

__global__ void merge_attn_kernel(const int* context, const float* parts, bf* out) {
    int row = blockIdx.x*4 + (threadIdx.x>>5), lane = threadIdx.x&31;
    int n = min(16, (*context + 127)/128);
    const float* p = parts + row*SPLITS*PART;
    float2 stat=make_float2(-CUDART_INF_F,0.f);
    if (lane<=n) stat=*reinterpret_cast<const float2*>(p + (lane==n ? 16 : lane)*PART);
    float top=max_warp<32>(stat.x);
    float w=__expf(stat.x-top);
    float scale=1.f/sum_warp(w*stat.y);
    float4 z{};
    #pragma unroll 4
    for (int i=0; i<=n; ++i) {
        float a=__shfl_sync(ALL,w,i);
        float4 v=*reinterpret_cast<const float4*>(p + (i==n ? 16 : i)*PART + 4 + 4*lane);
        z.x=fmaf(a,v.x,z.x); z.y=fmaf(a,v.y,z.y);
        z.z=fmaf(a,v.z,z.z); z.w=fmaf(a,v.w,z.w);
    }
    reinterpret_cast<uint2*>(out)[row*32+lane]=make_uint2(pair_bf(z.x*scale,z.y*scale),
                                                           pair_bf(z.z*scale,z.w*scale));
}
void attention(cudaStream_t s, const bf* raw, const float* qw, const float* kw, Ring ring,
               const int* context, bf* out, float* partial) {
    dflash2_swa_bidir_attn_kernel<<<dim3(8,SPLITS),512,0,s>>>(raw,qw,kw,ring,context,partial);
    merge_attn_kernel<<<128,128,0,s>>>(context,partial,out);
}


// BF16's sortable representation fits in the high word. The low word is
// an inverted index so all reductions are exact unsigned maxima. Shards
// cover consecutive IDs, and their lists are emitted in descending order.
DEV U top_key(U u, int local) {
    if (!(u & 0x7fffu)) u=0; // signed zero is a tie
    U rank=(u & 0x8000u) ? (u ^ 0xffffu) : (u ^ 0x8000u);
    if ((u & 0x7fffu)>0x7f80u) rank=0xff81u;
    return (rank<<16) | (0xffffu-local);
}
template<int N>
DEV U warp_pick(const U (&keys)[N], U ceiling) {
    U best=0;
    #pragma unroll
    for (int i=0; i<N; ++i) best=max(best, keys[i]<ceiling ? keys[i] : 0u);
    return __reduce_max_sync(ALL,best);
}
template<int ITEMS>
__global__ __launch_bounds__(512) void topk_shards_kernel(const bf* logits, U* scratch, int shard) {
    __shared__ U winners[16*16];
    int t=threadIdx.x, lane=t&31, base=(blockIdx.y*16+blockIdx.x);
    logits+=base*shard;
    U keys[ITEMS];
    if (ITEMS==25 && shard>=24*512) {
        // Full-vocabulary shards are 12628 BF16s, alternately aligned
        // and four elements off. Round down within the logits allocation,
        // suppress the overlap, then handle the final <512 IDs separately.
        int skip=(base*shard)&7;
        #pragma unroll
        for (int j=0; j<3; ++j) {
            int k=(j*512+t)*8-skip;
            uint4 v=stream128(logits+k);
            U words[4]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int i=0; i<8; ++i) {
                U u=(words[i/2]>>(16*(i&1)))&0xffffu;
                keys[8*j+i]=k+i>=0 ? top_key(u,k+i) : 0u;
            }
        }
        int k=24*512+t-skip;
        keys[24]=k<shard ? top_key(__bfloat16_as_ushort(logits[k]),k) : 0;
    } else {
        #pragma unroll
        for (int j=0; j<ITEMS; ++j) {
            int k=j*512+t;
            keys[j]=k<shard ? top_key(__bfloat16_as_ushort(logits[k]),k) : 0;
        }
    }
    U ceiling=0xffffffffu;
    #pragma unroll 1
    for (int j=0; j<16; ++j) {
        ceiling=warp_pick(keys,ceiling);
        if (!lane) winners[(t>>5)*16+j]=ceiling;
    }
    __syncthreads();
    if (t>=32) return;
    U row[8];
    #pragma unroll
    for (int j=0; j<8; ++j) row[j]=winners[32*j+lane];
    ceiling=0xffffffffu;
    #pragma unroll 1
    for (int j=0; j<16; ++j) {
        ceiling=warp_pick(row,ceiling);
        if (!lane) scratch[base*16+j]=ceiling;
    }
}
__global__ void topk_merge_kernel(const bf* logits, const U* scratch, Candidates out,
                                  int vocab, const int64_t* hot_ids) {
    int lane=threadIdx.x, slot=blockIdx.x;
    scratch+=slot*256;
    U row[8];
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int i=j*32+lane;
        row[j]=(scratch[i] & 0xffff0000u) | (0xffffu-i);
    }
    U ceiling=0xffffffffu;
    int item=0;
    #pragma unroll 1
    for (int j=0; j<16; ++j) {
        ceiling=warp_pick(row,ceiling);
        if (j==lane) item=(~ceiling)&0xffff;
    }
    if (lane<16) {
        // A shard may have fewer than 16 entries. Padding has rank zero,
        // strictly below even BF16 -inf, and cannot win for vocab >= 16.
        int token=(item>>4)*(vocab/16) + ((~scratch[item])&0xffff);
        out.ids[slot*16+lane]=hot_ids ? hot_ids[token] : token;
        out.values[slot*16+lane]=float(logits[slot*vocab+token]);
    }
}
void topk(cudaStream_t s, const bf* logits, Candidates out, U* scratch,
          int vocab, const int64_t* hot_ids) {
    int shard=vocab/16;
    dim3 grid(16,STEPS);
    if (shard<=4*512) topk_shards_kernel<4><<<grid,512,0,s>>>(logits,scratch,shard);
    else if (shard<=8*512) topk_shards_kernel<8><<<grid,512,0,s>>>(logits,scratch,shard);
    else topk_shards_kernel<(V/16+511)/512><<<grid,512,0,s>>>(logits,scratch,shard);
    topk_merge_kernel<<<STEPS,32,0,s>>>(logits,scratch,out,vocab,hot_ids);
}

// Products of two normal BF16 codebook/gate values carry at most 16
// significant bits. The BF16 high part and its BF16 residual keep them
// for two tensor-core passes, both accumulated into the same FP32 score.
DEV uint2 gated_pair(U a, U b) {
    float x=__uint_as_float(a<<16)*__uint_as_float(b<<16);
    float y=__uint_as_float(a&0xffff0000u)*__uint_as_float(b&0xffff0000u);
    return make_uint2(pair_bf(x,y),pair_bf(x-rb(x),y-rb(y)));
}
DEV void score4(float4& lo, float4& hi, uint2 gate, uint2 first, uint2 second,
                uint2 left, uint2 right) {
    uint2 a=gated_pair(first.x,gate.x), b=gated_pair(second.x,gate.x);
    uint2 c=gated_pair(first.y,gate.y), d=gated_pair(second.y,gate.y);
    mma(lo,a.x,b.x,c.x,d.x,left.x,left.y);
    mma(hi,a.x,b.x,c.x,d.x,right.x,right.y);
    mma(lo,a.y,b.y,c.y,d.y,left.x,left.y);
    mma(hi,a.y,b.y,c.y,d.y,right.x,right.y);
}
DEV uint4 codebook(const bf* table, int64_t id, int lane) {
    int row=uint64_t(id)<V ? int(id) : 0;
    return reinterpret_cast<const uint4*>(table)[row*32+lane];
}
DEV int first16(bool match) {
    U bits=__ballot_sync(ALL,match);
    // Even a non-finite external score row must never index candidate -1.
    return max(0,__ffs(int((bits >> (threadIdx.x & 16)) & 0xffffu))-1);
}

// One warp computes all 16x16 scores for an edge. All 16 rows of
// edge zero share the anchor. Each codebook row is read just once per edge.
__global__ __launch_bounds__(256,3) void selector_lattice_tree_kernel(
        const bf* gate, const bf* prev, const bf* next, Candidates cand, const int64_t* anchor,
        Tree out, int budget, float tau, int branch, bool linear, Graft graft, TipQuery tip,
        float tau_high_conf, float gap_lo, float gap_hi) {
    __shared__ __align__(8) float scores[STEPS][16][16];
    __shared__ float mean_gap;
    int t=threadIdx.x, warp=t>>5, lane=t&31;
    int64_t seed=*anchor;
    int edges=min(STEPS,budget-1);
    for (int e=warp; e<edges; e+=8) {
        int r=lane>>2, c=lane&3;
        int64_t p0=e ? cand.ids[(e-1)*16+r] : seed;
        int64_t p1=e ? cand.ids[(e-1)*16+r+8] : seed;
        int64_t s0=cand.ids[e*16+r], s1=cand.ids[e*16+r+8];
        float4 lo{}, hi{};
        #pragma unroll 1
        for (int j=0; j<8; ++j) {
            int i=4*j+c;
            uint4 g=reinterpret_cast<const uint4*>(gate)[32*e+i];
            uint4 a=codebook(prev,p0,i), b=codebook(prev,p1,i);
            uint4 u=codebook(next,s0,i), v=codebook(next,s1,i);
            score4(lo,hi,make_uint2(g.x,g.y),make_uint2(a.x,a.y),make_uint2(b.x,b.y),
                   make_uint2(u.x,u.y),make_uint2(v.x,v.y));
            score4(lo,hi,make_uint2(g.z,g.w),make_uint2(a.z,a.w),make_uint2(b.z,b.w),
                   make_uint2(u.z,u.w),make_uint2(v.z,v.w));
        }
        const float2* unary=reinterpret_cast<const float2*>(cand.values+e*16)+c;
        float2* scores2=reinterpret_cast<float2*>(&scores[e][r][2*c]);
        scores2[0]=make_float2(lo.x+unary[0].x,lo.y+unary[0].y);
        scores2[4]=make_float2(hi.x+unary[4].x,hi.y+unary[4].y);
        scores2[64]=make_float2(lo.z+unary[0].x,lo.w+unary[0].y);
        scores2[68]=make_float2(hi.z+unary[4].x,hi.w+unary[4].y);
    }
    // Warp 7 has at most one edge. Use its spare pass and the existing score
    // barrier to broadcast all 15 top-1 minus top-2 gaps, even at small budgets.
    if (warp==7 && (tau_high_conf>0.f || tip.spines)) {
        float gap=lane<STEPS ? cand.values[lane*16]-cand.values[lane*16+1] : 0.f;
        float total=sum_warp<16>(gap);
        // Retain the original division rounding for constant-temperature tip gates.
        if (!lane) mean_gap=tau_high_conf>0.f ? (1.f/STEPS)*total : total/STEPS;
    }
    __syncthreads();
    int c=lane&15;
    if (!linear) {
        float eff_tau=tau_high_conf>0.f ? effective_tau(tau,tau_high_conf,gap_lo,gap_hi,mean_gap) : tau;
        for (int e=0; e<edges; ++e) {
            int p=t>>4;
            float x=scores[e][p][c];
            x=(x-max_warp<16>(x))/eff_tau;
            float logp=x-logf(sum_warp<16>(expf(x)));
            scores[e][p][c]=logp;
        }
        __syncthreads();
    }
    if (warp) return;
    // One node per lane. Reserve the suffix, then resume the same frontier
    // for each slot reclaimed by matching an existing (parent, token) edge.
    int length=graft.cap ? min(graft.cap,max(0,*graft.length)) : 0;
    int suffix=0;
    if (length) {
        int64_t id=lane<length ? graft.tokens[lane] : 0;
        U invalid=__ballot_sync(ALL,uint64_t(id)>=V);
        if (invalid) length=__ffs(int(invalid))-1;
        suffix=int(id);
    }
    int matched=0, tail=0, n=1;
    int cap=(linear || branch==1) ? min(BLOCK,budget) : budget;
    int limit=min(cap,budget-length);
    int depth=0, pred=0, parent=-1, used=0, last=0, pick=0;
    U mask=1u<<lane;
    double path=0., key=-CUDART_INF;
    int64_t token;
    for (;;) {
        if (linear) {
            int p=__shfl_sync(ALL,pred,n-1);
            for (; n<limit; ++n) {
                float x=scores[n-1][p][c];
                p=first16(x==max_warp<16>(x));
                if (lane==n) {
                    pred=p; parent=n-1; depth=n; mask=(2u<<n)-1u;
                }
            }
        } else {
            // Refresh only the new node and the previous winner, one per
            // half-warp. All 32 cached keys participate in the parent pop.
            for (; n<limit; ++n) {
                int src=lane<16 ? n-1 : last;
                int e=__shfl_sync(ALL,depth,src);
                int p=__shfl_sync(ALL,pred,src);
                int taken=__shfl_sync(ALL,used,src);
                // Never read a sixteenth edge. Keep an unused column ahead
                // of every used column even if a tiny tau overflows a logit.
                float x=fmaxf(scores[min(e,STEPS-1)][p][c],-CUDART_MAX_NORMAL_F);
                if (taken&(1<<c)) x=-CUDART_INF_F;
                float best=max_warp<16>(x);
                int idx=first16(x==best);
                int half_lane=(lane==last && n>1) ? 16 : 0;
                float score=__shfl_sync(ALL,best,half_lane);
                int child=__shfl_sync(ALL,idx,half_lane);
                if (lane==n-1 || lane==last) {
                    pick=child;
                    key=depth<STEPS && __popc(used)<branch ? path+double(score) : -CUDART_INF;
                }
                double win=key;
                #pragma unroll
                for (int i=16; i; i/=2) win=fmax(win,__shfl_xor_sync(ALL,win,i));
                last=__ffs(int(__ballot_sync(ALL,key==win)))-1;
                int chosen=__shfl_sync(ALL,pick,last);
                int d=__shfl_sync(ALL,depth,last)+1;
                U bits=__shfl_sync(ALL,mask,last)|(1u<<n);
                if (lane==last) used|=1<<chosen;
                if (lane==n) {
                    path=win; pred=chosen; depth=d; mask=bits; parent=last;
                }
            }
        }
        token=lane==0 ? seed : (lane<n ? cand.ids[(depth-1)*16+pred] : 0);
        if (matched==length) break;
        while (matched<length) {
            int want=__shfl_sync(ALL,suffix,matched);
            U hit=__ballot_sync(ALL,parent==tail && token==want);
            if (!hit) break;
            tail=__ffs(int(hit))-1;
            ++matched;
        }
        limit=min(cap,budget-length+matched);
        if (limit==n) break;
    }
    // No child of tail has the first missing token. Each later suffix
    // token has a brand-new parent, so no sibling can be duplicated.
    if (matched<length) {
        U ancestors=__shfl_sync(ALL,mask,tail);
        int offset=lane-n, step=matched+offset;
        int id=__shfl_sync(ALL,suffix,step&31);
        if (offset>=0 && step<length && step<STEPS) {
            parent=offset ? lane-1 : tail;
            depth=step+1;
            token=id;
            mask=ancestors | ((ALL<<n) & (ALL>>(31-lane)));
        }
    }
    // A strictly linear lattice ends at depth 15. Extra rows are isolated
    // self-only padding, just like rows beyond a non-native verifier budget.
    if (lane<budget) {
        out.tokens[lane]=token; out.parents[lane]=parent; out.depths[lane]=depth;
        if (out.narrow) static_cast<uint16_t*>(out.masks)[lane]=uint16_t(mask);
        else static_cast<U*>(out.masks)[lane]=mask;
    }
    if (tip.spines) {
        int* meta=reinterpret_cast<int*>(tip.spines+tip.count*BLOCK);
        // Linear construction bypasses 'used'. Root grafts cannot reach the
        // minimum tip depth. Two distinct leaves can never be ancestors.
        bool eligible=lane<budget && depth>=tip.min_depth && !used && (!linear || lane==n-1);
        #pragma unroll 1
        for (int i=0; i<tip.count; ++i) {
            int dep=__reduce_max_sync(ALL,eligible ? depth : 0);
            U hits=__ballot_sync(ALL,eligible && depth==dep);
            int node=__ffs(int(hits))-1; // first in best-first order, or -1
            if (hits) {
                U anc=__shfl_sync(ALL,mask,node);
                if ((anc>>lane)&1u) tip.spines[i*BLOCK+depth]=token;
            }
            if (!lane) {
                meta[2*i]=node;
                if (!tip.legacy()) meta[2*i+1]=dep;
            }
            eligible=eligible && lane!=node;
        }
        if (!lane) meta[tip.legacy() ? 1 : 2*tip.count]=__float_as_int(mean_gap);
    }
}
void select_tree(cudaStream_t s, const bf* gate, const bf* prev, const bf* next, Candidates cand,
                 const int64_t* anchor, Tree tree, int budget, float tau, int branch, bool linear,
                 Graft graft, TipQuery tip, float tau_high_conf, float gap_lo, float gap_hi) {
    selector_lattice_tree_kernel<<<1,256,0,s>>>(gate,prev,next,cand,anchor,tree,budget,tau,branch,
                                                linear,graft,tip,tau_high_conf,gap_lo,gap_hi);
}

// All parents precede their children. The retained prefix includes the
// selected leaf and all its ancestors. Never shift by 32, even at lane 31.
DEV bool write_tip_tail(Tree tree, int node, int base_depth, int keep, int budget, int id) {
    int lane=threadIdx.x;
    // The selector guarantees a leaf. Also protect direct callers supplying
    // a query for a non-leaf against duplicating a retained sibling.
    int first=__shfl_sync(ALL,id,keep);
    if (__any_sync(ALL,lane<keep && tree.parents[lane]==node && tree.tokens[lane]==first))
        return false;
    if (lane>=keep && lane<budget) {
        int off=lane-keep;
        auto masks=static_cast<U*>(tree.masks);
        U tail=(ALL<<keep) & (ALL>>(31-lane));
        tree.tokens[lane]=id;
        tree.parents[lane]=off ? lane-1 : node;
        tree.depths[lane]=base_depth+1+off;
        masks[lane]=masks[node]|tail;
    }
    return true;
}
__global__ __launch_bounds__(32) void apply_tip_graft_kernel(
        int64_t* tokens, int* masks, int* depths, int* parents,
        const int* tip_tokens, const int* tip_len, int capacity, int node, int budget) {
    if (node<MIN_TIP_DEPTH || node>=budget-1) return;
    int base_depth=depths[node];
    if (base_depth<MIN_TIP_DEPTH || base_depth>STEPS) return;
    int length=min(min(*tip_len,capacity),min(PATH-1-base_depth,budget-1-node));
    if (length<=0) return;
    int lane=threadIdx.x, keep=budget-length;
    int id=lane>=keep && lane<budget ? tip_tokens[lane-keep] : 0;
    write_tip_tail({tokens,masks,depths,parents,false},node,base_depth,keep,budget,id);
}
void apply_tip(cudaStream_t s, int64_t* tokens, int* masks, int* depths, int* parents,
               const int* tip_tokens, const int* tip_len, int capacity, int node, int budget) {
    apply_tip_graft_kernel<<<1,32,0,s>>>(tokens,masks,depths,parents,tip_tokens,tip_len,capacity,node,budget);
}

// One graph node after the selector. No host query, reply, or launch on replay.
__global__ __launch_bounds__(256) void gpu_tip31_graft_kernel(
        TipQuery tip, History hist, Tree tree, int budget, int max_len, float gap_thresh,
        const int* context, int last_tip_pos, int* hit, TipPolicy policy) {
    __shared__ int32_t spine[BLOCK];
    __shared__ U winners[TIP_THREADS/32];
    int t=threadIdx.x;
    if (!t && hit) *hit=0;
    const int* meta=reinterpret_cast<const int*>(tip.spines+tip.count*BLOCK);
    float gap=__int_as_float(meta[tip.legacy() ? 1 : 2*tip.count]);
    int deep=gap>=gap_thresh ? tip.count : 0;
    bool fallback=policy.root && gap<policy.root_gap;
    if ((!deep && !fallback) || (context && *context>last_tip_pos)) return;
    int written=*hist.len;
    if (written<=0) return;  // warm-up before the first prefill
    int size=min(written,HIST_CAP);
    TipWindow window{hist.tokens,spine,written-size,size};
    #pragma unroll 1
    for (int i=0; i<deep+int(fallback); ++i) {
        bool root=i==deep;
        int node=root ? 0 : meta[2*i];
        int depth=root ? 0 : (tip.legacy() ? STEPS : meta[2*i+1]);
        if (!root && (depth<tip.min_depth || depth>STEPS || node<depth || node>=budget-1)) continue;
        int avail=min(root ? 6 : max_len,min(PATH-1-depth,budget-1-node));
        avail=min(avail,budget-policy.reserved(gap));
        if (avail<=0) continue;
        if (!root && t<=depth) spine[t]=int32_t(tip.spines[i*BLOCK+t]);
        __syncthreads();
        uint64_t score=window.best(t,depth,root ? 4 : policy.minimum(gap));
        // End positions fit in 16 bits. Narrow losslessly for SM89's native
        // unsigned warp maximum. The vote also fences reuse of the spine.
        U packed=(U(score>>32)<<16) | U(score);
        U best=__reduce_max_sync(ALL,packed);
        if (!(t&31)) winners[t>>5]=best;
        if (!__syncthreads_or(best!=0)) continue;
        if (t>=32) return;
        U winner=__reduce_max_sync(ALL,t<TIP_THREADS/32 ? winners[t] : 0u);
        int first=int(winner&0xffffu)+1;
        int keep=budget-min(avail,size+depth-first);
        int id=t>=keep && t<budget ? window.get(first+t-keep) : 0;
        if (root) {
            // Follow an existing prefix and reclaim one tail row per hit.
            // IDs are already in their final lanes. Never attach a second
            // child with the same token, even when only one row is free.
            int parent=tree.parents[t];
            int token=int(tree.tokens[t]);
            while (keep<budget) {
                int want=__shfl_sync(ALL,id,keep);
                U found=__ballot_sync(ALL,t<keep && parent==node && token==want);
                if (!found) break;
                node=__ffs(int(found))-1;
                ++depth;
                ++keep;
            }
            if (keep==budget) return;
        }
        if (write_tip_tail(tree,node,depth,keep,budget,id) && !t && hit) *hit=root ? -1 : i+1;
        return;
    }
}
void gpu_tip31(cudaStream_t s, TipQuery tip, History hist, Tree tree, int budget, int max_len,
               float gap_thresh, const int* context, int last_tip_pos, int* hit, TipPolicy policy) {
    gpu_tip31_graft_kernel<<<1,TIP_THREADS,0,s>>>(tip,hist,tree,budget,max_len,gap_thresh,
                                                 context,last_tip_pos,hit,policy);
}

// The path has one emitted successor per consumed input, including the
// correction (or bonus) at its last node. A separate grid gathers the taps.
__global__ void match_path_kernel(const int64_t* preds, const int64_t* toks, const int* parents,
                                   Accepted out, int budget, int max_emit, History hist, int* stop) {
    int t=threadIdx.x, cur=0, n=0, parent=t<budget ? parents[t] : -1;
    int64_t token=t<budget ? toks[t] : -1, pred=t<budget ? preds[t] : -1;
    int64_t next;
    int32_t emitted=0;
    do {
        next=__shfl_sync(ALL,pred,cur);
        if (t==n) { out.slots[n]=cur; out.emitted[n]=next; emitted=int32_t(next); }
        ++n;
        cur=__ffs(int(__ballot_sync(ALL,parent==cur && token==next)))-1;
    } while (cur>=0 && n<max_emit && n<PATH);
    // Keep the original acceptance count in the D2H packet for statistics.
    // Limit actual writes before a partial commit can wrap either ring and
    // destroy still-live rows. Only the pending anchor is excluded from KV.
    int take=n;
    if (stop) {
        int stop_at=stop[1], eos_count=min(stop[2],PATH);
        bool eos=false;
        if (eos_count<0) {
            if (U(emitted)<V) eos=(U(stop[3+(emitted>>5)])>>(emitted&31))&1u;
        } else {
            for (int i=0; i<eos_count; ++i) eos |= emitted==stop[3+i];
        }
        U ends=__ballot_sync(ALL,t<n && eos);
        take=min(n,max(0,stop_at-__shfl_sync(ALL,!t ? *out.context : 0,0)));
        if (ends) take=min(take,__ffs(int(ends)));
        if (!t) *stop=take;
    }
    if (hist.tokens) {
        // The old anchor is already in the ring. Broadcast the cursor before
        // lane zero advances it, and append each lane's verified successor.
        int h=__shfl_sync(ALL,!t ? *hist.len : 0,0);
        if (t<take) hist.tokens[(h+t)&(HIST_CAP-1)]=emitted;
        if (!t) *hist.len=h+take;
    }
    if (!t) {
        int pos=*out.context;
        *out.start=pos;
        *out.count=n;
        *out.anchor=next;
        *out.context=pos+n;
    }
}
__global__ void gather_taps_kernel(const uint4* taps, Accepted out) {
    constexpr int WIDTH4=5*D/8;
    int row=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    if (row<*out.count && i<WIDTH4)
        reinterpret_cast<uint4*>(out.taps)[row*WIDTH4+i]=taps[out.slots[row]*WIDTH4+i];
}
void match(cudaStream_t s, const int64_t* preds, const int64_t* toks, const int* parents,
           const bf* taps, Accepted out, int budget, int max_emit, History hist, int* stop) {
    int rows=budget<max_emit ? budget : max_emit;
    match_path_kernel<<<1,NODES,0,s>>>(preds,toks,parents,out,budget,rows,hist,stop);
    gather_taps_kernel<<<dim3((5*D/8+255)/256,rows),256,0,s>>>(
        reinterpret_cast<const uint4*>(taps),out);
}


#else // MUSE_DFLASH2_BINDINGS
using T = const at::Tensor&;
using OptionalTensor = const std::optional<at::Tensor>&;
using Shape = std::initializer_list<int64_t>;

uint64_t tip31_score_cpu(const std::vector<int32_t>& ring, int written,
                         const std::vector<int32_t>& spine, int minimum) {
    TORCH_CHECK(ring.size()==HIST_CAP && written>0 && (spine.size()==1 || spine.size()>MIN_TIP_DEPTH) &&
                spine.size()<=BLOCK && minimum>=3 && minimum<=6,"invalid tip search window");
    if (spine.size()==1) minimum=std::max(minimum,4);
    int size=std::min(written,HIST_CAP);
    TipWindow window{ring.data(),spine.data(),written-size,size};
    uint64_t best=0;
    for (int t=0; t<TIP_THREADS; ++t)
        best=std::max(best,window.best(t,int(spine.size())-1,minimum));
    return best;
}

// Host only. Four flat hash tables store continuation positions. Resolve
// collisions against the actual history, including any leading zero IDs.
// No per-key allocation or pointer chasing on long prompts.
class SuffixIndex {
    std::vector<int> history;
    std::vector<U> positions;
    U capacity=0;

    // Visit the requested suffixes in order of increasing length. The hash
    // adds one older token per step and is identical for insert and lookup.
    template<class Visit>
    void probe(const int* stop, size_t size, int min_n, int max_n, Visit visit) const {
        uint64_t hash=0;
        for (int n=1; n<=max_n && size_t(n)<=size; ++n) {
            hash=(hash ^ U(*(stop-n)+1))*0x9e3779b97f4a7c15ull;
            if (n<min_n) continue;
            size_t base=size_t(n-3)*capacity;
            const U* table=positions.data()+base;
            U slot=U(hash>>32) & (capacity-1);
            while (table[slot] && std::memcmp(stop-n,history.data()+table[slot]-n,n*sizeof(int)))
                slot=(slot+1)&(capacity-1);
            visit(n,base+slot);
        }
    }
public:
    explicit SuffixIndex(const std::vector<int>& prompt) {
        history.reserve(prompt.size()+4096);
        extend(prompt);
    }
    void extend(const std::vector<int>& tokens) {
        for (int id : tokens) TORCH_CHECK(unsigned(id)<V,"suffix token outside vocabulary");
        U begin=U(history.size());
        TORCH_CHECK(begin+tokens.size()+4096<=(1u<<29),"suffix tables exceed 32-bit addressing");
        history.insert(history.end(),tokens.begin(),tokens.end());
        if (!capacity || capacity<2*history.size()) {
            capacity=8192;
            while (capacity<2*(history.size()+4096)) capacity*=2;
            positions.assign(size_t(4)*capacity,0);
            begin=0;
        }
        // Index only positions whose next token is known, never the live suffix.
        for (U end=std::max(3u,begin); end<history.size(); ++end)
            probe(history.data()+end,end,3,6,[&](int, size_t slot) { positions[slot]=end; });
    }
    std::vector<int> match(int limit) const {
        TORCH_CHECK(limit>=0 && limit<=GRAFT,"invalid suffix length");
        if (!limit || history.size()<5) return {};
        size_t start=0;
        probe(history.data()+history.size(),history.size(),4,6,[&](int, size_t slot) {
            if (positions[slot]) start=positions[slot];
        });
        if (!start) return {};
        return {history.begin()+start,history.begin()+std::min(history.size(),start+limit)};
    }
    std::vector<int64_t> match_after(const std::vector<int64_t>& extra, int max_len,
                                     int min_n=3, int max_n=6) const {
        TORCH_CHECK(max_len>=0 && min_n>=3 && min_n<=max_n && max_n<=6,
                    "expected max_len >= 0 and 3 <= min_n <= max_n <= 6");
        // Only these keys can be newer than the index. Include the last
        // committed tokens so a key may straddle the history/extra boundary.
        size_t prefix=std::min(history.size(),size_t(max_n));
        size_t base=history.size()-prefix;
        std::vector<int> window;
        window.reserve(prefix+extra.size());
        window.insert(window.end(),history.begin()+base,history.end());
        for (int64_t token : extra) {
            TORCH_CHECK(uint64_t(token)<V,"suffix token outside vocabulary");
            window.push_back(int(token));
        }
        size_t total=history.size()+extra.size(), start=0;
        if (!max_len || total<=size_t(min_n)) return {};
        const int* stop=window.data()+window.size();
        probe(stop,window.size(),min_n,max_n,[&](int n, size_t slot) {
            // A longer hit replaces a shorter one. At equal length the first
            // local hit wins, including overlapping repeats within the draft.
            size_t first=std::max(prefix,size_t(n));
            for (size_t end=window.size(); end>first; ) {
                --end;
                if (!std::memcmp(stop-n,window.data()+end-n,n*sizeof(int))) {
                    start=base+end;
                    return;
                }
            }
            if (positions[slot]) start=positions[slot];
        });
        if (!start) return {};
        size_t count=std::min(size_t(max_len),total-start);
        std::vector<int64_t> result;
        result.reserve(count);
        for (size_t i=start; i<start+count; ++i)
            result.push_back(i<history.size() ? history[i] : extra[i-history.size()]);
        return result;
    }
};

// Check CPU-visible metadata only. Graph replay never re-enters these bindings.
class Args {
    c10::Device device;
    static c10::Device checked(T ref) {
        TORCH_CHECK(ref.is_cuda(), "DFlash-2 expects CUDA tensors");
        return ref.device();
    }
    c10::cuda::CUDAGuard guard;
public:
    cudaStream_t stream;
    explicit Args(T ref) : device(checked(ref)), guard(device),
        stream(c10::cuda::getCurrentCUDAStream(device.index()).stream()) {}

    void* data(T x, at::ScalarType type, int align, Shape shape) const {
        TORCH_CHECK(x.device()==device && x.is_contiguous() && x.scalar_type()==type &&
                    (!shape.size() || x.sizes()==at::IntArrayRef(shape)) &&
                    uintptr_t(x.data_ptr())%align==0,
                    "expected contiguous ", type, " ", at::IntArrayRef(shape), " on ", device,
                    " with ",align,"-byte alignment, got ",x.scalar_type()," ",x.sizes()," on ",x.device());
        return x.data_ptr();
    }
    bf* b(T x, Shape dims) const {
        return static_cast<bf*>(data(x,at::kBFloat16,16,dims));
    }
    float* f(T x, Shape dims) const {
        return static_cast<float*>(data(x,at::kFloat,4,dims));
    }
    int* i(T x, int n=1) const {
        return static_cast<int*>(data(x,at::kInt,4,{n}));
    }
    int64_t* l(T x, Shape dims={1}) const {
        return static_cast<int64_t*>(data(x,at::kLong,8,dims));
    }
    Weights w(T q, T scale, T off, int n, int k) const {
        return {static_cast<uint8_t*>(data(q,at::kByte,16,{n,k/2})),
                static_cast<fp16*>(data(scale,at::kHalf,2,{n,k/256})),
                static_cast<fp16*>(data(off,at::kHalf,2,{n,k/256}))};
    }
    Ring ring(T k, T v) const {
        TORCH_CHECK(k.data_ptr()!=v.data_ptr(),"K and V must be separate");
        return {b(k,{8,W,128}),b(v,{8,W,128})};
    }
    Candidates cand(T ids, T vals) const {
        return {l(ids,{STEPS,16}),static_cast<float*>(data(vals,at::kFloat,8,{STEPS,16}))};
    }
    TipQuery query(T x, int depth, int count) const {
        TipQuery tip{nullptr,depth,count};
        int words=(2*BLOCK+2)*count+1;
        tip.spines=tip.legacy() ? l(x,{BLOCK+1}) : static_cast<int64_t*>(data(x,at::kInt,8,{words}));
        return tip;
    }
    History history(T tokens, T len) const {
        History hist{i(tokens,HIST_CAP),i(len)};
        TORCH_CHECK(uintptr_t(hist.len)-uintptr_t(hist.tokens)>=HIST_CAP*sizeof(int32_t),
                    "history cursor overlaps token storage");
        return hist;
    }
};

int rows(T x, int limit=2048) {
    TORCH_CHECK(x.dim()>=1 && x.size(0)>0 && x.size(0)<=limit,"invalid row count ",x.sizes());
    return int(x.size(0));
}
void check_epsilon(float x) {
    TORCH_CHECK(std::isfinite(x) && x>0.f,"epsilon must be positive and finite");
}
void w4a16_q4_gemm(T x, T q, T scale, T offset, T out) {
    Args a(x);
    int m=rows(x);
    TORCH_CHECK(x.dim()==2 && q.dim()==2 && q.size(0)>0 && q.size(0)<=INT_MAX &&
                x.size(1)>0 && x.size(1)<=INT_MAX && q.size(0)%16==0 && x.size(1)%256==0,
                "expected [M,K], [N,K/2], N divisible by 16 and K divisible by 256");
    int k=int(x.size(1)), n=int(q.size(0));
    TORCH_CHECK(x.data_ptr()!=out.data_ptr(),"GEMM requires separate output");
    gemm(a.stream,m,n,k,a.b(x,{m,k}),a.w(q,scale,offset,n,k),a.b(out,{m,n}));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bf16_projection(T x, T weight, T out) {
    Args a(x);
    int m=rows(x,16), n=rows(weight);
    TORCH_CHECK((m==16 && n==1664) || (m==15 && n==256),"invalid draft BF16 projection");
    projection(a.stream,m,n,a.b(x,{m,D}),a.b(weight,{n,D}),a.b(out,{m,n}));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void embed_raw_q4(T ids, T q, T sc, T off, T out) {
    Args a(ids);
    int m=rows(ids,65535);
    embed(a.stream,m,a.l(ids,{m}),-1,a.w(q,sc,off,V,D),a.b(out,{m,D}));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fill_block_embed_raw(T anchor, int mask, T q, T sc, T off, T out) {
    Args a(anchor);
    TORCH_CHECK(mask>=0 && mask<V,"invalid mask token");
    embed(a.stream,16,a.l(anchor),mask,a.w(q,sc,off,V,D),a.b(out,{16,D}));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void rms_norm(T x, T weight, T out, float eps) {
    Args a(x);
    int m=rows(x,INT_MAX);
    check_epsilon(eps);
    normalize(a.stream,m,a.b(x,{m,D}),a.f(weight,{D}),a.b(out,{m,D}),eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void grouped_conv_prepare(T x, T dyn, T base, T out) {
    Args a(x);
    TORCH_CHECK(x.data_ptr()!=out.data_ptr(),"convolution requires a separate output");
    prepare(a.stream,a.b(x,{16,D}),a.b(dyn,{16,1664}),a.b(base,{2,2,D}),a.b(out,{16,D}));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void grouped_conv_finish_add_norm(T y, T dyn, T base, T residual, T norm, T out, float eps) {
    Args a(y);
    check_epsilon(eps);
    TORCH_CHECK(y.data_ptr()!=residual.data_ptr() && y.data_ptr()!=out.data_ptr() &&
                residual.data_ptr()!=out.data_ptr(),"keep convolution, residual and norm buffers separate");
    finish(a.stream,a.b(y,{16,D}),a.b(dyn,{16,1664}),a.b(base,{2,2,D}),a.b(residual,{16,D}),
           a.f(norm,{D}),a.b(out,{16,D}),eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void swiglu_bf16(T gu, T out) {
    Args a(gu);
    TORCH_CHECK(gu.data_ptr()!=out.data_ptr(),"SwiGLU requires a separate output");
    swiglu(a.stream,a.b(gu,{16,2*F}),a.b(out,{16,F}));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void inject_kv_scatter(T raw, T weight, T k, T v, T pos, T count) {
    Args a(raw);
    int m=rows(raw);
    scatter(a.stream,m,a.b(raw,{m,2048}),a.f(weight,{128}),a.ring(k,v),a.i(pos),a.i(count),0,0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void inject_kv_scatter_host(T raw, T weight, T k, T v, int pos, int count) {
    Args a(raw);
    int m=rows(raw);
    TORCH_CHECK(count>=0 && count<=m && pos>=0 && pos<=1048576-count,"invalid KV range");
    scatter(a.stream,m,a.b(raw,{m,2048}),a.f(weight,{128}),a.ring(k,v),nullptr,nullptr,pos,count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void dflash2_swa_bidir_attn(T raw, T qw, T kw, T k, T v, T ctx, T out, T partial) {
    Args a(raw);
    TORCH_CHECK(partial.numel()>=PARTIAL,"attention needs ",PARTIAL," floats");
    auto buf=static_cast<float*>(a.data(partial,at::kFloat,16,{}));
    attention(a.stream,a.b(raw,{16,WIDTH}),a.f(qw,{128}),a.f(kw,{128}),a.ring(k,v),
              a.i(ctx),a.b(out,{16,Q}),buf);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void topk16_vocab(T logits, T ids, T vals, T scratch, std::optional<int> vocab_size,
                  OptionalTensor hot_vocab_ids_opt) {
    Args a(logits);
    TORCH_CHECK(logits.dim()==2 && logits.size(1)>=16 && logits.size(1)<=V &&
                logits.size(1)%16==0 && (!vocab_size || *vocab_size==logits.size(1)),
                "expected 15 rows and a vocabulary in 16..202048 divisible by 16");
    int vocab=int(logits.size(1));
    auto dtype=scratch.scalar_type();
    TORCH_CHECK((dtype==at::kInt || dtype==at::kUInt32 || dtype==at::kFloat) &&
                scratch.numel()>=TOP_SCRATCH,"topk scratch requires at least ",TOP_SCRATCH," 32-bit words");
    topk(a.stream,a.b(logits,{STEPS,vocab}),a.cand(ids,vals),
         static_cast<U*>(a.data(scratch,dtype,4,{})),vocab,
         hot_vocab_ids_opt ? a.l(*hot_vocab_ids_opt,{vocab}) : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void selector_lattice_tree(T gate, T prev, T next, T ids, T values, T anchor,
                           T tokens, T masks, T depths, T parents, int budget, float tau,
                           int branch, bool linear, OptionalTensor graft_tokens,
                           OptionalTensor graft_len_gpu, int max_graft, OptionalTensor tip_query,
                           float tau_high_conf, float gap_lo, float gap_hi,
                           int tip_min_depth, int tip_max_candidates) {
    Args a(gate);
    TORCH_CHECK(budget>=1 && budget<=NODES && branch>=1 && branch<=16 &&
                max_graft>=0 && max_graft<=GRAFT && tau>0.f && std::isfinite(tau) &&
                std::isfinite(tau_high_conf) && std::isfinite(gap_lo) && std::isfinite(gap_hi),
                "invalid tree parameters");
    TORCH_CHECK(tip_min_depth>=MIN_TIP_DEPTH && tip_min_depth<=STEPS &&
                tip_max_candidates>=1 && tip_max_candidates<=4,"invalid tip selection parameters");
    bool narrow=masks.scalar_type()==at::kUInt16;
    TORCH_CHECK(!narrow || budget<=16,"budgets above 16 require int32 masks");
    auto capacity=[budget](T x) {
        int size=rows(x,NODES);
        TORCH_CHECK(size>=budget,"tree output smaller than budget");
        return size;
    };
    Tree tree{a.l(tokens,{capacity(tokens)}),
              a.data(masks,narrow ? at::kUInt16 : at::kInt,narrow ? 2 : 4,{capacity(masks)}),
              a.i(depths,capacity(depths)),a.i(parents,capacity(parents)),narrow};
    Graft graft{};
    if (max_graft && budget>=20) {
        TORCH_CHECK(graft_tokens && graft_len_gpu,"grafting requires tokens and length buffers");
        graft={a.l(*graft_tokens,{GRAFT}),a.i(*graft_len_gpu),max_graft};
    }
    TORCH_CHECK(!tip_query || (budget>=20 && !narrow),"tip query requires budget >= 20 and int32 masks");
    TipQuery tip{nullptr,tip_min_depth,tip_max_candidates};
    if (tip_query) tip=a.query(*tip_query,tip_min_depth,tip_max_candidates);
    select_tree(a.stream,a.b(gate,{STEPS,256}),a.b(prev,{V,256}),a.b(next,{V,256}),
                a.cand(ids,values),a.l(anchor),tree,budget,tau,branch,linear,graft,tip,
                tau_high_conf,gap_lo,gap_hi);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void apply_tip_graft(T tokens, T masks, T depths, T parents, T tip_tokens, T tip_len,
                     int node, int budget) {
    Args a(tokens);
    int capacity=rows(tip_tokens,PATH-1-MIN_TIP_DEPTH);
    TORCH_CHECK(budget>=20 && budget<=NODES && node>=-1 && node<budget && capacity>=BLOCK,
                "invalid tip graft parameters");
    apply_tip(a.stream,a.l(tokens,{NODES}),a.i(masks,NODES),a.i(depths,NODES),
              a.i(parents,NODES),a.i(tip_tokens,capacity),a.i(tip_len),capacity,node,budget);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gpu_tip31_graft(T tip_query, T hist_tokens, T hist_len, T tokens, T masks, T depths,
                     T parents, int budget, int tip_max_len, float tip_gap_thresh,
                     int tip_max_candidates, int tip_min_depth, OptionalTensor ctx,
                     int last_tip_pos, OptionalTensor hit, int tip_min_match, int tip_min_match_low_gap,
                     float tip_high_gap, int tip_protect_slots, float tip_full_gap,
                     bool tip_root_fallback, float tip_root_gap) {
    Args a(tokens);
    TORCH_CHECK(budget>=20 && budget<=NODES && std::isfinite(tip_gap_thresh) &&
                tip_min_depth>=MIN_TIP_DEPTH && tip_min_depth<=STEPS &&
                tip_max_len>=1 && tip_max_len<PATH-tip_min_depth &&
                tip_max_candidates>=1 && tip_max_candidates<=4 &&
                tip_min_match>=3 && tip_min_match<=6 && tip_min_match_low_gap>=3 &&
                tip_min_match_low_gap<=6 && tip_protect_slots>=0 && tip_protect_slots<=budget-2 &&
                std::isfinite(tip_high_gap) && std::isfinite(tip_full_gap) &&
                std::isfinite(tip_root_gap),"invalid GPU tip parameters");
    Tree tree{a.l(tokens,{NODES}),a.i(masks,NODES),a.i(depths,NODES),a.i(parents,NODES),false};
    gpu_tip31(a.stream,a.query(tip_query,tip_min_depth,tip_max_candidates),
              a.history(hist_tokens,hist_len),tree,budget,tip_max_len,tip_gap_thresh,
              ctx ? a.i(*ctx) : nullptr,last_tip_pos,hit ? a.i(*hit) : nullptr,
              {tip_min_match,tip_min_match_low_gap,tip_protect_slots,tip_high_gap,tip_full_gap,
               tip_root_gap,tip_root_fallback});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void match_and_gather_taps(T preds, T toks, T parents, T taps, T inject, T slots,
                           T emitted, T count, T anchor, T pos, T ctx, int budget,
                           std::optional<int> max_emit, OptionalTensor hist_tokens, OptionalTensor hist_len,
                           OptionalTensor stop) {
    Args a(preds);
    int m=rows(preds,NODES), n=rows(toks,NODES), p=rows(parents,NODES);
    TORCH_CHECK(budget>=1 && budget<=m && budget<=n && budget<=p &&
                pos.data_ptr()!=ctx.data_ptr() && taps.data_ptr()!=inject.data_ptr(),
                "invalid match budget or aliasing");
    // Standalone callers can still supply the original 16-row output buffers.
    int capacity=rows(inject,PATH), limit=max_emit.value_or(capacity);
    TORCH_CHECK((capacity==BLOCK || capacity==PATH) && limit>=1 && limit<=capacity,
                "invalid accepted path capacity or max_emit");
    Accepted out{a.b(inject,{capacity,5,D}),a.i(slots,capacity),a.l(emitted,{capacity}),a.i(count),
                 a.l(anchor),a.i(pos),a.i(ctx)};
    TORCH_CHECK(bool(hist_tokens)==bool(hist_len),"supply both hist_tokens and hist_len");
    History hist=hist_tokens ? a.history(*hist_tokens,*hist_len) : History{};
    match(a.stream,a.l(preds,{m}),a.l(toks,{n}),a.i(parents,p),a.b(taps,{m,5,D}),out,budget,limit,
          hist,stop ? a.i(*stop,STOP_WORDS) : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
} // namespace df

#ifdef MUSE_DFLASH2_BINDINGS
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace df;
    using pybind11::arg;
    m.attr("SPLITS")=SPLITS;
    m.attr("PART")=PART;
    m.attr("ATTN_PARTIAL_FLOATS")=PARTIAL;
    m.attr("TOPK_SCRATCH_WORDS")=TOP_SCRATCH;
    m.attr("HIST_CAP")=HIST_CAP;
    m.attr("STOP_WORDS")=STOP_WORDS;
    m.def("_tip31_score_cpu",&tip31_score_cpu,arg("ring"),arg("written"),arg("spine"),arg("minimum")=3);
    m.def("_effective_tau",&effective_tau,arg("tau"),arg("tau_high_conf"),arg("gap_lo"),
          arg("gap_hi"),arg("mean_gap"));
    // Bench scripts may load both dflash2_cuda and dflash2_muse.dflash2_cuda.
    if (auto existing=pybind11::detail::get_type_handle(typeid(SuffixIndex),false)) {
        m.attr("_SuffixIndex")=existing;
    } else {
        pybind11::class_<SuffixIndex>(m,"_SuffixIndex",pybind11::module_local())
            .def(pybind11::init<const std::vector<int>&>())
            .def("extend",&SuffixIndex::extend)
            .def("match",&SuffixIndex::match)
            .def("match_after",&SuffixIndex::match_after,arg("extra"),arg("max_len")=16,
                 arg("min_n")=3,arg("max_n")=6);
    }
    m.def("w4a16_q4_gemm",&w4a16_q4_gemm);
    m.def("w4a16_q4_gemm_b1",&w4a16_q4_gemm);
    m.def("bf16_projection",&bf16_projection);
    m.def("embed_raw_q4",&embed_raw_q4);
    m.def("fill_block_embed_raw",&fill_block_embed_raw,arg("anchor_gpu"),arg("mask_token_id")=201818,
          arg("emb_packed"),arg("emb_scale"),arg("emb_offset"),arg("out"));
    m.def("rms_norm",&rms_norm,arg("x"),arg("weight"),arg("out"),arg("eps")=1.e-5f);
    m.def("grouped_conv_prepare",&grouped_conv_prepare);
    m.def("grouped_conv_finish_add_norm",&grouped_conv_finish_add_norm,arg("y"),arg("dyn"),
          arg("base"),arg("residual"),arg("norm_w"),arg("out"),arg("eps")=1.e-5f);
    m.def("swiglu_bf16",&swiglu_bf16);
    m.def("inject_kv_scatter",&inject_kv_scatter);
    m.def("inject_kv_scatter_host",&inject_kv_scatter_host);
    m.def("dflash2_swa_bidir_attn",&dflash2_swa_bidir_attn);
    m.def("topk16_vocab",&topk16_vocab,arg("logits"),arg("ids"),arg("vals"),arg("scratch"),
          arg("vocab_size")=pybind11::none(),arg("hot_vocab_ids_opt")=pybind11::none());
    m.def("selector_lattice_tree",&selector_lattice_tree,arg("gate"),arg("sel_prev"),arg("sel_next"),
          arg("cand_ids"),arg("unary_vals"),arg("anchor_gpu"),arg("out_toks"),arg("out_masks"),
          arg("out_depths"),arg("out_parents"),arg("budget")=16,arg("tau")=2.f,
          arg("max_branch")=8,arg("linear_only")=false,arg("graft_tokens")=pybind11::none(),
          arg("graft_len_gpu")=pybind11::none(),arg("max_graft")=0,arg("tip_query")=pybind11::none(),
          arg("tau_high_conf")=0.f,arg("gap_lo")=2.5f,arg("gap_hi")=5.f,
          arg("tip_min_depth")=STEPS,arg("tip_max_candidates")=1);
    m.def("apply_tip_graft",&apply_tip_graft,arg("tokens"),arg("masks_i32"),arg("depths"),arg("parents"),
          arg("tip_tokens"),arg("tip_len_i32"),arg("d15_node_i32"),arg("budget"));
    m.def("gpu_tip31_graft",&gpu_tip31_graft,arg("tip_query"),arg("hist_tokens"),arg("hist_len"),
          arg("tokens"),arg("masks_i32"),arg("depths"),arg("parents"),arg("budget"),
          arg("tip_max_len")=16,arg("tip_gap_thresh")=5.f,arg("tip_max_candidates")=1,
          arg("tip_min_depth")=STEPS,arg("ctx_len_gpu")=pybind11::none(),arg("last_tip_pos")=INT_MAX,
          arg("tip_hit")=pybind11::none(),arg("tip_min_match")=3,arg("tip_min_match_low_gap")=3,
          arg("tip_high_gap")=5.f,arg("tip_protect_slots")=0,arg("tip_full_gap")=8.5f,
          arg("tip_root_fallback")=false,arg("tip_root_gap")=4.5f);
    m.def("match_and_gather_taps",&match_and_gather_taps,arg("target_preds"),arg("prop_toks"),
          arg("prop_parents"),arg("target_taps"),arg("out_inject_taps"),arg("out_slots"),
          arg("out_emitted"),arg("out_acc_len"),arg("out_new_anchor"),arg("out_inject_pos"),
          arg("ctx_len_gpu"),arg("budget")=16,arg("max_emit")=pybind11::none(),
          arg("hist_tokens")=pybind11::none(),arg("hist_len")=pybind11::none(),arg("stop")=pybind11::none());
}
#endif

