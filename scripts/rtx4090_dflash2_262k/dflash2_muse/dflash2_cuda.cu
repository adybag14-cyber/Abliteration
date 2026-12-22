// SM89 DFlash-2. All workspaces and graph input/output addresses belong to the caller.
// Build the CUDA and PyTorch halves of this translation unit separately.
#include <cstdint>
#include <climits>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifdef MUSE_DFLASH2_BINDINGS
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
constexpr int GROUPS = D / 16, Q = 4096, KV = 1024, WIDTH = Q + 2 * KV;
constexpr int SPLITS = 17, PART = 132, PARTIAL = SPLITS * 16 * 32 * PART;
constexpr int TOP_SCRATCH = STEPS * 16 * 16;
static_assert(PARTIAL == 1148928 && TOP_SCRATCH == 3840);
struct Weights { const uint8_t* q; const fp16 *scale, *offset; };
struct Ring { bf *k, *v; };
struct Candidates { int64_t* ids; float* values; };
struct Tree { int64_t* tokens; uint16_t* masks; int *depths, *parents; };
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
void topk(cudaStream_t, const bf*, Candidates, U*);
void select_tree(cudaStream_t, const bf*, const bf*, const bf*, Candidates, const int64_t*,
                 Tree, int, float, int, bool);
void match(cudaStream_t, const int64_t*, const int64_t*, const int*, const bf*, Accepted, int);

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
    __shared__ float4 tmp[8][32];
    int t=threadIdx.x, warp=t>>5, lane=t&31, r=lane>>2, c=lane&3;
    int col=8*blockIdx.x, k0=warp*32+c*8;
    const bf* w=weight+(col+r)*D+k0;
    const bf* u=x+r*D+k0;
    float4 a{};
    #pragma unroll 2
    for (int i=0; i<D; i+=256) {
        uint4 v=stream128(w+i), lo=*reinterpret_cast<const uint4*>(u+i);
        uint4 hi=r+8<m ? *reinterpret_cast<const uint4*>(u+8*D+i) : make_uint4(0,0,0,0);
        mma(a,lo.x,hi.x,lo.y,hi.y,v.x,v.y);
        mma(a,lo.z,hi.z,lo.w,hi.w,v.z,v.w);
    }
    tmp[warp][lane]=a;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int i=1; i<8; ++i) {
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

template<int Side>
DEV bf conv(const bf* x, const bf* dyn, const bf* base, int t, int c) {
    const bf* d = dyn + (t*4 + Side*2)*GROUPS + (c >> 4);
    const bf* b = base + Side*2*D + c;
    float a = (float(b[0]) + float(d[0])) * float(x[t*D+c]);
    if (t) a = __fadd_rn(a, __fmul_rn(float(b[D]) + float(d[GROUPS]), float(x[(t-1)*D+c])));
    return __float2bfloat16_rn(a);
}
__global__ void grouped_conv_prepare_kernel(const bf* x, const bf* dyn, const bf* base, bf* out) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    out[t*D+c] = conv<0>(x,dyn,base,t,c);
}
void prepare(cudaStream_t s, const bf* x, const bf* dyn, const bf* base, bf* out) {
    grouped_conv_prepare_kernel<<<dim3(26,16),256,0,s>>>(x,dyn,base,out);
}

// Fuse the second convolution, BF16 residual add and next layer's RMSNorm.
// Keep the separate BF16 rounding points of the reference forward pass.
template<bool Finish>
__global__ __launch_bounds__(512) void rms_kernel(const bf* x, const bf* dyn, const bf* base,
        bf* residual, const float* weight, bf* out, float eps) {
    int row = blockIdx.x, i = threadIdx.x;
    __shared__ float partial[16];
    float a[13], sum = 0;
    #pragma unroll
    for (int j=0; j<13; ++j) {
        int c = i + j*512;
        size_t k = size_t(row)*D+c;
        if constexpr (Finish) {
            bf y = conv<1>(x,dyn,base,row,c);
            bf z = __float2bfloat16_rn(float(residual[k]) + float(y));
            residual[k] = z;
            a[j] = float(z);
        } else a[j] = float(x[k]);
        sum = fmaf(a[j], a[j], sum);
    }
    sum = sum_warp(sum);
    if (!(i & 31)) partial[i>>5] = sum;
    __syncthreads();
    float inv = rsqrtf(sum_warp<16>(partial[i & 15]) / D + eps);
    #pragma unroll
    for (int j=0; j<13; ++j) {
        int c = i + j*512;
        out[size_t(row)*D+c] = __float2bfloat16_rn(a[j] * inv * weight[c]);
    }
}
void normalize(cudaStream_t s, int m, const bf* x, const float* w, bf* out, float eps) {
    rms_kernel<false><<<m,512,0,s>>>(x,nullptr,nullptr,nullptr,w,out,eps);
}
void finish(cudaStream_t s, const bf* y, const bf* dyn, const bf* base, bf* res,
            const float* w, bf* out, float eps) {
    rms_kernel<true><<<16,512,0,s>>>(y,dyn,base,res,w,out,eps);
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
        float reduce[2][16][16];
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
constexpr int SHARD = V/16;
DEV U top_key(bf value, int local) {
    U u=__bfloat16_as_ushort(value);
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
__global__ __launch_bounds__(512) void topk_shards_kernel(const bf* logits, U* scratch) {
    __shared__ U winners[16*16];
    int t=threadIdx.x, lane=t&31, base=(blockIdx.y*16+blockIdx.x);
    logits+=base*SHARD;
    constexpr int ITEMS=(SHARD+511)/512;
    U keys[ITEMS];
    #pragma unroll
    for (int j=0; j<ITEMS; ++j) {
        int k=j*512+t;
        keys[j]=k<SHARD ? top_key(logits[k],k) : 0;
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
__global__ void topk_merge_kernel(const bf* logits, const U* scratch, Candidates out) {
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
        int token=(item>>4)*SHARD + ((~scratch[item])&0xffff);
        out.ids[slot*16+lane]=token;
        out.values[slot*16+lane]=float(logits[slot*V+token]);
    }
}
void topk(cudaStream_t s, const bf* logits, Candidates out, U* scratch) {
    topk_shards_kernel<<<dim3(16,STEPS),512,0,s>>>(logits,scratch);
    topk_merge_kernel<<<STEPS,32,0,s>>>(logits,scratch,out);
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
        Tree out, int budget, float tau, int branch, bool linear) {
    __shared__ __align__(8) float scores[STEPS][16][16];
    int t=threadIdx.x, warp=t>>5, lane=t&31;
    int64_t seed=*anchor;
    for (int e=warp; e<budget-1; e+=8) {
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
    __syncthreads();
    int c=lane&15;
    if (!linear) {
        for (int e=0; e<budget-1; ++e) {
            int p=t>>4;
            float x=scores[e][p][c];
            x=(x-max_warp<16>(x))/tau;
            float logp=x-logf(sum_warp<16>(expf(x)));
            scores[e][p][c]=logp;
        }
        __syncthreads();
    }
    if (warp) return;
    if (!lane) {
        out.tokens[0]=seed; out.parents[0]=-1; out.depths[0]=0; out.masks[0]=1;
    }
    if (linear) {
        int p=0;
        for (int n=1; n<budget; ++n) {
            float x=scores[n-1][p][c];
            p=first16(x==max_warp<16>(x));
            if (!lane) {
                out.tokens[n]=cand.ids[(n-1)*16+p]; out.parents[n]=n-1;
                out.depths[n]=n; out.masks[n]=uint16_t((1u<<(n+1))-1);
            }
        }
        return;
    }

    // One cached frontier maximum per parent in lanes 0..15. At each pop
    // only that parent and the newly inserted node need a new child search.
    // The two half-warps do these searches together. Earlier parents win ties.
    int depth=0, pred=0, used=0, mask=1, last=0, pick=0;
    double path=0., key=-CUDART_INF;
    for (int n=1; n<budget; ++n) {
        int src=lane<16 ? n-1 : last;
        int e=__shfl_sync(ALL,depth,src);
        int p=__shfl_sync(ALL,pred,src);
        int taken=__shfl_sync(ALL,used,src);
        float x=scores[e][p][c];
        if (taken&(1<<c)) x=-CUDART_INF_F;
        float best=max_warp<16>(x);
        int idx=first16(x==best);
        int half_lane=(lane==last && n>1) ? 16 : 0;
        float score=__shfl_sync(ALL,best,half_lane);
        int child=__shfl_sync(ALL,idx,half_lane);
        if (lane==n-1 || lane==last) {
            pick=child;
            key=__popc(used)<branch ? path+double(score) : -CUDART_INF;
        }
        double win=key;
        #pragma unroll
        for (int i=8; i; i/=2) win=fmax(win,__shfl_xor_sync(ALL,win,i));
        win=__shfl_sync(ALL,win,0);
        last=max(0,__ffs(int(__ballot_sync(ALL,key==win)))-1);
        int chosen=__shfl_sync(ALL,pick,last);
        int d=__shfl_sync(ALL,depth,last)+1;
        int bits=__shfl_sync(ALL,mask,last)|(1<<n);
        if (lane==last) used|=1<<chosen;
        if (lane==n) {
            path=win; pred=chosen; depth=d; mask=bits;
            out.tokens[n]=cand.ids[(d-1)*16+chosen]; out.parents[n]=last;
            out.depths[n]=d; out.masks[n]=uint16_t(bits);
        }
    }
}
void select_tree(cudaStream_t s, const bf* gate, const bf* prev, const bf* next, Candidates cand,
                 const int64_t* anchor, Tree tree, int budget, float tau, int branch, bool linear) {
    selector_lattice_tree_kernel<<<1,256,0,s>>>(gate,prev,next,cand,anchor,tree,budget,tau,branch,linear);
}

// The path has one emitted successor per consumed input, including the
// correction (or bonus) at its last node. A separate grid gathers the taps.
__global__ void match_path_kernel(const int64_t* preds, const int64_t* toks, const int* parents,
                                   Accepted out, int budget) {
    int t=threadIdx.x, cur=0, n=0, parent=t<budget ? parents[t] : -1;
    int64_t token=t<budget ? toks[t] : -1, pred=t<budget ? preds[t] : -1;
    int64_t next;
    do {
        next=__shfl_sync(ALL,pred,cur);
        if (t==n) { out.slots[n]=cur; out.emitted[n]=next; }
        ++n;
        cur=__ffs(int(__ballot_sync(ALL,parent==cur && token==next)))-1;
    } while (cur>=0 && n<budget);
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
           const bf* taps, Accepted out, int budget) {
    match_path_kernel<<<1,32,0,s>>>(preds,toks,parents,out,budget);
    gather_taps_kernel<<<dim3((5*D/8+255)/256,budget),256,0,s>>>(reinterpret_cast<const uint4*>(taps),out);
}


#else // MUSE_DFLASH2_BINDINGS
using T = const at::Tensor&;
using Shape = std::initializer_list<int64_t>;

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
void topk16_vocab(T logits, T ids, T vals, T scratch) {
    Args a(logits);
    auto dtype=scratch.scalar_type();
    TORCH_CHECK((dtype==at::kInt || dtype==at::kUInt32 || dtype==at::kFloat) &&
                scratch.numel()>=TOP_SCRATCH,"topk scratch requires at least ",TOP_SCRATCH," 32-bit words");
    topk(a.stream,a.b(logits,{STEPS,V}),a.cand(ids,vals),static_cast<U*>(a.data(scratch,dtype,4,{})));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void selector_lattice_tree(T gate, T prev, T next, T ids, T values, T anchor,
                           T tokens, T masks, T depths, T parents, int budget, float tau,
                           int branch, bool linear) {
    Args a(gate);
    TORCH_CHECK(budget>=1 && budget<=16 && branch>=1 && branch<=16 &&
                tau>0.f && std::isfinite(tau),"invalid tree parameters");
    Tree tree{a.l(tokens,{16}),static_cast<uint16_t*>(a.data(masks,at::kUInt16,2,{16})),
              a.i(depths,16),a.i(parents,16)};
    select_tree(a.stream,a.b(gate,{STEPS,256}),a.b(prev,{V,256}),a.b(next,{V,256}),
                a.cand(ids,values),a.l(anchor),tree,budget,tau,branch,linear);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void match_and_gather_taps(T preds, T toks, T parents, T taps, T inject, T slots,
                           T emitted, T count, T anchor, T pos, T ctx, int budget) {
    Args a(preds);
    int m=rows(preds,16), n=rows(toks,16), p=rows(parents,16);
    TORCH_CHECK(budget>=1 && budget<=m && budget<=n && budget<=p &&
                pos.data_ptr()!=ctx.data_ptr() && taps.data_ptr()!=inject.data_ptr(),
                "invalid match budget or aliasing");
    Accepted out{a.b(inject,{16,5,D}),a.i(slots,16),a.l(emitted,{16}),a.i(count),
                 a.l(anchor),a.i(pos),a.i(ctx)};
    match(a.stream,a.l(preds,{m}),a.l(toks,{n}),a.i(parents,p),a.b(taps,{m,5,D}),out,budget);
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
    m.def("topk16_vocab",&topk16_vocab);
    m.def("selector_lattice_tree",&selector_lattice_tree,arg("gate"),arg("sel_prev"),arg("sel_next"),
          arg("cand_ids"),arg("unary_vals"),arg("anchor_gpu"),arg("out_toks"),arg("out_masks"),
          arg("out_depths"),arg("out_parents"),arg("budget")=16,arg("tau")=2.f,
          arg("max_branch")=8,arg("linear_only")=false);
    m.def("match_and_gather_taps",&match_and_gather_taps,arg("target_preds"),arg("prop_toks"),
          arg("prop_parents"),arg("target_taps"),arg("out_inject_taps"),arg("out_slots"),
          arg("out_emitted"),arg("out_acc_len"),arg("out_new_anchor"),arg("out_inject_pos"),
          arg("ctx_len_gpu"),arg("budget")=16);
}
#endif

