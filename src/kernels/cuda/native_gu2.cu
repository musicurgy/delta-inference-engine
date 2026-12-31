// src/kernels/cuda/native_gu2.cu - STRATA_GU2=1|2: the grouped gate/up rows at n_embd 5120, two rows per warp (IQ1_S,
// IQ2_XXS, IQ2_S).  Off by default; native_expert_grouped launches it.  CUDA only.
//
// From Basalt's src/kernels/cuda/gu2.cuh (github.com/jesdga95/basalt; MIT, Copyright (c) 2026 Jesus Gulfo:
// third_party/basalt/LICENSE), cut to rows of 160 calls, without its launch chaining, and with IQ1_S's sum written as
// this engine's Split<19> has it (the q8_1 block's stored activation sum).  Ours: IQ2_S, groups of four entries one row
// at a time, and STRATA_GU2=2's IQ2_XXS sign masks.
//
// A row of 5120 values is 160 calls, five whole passes of a warp, so there are no idle lanes to win back.  What the
// layout saves: one activation load serves both rows, and the codebook grid is copied to shared memory once per 16 rows
// instead of once per 8 (IQ1_S: today's kernel reads its grid from global memory for every value).  Each lane sums the calls k = lane, lane + 32, ... of a row in native_gu_multi_kernel's order,
// then the same warp sum: meant to give the same bits, which native_expert_bench --bytes checks.
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::kernels {
namespace {

constexpr int KC = 160;        // calls (q8_1 blocks) per row: n_embd 5120
constexpr int GU2_ROWS = 16;   // rows per block, two per warp

__device__ __forceinline__ uint32_t ldw(const uint8_t* p) { return __ldg((const unsigned int*) p); }
// the 32-bit value at the 2-byte aligned p
__device__ __forceinline__ uint32_t int_at(const uint8_t* p) {
    const uint8_t* a = (const uint8_t*) ((uintptr_t) p & ~(uintptr_t) 3);
    return __funnelshift_r(ldw(a), ldw(a + 4), ((uint32_t) (uintptr_t) p & 2u) << 3);
}
// the two 32-bit values at the 2-byte aligned p
__device__ __forceinline__ void int2_at(const uint8_t* p, uint32_t& v0, uint32_t& v1) {
    const uint8_t* a = (const uint8_t*) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t sh = ((uint32_t) (uintptr_t) p & 2u) << 3;
    const uint32_t w0 = ldw(a), w1 = ldw(a + 4), w2 = ldw(a + 8);
    v0 = __funnelshift_r(w0, w1, sh);
    v1 = __funnelshift_r(w1, w2, sh);
}
// each byte's top bit over the whole byte (__byte_perm takes 3-bit selectors only)
__device__ __forceinline__ uint32_t prmt_sign(uint32_t x) {
    uint32_t r;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(r) : "r"(x));
    return r;
}
// 7 sign bits and their parity as the eighth (ksigns): byte j of m0 all ones for bits 0..3, of m1 for bits 4..7
__device__ __forceinline__ void kmasks(uint32_t v7, uint32_t& m0, uint32_t& m1) {
    const uint32_t s = v7 | (uint32_t) (__popc(v7) & 1) << 7;
    m0 = prmt_sign((s & 0xfu) * 0x10204080u);
    m1 = prmt_sign(((s >> 4) & 0xfu) * 0x10204080u);
}
// the same masks in fewer steps (STRATA_GU2=2).  Seven bits times 2^7 + 2^14 + 2^21 + 2^28 are four copies side by side
// that never meet: bits 0..3 land on the bytes' top bits without masking the others out first.  Times 2^3 + 2^10 + 2^17
// bits 4..6 land on the first three, and the parity (popc's low bit) goes to the fourth.
__device__ __forceinline__ void kmasks2(uint32_t v7, uint32_t& m0, uint32_t& m1) {
    m0 = prmt_sign(v7 * 0x10204080u);
    m1 = prmt_sign(v7 * 0x00020408u + ((uint32_t) __popc(v7) << 31));
}
// the bytes of g negated where m is all ones; grid bytes are nonzero, so no byte carries into the next
__device__ __forceinline__ int neg(uint32_t g, uint32_t m) { return (int) ((g ^ m) + (m & 0x01010101u)); }

__device__ __forceinline__ int dp8(const int (&g)[8], const block_q8_1* __restrict__ x) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = STRATA_DP4A(g[j], ((const int*) x->qs)[j], s);
    return s;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// load(row, k, grid): call k (block k / 8, part k % 8) of a row, as Split<TY>::load; apply: Split<TY>::apply on the
// call's own q8_1 block.  SV: the sign masks' variant (IQ2_XXS only)
template<int TY, int SV> struct Fmt2;

template<int SV> struct Fmt2<19, SV> {   // IQ1_S: 50-byte blocks (d, qs[32], qh[8] as 16-bit words)
    static constexpr int grid_words = 2048;
    __device__ static uint32_t grid_word(int i) { return iq1s_grid_gpu[i]; }
    struct W { int g[8]; float d1q, delta; };
    __device__ static W load(const uint8_t* row, int k, const uint32_t* grid) {
        const uint8_t* b = row + (k >> 3) * sizeof(block_iq1_s);
        const int j = k & 7;
        const uint32_t qs = int_at(b + 2 + 4 * j);
        const uint32_t qh = __ldg((const unsigned short*) (b + 34 + 2 * j));
        W r;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = grid[((qs >> 8 * p) & 0xffu) | (((qh >> 3 * p) & 0x07u) << 8)];
            r.g[2 * p + 0] = (int) (g & 0x0F0F0F0Fu);
            r.g[2 * p + 1] = (int) ((g >> 4) & 0x0F0F0F0Fu);
        }
        r.d1q = __half2float(*(const __half*) b) * (int) (((qh >> 11) & 0x0Eu) + 1);
        r.delta = -1.0f + IQ1S_DELTA - (int) (qh & 0x8000u) * (2.0f * IQ1S_DELTA / 0x8000);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ x) {
        const int sumi = dp8(r.g, x);
        const float2 ds = __half22float2(x->ds);
        return r.d1q * (ds.x * sumi + ds.y * r.delta);
    }
};

template<int SV> struct Fmt2<16, SV> {   // IQ2_XXS: 66-byte blocks
    static constexpr int grid_words = 512;
    __device__ static uint32_t grid_word(int i) { return ((const uint32_t*) iq2xxs_grid)[i]; }
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const uint8_t* row, int k, const uint32_t* grid) {
        const uint8_t* b = row + (k >> 3) * sizeof(block_iq2_xxs);
        uint32_t q, aux;
        int2_at(b + 2 + 8 * (k & 7), q, aux);
        const uint2* g64 = (const uint2*) grid;
        W r;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint2 gp = g64[(q >> 8 * p) & 0xffu];
            uint32_t m0, m1;
            if constexpr (SV == 2) kmasks2((aux >> 7 * p) & 0x7fu, m0, m1);
            else kmasks((aux >> 7 * p) & 0x7fu, m0, m1);
            r.g[2 * p + 0] = neg(gp.x, m0);
            r.g[2 * p + 1] = neg(gp.y, m1);
        }
        r.ls = (int) (aux >> 27 | 1);
        r.dw = __half2float(*(const __half*) b);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ x) {
        const int sumi = dp8(r.g, x) * r.ls / 8;
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};

template<int SV> struct Fmt2<22, SV> {   // IQ2_S: 82-byte blocks (d, qs[32], signs[32], qh[8], scales[8])
    static constexpr int grid_words = 2048;
    __device__ static uint32_t grid_word(int i) { return ((const uint32_t*) iq2s_grid)[i]; }
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static W load(const uint8_t* row, int k, const uint32_t* grid) {
        const uint8_t* b = row + (k >> 3) * sizeof(block_iq2_s);
        const int j = k & 7;
        const uint32_t qs = int_at(b + 2 + 4 * j), sg = int_at(b + 34 + 4 * j);
        const uint32_t qh = __ldg(b + 66 + j), sc = __ldg(b + 74 + j);
        const uint32_t lo = sg & 0x0f0f0f0fu, hi = (sg >> 4) & 0x0f0f0f0fu;   // each byte's signs: bits 0..3, 4..7
        const uint2* g64 = (const uint2*) grid;
        W r;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint2 gp = g64[((qs >> 8 * p) & 0xffu) | ((qh << (8 - 2 * p)) & 0x300u)];
            r.g[2 * p + 0] = neg(gp.x, prmt_sign(__byte_perm(lo, 0, 0x4440u | p) * 0x10204080u));
            r.g[2 * p + 1] = neg(gp.y, prmt_sign(__byte_perm(hi, 0, 0x4440u | p) * 0x10204080u));
        }
        r.ls0 = (int) (sc & 0x0fu);
        r.ls1 = (int) (sc >> 4);
        r.dw = __half2float(*(const __half*) b);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ x) {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) s0 = STRATA_DP4A(r.g[j], ((const int*) x->qs)[j], s0);
#pragma unroll
        for (int j = 4; j < 8; ++j) s1 = STRATA_DP4A(r.g[j], ((const int*) x->qs)[j], s1);
        const int sumi = (s0 * r.ls0 + s1 * r.ls1 + (s0 + s1) / 2) / 4;
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};
static_assert(sizeof(block_iq2_s) == 82 && sizeof(block_iq2_xxs) == 66 && sizeof(block_iq1_s) == 50, "block sizes");

// rows r and r + 1 of `dst` (weights at rowA and row_bytes after it) for entries e .. e + NC - 1
template<int TY, int SV, int NC>
__device__ __forceinline__ void rows2(const uint8_t* rowA, size_t row_bytes, int r, int e,
                                      const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
                                      float* __restrict__ dst, int n_ff, const uint32_t* grid, int lane) {
    using F = Fmt2<TY, SV>;
    const uint8_t* rowB = rowA + row_bytes;
    const block_q8_1* xc[NC];
    float sA[NC], sB[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        xc[c] = xq + (size_t) ent_tok[e + c] * KC;
        sA[c] = sB[c] = 0.0f;
    }
#pragma unroll 1   // unrolled, the five passes' loads are moved together and spill registers (nvcc 13.0, sm_86)
    for (int it = 0; it < KC / 32; ++it) {
        const int k = lane + 32 * it;
        const typename F::W wa = F::load(rowA, k, grid);
        const typename F::W wb = F::load(rowB, k, grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sA[c] += F::apply(wa, xc[c] + k);
            sB[c] += F::apply(wb, xc[c] + k);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        sA[c] = warp_sum(sA[c]);
        sB[c] = warp_sum(sB[c]);
        if (lane == 2 * c) dst[(size_t) (e + c) * n_ff + r] = sA[c];
        if (lane == 2 * c + 1) dst[(size_t) (e + c) * n_ff + r + 1] = sB[c];
    }
}

// one row for exactly NC entries, as native_gu_multi_kernel's pass: four entries for two rows at once do not fit the registers
template<int TY, int SV, int NC>
__device__ __forceinline__ void rows1(const uint8_t* row, int r, int e, const int32_t* __restrict__ ent_tok,
                                      const block_q8_1* __restrict__ xq, float* __restrict__ dst, int n_ff,
                                      const uint32_t* grid, int lane) {
    using F = Fmt2<TY, SV>;
    const block_q8_1* xc[NC];
    float s[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        xc[c] = xq + (size_t) ent_tok[e + c] * KC;
        s[c] = 0.0f;
    }
#pragma unroll 1
    for (int it = 0; it < KC / 32; ++it) {
        const int k = lane + 32 * it;
        const typename F::W w = F::load(row, k, grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] += F::apply(w, xc[c] + k);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = warp_sum(s[c]);
        if (lane == c) dst[(size_t) (e + c) * n_ff + r] = s[c];
    }
}

// IQ2_XXS fits four blocks per SM (64 registers); IQ1_S needs more (IQ2_S: not compiled yet, three assumed)
template<int TY> inline constexpr int kMinBlocks = TY == 16 ? 4 : 3;

template<int TY, int SV>
__global__ void __launch_bounds__(256, kMinBlocks<TY>) native_gu2_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                          const int32_t* __restrict__ grp_start,
                                                                          const int32_t* __restrict__ n_groups,
                                                                          const int32_t* __restrict__ ent_tok,
                                                                          const block_q8_1* __restrict__ xq,
                                                                          NativeExpertLayout L, float* __restrict__ gate,
                                                                          float* __restrict__ up) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    using F = Fmt2<TY, SV>;
    __shared__ uint2 s_grid[F::grid_words / 2];   // uint2: the pairs are read as 8 bytes
    uint32_t* sg = (uint32_t*) s_grid;
    for (int i = threadIdx.x; i < F::grid_words; i += 256) sg[i] = F::grid_word(i);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU2_ROWS + 2 * warp, n_ff = (int) L.n_ff;   // rows row, row + 1: n_ff is even
    if (row >= 2 * n_ff) return;
    const bool is_up = row >= n_ff;
    const int r = is_up ? row - n_ff : row;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
        const int e1 = grp_start[g + 1];
        for (int e = grp_start[g]; e < e1; ) {   // three entries a pass: the decode then fits the registers
            const int n = e1 - e;
            if (n == 4) {   // cheaper one row at a time than as 3 + 1
                rows1<TY, SV, 4>(wr, r, e, ent_tok, xq, dst, n_ff, sg, lane);
                rows1<TY, SV, 4>(wr + L.gu_row, r + 1, e, ent_tok, xq, dst, n_ff, sg, lane);
                break;
            }
            if (n == 1) rows2<TY, SV, 1>(wr, L.gu_row, r, e, ent_tok, xq, dst, n_ff, sg, lane);
            else if (n == 2) rows2<TY, SV, 2>(wr, L.gu_row, r, e, ent_tok, xq, dst, n_ff, sg, lane);
            else rows2<TY, SV, 3>(wr, L.gu_row, r, e, ent_tok, xq, dst, n_ff, sg, lane);
            e += 3;
        }
    }
}

}  // namespace

static std::atomic<long long> g_launches{0};
long long native_gu2_launches() { return g_launches.load(); }

bool native_gu2_covers(const NativeExpertLayout& L) {
    return (L.gu_type == 16 || L.gu_type == 19 || L.gu_type == 22) && L.n_embd == 32 * KC && L.n_ff % 2 == 0 &&
           L.gu_row % 4 == 0 && L.up_off % 4 == 0 && (L.up_type < 0 || L.up_type == L.gu_type) && L.tail_off == 0;
}

// gate and up rows as native_expert_grouped's gate/up launch writes them; false: not a shape or format it takes
bool native_gu2_launch(int variant, const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, int64_t grid_groups,
                       const void* x_q8_1, float* gate, float* up, void* stream) {
    if (!native_gu2_covers(L)) return false;
    const dim3 grid((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), (unsigned) grid_groups);
    const auto* X = (const block_q8_1*) x_q8_1;
    cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == 19) native_gu2_kernel<19, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (L.gu_type == 22) native_gu2_kernel<22, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (variant == 2) native_gu2_kernel<16, 2><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else native_gu2_kernel<16, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    ++g_launches;
    static const bool logged = [&] {   // once, at the first launch
        std::fprintf(stderr, "STRATA_GU2=%d: expert gate/up rows (n_embd 5120) run two per warp, first on type %d\n",
                     variant, L.gu_type);
        return true;
    }();
    (void) logged;
    return true;
}

}  // namespace strata::kernels
