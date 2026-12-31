// src/kernels/cuda/fork/fork_down72.cuh - STRATA_DOWN72=1: the grouped down projection for rows of nine 256-value blocks
// (n_ff 2304: DeepSeek-V4.1's experts), four rows per warp.  72 calls a row for the i-quants, 144 for Q2_K.
// Included by iq_kernels.cu after native_down_multi_kernel, whose helpers it uses (not a standalone header).
//
// row_dot72_sub8 and native_down72_kernel follow Basalt's row_dot_sub8 and native_down_sub8_kernel
// (github.com/jesdga95/basalt, src/kernels/cuda/iq_kernels_down.cuh; MIT, Copyright (c) 2026 Jesus Gulfo:
// third_party/basalt/LICENSE), without its launch chaining and with this engine's per-expert scale.
//
// native_down_multi_kernel gives such a row a whole warp: 72 calls over 32 lanes are three steps, and the third has 24
// lanes idle.  Eight lanes a row are nine full steps for four rows, against twelve.  The sum is the same one: lane t of
// the eight keeps the partial sums of the warp's lanes t, t + 8, t + 16 and t + 24 apart, each over its own calls in the
// same order, and adds them as warp_sum does (lane distance 16, then 8, then 4, 2, 1).  native_expert_bench --bytes
// compares the output with the old kernels' byte for byte.
//
// Q2_K is ours, not Basalt's: its 144 calls leave only 16 of 160 lane slots idle in the old layout, but its old kernel
// (native_down_kernel) also decodes the weights again for every entry; this one decodes them once per four entries.
#pragma once

constexpr int DOWN72_FF = 2304;   // nine blocks of 256
constexpr int DOWN72_ROWS = 32;   // rows per block (four per warp)

template<int TD> inline constexpr bool kDown72 = TD == 10 || TD == 16 || TD == 17 || TD == 18 || TD == 19 || TD == 22;

// the decode-once traits: Split<> where the format has them
template<int TD> struct Down72Split : Split<TD> {};
// Q2_K has none (kSplit<10> would change the default kernels too): vec_dot_q2_K_q8_1 as load + apply
template<> struct Down72Split<10> {
    struct W { int v; uint32_t sc; half2 dm; };   // sc: the four scale / min bytes
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = (const block_q2_K*) vbq + kbx;
        const uint8_t* s = b->scales + (iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2));
        W r;
        r.v = get_int_b4(b->qs, iqs);
        r.sc = (uint32_t) s[0] | (uint32_t) s[2] << 8 | (uint32_t) s[4] << 16 | (uint32_t) s[6] << 24;
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR2_K * (iqs / QI8_1);
        int u[QR2_K];
        float d8[QR2_K];
        uint8_t scales[2 * QR2_K];
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
            d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
            scales[2 * i] = (uint8_t) (r.sc >> (8 * i));
            scales[2 * i + 1] = 0;   // not read
        }
        return vec_dot_q2_K_q8_1_impl_mmvq(r.v, u, scales, r.dm, d8);
    }
};

// one row against exactly NC activations x + off[c] (offsets in q8_1 blocks) on eight lanes, t the lane's index in them
template<int TD, int NC>
__device__ __forceinline__ void row_dot72_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int t,
                                               float (&s)[NC]) {
    using F = Fmt<TD>;
    using S = Down72Split<TD>;
    float a[4][NC];   // a[i]: the warp lane t + 8 i's sum
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
        for (int k = t + 8 * i; k < (DOWN72_FF / F::qk) * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c) a[i][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
}

// entries e .. e + NC - 1 of one group, one row
template<int TD, int NC>
__device__ __forceinline__ void down72_entries(const uint8_t* wr, const block_q8_1* hq, int hb, int e, int t, float sd,
                                               const int32_t* ent_dst, int64_t n_embd, int r, float* out) {
    int off[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) off[c] = (e + c) * hb;
    float s[NC];
    row_dot72_sub8<TD, NC>(wr, hq, off, t, s);
#pragma unroll
    for (int c = 0; c < NC; ++c)   // every lane of the eight holds the same sums: lane c stores entry c
        if (t == c) out[(size_t) ent_dst[e + c] * n_embd + r] = s[c] * sd;
}

template<int TD>
__global__ void __launch_bounds__(256) native_down72_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_dst,
                                                            const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                            float* __restrict__ out) {
    static_assert(DOWN72_ROWS == 256 / 8 && GRP_NC == 4, "eight lanes a row, up to four entries a pass");
    const int ng = *n_groups;
    const int r = blockIdx.x * DOWN72_ROWS + (threadIdx.x >> 3), t = threadIdx.x & 7;
    if (r >= L.n_embd) return;   // whole 8-lane sets leave together: the shuffles stay inside a set
    const int hb = (int) (L.n_ff / 32);
    const size_t w_off = L.down_off + (size_t) r * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;   // as native_down_multi_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) down72_entries<TD, 1>(wr, hq, hb, e, t, sd, ent_dst, L.n_embd, r, out);
            else if (n == 2) down72_entries<TD, 2>(wr, hq, hb, e, t, sd, ent_dst, L.n_embd, r, out);
            else if (n == 3) down72_entries<TD, 3>(wr, hq, hb, e, t, sd, ent_dst, L.n_embd, r, out);
            else down72_entries<TD, 4>(wr, hq, hb, e, t, sd, ent_dst, L.n_embd, r, out);
        }
    }
}

int g_down72 = -1;   // native_expert_set_down72 (the bench); -1 = STRATA_DOWN72 (off unless set to 1)
bool down72_on() {
    static const bool env = [] { const char* v = std::getenv("STRATA_DOWN72"); return v != nullptr && v[0] == '1'; }();
    return g_down72 < 0 ? env : g_down72 != 0;
}
void down72_log(int type) {   // once, at the first launch
    static const bool logged = [type] {
        std::fprintf(stderr, "STRATA_DOWN72: expert down rows (n_ff 2304) run four per warp, first on type %d\n", type);
        return true;
    }();
    (void) logged;
}

// true: the down projection was launched here (grid_y: the caller's group rows)
template<int TD>
bool launch_down72(unsigned grid_y, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                   float* out) {
    if constexpr (!kDown72<TD>) {
        return false;
    } else {
        static_assert(Fmt<TD>::qk == 256, "a row is nine 256-value blocks");
        if (!down72_on() || L.n_ff != DOWN72_FF) return false;
        const dim3 grid((unsigned) ((L.n_embd + DOWN72_ROWS - 1) / DOWN72_ROWS), grid_y);
        native_down72_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        down72_log(TD);
        return true;
    }
}
