// src/kernels/cuda/fork/fork_weighted_sum.cuh - weighted_rows_sum: the prompt chunk's top-k mix on the card (MiMo prefill).
// Fork code kept out of upstream's iq_kernels.cu (one #include line there) so upstream merges do not conflict
// on it; included at a fixed point of that translation unit and uses its helpers (not a standalone header).
#pragma once

// out[t][i] = sum_k w[t*K + k] * parts[(t*K + k)][i] - the prompt chunk's top-k mix on the card (MiMo prefill), so
// only n rows come back instead of n*K.  Summed in k order, like the host loop it replaces.
__global__ void weighted_rows_sum_kernel(const float* __restrict__ parts, const float* __restrict__ w, int K,
                                         int64_t H, int64_t n, float* __restrict__ out) {
    const int64_t total = n * H;
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = q / H, i = q - t * H;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += w[t * K + k] * parts[(t * K + k) * H + i];
        out[q] = acc;
    }
}

void weighted_rows_sum(const float* parts, const float* w, int K, int64_t H, int64_t n, float* out, void* stream) {
    const int64_t total = n * H;
    const unsigned blocks = (unsigned) std::min<int64_t>((total + 255) / 256, 65535);
    weighted_rows_sum_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(parts, w, K, H, n, out);
    check("weighted_rows_sum");
}

// Decode (one token): out[i] = sum over k of w[k] * parts[k][i], k in routing order, accumulated in DOUBLE and rounded
// once - the host loop it replaces (ds41_moe gpu_run) bit for bit: a float x float product is exact in double, so
// fused or not the sum is the same; w[k] == 0 (a dropped miss: its row was never computed) is skipped, as there.
__global__ void decode_rows_sum_kernel(const float* __restrict__ parts, const float* __restrict__ w, int K, int64_t H,
                                       float* __restrict__ out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < H; i += (int64_t) gridDim.x * blockDim.x) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) {
            const float wk = w[k];
            if (wk == 0.0f) continue;
            s = __dadd_rn(s, __dmul_rn((double) wk, (double) parts[(int64_t) k * H + i]));
        }
        out[i] = (float) s;
    }
}

// STRATA_DEFER (multi-row): out[i] += sum over k of w[k] * parts[k][i] - the previous layer's deferred experts of one
// token added to that token's routed sum (decode_rows_sum has already written it)
__global__ void decode_rows_add_kernel(const float* __restrict__ parts, const float* __restrict__ w, int K, int64_t H,
                                       float* __restrict__ out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < H; i += (int64_t) gridDim.x * blockDim.x) {
        double s = (double) out[i];
        for (int k = 0; k < K; ++k) {
            const float wk = w[k];
            if (wk == 0.0f) continue;
            s = __dadd_rn(s, __dmul_rn((double) wk, (double) parts[(int64_t) k * H + i]));
        }
        out[i] = (float) s;
    }
}

// STRATA_LATE (ds41_late.hpp add_late): a token's late rows are summed once a column, then go into its HC streams
struct LateRowsArgs {
    float w[kLateRowsMax];
    int tok[kLateRowsMax];
};

__global__ void late_rows_add_kernel(const float* __restrict__ parts, const LateRowsArgs a, int n, int HC, int64_t H, int64_t total,
                                     const float* __restrict__ post, const float* __restrict__ comb, float* __restrict__ hap) {
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = q / H, i = q - t * H;
        double s = 0.0;
        bool any = false;
        for (int j = 0; j < n; ++j) {
            if (a.tok[j] != (int) t) continue;
            any = true;
            s = __dadd_rn(s, __dmul_rn((double) a.w[j], (double) parts[(int64_t) j * H + i]));
        }
        if (!any) continue;
        for (int h = 0; h < HC; ++h) {
            float c = 0.0f;
            for (int r = 0; r < HC; ++r) c += comb[(t * HC + r) * HC + h] * post[t * HC + r];
            hap[(t * HC + h) * H + i] += c * (float) s;
        }
    }
}

void late_rows_add(const float* parts, const float* w, const int* tok, int n, int T, int HC, int64_t H, const float* post,
                   const float* comb, float* hap, void* stream) {
    if (n < 1 || n > kLateRowsMax || T < 1 || HC < 1) throw std::invalid_argument("late_rows_add: bad rows");
    LateRowsArgs a = {};
    for (int j = 0; j < n; ++j) { a.w[j] = w[j]; a.tok[j] = tok[j]; }
    const int64_t total = (int64_t) T * H;
    const unsigned blocks = (unsigned) std::min<int64_t>((total + 255) / 256, 65535);
    late_rows_add_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(parts, a, n, HC, H, total, post, comb, hap);
    check("late_rows_add");
}

// STRATA_SUM_ONE: decode_rows_sum_kernel for every token of the pass (the same terms in the same order)
struct RowsSumArgs {
    float w[kRowsSumMax];
    uint32_t host[kRowsSumMax / 32];
};

__global__ void decode_rows_sum_pass_kernel(const float* __restrict__ parts, const float* __restrict__ host_parts,
                                            const RowsSumArgs a, int K, int64_t H, int64_t total, float* __restrict__ out) {
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = q / H, i = q - t * H;
        double s = 0.0;
        for (int k = 0; k < K; ++k) {
            const int j = (int) t * K + k;
            const float wk = a.w[j];
            if (wk == 0.0f) continue;
            const float* src = (a.host[j >> 5] >> (j & 31)) & 1u ? host_parts : parts;
            s = __dadd_rn(s, __dmul_rn((double) wk, (double) src[(int64_t) j * H + i]));
        }
        out[q] = (float) s;
    }
}

void decode_rows_sum_pass(const float* parts, const float* host_parts, const float* w, const uint8_t* on_host, int T, int K,
                          int64_t H, float* out, void* stream) {
    if (T < 1 || K < 1 || T * K > kRowsSumMax) throw std::invalid_argument("decode_rows_sum_pass: too many rows");
    RowsSumArgs a = {};
    for (int j = 0; j < T * K; ++j) {
        a.w[j] = w[j];
        if (on_host[j]) a.host[j >> 5] |= 1u << (j & 31);
    }
    const int64_t total = (int64_t) T * H;
    const unsigned blocks = (unsigned) std::min<int64_t>((total + 255) / 256, 65535);
    decode_rows_sum_pass_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(parts, host_parts, a, K, H, total, out);
    check("decode_rows_sum_pass");
}

void decode_rows_add(const float* parts, const float* w, int K, int64_t H, float* out, void* stream) {
    const unsigned blocks = (unsigned) std::min<int64_t>((H + 255) / 256, 1024);
    decode_rows_add_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(parts, w, K, H, out);
    check("decode_rows_add");
}

void decode_rows_sum(const float* parts, const float* w, int K, int64_t H, float* out, void* stream) {
    const unsigned blocks = (unsigned) std::min<int64_t>((H + 255) / 256, 1024);
    decode_rows_sum_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(parts, w, K, H, out);
    check("decode_rows_sum");
}
