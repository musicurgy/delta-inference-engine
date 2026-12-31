// include/strata/kernels/iq_kernels.hpp - the i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ4_NL) and Q2_0 on the GPU for the IQ2_XS / IQ3_XXS model files, Q4_K / Q5_K / Q5_1 / Q8_0 for Unsloth's
// UD-Q4_K_XL (gate/up Q4_K or Q5_K, down Q5_1 or Q8_0, a Q8_0 embedding), and Q2_K for DeepSeek-V4-Flash's expert
// down projections (with Q3_K, the Q2_0 file's embedding).
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, see third_party/ggml/LICENSE and VERSION.txt), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::kernels {

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
/// The token-embedding types iq_embed_rows and iq_dequant_f32 read: the i-quants above and BF16 (30).
bool embed_type_supported(int ggml_type) noexcept;
/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block).
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// q8_1 blocks for `n_rows` rows of `n_cols` floats (n_cols a multiple of 32): y is n_rows * n_cols/32 blocks.
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16 / fp32; fp16 times `*scale` when given (device:
/// an NVFP4 expert's s_down, read by the kernel itself so the source may be released right after it).
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale = nullptr);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);
/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table (`row_bytes` per row; the table may be mapped
/// host memory) dequantized to fp32, `n_embd` per row (a multiple of 256).
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream);
/// One expert's gate and up matrices (n_ff rows of n_embd each) into the interleaved fp16 layout the prompt path
/// uses: row 2r = gate row r, row 2r+1 = up row r.  `tail` (device, NVFP4 only): the blob's {s_gate, s_up,
/// s_down, 0}; gate rows are scaled by s_gate and up rows by s_up (s_down goes on the down matrix: folded into up,
/// the up weights would sit near 1e-8, deep in FP16's subnormals).
void iq_dequant_gu_f16(int ggml_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream, const float* tail = nullptr);

/// The layout of one native expert blob: [gate rows | up rows | down rows], raw GGUF blocks.
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob
    // MiMo GSQ-RCO: the up projection's own type when it differs from the gate's (-1 = gu_type, every other model);
    // set only by native_expert_layout3.  Gate and up rows are computed by different warps, so a block never mixes.
    int up_type = -1;
    size_t up_row = 0;
    // DeepSeek-V4's SwiGLU clamp (swiglu_clamp_exp): gate -> min(gate, lim), up -> clamp(up, -lim, lim) before
    // silu(gate) * up.  +inf (native_expert_layout's default, every other model) = no clamp, the same bits as before.
    float swiglu_limit = std::numeric_limits<float>::infinity();
    size_t tail_off = 0;                // NVFP4: {s_gate, s_up, s_down, 0} at the blob's end; 0 = none
};
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
/// Whether `native_expert_grouped` has kernels for this gate/up and down type pair at these dimensions, and the
/// prompt path's dequantizer takes both (checked for every layer at startup, before anything is allocated).
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

/// Gate and up of different types (MiMo GSQ-RCO): equal types give exactly `native_expert_layout`'s layout.
NativeExpertLayout native_expert_layout3(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff);
/// `native_expert_supported` for a gate/up/down triple: equal gate/up = the pair check; otherwise only the mixed
/// pairs that have a kernel (Q2_K/Q3_K either way round).
bool native_expert_supported3(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

/// Delta: EXL3 experts (src/kernels/cuda/exl3_experts.cu) - what native_expert_grouped runs for an EXL3 class: gate and
/// up into `gate` / `up` (cap_entries x n_ff floats each, by entry), the SwiGLU into `gate`, down into out row ent_dst[e].
bool exl3_expert_supported(int k2, int64_t n_embd, int64_t n_ff) noexcept;
void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t grid_groups,
                         int64_t cap_entries, const void* x_q8_1, float* gate, float* up, float* out, void* stream);
/// Bytes of scratch `native_expert_grouped` needs for `cap_entries` entries.
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);
/// out[t] = sum_k w[t*K + k] * parts[t*K + k] over rows of H floats, t < n (device pointers; the prompt chunk's mix).
void weighted_rows_sum(const float* parts, const float* w, int K, int64_t H, int64_t n, float* out, void* stream);
/// One decode token's top-k mix on the card: out[i] = sum_k w[k] * parts[k * H + i] in double, k in order (== the
/// tier's host loop bit for bit); w[k] == 0 skips row k.
void decode_rows_sum(const float* parts, const float* w, int K, int64_t H, float* out, void* stream);
/// decode_rows_sum for all T tokens of a pass in one launch (STRATA_SUM_ONE): out[t] = the same sum over rows t*K .. t*K+K-1,
/// bit for bit.  Row j is read from host_parts (pinned host memory, the same layout) where on_host[j] is set, else from
/// parts.  w and on_host are host arrays of T*K, copied at the call.  T*K <= kRowsSumMax.
constexpr int kRowsSumMax = 128;
void decode_rows_sum_pass(const float* parts, const float* host_parts, const float* w, const uint8_t* on_host, int T, int K,
                          int64_t H, float* out, void* stream);
/// The same, added to what out already holds (STRATA_DEFER: the previous layer's deferred experts of one token).
void decode_rows_add(const float* parts, const float* w, int K, int64_t H, float* out, void* stream);
/// STRATA_LATE: the layer before's late experts into this layer's streams, hap[t][h] += (sum_s comb[t][s][h] post[t][s]) *
/// (sum of w[j] * parts[j] over the rows j with tok[j] == t), t < T, h < HC, for hap [T][HC][H], post [T][HC], comb [T][HC][HC].
/// parts may be pinned host memory; w and tok are host arrays of n <= kLateRowsMax, copied at the call.
constexpr int kLateRowsMax = 32;
void late_rows_add(const float* parts, const float* w, const int* tok, int n, int T, int HC, int64_t H, const float* post,
                   const float* comb, float* hap, void* stream);

/// A770 port (STRATA_PF_XMX=2): up to kXmxGroupMax experts' products in one XMX launch, the weights decoded from the
/// quantized rows into local memory.  Expert i: Y_i[cnt[i]][N] = X_i . W_i^T (X FP16, Y FP32, rows back to back).
/// gate/up: b != nullptr (a = gate, b = up rows of n_embd = K; the output's virtual rows interleave gate/up);
/// down: b == nullptr, a = the [N][K] rows.  N a multiple of 128, K of 32 (and a whole number of rows per 256 block).
constexpr int kXmxGroupMax = 16;
void iq_xmx_grouped(int ty, const uint8_t* const* a, const uint8_t* const* b, const int32_t* cnt, int n,
                    const uint16_t* X, float* Y, int N, int K, void* stream);

/// Routed-expert rank-1 LoRA (the GLM abliteration adapter): per-layer deltas the grouped path adds to the experts'
/// gate/up pre-activations and to their down outputs, WITHOUT touching the quantized blobs.  For expert e, entry
/// token x: s_g = <a_g[e], x>, gate_r += b_g[e][r] * s_g (and the same for up); then s_d = <a_d[e], h>, and the
/// down output += b_d[e] * s_d (h = the SwiGLU output already in scratch).  Every pointer is DEVICE memory; all
/// null (the default) = off, bit-identical to the unmodified path.  The arrays are indexed by expert id.
/// UNION (xolotl): independent of the fork's decode_rows_sum/iq_xmx_grouped above - both declarations kept.
struct NativeExpertLora {
    const float* a_g = nullptr;      ///< [n_experts][n_embd]
    const float* b_g = nullptr;      ///< [n_experts][n_ff]
    const float* a_u = nullptr;
    const float* b_u = nullptr;
    const float* a_d = nullptr;      ///< [n_experts][n_ff]
    const float* b_d = nullptr;      ///< [n_experts][n_embd]
    const int32_t* ent_exp = nullptr;   ///< [cap_entries] expert id of each entry (device, as ent_tok/ent_dst)
    const float* x = nullptr;        ///< fp32 activations, `x_stride` floats per token (indexed by ent_tok[e])
    int64_t x_stride = 0;
    int64_t n_experts = 0;
    int64_t ent_lo = 0, ent_hi = 0;  ///< correct entries [lo, hi) (the launch's active entry range); lo == hi = none
};

/// Grouped experts in the native format: group g's blob at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s q8_1 activation (n_embd/32 blocks per token in x_q8_1)
/// and write row ent_dst[e] of `out` (n_embd floats).  Counts are read on the device.
/// `grid_groups` (1 .. cap_groups; 0 = cap_groups) groups run side by side, a block row each striding over the rest:
/// a call that usually has few groups or none (the verify window's PCIe share) launches less for the ones it does
/// not have.  The results do not depend on it.
/// `lora` (optional): the routed-expert rank-1 deltas above; null = the unmodified path.
void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups = 0, const NativeExpertLora* lora = nullptr);
/// The routed-expert LoRA's down correction on its own (for the MMQ chunk path): entries [0, n), expert ent_exp[i],
/// float SwiGLU row h + i * n_ff, adds b_d[e] * (a_d[e] . h) into row ent_dst[i] of `out` (n_embd floats).
void native_expert_lora_down(const NativeExpertLora& lora, const int32_t* ent_exp, const int32_t* ent_dst,
                             const float* h, int64_t n_ff, int64_t n_embd, int32_t n, float* out, void* stream);
/// true: `native_expert_grouped`'s launches before the group stride (STRATA_GROUPED_V1=1 at startup) - a block row
/// per possible group, SwiGLU and the q8_1 quantization as two kernels over all cap_entries.  Bitwise the same results
/// (native_grouped_parity checks it); kept for A/B timing.  Set before graph capture; captured graphs keep theirs.
void native_grouped_set_v1(bool v1);

/// The bench only: the AMD kernel layout (STRATA_EXP_MODE values; -1 = the environment's) and the phase
/// (0 all, 1 gate/up + SwiGLU + quantize, 2 down, 3 gate/up alone; mode 8 fuses phase 1's steps for the types it
/// covers, so its phase 3 is phase 1 there).
void native_expert_set_mode(int mode, int phase);
/// The bench only: STRATA_DOWN72 (four down rows per warp at n_ff 2304; off by default): 1 on, 0 off, -1 = the
/// environment's.
void native_expert_set_down72(int on);
/// The bench only: STRATA_GU2 (two gate/up rows per warp at n_embd 5120; CUDA): 0 off, 1 or 2 = the variant, -1 = the
/// environment's.  native_gu2_covers: whether its kernel takes this layout.
void native_expert_set_gu2(int variant);
bool native_gu2_covers(const NativeExpertLayout& L);
/// The bench only: how often STRATA_GU2's kernel was launched, so a comparison knows that it ran.
long long native_gu2_launches();
/// The bench only: whether STRATA_DOWN72's kernel takes this down type and n_ff (false too under STRATA_OLD_IQ_MMVQ=1).
bool native_expert_down72_covers(int d_type, int64_t n_ff);
/// `iq_mmvq` and `native_expert_grouped` decode each weight part once and apply it to every column / entry;
/// true selects the older kernels that decode it again per column (STRATA_OLD_IQ_MMVQ=1 at startup).  Both give
/// bitwise the same results.  Set before graph capture; captured graphs keep the kernels they captured.
void iq_set_old_kernels(bool old);
bool iq_old_kernels();

/// Strata-DS4 fork: the prompt-batch ("PROM") grouped kernels for the PTQ1_0 (143) / Q2_0 (42) expert tiers - one
/// weight-tile decode per (row, group) in shared memory, applied to every entry of the group with int8 dp4a
/// (STRATA_PROM=1 at first use selects it; default off).  Used by `native_expert_grouped` for those formats only.
void native_expert_prom_set_enabled(bool enabled);
bool native_expert_prom_enabled();
/// Test only: ignore the measured type/size gate (PTQ1_0 and >= 64 entries per group), so a unit test can run the
/// kernels on both tiers at every row count.  Never set by the engine.
void native_expert_prom_set_force(bool force);

}  // namespace strata::kernels
