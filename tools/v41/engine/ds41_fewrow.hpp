// tools/v41/engine/ds41_fewrow.hpp - STRATA_FEWROW_IL=1 (off by default): the dense half's matrix products with 2 to 4
// columns (a verify pass with 1 to 3 drafts) run on native_mmvq_il, which reads the columns interleaved, instead of
// ggml's MMVQ kernel.  ggml hands each plain 2-D product over (ggml_cuda_set_fewrow, xolotl-ggml.patch); what the
// kernel's table leaves out (STRATA_MMVQ_IL_ROWS overrides it), fused groups and 3-D products stay on ggml's.
// The sums are the same terms in another order, so results may differ from ggml's in the last bits.
#pragma once

#include "ggml-backend.h"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <exception>

namespace ds41_fewrow {

inline std::atomic<long long> & taken() { static std::atomic<long long> n{0}; return n; }   // products handed over (a captured graph counts once)

/// The products it can take: whole 256-value blocks, 2 to 4 columns, room in the scratch.
inline bool shape_ok(int n_in, int n_out, int ncols, size_t scratch_bytes, size_t image, size_t interleaved) {
    return n_in > 0 && n_out > 0 && n_in % 256 == 0 && ncols >= 2 && ncols <= 4 && image + interleaved <= scratch_bytes;
}

inline bool run(int type, const void * w, const float * x, const void * x_q8_1, float * y, int n_in, int n_out, int ncols,
                void * scratch, size_t scratch_bytes, void * stream) {
    namespace K = strata::kernels;
    static std::atomic<bool> off{false};
    if (off.load(std::memory_order_relaxed) || n_in <= 0 || n_in % 256 != 0) return false;
    if (ncols < 2 || ncols > 4 || !K::native_mmvq_il_supported(type, ncols, n_out)) return false;
    const size_t image = (K::native_q8_1_bytes(n_in, ncols) + 255) / 256 * 256;
    if (!shape_ok(n_in, n_out, ncols, scratch_bytes, image, K::native_q8_1_il_bytes(n_in, ncols))) return false;
    try {
        if (!x_q8_1) {
            K::quantize_q8_1_rows(x, ncols, n_in, scratch, stream);
            x_q8_1 = scratch;
        }
        void * il = (char *) scratch + image;
        K::native_q8_1_interleave(x_q8_1, il, n_in, ncols, stream);
        K::native_mmvq_il(type, w, x_q8_1, il, y, n_in, n_out, ncols, stream);
    } catch (const std::exception & e) {   // ggml's kernel then writes the whole output
        off = true;
        std::fprintf(stderr, "ds41: STRATA_FEWROW_IL: %s; off from here on\n", e.what());
        return false;
    }
    if (taken().fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "ds41: STRATA_FEWROW_IL: in use (first product: %d x %d, %d columns)\n", n_in, n_out, ncols);
    return true;
}

/// Hand ggml's CUDA backend the kernel (on) or take it back.  False: no CUDA backend, or a ggml without the hook.
inline bool install(ggml_backend_t be, bool on = true) {
    ggml_backend_dev_t dev = be ? ggml_backend_get_device(be) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return false;
    auto set = (void (*)(decltype(&run))) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_set_fewrow");
    if (!set) return false;
    set(on ? &run : nullptr);
    return true;
}

}  // namespace ds41_fewrow
