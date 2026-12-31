// STRATA_LRU_FREQ: which expert gives up its place on the card, by how often each was used lately instead of by its last use
// (ds41_moe.cpp gpu_run_n_ex; test_ds41_rowskip.cpp).  Plain numbers: no device, no I/O.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41_freq {

/// STRATA_LRU_FREQ: how much of an expert's count is left one pass later, in [0.5, 1) (0.9: about the last ten passes).
/// Anything else = off (0).
inline float parse(const char * v) {
    if (!v) return 0.0f;
    char * e = nullptr;
    const double x = std::strtod(v, &e);
    return e != v && !*e && x >= 0.5 && x < 1.0 ? (float) x : 0.0f;
}

/// Decayed use counts, brought up to date only when they are read.  `call` = the layer's call count, never going back.
struct Uses {
    std::vector<float> f;
    std::vector<int64_t> at;
    void size(size_t n) { if (f.size() != n) { f.assign(n, 0.0f); at.assign(n, 0); } }
    float now(size_t i, int64_t call, float keep) const {
        return f[i] > 0.0f && call > at[i] ? f[i] * std::pow(keep, (float) (call - at[i])) : f[i];
    }
    void used(size_t i, int64_t call, float keep) { f[i] = now(i, call, keep) + 1.0f; at[i] = call; }
};

}  // namespace ds41_freq
