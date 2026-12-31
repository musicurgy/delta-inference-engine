// tools/v41/engine/ds41_enc_cut.hpp - where a prompt's last rows start in the layers past the last kv source.
//
// STRATA_ENC_BOUND=N (the launcher's 128): only a prompt's last N tokens run layers 21-39.  The read cuts there on a
// sub-batch boundary (512 columns), rounded down, so it really runs the last N .. N + 511 tokens, and a turn of 129 to 639
// new tokens is not cut at all: a 567-token prompt runs all 567 rows through all 40 layers.
//
// STRATA_ENC_CUT_STEP=S (0 / unset = off, the sub-batch boundary): the cut lands on a multiple of S columns instead, so those
// layers run the last N .. N + S - 1 tokens.  Which rows a prompt's last tokens can see in these layers changes with it, so
// the text can change - to what the same prompt gets today when its length puts the boundary there.  The replay is never
// shorter than N.  S divides the sub-batch, so a read that resumes on a sub-batch boundary (shared prefixes, tail resumes)
// cuts at the same position as a full read of that prompt.
// Header only, no ggml: test_ds41_enc_cut.cpp.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::v41::enc_cut {

/// The step for STRATA_ENC_CUT_STEP's value: the largest even divisor of the sub-batch sb that is not above it; 0 = off
/// (unset, not a number, below 16 - a cut that moves by less saves nothing - or not below sb).
inline int64_t parse(const char * e, int64_t sb) {
    const int64_t v = e && *e ? std::atoll(e) : 0;
    if (v < 16 || v >= sb) return 0;
    for (int64_t s = v; s >= 16; --s)
        if (s % 2 == 0 && sb % s == 0) return s;
    return 0;
}

/// The columns [0, cut) of a batch of B that stop after the last kv source.  skip: how many of the batch's columns lie before
/// the replay window (<= 0: none, >= B: all).  step 0: the sub-batch boundary, as before the switch.
inline int cut(int64_t skip, int64_t B, int64_t sb, int64_t step) {
    if (skip <= 0) return 0;
    if (skip >= B) return (int) (step > 0 ? B : B / sb * sb);   // with a step a batch before the replay skips them whole
    const int64_t r = step > 0 ? step : sb;
    return (int) (skip / r * r);
}

/// The position a full read of n tokens starts its replay at (0 = it runs every row): the window floor.
inline int64_t floor_of(int64_t n, int64_t replay, int64_t sb, int64_t step) {
    const int64_t r = step > 0 ? step : sb;
    return n > replay ? (n - replay) / r * r : 0;
}

}   // namespace strata::v41::enc_cut
