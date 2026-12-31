// tools/v41/engine/ds41_prefix_fine.hpp - where the restore points of a system + tools block lie with STRATA_SHARED_PREFIX_FINE.
//
// Without it (STRATA_SHARED_PREFIX alone) a block of e tokens gets one point, at the sub-batch boundary (512) at or below
// e - ER (ER = STRATA_ENC_BOUND's replay, 128): every prompt with the block reads 128 to 639 of its tokens again, 383 on average.
//
// With it the points lie on multiples of the replay's own step (STRATA_ENC_CUT_STEP, 64), and there are two:
//   near = the last multiple at or below e: for a prompt that goes on for ER tokens or more past it (0 to 63 tokens read again);
//   far  = the last multiple at or below e - ER: for any other prompt with this block (128 to 191 read again).
// The replay itself stays.  A full read of a prompt of n tokens runs the layers up to the last kv source for every token and
// the layers past it from F = (n - ER) / step * step on, with their windows cut at F.  A point p is used only when p <= F
// (floor_at), so a resumed read runs those upper layers for the same tokens [F, n), at least ER of them, with the same floor;
// the state at p holds what the lower layers need.  Only the shapes of the sub-batches differ (rounding).
// With STRATA_ATTN_HEADS (ds41_attn_heads.hpp; the launcher sets 32) a prompt's last 128 tokens are read by another attention
// kernel than the rest: the same sums in another order.  Rows a later prompt goes on from must not be such last rows, or the
// text would depend on how long the prompt was that saved them:
//   - a point is saved only by a prompt that goes on for 128 tokens or more past it (saves); the far point always is, and a
//     prompt too short to save the near point could not use it either;
//   - the read that makes a top point takes the wide kernel only up to the last of the other two points at or below its floor F
//     (below, kernel_end), so every prompt with that F leaves the same rows, wherever its read started.
// A resumed read may take the wide kernel for some rows between 640 and 128 tokens before the prompt's end where a full read
// does not, and the other way round: its sub-batches lie elsewhere, which is the rounding this switch has anyway.
// Header only, no ggml: test_ds41_prefix_fine.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::v41::prefix_fine {

/// Why the points cannot be made, or nullptr: they can.  The engine asks with the values it runs with, and
/// ds41_switch_needs.hpp with those of the launcher.  heads: STRATA_ATTN_HEADS (0 = off); keep: attn_heads::kKeep.
inline const char * off(bool shared, bool enc_skip, int64_t enc_bound, int64_t cut_step, int heads, int64_t replay, int64_t keep) {
    if (!shared) return "STRATA_SHARED_PREFIX is off";
    if (enc_bound <= 0) return "STRATA_ENC_BOUND is off";
    if (cut_step <= 0) return "STRATA_ENC_CUT_STEP is off";
    if (!enc_skip) return "this run reads every token through all layers (--no-enc-skip, or --prompt-batch 1)";
    if (heads > 8 && replay < keep) return "STRATA_ATTN_HEADS needs STRATA_ENC_BOUND=128 or more";
    return nullptr;
}

/// Whether a prompt of n tokens may save the point p: none of the rows below it are its last ones (see above).
inline bool saves(int64_t p, int64_t n, int heads, int64_t keep) { return heads <= 8 || p <= n - keep; }

/// The prompt end the attention kernels are chosen by in a read of n tokens; wide_to (> 0): it makes a top point, and the wide
/// kernel stops there (below()).
inline int64_t kernel_end(int64_t n, int64_t wide_to, int64_t keep) { return wide_to > 0 ? std::min(n, wide_to + keep) : n; }

struct Points { int64_t near_ = 0, far_ = 0; };   // 0 = none

/// The points of a block of `end` tokens (blocks shorter than `min_tokens` get none); far_ = 0 when both would be the same.
inline Points points(int64_t end, int64_t replay, int64_t step, int64_t min_tokens) {
    Points p;
    if (step < 2 || step % 2 != 0 || end < min_tokens) return p;
    p.near_ = end / step * step;
    p.far_ = end > replay ? (end - replay) / step * step : 0;
    if (p.far_ == p.near_) p.far_ = 0;
    return p;
}

/// The last of the block's two points at or below the floor of a prompt that makes a top point.
inline int64_t below(const Points & p, int64_t top_floor) { return p.near_ <= top_floor ? p.near_ : p.far_; }

/// The window floor of a prompt of n tokens that resumes at point p, or -1: it cannot resume there.
inline int64_t floor_at(int64_t p, int64_t n, int64_t replay, int64_t step) {
    if (step < 2 || p <= 0 || p % step != 0 || n <= replay) return -1;
    const int64_t f = (n - replay) / step * step;
    return p <= f ? f : -1;
}

// STRATA_SHARED_PREFIX_TOP: the top point, for prompts that go on for less than the replay past the block.  It lies at the
// block's end (even: a fresh ratio-2 group) and holds every layer's rows.  The layers past the last kv source ran only from a
// prompt's floor F on and saw nothing before it, so their rows [F, p) are those of every prompt with the same F: such a prompt
// can go on at p and runs nothing again.  A prompt with another F needs a point of its own (1 to 127 tokens past p, up to 190 when p is no multiple of the step: 2 or 3
// values of F).  The first prompt that starts before F saves it as it goes by.

/// The top point of a block of `end` tokens (0 = none).
inline int64_t top_point(int64_t end, int64_t min_tokens) { return end < min_tokens ? 0 : end / 2 * 2; }

/// The floor a prompt of n tokens needs the top point p with, or -1: none (it goes on for the replay past p, where near serves it).
inline int64_t top_floor(int64_t p, int64_t n, int64_t replay, int64_t step) {
    if (step < 2 || p <= 0 || n <= p || n <= replay) return -1;
    const int64_t f = (n - replay) / step * step;
    return f > 0 && f < p ? f : -1;
}

/// Whether the read of such a prompt that starts at `from` makes the point: it runs all of [floor, p) with that floor, on its grid.
inline bool top_made(int64_t from, int64_t floor, int64_t step) { return floor > 0 && from >= 0 && from <= floor && from % step == 0; }

/// How many of the m columns from position `at` on the next span runs, so that a span ends at each armed position (< 0: none).
inline int64_t span(int64_t at, int64_t m, const int64_t * armed, int n_armed) {
    for (int i = 0; i < n_armed; ++i)
        if (armed[i] > at && armed[i] < at + m) m = armed[i] - at;
    return m;
}

// Which saved points a prompt may use.  A point's rows, rings and drafter window are those of the steering strength they were
// computed at (STRATA_FOCUS; always the same without it): at another strength the point does not exist.
//   E: toks, top (a top point's floor, else -1), focus

/// The prompt starts with the point's tokens and goes on.
template <class E, class F> bool starts(const E & e, const std::vector<int> & ids, const F & focus) {
    return e.focus == focus && e.toks.size() < ids.size() && std::equal(e.toks.begin(), e.toks.end(), ids.begin());
}

/// The point is the prompt's own one at p, of this kind.
template <class E, class F> bool same_point(const E & e, int64_t top, int64_t p, const std::vector<int> & ids, const F & focus) {
    return e.top == top && (int64_t) e.toks.size() == p && e.focus == focus && e.toks.size() <= ids.size() &&
           std::equal(e.toks.begin(), e.toks.end(), ids.begin());
}

}   // namespace strata::v41::prefix_fine
