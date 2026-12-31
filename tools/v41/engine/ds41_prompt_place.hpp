// tools/v41/engine/ds41_prompt_place.hpp - card memory for a prompt batch: settle it first, check the state columns.
//
// Between server starts the same prompt's dense part takes either ~0.36 or 0.45-0.51 ms a token, with the same free-memory
// readings.  Inside one slow start some widths are fast and others slow, so it follows a block that every prompt allocates
// anew, not what is loaded at start.  Two switches, both off by default; neither changes the width or a value:
//
// STRATA_PROMPT_VRAM_SETTLE=1: before a layer-major batch, take the free card memory in the blocks the batch will ask for (the
// last one takes what is left) and give it back - what STRATA_PROMPT_SWEEP_POOL's test allocation does, without its width.
//
// STRATA_PROMPT_STATE_CHECK=1: time the clearing of a batch's state columns piece by piece and print the slow bytes (card memory
// clears at hundreds of GB/s, memory the driver keeps in RAM at the bus's 12-25).  =2: also allocate slow columns once more while
// the slow block is held, and keep the better of the two.
// Header only, no ggml: test_ds41_prompt_place.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace strata::v41::prompt_place {

constexpr size_t kPiece = (size_t) 64 << 20;   // what is timed at once: ~0.2 ms on the card, 2.7 ms or more over the bus
constexpr double kSlowGBs = 50.0;              // between the two, well away from both

inline bool settle_on(const char * e) { return e && *e && *e != '0'; }
/// STRATA_PROMPT_STATE_CHECK: 0 = off, 1 = print, 2 = print and allocate again
inline int check_mode(const char * e) { return e && *e ? std::max(0, std::min(2, std::atoi(e))) : 0; }

/// The blocks to take: `want` in order, never more than `free` in all, and the rest as one more block.
inline std::vector<size_t> settle_blocks(size_t free, const std::vector<size_t> & want) {
    std::vector<size_t> out;
    for (size_t w : want) {
        const size_t b = std::min(w, free);
        if (b == 0) continue;
        out.push_back(b);
        free -= b;
    }
    if (free > 0) out.push_back(free);
    return out;
}

/// Was a piece of `bytes` cleared in `ms` too slowly to be card memory?
inline bool slow(size_t bytes, double ms) { return ms > 0 && (double) bytes / (ms * 1e6) < kSlowGBs; }

struct Timing {
    size_t bytes = 0, slow_bytes = 0;
    double ms = 0;
    double gbs() const { return ms > 0 ? (double) bytes / (ms * 1e6) : 0; }
};

/// Time `bytes` of one tensor in pieces: run(offset, size) returns the milliseconds.  A slow piece is timed again (another
/// program's work on the card can delay one), the better time counts.  A tail below a quarter piece is not timed.
template <class F> void time_pieces(size_t bytes, F && run, Timing & t) {
    for (size_t off = 0; off < bytes; off += kPiece) {
        const size_t n = std::min(kPiece, bytes - off);
        if (n < kPiece / 4) break;
        double ms = run(off, n);
        if (slow(n, ms)) ms = std::min(ms, run(off, n));
        t.bytes += n;
        t.ms += ms;
        if (slow(n, ms)) t.slow_bytes += n;
    }
}

/// Allocate again?  Only in mode 2, with slow bytes, and when a second block of the same size leaves 1 GiB free.
inline bool again(int mode, const Timing & t, size_t block, size_t free) {
    return mode >= 2 && t.slow_bytes > 0 && free >= block + ((size_t) 1 << 30);
}

}   // namespace strata::v41::prompt_place
