// tools/v41/engine/ds41_state_ring.hpp - which rows of the ratio-2 compressor's state a pass reads and writes, as plain
// functions shared by Ds41Dense (upload_inputs, upload_span) and test_ds41_state_ring.cpp.  Positions only, no tensors.
//
// A ratio-2 kv source layer pools the positions (2g, 2g + 1) into one compressed row, so a pass that starts at an odd
// position needs the state its predecessor left.  Each token's state is a row; a pass sees [ring | its own rows], and at
// its end stores its last rows in the ring, slot = position % rows.
//
// The ring has 2 rows.  A verify pass whose drafts were rejected has then overwritten the last accepted token's state, so
// when the next position is odd the serve loop runs that token AGAIN, through all layers (`refeed`): about one pass in six.
// STRATA_STATE_RING=1 (default off) keeps kWide rows instead, as the window ring does: a pass of up to kWide - 1 rows
// starting right after position P cannot touch P's slot, so the row P wrote when it was accepted is still there and no
// token is run twice.  The same arithmetic on the same row; only the pass widths (and so the last bits of sums, and the
// text of a seed) move.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41_state_ring {

constexpr int64_t kClassic = 2, kWide = 32;

inline int64_t rows_from_env() {
    const char * e = std::getenv("STRATA_STATE_RING");
    return e && std::atoi(e) > 0 ? kWide : kClassic;
}

/// A pass of n rows that starts right after the last accepted position leaves that position's state in place.
inline bool keeps_last(int64_t rows, int64_t n) { return n < rows; }

/// Rows of [ring (rows) | pass] each of the pass's tokens pools: 2g and 2g + 1 (an open group repeats 2g).
inline std::vector<int32_t> read_rows(int64_t rows, int64_t pos0, int64_t n) {
    std::vector<int32_t> si((size_t) (2 * n));
    auto row = [&](int64_t q) { return (int32_t) (q >= pos0 ? rows + (q - pos0) : q % rows); };
    for (int64_t t = 0; t < n; ++t) {
        const int64_t p = pos0 + t, g0 = (p / 2) * 2;
        si[(size_t) (2 * t)] = row(g0);
        si[(size_t) (2 * t + 1)] = row(p >= g0 + 1 ? g0 + 1 : g0);
    }
    return si;
}

/// The slots the pass's last min(n, rows) tokens are stored in, in token order.
inline std::vector<int32_t> write_slots(int64_t rows, int64_t pos0, int64_t n) {
    const int64_t k = std::min(n, rows);
    std::vector<int32_t> ss((size_t) k);
    for (int64_t j = 0; j < k; ++j) ss[(size_t) j] = (int32_t) ((pos0 + n - k + j) % rows);
    return ss;
}

} // namespace ds41_state_ring
