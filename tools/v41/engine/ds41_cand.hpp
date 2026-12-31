// STRATA_INDEXER_CAND: when a layer that ranks inside another layer's candidate blocks may score only those blocks
// (ds41_dense.cpp build_attn; test_ds41_cand.cpp).
#pragma once

#include <cstdint>

namespace ds41_cand {

/// `cap` rows are ranked (a power of two, or the context's end: more than half of them are visible to the last query),
/// `blocks` candidate blocks of `size` rows are picked, `top` rows are taken, and the first query of the graph sees at most
/// `back` rows fewer than the last.  True when there is something to save and every query is sure to have `top` visible
/// rows among its candidates; then no hidden row can be taken, and which hidden row comes first does not matter.
inline bool applies(int64_t cap, int64_t blocks, int64_t size, int64_t top, int64_t back) {
    return blocks > 0 && size > 0 && cap % size == 0 && cap > blocks * size && cap / 2 >= top + back && (blocks - 1) * size >= top;
}

/// STRATA_PASS_CAP_MIN=`floor` never lets `cap` go below the power of two at or above it.  True when that is at most the rows of
/// the candidate blocks: every cap the floor decides is then one applies() refuses, and each larger cap is what it would be
/// without a floor, so more than half of its rows are visible.
inline bool floor_ok(int64_t floor, int64_t blocks, int64_t size) {
    int64_t cap = 1;
    while (cap < floor && cap <= blocks * size) cap <<= 1;
    return cap <= blocks * size;
}

}  // namespace ds41_cand
