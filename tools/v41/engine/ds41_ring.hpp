// The window ring's and the tail ring's bookkeeping as plain functions, shared by the serve loop (ds41_generate.cpp),
// Ds41Dense and test_ds41_ring.cpp.  No tensors here: positions only.
//
// The window ring holds one row per slot, slot = position % RAW, RAW = SWA + spare.  When `top` is the highest position
// ever written into it (since it last held only this history), a row at q survives for every q > top - RAW.  A query at p
// reads [p - SWA + 1, p], so re-feeding from rs is exact only when rs - SWA + 1 > top - RAW, i.e. rs >= top - spare.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ds41_ring {

/// Re-feeding from rs finds every window row it reads (positions below rs) in a ring whose highest write is `top`.
inline bool rewind_ok(int64_t rs, int64_t top, int64_t spare) { return rs >= top - spare; }

/// The top to carry after a resume at rs from a ring with top `top`: the rows of [rs - SWA + 1, rs) are in place (they
/// were still there, or a tail wrote them back), so the ring is at least as good as one whose top is rs + spare.
/// -1 = no row past rs - 1 (nothing to carry).
inline int64_t top_after_resume(int64_t top, int64_t rs, int64_t spare) {
    const int64_t t = std::min(top, rs + spare);
    return t >= rs ? t : -1;
}

/// The tail ring (slot = position % tags.size(), tags = the position each slot holds) has every window row a re-feed
/// from rs reads: [rs - swa + 1, rs), clipped at 0.
inline bool tail_holds(const std::vector<int64_t> & tags, int64_t rs, int64_t swa) {
    const int64_t n = (int64_t) tags.size();
    if (rs < 1 || n < swa) return false;
    for (int64_t q = std::max<int64_t>(0, rs - swa + 1); q < rs; ++q)
        if (tags[(size_t) (q % n)] != q) return false;
    return true;
}

} // namespace ds41_ring
