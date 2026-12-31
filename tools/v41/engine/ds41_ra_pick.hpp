// What the prompt read-ahead (STRATA_BM_PREFILL_READAHEAD) reads early for one layer, as plain functions shared by the
// tier (ds41_moe.cpp: ra_hint / ra_alloc) and test_ds41_ra_pick.cpp.  No tensors, no I/O.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ds41_ra {

struct Plan {
    std::vector<int32_t> e;      ///< the experts to read, most guessed first (= read order)
    std::vector<int64_t> off;    ///< each one's slab offset
    std::vector<uint32_t> len;   ///< its blob bytes
    int64_t low = 0;             ///< candidates left out because fewer than min_picks rows guessed them
};

/// cnt[e] = rows whose guess names expert e; cand(e) = it lies on the drive (not in VRAM, not in the RAM arena);
/// bytes(e) = its blob.  Candidates guessed by at least min_picks rows, most guessed first (ties: ascending id), as many
/// as fit `cap` bytes; a blob that does not fit is passed over, a smaller one behind it may still go in.
template <class Cand, class Bytes>
Plan pick(const std::vector<int32_t> & cnt, int min_picks, int64_t cap, Cand cand, Bytes bytes) {
    Plan p;
    std::vector<int32_t> c;
    for (size_t e = 0; e < cnt.size(); ++e) {
        if (cnt[e] < 1 || !cand((int32_t) e)) continue;
        if (cnt[e] < min_picks) { ++p.low; continue; }
        c.push_back((int32_t) e);
    }
    std::stable_sort(c.begin(), c.end(), [&](int32_t x, int32_t y) { return cnt[(size_t) x] > cnt[(size_t) y]; });
    int64_t at = 0;
    for (int32_t e : c) {
        const uint32_t bl = (uint32_t) bytes(e);
        if (at + (int64_t) bl > cap) continue;
        p.e.push_back(e);
        p.off.push_back(at);
        p.len.push_back(bl);
        at += (int64_t) bl;
    }
    return p;
}

/// The next slab size to try after `cap` bytes were refused: half of it, never under min_blobs blobs; 0 = give up.
inline int64_t next_cap(int64_t cap, int64_t blob, int64_t min_blobs) {
    const int64_t lo = blob * min_blobs, h = cap / 2;
    return blob > 0 && h >= lo ? h : 0;
}

} // namespace ds41_ra
