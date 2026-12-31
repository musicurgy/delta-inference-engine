// STRATA_FG_PART_DMA next to STRATA_D3_DMA_EARLY: which parts of the experts being read from the drive go to the card now.
// The readers mark each part that is home in RAM; the thread that queues the copies looks through all blobs in turn, so a
// blob's copy runs while the rest is still being read.  No CUDA in here: the caller queues the copies (test_ds41_part_copy.cpp).
#pragma once

#include <atomic>
#include <cstdint>

namespace ds41_parts {

constexpr int kMaxSplit = 64;   ///< parts a blob may have (the bits of Blob::sent)

struct Blob {
    const std::atomic<int>* home = nullptr;   ///< [parts] 1 = in RAM (stored with release after the bytes)
    int parts = 0;
    uint64_t sent = 0;                        ///< bit p: part p's copy is queued
    int n_sent = 0;
    bool done() const { return n_sent == parts; }
};

/// Queues what came home since the last look: copy(p, q) for each run of parts [p, q), every part once.  Waits (false) until a
/// quarter of the blob or its last part is there: each copy has to be handed to the driver, which costs more than a small
/// part's head start is worth.
template <class F>
bool send(Blob& b, F&& copy) {
    uint64_t now = 0;
    int k = 0;
    for (int p = 0; p < b.parts; ++p)
        if (!(b.sent >> p & 1) && b.home[p].load(std::memory_order_acquire)) { now |= 1ull << p; ++k; }
    if (k == 0 || (4 * k < b.parts && b.n_sent + k < b.parts)) return false;
    for (int p = 0; p < b.parts;) {
        if (!(now >> p & 1)) { ++p; continue; }
        int q = p;
        while (q < b.parts && (now >> q & 1)) ++q;
        copy(p, q);
        p = q;
    }
    b.sent |= now;
    b.n_sent += k;
    return true;
}

}  // namespace ds41_parts
