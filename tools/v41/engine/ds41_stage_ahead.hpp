// ds41_stage_ahead.hpp - STRATA_STAGE_AHEAD's plan: which of the next layer's experts are copied to the card while its
// attention runs, where each lands, and what a batch slot may take from there.  No CUDA in here (test_ds41_stage_ahead.cpp).
//
// The layer's experts are streamed in list order, `per_half` to a batch, batch b into half b % 2, slot by slot.  An expert
// copied ahead lies either in the half slot the list gives it (positions 0 .. 2 * per_half - 1) or in the extra region.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata {
namespace v41 {
namespace stage_ahead {

struct Item {
    int32_t e = -1;
    const uint8_t* src = nullptr;   ///< the RAM it is copied from; null = not copied ahead (its place in the list still counts)
};
struct Put {
    int32_t e = -1;
    const uint8_t* src = nullptr;
    int64_t pos = 0;    ///< its place in the predicted list
    int64_t at = -1;    ///< byte offset in the region, -1 = in the half slot of `pos`
};

struct Plan {
    int64_t layer = -1, per_half = 0;
    std::vector<Put> put;       ///< in list order
    std::vector<int32_t> of;    ///< expert -> index in put, -1 = none
    size_t sent = 0;            ///< put[0 .. sent) have been queued

    bool open() const { return layer >= 0; }
    size_t left() const { return put.size() - sent; }
    void clear() { layer = -1; per_half = 0; put.clear(); of.clear(); sent = 0; }

    void make(int64_t l, const std::vector<Item>& list, int64_t n_experts, int64_t half_slots, int64_t region_bytes, int64_t stride) {
        clear();
        if (l < 0 || half_slots < 1 || stride < 1) return;
        of.assign((size_t) n_experts, -1);
        int64_t at = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            const Item& x = list[i];
            if (!x.src || x.e < 0 || x.e >= n_experts) continue;
            Put p { x.e, x.src, (int64_t) i, -1 };
            if (p.pos >= 2 * half_slots) {
                if (at + stride > region_bytes) break;
                p.at = at;
                at += stride;
            }
            of[(size_t) x.e] = (int32_t) put.size();
            put.push_back(p);
        }
        if (put.empty()) { clear(); return; }
        layer = l;
        per_half = half_slots;
    }

    /// how many to queue beside the next graph when `spans` graphs (this one too) are left: even, at most `most`
    size_t step(int spans, size_t most) const {
        const size_t s = (size_t) std::max(1, spans);
        return std::min({ left(), most, (left() + s - 1) / s });
    }

    /// Expert e is about to go into list slot `i` of the layer's stream (slots are filled in ascending order): the entry it
    /// can be taken from, or -1.  A half slot is overwritten by the expert that streams at its own position or by a later
    /// batch, so an entry there is good only up to its position.
    int take(int32_t e, int64_t i, const uint8_t* src) const {
        if (e < 0 || (size_t) e >= of.size()) return -1;
        const int32_t j = of[(size_t) e];
        if (j < 0 || (size_t) j >= sent || put[(size_t) j].src != src) return -1;
        return put[(size_t) j].at >= 0 || i <= put[(size_t) j].pos ? j : -1;
    }
    /// entry j lies in list slot i already (the same half, the same place)
    bool in_place(int j, int64_t i) const { return put[(size_t) j].at < 0 && put[(size_t) j].pos == i; }
};

}  // namespace stage_ahead
}  // namespace v41
}  // namespace strata
