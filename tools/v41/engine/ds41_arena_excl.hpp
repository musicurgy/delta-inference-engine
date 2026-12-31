// STRATA_ARENA_EXCLUSIVE: which RAM copies give way so that an expert on the card does not also hold a RAM slot, as plain
// functions shared by the tier (ds41_moe.cpp: arena_victim, exclusive_write_back) and test_ds41_arena_excl.cpp.  No I/O.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ds41_excl {

/// Decode, one layer: an expert just read from the drive needs a RAM slot.  The expert whose RAM copy it takes: one that is
/// on the card too (`dup`), the most recently used of them - the card's LRU evicts from the other end - or -1: none, the
/// caller's own rule decides.  usable(v) = v has a RAM slot, the blob fits it, this call does not route v, nobody took it.
template <class Usable, class Dup, class Last>
int32_t victim(int64_t nx, Usable usable, Dup dup, Last last) {
    int32_t best = -1;
    int64_t bu = 0;
    for (int64_t v = 0; v < nx; ++v) {
        if (!dup((int32_t) v) || !usable((int32_t) v)) continue;
        const int64_t u = last((int32_t) v);
        if (best < 0 || u > bu) { bu = u; best = (int32_t) v; }
    }
    return best;
}

/// The caller's own rule: the usable expert not used for the longest time (ties: the first), or -1.
template <class Usable, class Last>
int32_t oldest(int64_t nx, Usable usable, Last last) {
    int32_t best = -1;
    int64_t bu = INT64_MAX;
    for (int64_t v = 0; v < nx; ++v) {
        if (!usable((int32_t) v)) continue;
        const int64_t u = last((int32_t) v);
        if (u < bu) { bu = u; best = (int32_t) v; }
    }
    return best;
}

/// Used by the running call (its number is `tick`), or held for it: no drive read takes that expert's RAM slot.
inline bool in_use(int64_t last_use, int64_t tick) { return last_use >= tick; }

/// STRATA_LATE: the mark for an expert that the layer's next call must leave in RAM although that call does not know of it.
/// The call counts `tick` up by one before it looks for slots.
inline int64_t hold(int64_t tick) { return tick + 1; }

/// The same call may also evict from the card.  gave[0..n) (experts, -1 = none) handed their RAM slot to a drive read of this
/// call, though the map says so only at its end: expert e's RAM slot as the eviction must see it.  -1 = no copy, so an
/// expert that leaves the card is written back into the slot the incoming one leaves, not dropped.
inline int32_t slot_left(int32_t e, int32_t slot, const int32_t* gave, int n) {
    for (int i = 0; i < n; ++i)
        if (gave[i] == e) return -1;
    return slot;
}

struct Move { int32_t e, victim, slot; };   ///< e's bytes go into RAM slot `slot`, which `victim` gives up

/// The card is about to give up the experts `going` of one layer.  Those without a RAM copy take the slots of: experts that
/// STAY on the card (stays) first, then the ones used longest ago (ties: the higher slot = the lower rank first), each only
/// while it was used longer ago than the expert coming back.  No slot and no expert appears in two moves, and a victim is
/// never one of `going`: that one needs its RAM copy now.
template <class Slot, class Stays, class Last, class Fits>
std::vector<Move> write_back(int64_t nx, const std::vector<int32_t>& going, Slot slot, Stays stays, Last last, Fits fits) {
    std::vector<Move> out;
    std::vector<int32_t> come, vict;
    std::vector<char> goes((size_t) nx, 0);
    for (int32_t e : going) {
        if (e < 0 || e >= nx || goes[(size_t) e]) continue;
        goes[(size_t) e] = 1;
        if (slot(e) < 0) come.push_back(e);
    }
    if (come.empty()) return out;
    for (int64_t v = 0; v < nx; ++v)
        if (!goes[(size_t) v] && slot((int32_t) v) >= 0) vict.push_back((int32_t) v);
    std::stable_sort(come.begin(), come.end(), [&](int32_t a, int32_t b) { return last(a) > last(b); });
    std::stable_sort(vict.begin(), vict.end(), [&](int32_t a, int32_t b) {
        if (stays(a) != stays(b)) return (bool) stays(a);
        if (last(a) != last(b)) return last(a) < last(b);
        return slot(a) > slot(b);
    });
    std::vector<char> taken(vict.size(), 0);
    for (int32_t e : come)
        for (size_t j = 0; j < vict.size(); ++j) {
            if (taken[j]) continue;
            if (!stays(vict[j]) && last(vict[j]) >= last(e)) break;   // sorted: nobody behind it is worth less
            if (!fits(e, slot(vict[j]))) continue;
            taken[j] = 1;
            out.push_back({ e, vict[j], slot(vict[j]) });
            break;
        }
    return out;
}

} // namespace ds41_excl
