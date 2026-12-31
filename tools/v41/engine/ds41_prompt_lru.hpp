// tools/v41/engine/ds41_prompt_lru.hpp - STRATA_PROMPT_SEED_VRAM=2: what the VRAM cache would hold had the prompt been
// read by passes.
//
// A prompt batch never touches the VRAM cache's LRU: its experts leave no use and no miss behind, and the tail slots it
// borrowed get back the experts they held, usually the last conversation's.  So the first passes of the answer
// miss, and an expert must miss twice before it is admitted.  A prompt under STRATA_SERVE_BATCH_MIN tokens is read by passes and
// warms the LRU on the way.  This does the same bookkeeping after a batch: the prompt's last rows are replayed through the
// cache's own rules (least recently used of the layer and size class out, an expert in at its second miss inside the
// window) on the host, without a copy, and the freed slots of each layer - which are refilled anyway - then take the
// replay's experts.  A layer keeps its number of slots, and no slot that stayed resident is touched.
// Header only, no ggml, no CUDA: test_ds41_prompt_lru.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::v41::prompt_lru {

constexpr int64_t kRows = 128;   ///< the prompt rows a layer replays (the launcher's STRATA_ENC_BOUND: every layer has them)
constexpr int64_t kPass = 8;     ///< rows a virtual pass (offline replay of decode traces: 8 a little better than 4, 2, 1)

/// One layer's cache state, NX experts.  vlast / vmiss / lcalls are the engine's own arrays (ds41_moe.cpp vram_lru).
struct Layer {
    int64_t NX = 0;
    std::vector<char> in;        ///< the residents, the experts evicted for the batch included; the replay swaps them
    const int32_t * cls = nullptr;
    int64_t * vlast = nullptr;   ///< the tick of the last use
    int64_t * vmiss = nullptr;   ///< the layer's call number at the last miss
    int64_t lcalls = 0;          ///< calls so far
};

/// Keep the last kRows rows of what a layer's prompt calls routed (ids: n = rows x K, in order).
inline void keep_rows(std::vector<int32_t> & v, const int32_t * ids, int64_t n, int64_t K) {
    if (K < 1 || n < K || n % K) return;
    const int64_t cap = kRows * K;
    if (n >= cap) { v.assign(ids + (n - cap), ids + n); return; }
    v.insert(v.end(), ids, ids + n);
    if ((int64_t) v.size() > cap) v.erase(v.begin(), v.end() - (std::ptrdiff_t) cap);
}

/// Replay the rows (K ids each) as passes of kPass rows, the pass p at tick0 + 1 + p.  Returns the passes.
inline int64_t replay(Layer & L, const std::vector<int32_t> & ids, int64_t K, int64_t window, int64_t tick0) {
    const int64_t rows = K > 0 ? (int64_t) ids.size() / K : 0, np = (rows + kPass - 1) / kPass;
    std::vector<int32_t> u;
    for (int64_t p = 0; p < np; ++p) {
        const int64_t tick = tick0 + 1 + p;
        ++L.lcalls;
        u.clear();
        for (int64_t j = p * kPass * K; j < std::min(rows, (p + 1) * kPass) * K; ++j) {
            const int32_t e = ids[(size_t) j];
            if (e < 0 || e >= L.NX || L.vlast[e] == tick) continue;
            L.vlast[e] = tick;   // every lookup is a use, a miss too (as the passes count it)
            u.push_back(e);
        }
        for (int32_t e : u) {
            if (L.in[(size_t) e]) continue;
            const int64_t m = L.vmiss[e];
            L.vmiss[e] = L.lcalls;
            if (m < 0 || L.lcalls - m > window) continue;   // the first miss admits nothing
            int64_t v = -1;
            for (int64_t q = 0; q < L.NX; ++q)
                if (L.in[(size_t) q] && L.cls[q] == L.cls[e] && L.vlast[q] < tick && (v < 0 || L.vlast[q] < L.vlast[v])) v = q;
            if (v < 0) continue;
            L.in[(size_t) v] = 0;
            L.in[(size_t) e] = 1;
        }
    }
    return np;
}

struct Slot { int32_t slot = -1; int64_t cap = 0; };

/// Which experts take one layer's freed slots: first the evicted experts whose only copy in RAM went with the slot
/// (must_back), then the replay's residents that are not on the card, the last used first, then the evicted ones.  stays:
/// resident through the batch; ok(e): may be loaded without a drive read; bytes(e): its size - it takes the smallest slot
/// it fits.  Appends {slot, expert}; returns how many were not among the evicted.
template <class Ok, class Bytes>
inline int64_t fill(const Layer & L, const std::vector<char> & stays, const std::vector<int32_t> & evicted, const std::vector<char> & must_back,
                    const std::vector<Slot> & slots, Ok ok, Bytes bytes, std::vector<std::array<int32_t, 2>> & out) {
    std::vector<int32_t> cand;
    std::vector<char> seen((size_t) L.NX, 0), was((size_t) L.NX, 0);
    auto add = [&](int32_t e) { if (!seen[(size_t) e] && !stays[(size_t) e]) { seen[(size_t) e] = 1; cand.push_back(e); } };
    auto newest = [&](std::vector<int32_t> & v) {
        std::stable_sort(v.begin(), v.end(), [&](int32_t a, int32_t b) { return L.vlast[a] > L.vlast[b]; });
        for (int32_t e : v) add(e);
    };
    for (size_t i = 0; i < evicted.size(); ++i) {
        was[(size_t) evicted[i]] = 1;
        if (must_back[i]) add(evicted[i]);
    }
    std::vector<int32_t> v;
    for (int64_t e = 0; e < L.NX; ++e)
        if (L.in[(size_t) e] && !stays[(size_t) e] && (was[(size_t) e] || ok((int32_t) e))) v.push_back((int32_t) e);
    newest(v);
    v = evicted;
    newest(v);
    std::vector<char> used(slots.size(), 0);
    size_t n = 0;
    int64_t fresh = 0;
    for (int32_t e : cand) {
        if (n == slots.size()) break;
        const int64_t b = bytes(e);
        int best = -1;
        for (size_t s = 0; s < slots.size(); ++s)
            if (!used[s] && slots[s].cap >= b && (best < 0 || slots[s].cap < slots[(size_t) best].cap)) best = (int) s;
        if (best < 0) continue;
        used[(size_t) best] = 1;
        out.push_back({ slots[(size_t) best].slot, e });
        ++n;
        fresh += !was[(size_t) e];
    }
    return fresh;
}

}   // namespace strata::v41::prompt_lru
