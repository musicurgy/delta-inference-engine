// tools/v41/engine/ds41_prompt_share.hpp - STRATA_CHUNK_CPU_SHARE: which of a prompt layer's experts the processor computes.
//
// STRATA_CHUNK_CPU gives the processor the experts that at most k of the layer's tokens need; the rest cross the bus.  A
// fixed k leaves one side waiting for the other: few tokens a layer and the processor is the slow side, many and the bus
// is.  Here the experts are taken in the order of bus time saved per token computed (an expert outside the pinned RAM
// copies at about half the speed, so it comes first), and as many go to the processor as make both sides end together.
// The speeds are the measured ones of earlier layers.  A processor rated too fast costs time and one rated too slow
// only part of the gain (replay of 1214's own choices, 12-27), so its rate carries a margin.
// Header only, no ggml, no CUDA: test_ds41_prompt_share.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::v41::prompt_share {

constexpr double kMargin = 1.2;       // on the processor's time
constexpr double kUnpinned = 2.1;     // time of a copy from RAM that is not pinned, against a pinned one
constexpr int kFewTokens = 512;       // layers of a prompt's last tokens (few tokens an expert) and whole ones: a rate each

/// The switch: 0 = off, 1 = measured speeds, 2 = the starting speeds stay and all RAM counts as pinned: the split then
/// depends only on the prompt and on which experts the card already holds.
template <class Get> int parse(Get && get) {
    const char * e = get("STRATA_CHUNK_CPU_SHARE");
    const int v = e && *e ? std::atoi(e) : 0;
    return v == 1 || v == 2 ? v : 0;
}

constexpr double kRowMs[2] = {0.20, 0.17};   // the processor's starting rate
constexpr int64_t kLearnRows = 32;           // fewer tokens of experts say nothing about it

/// The processor's speed (one for all cards).
struct Cpu {
    double row_ms[2] = {kRowMs[0], kRowMs[1]};   // ms a token of an expert: [0] calls of up to kFewTokens tokens, [1] longer ones
    int64_t layers = 0;                          // learned from

    /// A layer's processor part took ms for `rows` tokens of experts.
    void took(int n_tokens, int64_t rows, double ms) {
        if (rows < kLearnRows || !(ms > 0)) return;
        double & r = row_ms[n_tokens > kFewTokens];
        r += 0.2 * (std::clamp(ms / (double) rows, 0.02, 3.0) - r);
        ++layers;
    }
    /// A layer gave the processor too little to learn from: a rate that is too slow drifts back, else it would stay so.
    void idle(int n_tokens) {
        const int k = n_tokens > kFewTokens;
        if (row_ms[k] > kRowMs[k]) row_ms[k] += 0.05 * (kRowMs[k] - row_ms[k]);
    }
};

/// One card's bus.
struct Bus {
    double gb_ms = 42.6;   // ms a GB of pinned RAM (23.5 GB/s)
    int64_t layers = 0;    // learned from
    /// A layer's copies took ms on the bus, waits for the card's memory included.
    void took(double pinned_gb, double unpinned_gb, double ms) {
        const double gb = pinned_gb + kUnpinned * unpinned_gb;
        if (gb < 0.05 || !(ms > 0)) return;
        gb_ms += 0.2 * (std::clamp(ms / gb, 10.0, 400.0) - gb_ms);
        ++layers;
    }
};

/// One missing expert that lies in RAM: the tokens that need it, whether its RAM is pinned, and whether STRATA_STAGE_AHEAD has
/// sent it already (then the bus gains nothing from the processor computing it).
struct Item { int32_t rows; bool pinned; bool sent = false; };

/// For each item 1 = the processor computes it.  blob_gb: one expert's size.
inline std::vector<char> choose(const std::vector<Item> & it, double blob_gb, int n_tokens, const Cpu & p, const Bus & s) {
    std::vector<char> out(it.size(), 0);
    auto copy_ms = [&](size_t i) { return blob_gb * s.gb_ms * (it[i].pinned ? 1.0 : kUnpinned); };
    std::vector<int32_t> o;
    double bus = 0, cpu = 0;
    for (size_t i = 0; i < it.size(); ++i) {
        if (it[i].sent) continue;
        bus += copy_ms(i);
        if (it[i].rows > 0) o.push_back((int32_t) i);
    }
    std::stable_sort(o.begin(), o.end(), [&](int32_t a, int32_t b) {
        return copy_ms((size_t) a) * it[(size_t) b].rows > copy_ms((size_t) b) * it[(size_t) a].rows;
    });
    const double row = p.row_ms[n_tokens > kFewTokens] * kMargin;
    for (int32_t i : o) {   // while the layer ends sooner for it
        const double b = bus - copy_ms((size_t) i), c = cpu + row * it[(size_t) i].rows;
        if (std::max(b, c) >= std::max(bus, cpu)) break;
        bus = b;
        cpu = c;
        out[(size_t) i] = 1;
    }
    return out;
}

}   // namespace strata::v41::prompt_share
