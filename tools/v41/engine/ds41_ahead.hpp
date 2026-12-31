// STRATA_PF_AHEAD: which experts of the NEXT layer are copied to the card while this layer's still run
// (ds41_generate.cpp pass_v, ds41_moe.cpp prefetch_next; test_ds41_ahead.cpp).  Plain choices: no device, no I/O.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ds41_ahead {

struct Cfg {
    float p = 0.0f;                 ///< copy only experts that at least one row uses with this probability; 0 = off
    int n = 1;                      ///< at most so many a layer
    bool on() const { return p > 0.0f; }
};
/// STRATA_PF_AHEAD / STRATA_PF_AHEAD_N.  Anything that is no probability in (0, 1] leaves it off.
inline Cfg parse(const char * p, const char * n, int cap) {
    Cfg c;
    if (p) {
        char * e = nullptr;
        const double v = std::strtod(p, &e);
        if (e != p && !*e && v > 0.0 && v <= 1.0) c.p = (float) v;
    }
    if (n) c.n = std::clamp(std::atoi(n), 1, std::max(1, cap));
    return c;
}

/// `miss` = (expert, probability that no row uses it), the likeliest expert first: those sure enough, in that order.
inline void likely(const std::vector<std::pair<int, float>> & miss, float p, std::vector<int> & out) {
    out.clear();
    for (const auto & q : miss)
        if (1.0f - q.second >= p) out.push_back(q.first);
}

/// The staging places a layer may fill when it begins, `early` of them taken by copies made a layer ahead: those count
/// against the layer's own guesses, so that looking ahead moves copies forward instead of adding more.
inline int places(int early, int own, int cap, bool on) {
    return std::min(on ? std::max(early, own) : early + own, cap);
}

/// STRATA_PF_EARLY=1: one guess for the NEXT layer while a layer waits for its missing experts, beside that layer's own
/// guess.  The chances (at least one row uses the expert) from which each pays for its time on the bus, found by replaying
/// recorded passes: an own guess behind an early one must be fairly likely, or it only delays the needed copies.
constexpr float kEarlyP = 0.70f, kOwnP = 0.60f;
inline bool early_on(const char * v) { return v && v[0] == '1' && !v[1]; }
/// what it lacks (null: nothing)
inline const char * early_needs(const char * noisyor, const char * async, bool copy_stream) {
    return !(noisyor && noisyor[0] == '1') ? "STRATA_D3_PF_NOISYOR=1" : !(async && async[0] == '1') ? "STRATA_D3_PF_ASYNC=1"
         : !copy_stream ? "STRATA_D3_DMA_STREAM=1" : nullptr;
}

/// Whether early copies still pay: the decayed share of them that their layer used.  Below kStop only every kProbe-th
/// goes out, until the share is back above kGo.
struct Share {
    static constexpr double kKeep = 0.98, kStop = 0.50, kGo = 0.60;
    static constexpr int kProbe = 8;
    double share = 0.75;
    bool held = false;
    int skipped = 0;
    long sent = 0, used = 0, kept = 0;      ///< since the last report: copied, used, held back
    bool may() {
        if (!held) return true;
        if (skipped + 1 >= kProbe) return true;   // until one is really copied (out)
        ++skipped;
        ++kept;
        return false;
    }
    void out(int n) {
        sent += n;
        if (n > 0) skipped = 0;
    }
    void result(bool was_used) {
        share = kKeep * share + (was_used ? 1.0 - kKeep : 0.0);
        if (share < kStop) held = true;
        else if (share > kGo) held = false;
        used += was_used;
    }
};

}  // namespace ds41_ahead
