// STRATA_D3_SPEC_LEARN: how often a guess that an expert will be needed came true, per layer and expert - so that the read-ahead
// (STRATA_D3_SPEC) reads from the drive what is worth it.  Experts on the drive are the ones the gate has not used for long; among
// them the stated chance of a guess is far too high (recorded routes of 1214: 17% came true at a stated 95-99%), and for some
// experts always.  Every guess counts, also for experts on the card or in RAM, so an expert has a record before it matters.  No I/O.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ds41_guess {

class Learn {
public:
    void init(int64_t layers, int64_t experts) {
        nx_ = experts;
        said_.assign((size_t) (layers * experts), 0.0f);
        came_.assign((size_t) (layers * experts), 0.0f);
        open_.assign((size_t) layers, {});
        hit_.assign((size_t) experts, 0);
    }
    bool ready() const { return nx_ > 0; }

    /// The guess for a layer of this pass: experts with their stated chance (0..1).  It replaces one never settled.
    void guess(int64_t l, const std::vector<std::pair<int, float>>& g) { open_[(size_t) l] = g; }

    /// The layer ran: ids[0..n) = the experts its rows were given (repeats allowed).  Settles the open guess, if there is one.
    void ran(int64_t l, const int32_t* ids, int n) {
        std::vector<std::pair<int, float>>& g = open_[(size_t) l];
        if (g.empty()) return;
        for (int i = 0; i < n; ++i) if (ids[i] >= 0 && ids[i] < nx_) hit_[(size_t) ids[i]] = 1;
        for (const auto& x : g) {
            if (x.first < 0 || x.first >= nx_) continue;
            const size_t k = (size_t) (l * nx_ + x.first);
            said_[k] += x.second;
            came_[k] += (float) hit_[(size_t) x.first];
            if (said_[k] > kWindow) { said_[k] *= 0.5f; came_[k] *= 0.5f; }   // the newer half counts double
        }
        for (int i = 0; i < n; ++i) if (ids[i] >= 0 && ids[i] < nx_) hit_[(size_t) ids[i]] = 0;
        g.clear();
    }

    /// The stated chance p, corrected by the expert's record.  Without a record: 0.3 p.
    float chance(int64_t l, int32_t e, float p) const {
        const size_t k = (size_t) (l * nx_ + e);
        return std::min(1.0f, p * (came_[k] + 0.3f) / (said_[k] + 1.0f));
    }

    /// Of the guess g, the experts on the drive (drive(e)) whose corrected chance is at least `least`: best first, at most n.
    template <class Drive>
    void pick(int64_t l, const std::vector<std::pair<int, float>>& g, float least, int n, Drive drive, std::vector<int32_t>& out) const {
        std::vector<std::pair<float, int32_t>> v;
        for (const auto& x : g) {
            if (x.first < 0 || x.first >= nx_ || !drive((int32_t) x.first)) continue;
            const float c = chance(l, (int32_t) x.first, x.second);
            if (c >= least) v.push_back({ c, (int32_t) x.first });
        }
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        out.clear();
        for (size_t i = 0; i < v.size() && (int) i < n; ++i) out.push_back(v[i].second);
    }

private:
    static constexpr float kWindow = 8.0f;    // recorded routes: 8 beat 32 and no limit
    int64_t nx_ = 0;
    std::vector<float> said_, came_;   // per (layer, expert): the chances stated so far; how many came true
    std::vector<std::vector<std::pair<int, float>>> open_;
    std::vector<uint8_t> hit_;
};

} // namespace ds41_guess
