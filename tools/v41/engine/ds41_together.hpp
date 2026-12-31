// tools/v41/engine/ds41_together.hpp - STRATA_READ_TOGETHER: the ends of several waiting prompts read in one batch.
//
// A question about a text that is already kept reads only its own last tokens, but every layer still copies the experts those
// tokens need to the card: two questions read one after the other copy most of them twice.  With STRATA_READ_TOGETHER=N (2 to 4;
// off by default) a request may bring other waiting prompts along (GEN key with=<ids>;<ids>..).  All of them resume at a kept
// start (STRATA_SHARED_PREFIX_FINE), and their new tokens are the columns of one layer-major batch: each layer's attention runs
// prompt by prompt, each with its own rings, compressed rows, positions, window floor and Engram rows, and then the experts run
// once over all columns.  The first prompt is answered as always.  The others go into the saved conversations with the
// logits of their last token, so that their own requests find the whole prompt read.
// The columns: first every prompt's tokens before its replay (STRATA_ENC_BOUND: they stop after the last kv source), then every
// prompt's replay.  So the layers past the last kv source run one connected range of columns.
// Header only, no ggml: test_ds41_together.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::v41::together {

constexpr int kMax = 4;

/// STRATA_READ_TOGETHER's value: the most prompts of one batch, 2 to 4; 0 = off (unset, 0, 1 or not a number).
inline int parse(const char * e) {
    const int v = e && *e ? std::atoi(e) : 0;
    return v < 2 ? 0 : std::min(v, kMax);
}

struct Part { int64_t from = 0; int n = 0; int cut = 0; };          ///< a prompt's new tokens [from, from + n); the first `cut` stop after the last kv source
struct Seg  { int col = 0; int n = 0; int64_t pos = 0; int who = 0; };   ///< columns [col, col + n) = positions pos.. of prompt `who`

/// The batch's columns: each prompt's part before its cut, then each prompt's rest.  Empty = nothing that can be read.
inline std::vector<Seg> layout(const std::vector<Part> & ps) {
    std::vector<Seg> s;
    int col = 0;
    for (const Part & p : ps) if (p.from < 0 || p.n < 1 || p.cut < 0 || p.cut >= p.n) return {};
    for (int half = 0; half < 2; ++half)
        for (size_t i = 0; i < ps.size(); ++i) {
            const Part & p = ps[i];
            const int n = half ? p.n - p.cut : p.cut;
            if (n > 0) s.push_back({ col, n, p.from + (half ? p.cut : 0), (int) i });
            col += n;
        }
    return s;
}

/// The segment of a column (null: past the last one).
inline const Seg * at(const std::vector<Seg> & segs, int col) {
    for (const Seg & s : segs) if (col >= s.col && col < s.col + s.n) return &s;
    return nullptr;
}

/// One past the last column of prompt `who`: its last token is the column before.
inline int end_col(const std::vector<Seg> & segs, int who) {
    int e = 0;
    for (const Seg & s : segs) if (s.who == who) e = std::max(e, s.col + s.n);
    return e;
}

/// How many new tokens the waiting prompts may add to a request with n of its own: a short question does not wait for
/// thousands of somebody else's.  Four times n lets four requests of about the same length through.
inline int64_t most_added(int64_t n) { return std::max<int64_t>(2048, 4 * n); }

/// The position below which every prompt's state is the same: the tokens they all start with, at most the smallest resume
/// position, rounded down to a whole ratio-2 group.
inline int64_t common(const std::vector<const std::vector<int> *> & ids, const std::vector<int64_t> & from) {
    if (ids.empty() || ids.size() != from.size()) return 0;
    int64_t c = *std::min_element(from.begin(), from.end());
    for (const auto * v : ids) {
        c = std::min<int64_t>(c, (int64_t) v->size());
        for (int64_t i = 0; i < c; ++i)
            if ((*v)[(size_t) i] != (*ids[0])[(size_t) i]) { c = i; break; }
    }
    return c & ~(int64_t) 1;
}

/// with=<ids>;<ids>..: the prompts, at most `most` of them; one that is not a list of token ids ends the list.
inline std::vector<std::vector<int>> parse_with(const std::string & s, int most) {
    std::vector<std::vector<int>> out;
    for (size_t i = 0; i < s.size() && (int) out.size() < most; ) {
        const size_t e = std::min(s.find(';', i), s.size());
        std::vector<int> v;
        bool ok = e > i;
        for (size_t j = i; ok && j < e; ) {
            long long x = 0;
            size_t k = j;
            for (; k < e && s[k] >= '0' && s[k] <= '9' && k - j < 9; ++k) x = x * 10 + (s[k] - '0');
            ok = k > j && (k == e || (s[k] == ',' && k + 1 < e));
            v.push_back((int) x);
            j = k + 1;
        }
        if (!ok) break;
        out.push_back(std::move(v));
        i = e + 1;
    }
    return out;
}

/// The experts the prompts of a batch ask for: each prompt's own, summed (what they would ask for one after the other),
/// against the different ones of all together.  Those already on the card count apart.
struct Asked {
    long long alone = 0, joined = 0;            ///< asked for
    long long alone_copy = 0, joined_copy = 0;  ///< ... and not on the card
    std::vector<uint8_t> seen;                  // [expert] a bit a prompt

    /// One layer: ids [rows * k] of the columns [col0, col0 + rows).
    template <class OnCard> void add(const std::vector<Seg> & segs, int col0, int rows, int k, const int32_t * ids, int n_expert, OnCard && on_card) {
        seen.assign((size_t) n_expert, 0);
        for (const Seg & s : segs)
            for (int c = std::max(s.col, col0); c < std::min(s.col + s.n, col0 + rows); ++c)
                for (int j = 0; j < k; ++j) {
                    const int32_t e = ids[(size_t) (c - col0) * (size_t) k + (size_t) j];
                    if (e >= 0 && e < n_expert) seen[(size_t) e] |= (uint8_t) (1u << s.who);
                }
        for (int e = 0; e < n_expert; ++e) {
            if (!seen[(size_t) e]) continue;
            int m = 0;
            for (int b = 0; b < kMax; ++b) m += seen[(size_t) e] >> b & 1;
            const bool copy = !on_card(e);
            alone += m;
            ++joined;
            if (copy) { alone_copy += m; ++joined_copy; }
        }
    }
};

}   // namespace strata::v41::together
