// tools/v41/engine/ds41_lookup_global.hpp - STRATA_LOOKUP_GLOBAL=1 (default off; SuffixDecoding arXiv 2411.04975,
// QuixiInfer b72760f / 182c58f / c793aed): a cross-request corpus for the lookup drafter
// (STRATA_SERVE_LOOKUP, ds41_generate.cpp).  The per-conversation lookup searches only `hist`; a re-asked reply (the
// regenerate button rolls the old answer out of `hist`), another chat's copy of the same file, a tool result seen in
// an earlier session - those live here.  RAM only: nothing touches the disk, the process exit clears it.
//
// Layout: the token streams of recent requests (prompt + output, the part a request added past what it reused) as
// documents with monotonic global positions; a fixed hashed index of the last g + 1 tokens (the same g as
// STRATA_LOOKUP_NGRAM) -> the kWays newest global positions of that n-gram's last token.  Collisions are harmless (every
// candidate is checked token by token); an evicted document's positions are stale (pos < base()) and skipped.  The
// budget (STRATA_LOOKUP_GLOBAL_MIB, default 256): a quarter for the index (fixed at the first insert), the rest for the
// tokens; the oldest documents are dropped first.
//
// A query sees the sequence hist[0 .. n) followed by t (the token for the next position, as the drafter's own scan):
// a place p (doc token == t) matches m tokens when doc[o - j] == seq(n - j) for j < m (m <= 64, inside one document);
// its copy is doc[o + 1 ..] of length min(cap, m - g + 1, D - 1 - o) - the same length rule as the local lookup.
// Drafts only: the target verifies every token, so the output distribution is unchanged.
//
// Who can see what: the corpus is one pool for everybody this engine serves.  Its tokens leave it only as drafts, and a
// draft reaches a reply only when the model itself picks that token there; its log lines hold counts, never tokens (a draft
// the attention-sink check rejects is named by its token id in the engine's own log, as any draft is).  What remains is timing: a reply that repeats somebody's
// earlier text comes out faster, as with any prompt cache - leave it off for users who must not learn even that.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace strata::v41 {

// The first L tokens of a copy up to and including the first one `ends` says ends it.
template <class F>
int copy_until(const int * toks, int L, F ends) {
    for (int i = 0; i < L; ++i)
        if (ends(toks[i])) return i + 1;
    return L;
}

// Whether copy a says nothing copy b does not: no longer, and the same tokens as far as it goes.
inline bool copy_within(const int * a, int na, const int * b, int nb) {
    if (na > nb) return false;
    for (int i = 0; i < na; ++i)
        if (a[i] != b[i]) return false;
    return true;
}

// How this request's copies from the corpus have done, kept apart from the local copies' numbers (the same rules).
// STRATA_LOOKUP_YIELD: a decayed hit rate (prior 0.5 over 4 tokens) and the offer (8, 16 after a full copy, 8 after a
// miss).  Without it: a pass with less than half accepted sits the corpus out 1, 2, 4 .. 64 passes.
struct CopyStanding {
    double hit = 0, offered = 0;
    int offer = 8, cool = 0, back = 1;
    bool ready() { return cool > 0 ? (--cool, false) : true; }   // once per pass
    double rate() const { return (hit + 2.0) / (offered + 4.0); }
    void passed_over() { hit *= 0.97; offered *= 0.97; }          // drifts back toward the prior
    void taken(int acc, int k, bool yield) {
        if (yield) {
            hit = 0.8 * hit + acc;
            offered = 0.8 * offered + k;
            offer = acc == k ? std::min(16, offer * 2) : 8;
        } else if (2 * acc < k) {
            cool = back;
            back = std::min(64, back * 2);
        } else back = 1;
    }
};

class GlobalLookup {
public:
    static constexpr int kWays = 4;
    static constexpr int kMaxM = 64;   // the drafter's match cap

    void configure(size_t budget_bytes, int g) {
        budget_ = std::max<size_t>(budget_bytes, 1u << 20);
        g_ = std::max(1, std::min(g, kMaxM - 2));
    }
    bool configured() const { return budget_ > 0; }

    // Forget everything and stay empty (no memory for it).
    void drop() {
        docs_.clear();
        std::vector<uint64_t>().swap(idx_);
        budget_ = tokens_ = 0;
        base_ = next_;
    }

    // Append one document (a request's new tokens).  Shorter than g + 2 tokens: nothing to index.
    void add(const int * toks, size_t n) {
        if (budget_ == 0 || n < (size_t) g_ + 2) return;
        if (idx_.empty()) {
            size_t want = budget_ / 4 / (sizeof(uint64_t) * kWays);
            size_t b = 1;
            while (b * 2 <= want) b *= 2;
            idx_.assign(b * kWays, kEmpty);
            mask_ = b - 1;
        }
        const size_t tok_budget = budget_ - idx_.size() * sizeof(uint64_t);
        size_t cap_toks = tok_budget / sizeof(int);
        if (n > cap_toks) { toks += n - cap_toks; n = cap_toks; }   // a single huge document: its newest part
        while (!docs_.empty() && tokens_ + n > cap_toks) {
            tokens_ -= docs_.front().t.size();
            base_ = docs_.front().start + docs_.front().t.size();
            docs_.pop_front();
            ++evicted_;
        }
        Doc d;
        d.start = next_;
        d.t.assign(toks, toks + n);
        next_ += n;
        tokens_ += n;
        docs_.push_back(std::move(d));
        const Doc & dd = docs_.back();
        for (size_t o = (size_t) g_; o < n; ++o) {   // the n-gram dd.t[o - g .. o], keyed at its last token
            uint64_t * w = &idx_[(size_t) (hash(dd.t.data() + o - g_) & mask_) * kWays];
            for (int i = kWays - 1; i > 0; --i) w[i] = w[i - 1];   // newest first
            w[0] = dd.start + o;
        }
        ++added_;
    }

    // The longest copy > floor_len (<= cap) for the sequence hist[0 .. n) + t; the first copied token must equal
    // `agree` when agree_on.  Returns its length (0: none) and the drafts in out[0 .. L).
    int query(const int * hist, int n, int t, int cap, bool agree_on, int agree, int floor_len, int * out,
              int * m_out = nullptr) const {
        if (idx_.empty() || n < g_ || cap < 2) return 0;
        auto sq = [&](int i) { return i == n ? t : hist[i]; };
        int key[kMaxM];
        for (int j = 0; j <= g_; ++j) key[j] = sq(n - g_ + j);
        const uint64_t * w = &idx_[(size_t) (hash(key) & mask_) * kWays];
        int best = 0, best_m = 0;
        const Doc * bd = nullptr;
        size_t bo = 0;
        for (int i = 0; i < kWays; ++i) {
            const uint64_t p = w[i];
            if (p == kEmpty || p < base_) continue;   // empty or evicted
            const Doc * d = find(p);
            if (!d) continue;
            const size_t o = (size_t) (p - d->start);
            const int * dt = d->t.data();
            if (dt[o] != t) continue;
            int m = 1;
            while (m < kMaxM && (size_t) m <= o && n - m >= 0 && dt[o - m] == sq(n - m)) ++m;
            if (m < g_ + 1) continue;   // a hash collision
            if (o + 1 >= d->t.size()) continue;
            if (agree_on && dt[o + 1] != agree) continue;
            const int L = std::min({ cap, m - g_ + 1, (int) (d->t.size() - 1 - o) });
            if (L > floor_len && (L > best || (L == best && m > best_m))) { best = L; best_m = m; bd = d; bo = o; }
        }
        if (best < 2 || !bd) return 0;
        for (int i = 0; i < best; ++i) out[i] = bd->t[bo + 1 + (size_t) i];
        if (m_out) *m_out = best_m;
        return best;
    }

    size_t docs() const { return docs_.size(); }
    size_t tokens() const { return tokens_; }
    long added() const { return added_; }
    long evicted() const { return evicted_; }
    double mib() const {
        return (double) (tokens_ * sizeof(int) + idx_.size() * sizeof(uint64_t)) / 1048576.0;
    }
    uint64_t base() const { return base_; }

private:
    struct Doc { uint64_t start = 0; std::vector<int> t; };
    static constexpr uint64_t kEmpty = ~(uint64_t) 0;

    uint64_t hash(const int * k) const {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int j = 0; j <= g_; ++j) {
            h ^= (uint64_t) (uint32_t) k[j];
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= h >> 31;
        }
        return h;
    }
    const Doc * find(uint64_t p) const {
        if (docs_.empty() || p < docs_.front().start) return nullptr;
        size_t lo = 0, hi = docs_.size();   // the last doc with start <= p
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            if (docs_[mid].start <= p) lo = mid; else hi = mid;
        }
        const Doc & d = docs_[lo];
        return p < d.start + d.t.size() ? &d : nullptr;
    }

    size_t budget_ = 0;
    int g_ = 3;
    std::deque<Doc> docs_;
    std::vector<uint64_t> idx_;
    size_t mask_ = 0;
    uint64_t next_ = 0, base_ = 0;
    size_t tokens_ = 0;
    long added_ = 0, evicted_ = 0;
};

}  // namespace strata::v41
