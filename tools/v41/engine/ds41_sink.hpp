// ds41_sink.hpp - STRATA_SINK_REPAIR: what to do with a sampled token that turned into an attention sink.  Header only,
// CPU only (test_ds41_sink.cpp).
//
// The 1214 checkpoint has experts it uses only to make the beginning-of-text position an attention sink ("BOS-sink"
// experts).  Its router sometimes picks them for a word in the middle of a reply (" can" in "Hi! How can").  Column 2455
// of that word's residual then jumps from under 500 to 10,000 - 100,000, and the row after it no longer reads the
// context: it is the flat distribution of a document's first token ("\n", "<", "#", a random word), so one junk token is
// drawn from it.  Only that one row is lost: the words after the junk are normal again.
//
// STRATA_SINK_REJECT swaps the WORD for another one, which is the wrong end to repair: the word was right, and what is
// left after it is often outside the sampler's own set ("let мне know", "feel Free").  The repair keeps the word and
// runs its row once more with those experts taken out of the selection, then draws the next token from the new row.
//
// The value alone does not tell a lost row from a good one (measured on 1214, 12-24: 11,060 - 44,895 before junk, but up
// to 28,050 on "\n", digits and dashes that were followed by the right text), so a row counts as lost when the value is
// over the limit AND its best token has less than STRATA_SINK_REPAIR_FLAT of the probability.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace ds41_sink {

using Experts = std::vector<std::pair<int, int>>;   // (layer, expert), sorted by layer

// 1214's BOS-sink experts: 22 pairs in 19 layers, as published (omlx a95da1d; Unsloth's llama.cpp PR 782; the finding is
// in the checkpoint's Hugging Face discussions 26 and 27).  Of this checkpoint only: other weights, other experts.
inline Experts bos_sinks_1214() {
    return { { 15, 355 }, { 16, 3 }, { 18, 147 }, { 20, 180 }, { 21, 320 }, { 22, 121 }, { 23, 268 }, { 24, 339 },
             { 25, 244 }, { 26, 170 }, { 27, 223 }, { 28, 7 }, { 29, 18 }, { 29, 243 }, { 30, 50 }, { 31, 370 },
             { 33, 332 }, { 34, 344 }, { 35, 282 }, { 35, 316 }, { 35, 364 }, { 37, 290 } };
}

// "15:355;29:18/243" (Unsloth's LLAMA_DSV41_BOS_SINK_TABLE syntax).  false = not such a list, or a layer / expert outside
// the model: nothing is taken then
inline bool parse(const std::string & s, int n_layers, int n_experts, Experts & out) {
    out.clear();
    size_t i = 0;
    auto num = [&](int & v) {
        const size_t b = i;
        long x = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9' && i - b < 6) x = x * 10 + (s[i++] - '0');
        v = (int) x;
        return i > b;
    };
    while (i < s.size()) {
        int l = 0, e = 0;
        if (!num(l) || l >= n_layers || i >= s.size() || s[i++] != ':') { out.clear(); return false; }
        for (;;) {
            if (!num(e) || e >= n_experts) { out.clear(); return false; }
            out.emplace_back(l, e);
            if (i < s.size() && s[i] == '/') { ++i; continue; }
            break;
        }
        if (i < s.size() && s[i++] != ';') { out.clear(); return false; }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return !out.empty();
}

// the probability of the best token of a logits row at temperature 1 (whatever the request's temperature is)
inline double top_prob(const float * row, int nv, int * best = nullptr) {
    int b = -1;
    for (int i = 0; i < nv; ++i)
        if (std::isfinite(row[i]) && (b < 0 || row[i] > row[b])) b = i;
    if (best) *best = b;
    if (b < 0) return 0.0;
    double z = 0.0;
    for (int i = 0; i < nv; ++i)
        if (std::isfinite(row[i])) z += std::exp((double) row[i] - (double) row[b]);
    return 1.0 / z;
}

struct Repair {
    double limit = 0.0;   // STRATA_SINK_REPAIR: the smallest value looked at (0 = off)
    double flat = 0.25;   // STRATA_SINK_REPAIR_FLAT: a best token under this probability = the row is lost

    template <class Get> static Repair read(Get && get) {
        Repair r;
        if (const char * e = get("STRATA_SINK_REPAIR")) { const double v = std::atof(e); if (v > 0 && std::isfinite(v)) r.limit = v; }
        if (const char * e = get("STRATA_SINK_REPAIR_FLAT")) { const double v = std::atof(e); if (v > 0 && v <= 1) r.flat = v; }
        return r;
    }
    bool on() const { return limit > 0; }
    // can any request of this run repair a row?  (a request may still not: a one-token prompt, bias_top)
    bool usable(const Experts & x, bool guard) const { return on() && !x.empty() && !guard; }
    // is the row that follows a token with this value lost?  hard = STRATA_SINK_REJECT's limit (0 = off): over it the row
    // is run again whatever it looks like - today's rule would have replaced the token.  The row is read only over `limit`
    bool lost(double value, double hard, const float * row, int nv, double * top = nullptr) const {
        if (!on() || !(value > limit)) return false;
        const double p = top_prob(row, nv);
        if (top) *top = p;
        return p < flat || (hard > 0 && value > hard);
    }
};

// a layer's selection bias with that layer's listed experts out of reach (-1e4: far below any score, as the soft prune)
inline std::vector<float> without(const std::vector<float> & bias, const Experts & x, int layer, int n_experts) {
    std::vector<float> b = bias;
    b.resize((size_t) n_experts, 0.0f);
    for (const auto & p : x)
        if (p.first == layer) b[(size_t) p.second] = -1e4f;
    return b;
}

// STRATA_SINK_GUARD_PROMPT=1 (with STRATA_SINK_GUARD=1): the listed experts are out for prompt tokens too, every one but
// position 0 - the beginning-of-text token they exist for
template <class Get> bool prompt_set(Get && get) {
    const char * g = get("STRATA_SINK_GUARD"), * p = get("STRATA_SINK_GUARD_PROMPT");
    return g && std::atoi(g) > 0 && p && std::atoi(p) > 0;
}
inline bool prompt_on() {
    static const bool on = prompt_set([](const char * k) { return (const char *) std::getenv(k); });
    return on;
}

// STRATA_SINK_GUARD_THINK=0 (with STRATA_SINK_GUARD=1): the reply's guard waits for the end of its thinking.  Unset, empty
// or above 0: from the reply's first token
template <class Get> bool think_set(Get && get) {
    const char * e = get("STRATA_SINK_GUARD_THINK");
    return !e || !*e || std::atoi(e) > 0;
}

}   // namespace ds41_sink
