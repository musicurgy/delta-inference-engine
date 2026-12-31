// STRATA_LAYER_SCAN: what a whole layer is worth.  --score-cases scores its texts once per arm; in an arm the chosen layers go
// without their routed experts (e), their attention (a) or both (b) (ds41_generate.cpp's scorer; Ds41Dense::set_layer_gate;
// test_ds41_layerscan.cpp).  A MEASUREMENT: everything is still computed, only the answers are multiplied by 0, so it saves no
// time and says nothing about speed.  Plain values: no device, no I/O.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace ds41_layerscan {

struct Part {
    char kind = 'e';   // e = the routed experts (the shared one stays), a = the attention, b = both
    int  layer = 0;
    bool experts() const { return kind != 'a'; }
    bool attention() const { return kind != 'e'; }
};

/// One reading of all texts.  No parts: the whole model, the reference.
struct Arm {
    std::string name;
    std::vector<Part> parts;
};

/// "none,e,a12,e3+a5": none = the whole model, a letter alone = one arm for every layer, letter + number = that layer,
/// + = several at once.  Empty and err set when a word is wrong: a typo must not cost a run.
inline std::vector<Arm> parse(const std::string & s, int layers, std::string & err) {
    std::vector<Arm> out;
    auto bad = [&](const std::string & w) { err = "'" + w + "' is not none, e, a, b, or e / a / b with a layer below " + std::to_string(layers); return std::vector<Arm>(); };
    auto kind = [](char c) { return c == 'e' || c == 'a' || c == 'b'; };
    size_t i = 0;
    while (i <= s.size()) {
        const size_t j = std::min(s.find(',', i), s.size());
        const std::string w = s.substr(i, j - i);
        i = j + 1;
        if (w == "none") { out.push_back({ w, {} }); continue; }
        if (w.size() == 1 && kind(w[0])) {
            for (int l = 0; l < layers; ++l) out.push_back({ w + std::to_string(l), { { w[0], l } } });
            continue;
        }
        Arm a;
        a.name = w;
        size_t p = 0;
        while (p <= w.size()) {
            const size_t q = std::min(w.find('+', p), w.size());
            const std::string x = w.substr(p, q - p);
            p = q + 1;
            if (x.size() < 2 || x.size() > 4 || !kind(x[0]) || x.find_first_not_of("0123456789", 1) != std::string::npos) return bad(w);
            const int l = std::atoi(x.c_str() + 1);
            if (l >= layers) return bad(w);
            a.parts.push_back({ x[0], l });
        }
        out.push_back(a);
    }
    return out;
}

/// The arm after arm `at`, or -1: the end.  With a time limit (limit_s > 0) an arm begins only when it, and a last arm that is
/// "none" (the check that the reference repeats), are still expected to fit; otherwise that last arm comes at once.
inline int next(const std::vector<Arm> & arms, int at, double used_s, double longest_s, double limit_s) {
    const int last = (int) arms.size() - 1;
    if (at >= last) return -1;
    if (limit_s <= 0 || at + 1 == last) return limit_s > 0 && used_s + longest_s > limit_s && !arms[(size_t) last].parts.empty() ? -1 : at + 1;
    const bool keep = arms[(size_t) last].parts.empty();
    if (used_s + (keep ? 2 : 1) * longest_s <= limit_s) return at + 1;
    return keep ? last : -1;
}

}  // namespace ds41_layerscan
