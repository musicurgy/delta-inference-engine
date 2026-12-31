// tools/v41/engine/ds41_dspark_keep.hpp - STRATA_DSPARK_KEEP: which bytes of the drafter's file its load reads, and so
// which pages STRATA_DSPARK_BG has to bring into RAM before it.  One place for both: the read-ahead used to page in
// every expert of the file, also the ones the load then leaves out (4.19 GB read for 2.87 GB of weights).
// No ggml, no CUDA: test_ds41_dspark_keep runs it on the CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ds41_dspark_keep {

using Keep = std::vector<std::vector<int32_t>>;   ///< per block, the kept experts in ascending order; empty = all of them

inline int block_of(const std::string & n) { return n.rfind("mtp.", 0) == 0 ? std::atoi(n.c_str() + 4) : -1; }

/// What a tensor is cut along: 0 = never cut, 1 = the experts (dimension 2), 2 = the gate's rows (1), 3 = its bias (0)
inline int part_of(const std::string & n) {
    if (block_of(n) < 0) return 0;
    if (n.find(".ffn.experts.") != std::string::npos) return 1;
    auto ends = [&](const char * x) { const size_t l = std::strlen(x); return n.size() > l && n.compare(n.size() - l, l, x) == 0; };
    return ends(".ffn.gate.weight") ? 2 : ends(".ffn.gate.bias") ? 3 : 0;
}

/// STRATA_DSPARK_KEEP=<counts file>:<K>[,<K1>,<K2>]: per block, the K most-used experts.  Unset = all (`keep` empty, true).
inline bool read(const char * spec, int n_used, Keep & keep, std::string & e) {
    keep.clear();
    if (!spec) return true;
    std::string a(spec);
    const size_t c = a.rfind(':');
    if (c == std::string::npos) { e = "STRATA_DSPARK_KEEP=<counts file>:<K>"; return false; }
    std::vector<int> Ks;   // one K for every block, or a comma list per block (block 0's picks spread more widely)
    for (const char * q = a.c_str() + c + 1; *q;) { Ks.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
    FILE * f = std::fopen(a.substr(0, c).c_str(), "r");
    if (!f) { e = "STRATA_DSPARK_KEEP: cannot open " + a.substr(0, c); return false; }
    std::vector<char> line(65536);
    while (std::fgets(line.data(), (int) line.size(), f)) {
        std::vector<std::pair<long long, int32_t>> v;
        char * q = line.data();
        for (int32_t i = 0;; ++i) { char * end; const long long x = std::strtoll(q, &end, 10); if (end == q) break; v.push_back({ x, i }); q = end; }
        if (v.empty()) continue;
        const int K = Ks.empty() ? 0 : Ks[std::min(keep.size(), Ks.size() - 1)];
        if (K < n_used || K > (int) v.size()) { std::fclose(f); e = "STRATA_DSPARK_KEEP: K out of range"; return false; }
        std::stable_sort(v.begin(), v.end(), [](auto & x, auto & y) { return x.first > y.first; });
        std::vector<int32_t> k;
        for (int i = 0; i < K; ++i) k.push_back(v[(size_t) i].second);
        std::sort(k.begin(), k.end());
        keep.push_back(k);
    }
    std::fclose(f);
    if (keep.size() != 3) { e = "STRATA_DSPARK_KEEP: expected 3 lines of counts"; return false; }
    return true;
}

struct Span { uintptr_t a = 0, b = 0; };   ///< bytes [a, b)

/// The bytes at `base` a load reads: all `bytes`, or with `k` only those entries of `unit` bytes each.  A list that does
/// not fit the tensor: all of it (the load reports the error).
inline void add(std::vector<Span> & out, uintptr_t base, uint64_t bytes, const std::vector<int32_t> * k, uint64_t unit) {
    if (!base || bytes == 0) return;
    if (k)
        for (int32_t i : *k)
            if (unit == 0 || i < 0 || ((uint64_t) i + 1) * unit > bytes) { k = nullptr; break; }
    if (!k) { out.push_back({ base, base + (uintptr_t) bytes }); return; }
    for (int32_t i : *k) out.push_back({ base + (uintptr_t) ((uint64_t) i * unit), base + (uintptr_t) (((uint64_t) i + 1) * unit) });
}

/// Whole pages, in address order, merged where they touch, then cut into groups of at most `chunk` bytes (a multiple of
/// the page) that are each asked for with one call
inline std::vector<std::vector<Span>> groups(std::vector<Span> s, uintptr_t page, uint64_t chunk) {
    for (Span & x : s) { x.a = x.a / page * page; x.b = (x.b + page - 1) / page * page; }
    std::sort(s.begin(), s.end(), [](const Span & x, const Span & y) { return x.a < y.a; });
    std::vector<Span> m;
    for (const Span & x : s) {
        if (!m.empty() && x.a <= m.back().b) m.back().b = std::max(m.back().b, x.b);
        else m.push_back(x);
    }
    chunk = std::max<uint64_t>(chunk / page * page, page);
    std::vector<std::vector<Span>> g;
    uint64_t left = 0;
    for (Span x : m)
        while (x.a < x.b) {
            if (left == 0) { g.emplace_back(); left = chunk; }
            const uintptr_t n = (uintptr_t) std::min<uint64_t>(left, x.b - x.a);
            g.back().push_back({ x.a, x.a + n });
            x.a += n;
            left -= n;
        }
    return g;
}

}  // namespace ds41_dspark_keep
