#pragma once
// ds41_dspark_tap.hpp - STRATA_DSPARK_TAP=<file> (data collection, off; nothing else reads it): what the drafter was given and what it
// answered, call by call, and what the model said about its drafts.  For replaying the live drafter offline (test_ds41_dspark --tap) and
// for judging other draft lengths, draft temperatures and second guesses without a new run.  About 0.2 MB a pass; it stops at
// STRATA_DSPARK_TAP_MIB (4096).
//
// Records: int32 {MAGIC, type, bytes that follow}, then
//   RESET   nothing: the window was forgotten
//   STEP    int32 k, bonus (-1: rows only), mode, dim; float 1/T, u[5]; int32 pos[k]; float rows[k][dim]; with a bonus: int32 ids[5]; float conf[5]
//   WINDOW  nothing: a saved window came back, its rows are not in this file
//   PASS    int32 request, P, t, k, accepted, next token, lookup (0 / 1), rows (k + 1), KTOP, slots (0: greedy); float T; int32 drafts[k];
//           per row: float log-sum-exp of the logits, int32 ids[KTOP], float logits[KTOP]; per slot: int32 ids[KTOP], float q[KTOP]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41_tap {

constexpr int32_t MAGIC = 0x31504154;   // "TAP1"
constexpr int KTOP = 64;
enum Type : int32_t { RESET = 0, STEP = 1, WINDOW = 2, PASS = 3 };

struct Rec {
    std::vector<uint8_t> b;
    template <class T> void put(const T * p, size_t n) {
        const size_t o = b.size();
        b.resize(o + n * sizeof(T));
        if (n) std::memcpy(b.data() + o, p, n * sizeof(T));
    }
    void i(int32_t v) { put(&v, 1); }
    void f(float v) { put(&v, 1); }
    /// the KTOP largest of v[0..n), largest first (ids, then values; -1 / 0 where there are fewer)
    void top(const float * v, int64_t n) {
        std::vector<int32_t> id;
        id.reserve(4 * KTOP);
        float cut = -INFINITY;
        auto more = [&](int32_t x, int32_t y) { return v[x] != v[y] ? v[x] > v[y] : x < y; };
        auto trim = [&](size_t k) {
            if (id.size() <= k) return;
            std::nth_element(id.begin(), id.begin() + (std::ptrdiff_t) (k - 1), id.end(), more);
            id.resize(k);
        };
        for (int64_t x = 0; x < n; ++x) {
            if (!(v[x] > cut)) continue;
            id.push_back((int32_t) x);
            if (id.size() == 4 * (size_t) KTOP) { trim(KTOP); cut = v[id.back()]; }
        }
        trim(KTOP);
        std::sort(id.begin(), id.end(), more);
        std::vector<float> val(KTOP, 0.0f);
        for (size_t j = 0; j < id.size(); ++j) val[j] = v[id[j]];
        id.resize(KTOP, -1);
        put(id.data(), KTOP);
        put(val.data(), KTOP);
    }
};

inline std::FILE * file() {
    static std::FILE * f = [] {
        const char * e = std::getenv("STRATA_DSPARK_TAP");
        std::FILE * x = e && *e ? std::fopen(e, "wb") : nullptr;
        if (e && *e) std::fprintf(stderr, "STRATA_DSPARK_TAP: %s\n", x ? "recording the drafter's inputs and drafts" : "cannot write the file - off");
        return x;
    }();
    return f;
}
inline bool & full() { static bool x = false; return x; }
inline bool on() { return file() != nullptr && !full(); }

inline void write(Type t, const Rec & r) {
    if (!on()) return;
    static const double cap = [] { const char * e = std::getenv("STRATA_DSPARK_TAP_MIB"); return (e && std::atof(e) > 0 ? std::atof(e) : 4096.0) * 1048576.0; }();
    static double done = 0;
    const int32_t h[3] = { MAGIC, (int32_t) t, (int32_t) r.b.size() };
    done += (double) (sizeof h + r.b.size());
    if (done > cap) { full() = true; std::fflush(file()); std::fprintf(stderr, "STRATA_DSPARK_TAP: the file is full, recording ends\n"); return; }
    std::fwrite(h, 4, 3, file());
    if (!r.b.empty()) std::fwrite(r.b.data(), 1, r.b.size(), file());
    if (t != STEP) std::fflush(file());
}

}  // namespace ds41_tap
