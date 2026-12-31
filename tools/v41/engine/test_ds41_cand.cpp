// STRATA_INDEXER_CAND on the CPU, no model: ranking the candidate blocks alone takes the very rows that scoring every row and
// hiding the rest takes - with many equal scores, and whatever the rows visible to the query.
#include "ds41_cand.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

/// the engine's top-k: the k largest, the lower row of two equal ones, in ascending row order
static std::vector<int> topk(const std::vector<float> & s, int k) {
    std::vector<int> i(s.size());
    for (size_t j = 0; j < i.size(); ++j) i[j] = (int) j;
    std::partial_sort(i.begin(), i.begin() + k, i.end(), [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
    i.resize((size_t) k);
    std::sort(i.begin(), i.end());
    return i;
}

int main() {
    using ds41_cand::applies;
    CHECK(!applies(16384, 2048, 8, 1024, 8));    // all rows are candidates
    CHECK(applies(32768, 2048, 8, 1024, 8) && applies(1 << 20, 2048, 8, 1024, 4096));
    CHECK(!applies(32768, 2048, 8, 1024, 16384));// the first query may see too few rows
    CHECK(!applies(32764, 2048, 8, 1024, 8));    // not whole blocks
    CHECK(!applies(4096, 64, 8, 1024, 8));       // fewer candidates than rows to take
    CHECK(!applies(32768, 0, 8, 1024, 8));

    // STRATA_PASS_CAP_MIN: the launcher's 4096 is fine; whatever floor is, no cap it raised is ever used
    using ds41_cand::floor_ok;
    CHECK(floor_ok(0, 2048, 8) && floor_ok(4096, 2048, 8) && floor_ok(16384, 2048, 8));
    CHECK(!floor_ok(16385, 2048, 8) && !floor_ok(1 << 20, 2048, 8) && !floor_ok(INT64_MAX, 2048, 8));
    CHECK(!floor_ok(10000, 1250, 8) && floor_ok(8192, 1250, 8));   // (a cap is a power of two: 10,000 raises to 16,384)
    const auto cap_of = [](int64_t seen, int64_t floor) { int64_t p = 1; while (p < seen || p < floor) p <<= 1; return p; };
    for (int64_t floor : {1, 8, 4096, 8191, 8192, 8193, 10000, 16384})
        for (int64_t cb : {512, 1250, 2048})
            for (int64_t seen = 1; seen < 70000 && floor_ok(floor, cb, 8); seen += 1 + seen / 97)
                CHECK(!applies(cap_of(seen, floor), cb, 8, 1024, 512) || cap_of(seen, floor) == cap_of(seen, 8));

    std::mt19937 rng(7);
    const float inf = INFINITY;
    const int cap = 1024, size = 8, blocks = 32, top = 40, back = 16;
    CHECK(applies(cap, blocks, size, top, back));
    long n = 0;
    for (int it = 0; it < 4000; ++it) {
        const int nvis = cap / 2 + 1 - back + (int) (rng() % (cap / 2 + back));
        const int levels = 1 + (int) (rng() % (it % 3 ? 6 : 5000));   // few levels: ties everywhere, also across the cut
        auto scores = [&] { std::vector<float> s((size_t) cap); for (int i = 0; i < cap; ++i) s[(size_t) i] = i < nvis ? (float) (rng() % levels) : -inf; return s; };
        // the source layer: each block's best score, the newest visible block pinned
        const std::vector<float> a = scores();
        std::vector<float> bm((size_t) (cap / size), -inf);
        for (int i = 0; i < cap; ++i) bm[(size_t) (i / size)] = std::max(bm[(size_t) (i / size)], a[(size_t) i]);
        bm[(size_t) ((nvis - 1) / size)] += 1e30f;
        const std::vector<int> cand = topk(bm, blocks);
        // a later layer, both ways
        const std::vector<float> s = scores();
        std::vector<float> hid((size_t) cap, -inf), few((size_t) (blocks * size));
        for (int b = 0; b < blocks; ++b)
            for (int j = 0; j < size; ++j) few[(size_t) (b * size + j)] = hid[(size_t) (cand[(size_t) b] * size + j)] = s[(size_t) (cand[(size_t) b] * size + j)];
        const std::vector<int> want = topk(hid, top);
        std::vector<int> got = topk(few, top);
        for (int & g : got) g = cand[(size_t) (g / size)] * size + g % size;
        CHECK(got == want);
        for (int g : got) CHECK(g < nvis);
        ++n;
    }
    std::printf(bad ? "%d FAILED of %ld\n" : "all passed (%d failed, %ld selections)\n", bad, n);
    return bad != 0;
}
