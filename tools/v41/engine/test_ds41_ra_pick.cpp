// The prompt read-ahead's choice (ds41_ra_pick.hpp) on the CPU, no model:
//   min_picks 1 = the choice the tier made before the function existed (its loop is repeated here), byte for byte;
//   min_picks 2 = that choice without the experts a single row guessed;
//   the slab size steps down to the floor and then gives up.
#include "ds41_ra_pick.hpp"

#include <cstdio>
#include <random>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main() {
    std::mt19937 rng(7);
    for (int it = 0; it < 2000; ++it) {
        const int nx = 384, picks = it % 5 == 0 ? 6000 : 768;
        std::vector<int32_t> cnt(nx, 0);
        for (int j = 0; j < picks; ++j) ++cnt[(size_t) (std::min(rng() % nx, rng() % nx))];
        std::vector<char> drive(nx);
        std::vector<int64_t> len(nx);
        for (int e = 0; e < nx; ++e) { drive[e] = rng() % 3 == 0; len[e] = 7 + (int64_t) (rng() % 5); }
        const int64_t cap = 10 + (int64_t) (rng() % 900);
        auto cand = [&](int32_t e) { return drive[(size_t) e] != 0; };
        auto bytes = [&](int32_t e) { return len[(size_t) e]; };

        std::vector<int32_t> old, oe;   // the loop as it was in ra_hint
        std::vector<int64_t> oo;
        for (int e = 0; e < nx; ++e) if (cnt[e] && drive[e]) old.push_back(e);
        std::stable_sort(old.begin(), old.end(), [&](int32_t x, int32_t y) { return cnt[(size_t) x] > cnt[(size_t) y]; });
        int64_t at = 0;
        for (int32_t e : old) {
            if (at + len[(size_t) e] > cap) continue;
            oe.push_back(e); oo.push_back(at); at += len[(size_t) e];
        }
        const ds41_ra::Plan a = ds41_ra::pick(cnt, 1, cap, cand, bytes);
        CHECK(a.e == oe && a.off == oo && a.low == 0);

        const ds41_ra::Plan b = ds41_ra::pick(cnt, 2, cap, cand, bytes);
        int64_t end = 0, low = 0;
        for (size_t i = 0; i < b.e.size(); ++i) {
            CHECK(cnt[(size_t) b.e[i]] >= 2 && drive[(size_t) b.e[i]]);
            CHECK(i == 0 || cnt[(size_t) b.e[i]] <= cnt[(size_t) b.e[i - 1]]);
            CHECK(b.off[i] == end && b.len[i] == (uint32_t) len[(size_t) b.e[i]]);
            end += b.len[i];
        }
        CHECK(end <= cap);
        for (int e = 0; e < nx; ++e) low += drive[e] && cnt[e] == 1;
        CHECK(b.low == low);
    }
    const int64_t M = 1048576;
    CHECK(ds41_ra::next_cap(768 * M, 10 * M, 8) == 384 * M);
    CHECK(ds41_ra::next_cap(192 * M, 10 * M, 8) == 96 * M);
    CHECK(ds41_ra::next_cap(96 * M, 10 * M, 8) == 0);
    CHECK(ds41_ra::next_cap(0, 10 * M, 8) == 0 && ds41_ra::next_cap(768 * M, 0, 8) == 0);
    std::printf(bad ? "%d checks FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
