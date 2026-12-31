// STRATA_D3_SPEC_LEARN (ds41_guess_learn.hpp) on the CPU, no model: the record of each expert's guesses, the choice of the reads,
// and - with made-up experts whose guesses come true far less often than stated - more right reads for as many reads.
#include "ds41_guess_learn.hpp"

#include <cmath>
#include <cstdio>
#include <random>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { if (bad++ < 10) std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
    using G = std::vector<std::pair<int, float>>;
    {
        ds41_guess::Learn t;
        CHECK(!t.ready());
        t.init(3, 10);
        CHECK(t.ready());
        CHECK(std::fabs(t.chance(1, 4, 0.9f) - 0.27f) < 1e-6f);           // no record yet: 0.3 p
        const int32_t none[1] = { 4 };
        t.ran(1, none, 1);                                                // a layer without a guess: nothing to settle
        CHECK(std::fabs(t.chance(1, 4, 0.9f) - 0.27f) < 1e-6f);
        for (int i = 0; i < 10; ++i) {                                    // 4 is always needed, 5 never; repeated and dropped ids
            t.guess(1, G{ { 4, 0.9f }, { 5, 0.9f }, { 11, 0.9f } });
            const int32_t ids[5] = { 4, 7, 4, -1, 7 };
            t.ran(1, ids, 5);
            t.ran(1, ids, 5);                                             // settled once only
        }
        CHECK(t.chance(1, 4, 0.9f) > 0.8f && t.chance(1, 4, 0.9f) <= 1.0f);
        CHECK(t.chance(1, 5, 0.9f) < 0.06f);
        CHECK(std::fabs(t.chance(2, 4, 0.9f) - 0.27f) < 1e-6f);           // each layer its own record
        std::vector<int32_t> out;
        const auto all = [](int32_t) { return true; };
        const G g{ { 5, 0.95f }, { 6, 0.8f }, { 4, 0.5f }, { 7, 0.7f } };
        t.pick(1, g, 0.15f, 8, all, out);
        CHECK((out == std::vector<int32_t>{ 4, 6, 7 }));                  // best first; 5 has a bad record
        t.pick(1, g, 0.15f, 2, all, out);
        CHECK((out == std::vector<int32_t>{ 4, 6 }));
        t.pick(1, g, 0.15f, 8, [](int32_t e) { return e != 4; }, out);    // 4 is in RAM
        CHECK((out == std::vector<int32_t>{ 6, 7 }));
        t.pick(1, g, 0.15f, 0, all, out);
        CHECK(out.empty());
        for (int i = 0; i < 80; ++i) { t.guess(1, G{ { 5, 0.9f } }); const int32_t ids[1] = { 5 }; t.ran(1, ids, 1); }
        CHECK(t.chance(1, 5, 0.9f) > 0.8f);                               // an old record fades
    }
    // 400 experts, a guess states p; it comes true with p times the expert's own share (a few near 1, most near 0)
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<float> own(400);
    for (float& x : own) x = std::pow(U(rng), 6.0f);
    ds41_guess::Learn t;
    t.init(1, 400);
    int64_t reads = 0, right = 0, top = 0, top_right = 0;
    for (int pass = 0; pass < 4000; ++pass) {
        G g;
        for (int i = 0; i < 25; ++i) {
            const int e = (int) (rng() % 400);
            bool dup = false;
            for (auto& x : g) dup = dup || x.first == e;
            if (!dup) g.push_back({ e, 0.2f + 0.79f * U(rng) });
        }
        std::vector<int32_t> need, out;
        for (auto& x : g) if (U(rng) < x.second * own[(size_t) x.first]) need.push_back(x.first);
        auto hit = [&](int32_t e) { return std::find(need.begin(), need.end(), e) != need.end(); };
        t.pick(0, g, 0.15f, 8, [](int32_t) { return true; }, out);
        if (pass >= 1000) {
            for (int32_t e : out) { ++reads; right += hit(e); }
            std::stable_sort(g.begin(), g.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t i = 0; i < out.size(); ++i) { ++top; top_right += hit(g[i].first); }   // as many, by the stated chance
        }
        t.guess(0, g);
        t.ran(0, need.data(), (int) need.size());
    }
    std::printf("reads %lld: %lld right by the record, %lld by the stated chance\n", (long long) reads, (long long) right, (long long) top_right);
    CHECK(reads == top && reads > 1000);
    CHECK(right > 2 * top_right);
    std::printf(bad ? "%d checks FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
