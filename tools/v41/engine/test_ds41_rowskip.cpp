// STRATA_EXPERTS_SKIP_ROWS's choices (ds41_rowskip.hpp) on the CPU, no model.
#include "ds41_freq.hpp"
#include "ds41_rowskip.hpp"

#include <cstdio>
#include <random>

using namespace ds41_rowskip;
static int bad = 0;
static std::mt19937 rng(7);
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static const char * no6() { static const char z[6] = {}; return z; }

int main() {
    CHECK(parse(nullptr) == 0.0f && parse("") == 0.0f && parse("0") == 0.0f && parse("x") == 0.0f && parse("0.1x") == 0.0f);
    CHECK(parse("-1") == 0.0f && parse("1") == 0.0f && parse("nan") == 0.0f && parse("0.08") == 0.08f);

    // two rows of 3; expert 7 is missing in both, 8 only in the second, 9 only in the first
    const int ids[6] = { 1, 7, 9,  2, 7, 8 };
    const float w[6] = { 0.5f, 0.3f, 0.2f,  0.7f, 0.15f, 0.15f };
    const char miss[6] = { 0, 1, 1,  0, 1, 1 }, none[6] = {};
    char d[6];
    const float s[2] = { 1.0f, 0.5f };
    choose(ids, w, 2, 3, miss, none, s, 0.08f, 1, d);
    CHECK(!d[1] && !d[2]);          // the sure row loses nothing by this limit
    CHECK(!d[4]);                   // the first row computes 7 anyway
    CHECK(d[5]);                    // 0.15 x 0.5 < 0.08
    choose(ids, w, 2, 3, miss, none, s, 0.07f, 1, d);
    CHECK(!d[5]);
    const float sure[2] = { 1.0f, 1.0f };
    choose(ids, w, 2, 3, miss, none, sure, 0.9f, 1, d);
    for (char x : d) CHECK(!x);     // rows that are kept for sure: only SKIP_W's own choice
    const char light[6] = { 0, 0, 1,  0, 1, 0 };
    choose(ids, w, 2, 3, miss, light, sure, 0.08f, 1, d);
    for (int i = 0; i < 6; ++i) CHECK(d[i] == light[i]);
    choose(ids, w, 2, 3, miss, light, s, 0.01f, 1, d);
    CHECK(d[2] && !d[4] && !d[5]);  // light, but 7 is there: it stays

    // the heaviest entry stays, and the limit takes at most half a row
    const int one[4] = { 1, 2, 3, 4 };
    const float q[4] = { 0.25f, 0.25f, 0.25f, 0.25f }, low[1] = { 0.1f };
    const char all[4] = { 1, 1, 1, 1 }, no[4] = {};
    char e[4];
    choose(one, q, 1, 4, all, no, low, 0.9f, 1, e);
    CHECK(!e[0] && e[0] + e[1] + e[2] + e[3] == 2);

    // ... together with the light ones and with what another rule left out already
    {
        const int r[6] = { 1, 2, 3, 4, 5, 6 };
        const float v[6] = { 0.30f, 0.14f, 0.14f, 0.14f, 0.14f, 0.14f }, sr[1] = { 1.0f }, dr[1] = { 0.5f };
        const char ms[6] = { 1, 1, 1, 1, 1, 1 }, lt[6] = { 0, 1, 1, 1, 1, 1 }, l2[6] = { 0, 0, 0, 0, 1, 1 }, g[6] = { 0, 0, 0, 0, 0, 1 }, m5[6] = { 1, 1, 1, 1, 1, 0 };
        char x[6];
        auto sum = [&] { return x[0] + x[1] + x[2] + x[3] + x[4] + x[5]; };
        std::copy_n(lt, 6, x); at_most_half(r, v, 6, nullptr, x); CHECK(sum() == 3 && !x[0]);              // 0.42 of the row, not 0.70
        std::copy_n(lt, 6, x); x[5] = 0; at_most_half(r, v, 6, g, x); CHECK(sum() == 2 && !x[0] && !x[5]);
        choose(r, v, 1, 6, ms, lt, sr, 0.1f, 1, x); CHECK(sum() == 3 && !x[0]);                            // a sure row too
        choose(r, v, 1, 6, ms, l2, dr, 0.1f, 1, x); CHECK(sum() == 3 && x[4] && x[5]);                     // two light ones leave room for one more
        choose(r, v, 1, 6, m5, no6(), dr, 0.1f, 1, x, g); CHECK(sum() == 2 && !x[0] && !x[5]);
        const float ten[6] = { 0.50001f, 0.099998f, 0.099998f, 0.099998f, 0.099998f, 0.099998f };
        std::copy_n(lt, 6, x); at_most_half(r, ten, 6, nullptr, x); CHECK(sum() == 5);                     // a limit of 0.10 never gets there
        for (int it = 0; it < 20000; ++it) {
            float w6[6]; char want[6], a6[6]; double ws = 0.0, gone = 0.0, w0 = 0.0;
            for (float & q6 : w6) { q6 = 0.01f + (float) (rng() % 1000) / 1000.0f; ws += q6; }
            const double lim = it % 2 ? 0.1f : 0.05 + (double) (rng() % 25) / 100.0;
            for (int i = 0; i < 6; ++i) { want[i] = a6[i] = w6[i] < lim * ws; w0 += want[i] ? w6[i] : 0.0; }
            at_most_half(r, w6, 6, nullptr, a6);
            for (int i = 0; i < 6; ++i) { CHECK(!a6[i] || want[i]); gone += a6[i] ? w6[i] : 0.0; }
            CHECK(gone <= kHalf * ws + 1e-9);
            if (it % 2 || w0 <= 0.5 * ws) CHECK(std::equal(want, want + 6, a6));                          // 0.10: as without the rule
            for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) CHECK(!(want[i] && want[j] && a6[i] && !a6[j] && w6[j] < w6[i]));   // the lightest go first
        }
    }

    // a row's choice never depends on the rows after it
    for (int it = 0; it < 2000; ++it) {
        const int m = 2 + (int) (rng() % 5), K = 6;
        std::vector<int> a((size_t) (m * K));
        std::vector<float> v((size_t) (m * K)), sv((size_t) m, 1.0f);
        std::vector<char> mi((size_t) (m * K)), li((size_t) (m * K)), x((size_t) (m * K)), y((size_t) (m * K));
        for (int i = 0; i < m * K; ++i) { a[(size_t) i] = (int) (rng() % 12); v[(size_t) i] = 0.02f + (float) (rng() % 100) / 100.0f; }
        for (int i = 0; i < m * K; ++i) { mi[(size_t) i] = a[(size_t) i] % 2; li[(size_t) i] = mi[(size_t) i] && rng() % 5 == 0; }
        for (int t = 1; t < m; ++t) sv[(size_t) t] = sv[(size_t) t - 1] * (0.4f + (float) (rng() % 60) / 100.0f);
        choose(a.data(), v.data(), m, K, mi.data(), li.data(), sv.data(), 0.1f, 1, x.data());
        for (int c = 1; c < m; ++c) {
            choose(a.data(), v.data(), c, K, mi.data(), li.data(), sv.data(), 0.1f, 1, y.data());
            for (int i = 0; i < c * K; ++i) CHECK(x[(size_t) i] == y[(size_t) i]);
        }
        for (int i = 0; i < m * K; ++i) CHECK(!x[(size_t) i] || mi[(size_t) i]);
        y.assign(li.begin(), li.end());
        at_most_half(a.data(), v.data(), K, nullptr, y.data());                       // the sure row: the light ones, up to half of it
        for (int i = 0; i < K; ++i) CHECK(x[(size_t) i] == y[(size_t) i]);
        for (int t = 0; t < m; ++t) {
            double ws = 0.0, lost = 0.0;
            for (int k6 = t * K; k6 < (t + 1) * K; ++k6) { ws += v[(size_t) k6]; lost += x[(size_t) k6] ? v[(size_t) k6] : 0.0f; }
            CHECK(lost <= kHalf * ws + 1e-9);
        }
    }

    // STRATA_EXPERTS_SKIP_DRIVE
    {
        const int r[5] = { 1, 2, 3, 4, 5 };
        const float v[5] = { 0.12f, 0.40f, 0.12f, 0.24f, 0.12f };
        const char dr[5] = { 1, 1, 1, 1, 0 }, g0[5] = {}, g1[5] = { 0, 0, 1, 0, 0 };
        char l[5];
        drive_light(r, v, 5, dr, g0, 0.13f, 1, l);
        CHECK(l[0] && !l[1] && l[2] && !l[3] && !l[4]);       // 5 is in RAM, 4 is too heavy
        drive_light(r, v, 5, dr, g1, 0.13f, 1, l);
        CHECK(l[0] && !l[2]);                                 // 3 is gone by another rule already
        drive_light(r, v, 5, dr, g0, 0.9f, 1, l);
        CHECK(l[0] && l[2] && l[3] && !l[1]);                 // the heaviest stays; 0.48 of the row
        drive_light(r, v, 5, dr, g0, 0.0f, 1, l);
        for (char x : l) CHECK(!x);
        const float eq[5] = { 0.2f, 0.2f, 0.2f, 0.2f, 0.2f };
        const char alld[5] = { 1, 1, 1, 1, 1 };
        drive_light(r, eq, 5, alld, g0, 0.9f, 0, l);
        CHECK(!l[0] && l[0] + l[1] + l[2] + l[3] + l[4] == 2);   // at most half of the row

        const int two[6] = { 1, 7, 8,  2, 7, 8 };
        const char li[6] = { 0, 0, 1,  0, 1, 1 }, none6[6] = {};
        char q6[6] = { 0, 0, 1,  0, 1, 1 };
        drive_free(two, 2, 3, li, none6, q6);
        CHECK(!q6[1] && q6[2] && !q6[4] && q6[5]);            // the first row reads 7 anyway; nobody reads 8
        const char li2[6] = { 0, 1, 0,  0, 0, 0 };
        char p6[6] = { 0, 1, 0,  0, 0, 1 };
        drive_free(two, 2, 3, li2, none6, p6);
        CHECK(p6[1] && p6[5]);                                // never for a later row's sake, and another rule's choice stays

        for (int it = 0; it < 2000; ++it) {
            const int m = 2 + (int) (rng() % 5), K = 6;
            std::vector<int> a((size_t) (m * K));
            std::vector<float> w2((size_t) (m * K));
            std::vector<char> dv((size_t) (m * K)), go((size_t) (m * K), 0), lt((size_t) (m * K)), x, y;
            for (int i = 0; i < m * K; ++i) { a[(size_t) i] = (int) (rng() % 12); w2[(size_t) i] = 0.02f + (float) (rng() % 100) / 100.0f; dv[(size_t) i] = a[(size_t) i] % 2; go[(size_t) i] = rng() % 9 == 0; }
            for (int t = 0; t < m; ++t) drive_light(a.data() + t * K, w2.data() + t * K, K, dv.data() + t * K, go.data() + t * K, 0.16f, 1, lt.data() + t * K);
            x = lt;
            drive_free(a.data(), m, K, lt.data(), go.data(), x.data());
            for (int i = 0; i < m * K; ++i) CHECK(!x[(size_t) i] || (lt[(size_t) i] && dv[(size_t) i]));
            for (int c = 1; c < m; ++c) {                     // the rows after it change nothing
                y.assign(lt.begin(), lt.begin() + c * K);
                drive_free(a.data(), c, K, lt.data(), go.data(), y.data());
                CHECK(std::equal(y.begin(), y.end(), x.begin()));
            }
        }
    }

    // STRATA_SKIP_SOUND=2: a row's guesses come from the rows up to it, and the last row's are the pass's own
    {
        const float p[4] = { 0.9f, 0.5f, 0.3f, 0.1f };
        std::vector<int> g, h;
        const int pr[8] = { 1, 2, 3, 4,  5, 2, 3, 6 };
        guesses(pr, 2, 4, 4, p, 0.0f, 2, [](int) { return true; }, g);
        CHECK(g == std::vector<int>({ 1, 2, 1, 5 }));                    // 2: 0.75 in both rows, 5: 0.9
        guesses(pr, 2, 4, 4, p, 0.0f, 1, [](int e) { return e != 1; }, g);
        CHECK(g == std::vector<int>({ 2, 5 }));                          // the one place goes to another expert
        guesses(pr, 2, 4, 4, p, 0.8f, 2, [](int e) { return e != 1; }, g);
        CHECK(g == std::vector<int>({ -1, -1, 5, -1 }));
        for (int it = 0; it < 2000; ++it) {
            const int m = 1 + (int) (rng() % 5), S = 1 + (int) (rng() % 3);
            std::vector<int> a((size_t) m * 4);
            for (int t = 0; t < m; ++t)
                for (int i = 0; i < 4; ++i) a[(size_t) (t * 4 + i)] = 4 * (int) (rng() % 4) + i;
            auto ok = [](int e) { return e % 5 != 0; };
            guesses(a.data(), m, 4, 4, p, 0.0f, S, ok, g);
            for (int c = 1; c < m; ++c) {
                guesses(a.data(), c, 4, 4, p, 0.0f, S, ok, h);
                CHECK(std::equal(h.begin(), h.end(), g.begin()));
            }
        }
        CHECK(SoundStats::kind(true, true) == 0 && SoundStats::kind(true, false) == 1 && SoundStats::kind(false, true) == 2);
    }

    Kept k;
    CHECK(k.prob(0.0) > 0.26f && k.prob(0.0) < 0.28f && k.prob(1.0) == 0.999f && k.prob(-1.0) == 0.999f);
    for (int i = 0; i < 5000; ++i) k.add(0.5, i % 5 == 0);
    CHECK(k.prob(0.5) > 0.18f && k.prob(0.5) < 0.24f);
    CHECK(k.prob(0.9) == Kept().prob(0.9));
    double sum = 0.0;
    for (size_t i = 0; i < 20; ++i) sum += score_chance(i);
    CHECK(sum > 17.59 && sum < 17.61 && score_chance(20) == score_chance(0));   // every value once in 20 steps
    // STRATA_LRU_FREQ
    CHECK(ds41_freq::parse(nullptr) == 0.0f && ds41_freq::parse("1") == 0.0f && ds41_freq::parse("0.4") == 0.0f && ds41_freq::parse("0.9y") == 0.0f);
    CHECK(ds41_freq::parse("0.9") == 0.9f);
    ds41_freq::Uses f;
    f.size(3);
    for (int64_t c = 1; c <= 4; ++c) f.used(0, c, 0.5f);          // 1, 1.5, 1.75, 1.875
    f.used(1, 6, 0.5f);
    CHECK(f.now(0, 4, 0.5f) == 1.875f && f.now(0, 6, 0.5f) == 1.875f / 4.0f && f.now(1, 6, 0.5f) == 1.0f && f.now(2, 9, 0.5f) == 0.0f);
    f.size(3);
    CHECK(f.f[1] == 1.0f);                                        // the same size keeps the counts
    if (!bad) std::printf("test_ds41_rowskip: OK\n");
    return bad ? 1 : 0;
}
