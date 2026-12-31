// STRATA_LATE's choices and sums (ds41_late.hpp) on the CPU, no model.
#include "ds41_late.hpp"
#include "ds41_arena_excl.hpp"
#include "ds41_split.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using namespace ds41_late;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// x' = post y + comb x, HC streams of D (ggml_dsv4_hc_post)
static std::vector<double> hc_post(const std::vector<double> & y, const std::vector<double> & x, const float * post, const float * comb, int HC, int D) {
    std::vector<double> o((size_t) HC * D);
    for (int h = 0; h < HC; ++h)
        for (int i = 0; i < D; ++i) {
            double s = y[(size_t) i] * post[h];
            for (int r = 0; r < HC; ++r) s += x[(size_t) r * D + i] * comb[h + r * HC];
            o[(size_t) h * D + i] = s;
        }
    return o;
}

int main() {
    for (const char * v : { "", "0", "x", "-1", "1", "0.1x", "0.1/", "0.1/x", "0.1/0.05/", "0.1/0.05/0", "0.1/0.05/9", "0.1/0.05/2/1", "nan" }) CHECK(!parse(v).on);
    CHECK(!parse(nullptr).on);
    const Cfg a = parse("0.15"), b = parse("0.2/0.08/3");
    CHECK(a.on && a.limit == 0.15f && a.first == 0.075f && a.most == 2);
    CHECK(b.on && b.limit == 0.2f && b.first == 0.08f && b.most == 3);

    // two rows of 3, all missing
    const int ids[6] = { 1, 7, 9,  2, 7, 8 };
    const float w[6] = { 0.6f, 0.3f, 0.1f,  0.6f, 0.2f, 0.2f };
    const char all[6] = { 1, 1, 1, 1, 1, 1 }, none[6] = {};
    const float s[2] = { 1.0f, 0.5f };
    char l[6];
    CHECK(choose(ids, w, 2, 3, all, none, s, parse("0.15/0.12"), l) == 2 && l[2] && l[5] && !l[4]);   // 7 is there in time for row 0
    CHECK(choose(ids, w, 2, 3, all, none, s, parse("0.15/0.12/1"), l) == 1 && l[2] && !l[5]);         // one expert a layer: row 0's
    CHECK(choose(ids, w, 2, 3, all, none, s, parse("0.15/0"), l) == 1 && !l[2]);
    CHECK(choose(ids, w, 2, 3, none, none, s, parse("0.9/0.9"), l) == 0);
    const char gone[6] = { 0, 0, 1, 0, 0, 0 };
    CHECK(choose(ids, w, 2, 3, all, gone, s, parse("0.15/0.12"), l) == 1 && !l[2] && l[5]);           // skipped already
    // late for the first row, heavy in the second: in time there
    const int id2[4] = { 1, 5,  5, 2 };
    const float w2[4] = { 0.9f, 0.1f,  0.9f, 0.1f };
    CHECK(choose(id2, w2, 2, 2, all, none, s, parse("0.15/0.12"), l) == 2 && l[1] && !l[2] && l[3]);

    // random passes: the rules hold, and a row's choice never depends on the rows after it
    std::mt19937 g(5);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int it = 0; it < 4000; ++it) {
        const int m = 1 + (int) (g() % 8), K = 6;
        std::vector<int> id((size_t) m * K);
        std::vector<float> ww((size_t) m * K), sv((size_t) m);
        std::vector<char> can((size_t) m * K), gn((size_t) m * K), o((size_t) m * K), q((size_t) m * K);
        for (int t = 0; t < m; ++t) {
            sv[(size_t) t] = t == 0 ? 1.0f : std::min(sv[(size_t) t - 1], u(g) < 0.2f ? 1.0f : u(g));
            for (int k = 0; k < K; ++k) {
                const size_t j = (size_t) t * K + k;
                bool dup = true;
                while (dup) { id[j] = (int) (g() % 24); dup = false; for (int i = 0; i < k; ++i) dup |= id[(size_t) t * K + i] == id[j]; }
                ww[j] = 0.02f + u(g);
            }
        }
        for (size_t j = 0; j < id.size(); ++j) { can[j] = id[j] % 3 != 0; gn[j] = can[j] && u(g) < 0.1f; }
        Cfg c; c.on = true; c.limit = 0.05f + 0.3f * u(g); c.first = c.limit * u(g); c.most = 1 + (int) (g() % 4);
        const int n = choose(id.data(), ww.data(), m, K, can.data(), gn.data(), sv.data(), c, o.data());
        int cnt = 0;
        std::vector<int> ex;
        for (int t = 0; t < m; ++t) {
            double ws = 0, mv = 0;
            size_t top = (size_t) t * K;
            double go = 0;
            for (int k = 0; k < K; ++k) { const size_t j = (size_t) t * K + k; ws += ww[j]; if (gn[j]) go += ww[j]; if (ww[j] > ww[top]) top = j; }
            for (int k = 0; k < K; ++k) {
                const size_t j = (size_t) t * K + k;
                if (!o[j]) continue;
                ++cnt; mv += ww[j];
                CHECK(can[j] && !gn[j] && j != top);
                CHECK(sv[(size_t) t] < 1.0f ? (double) ww[j] * sv[(size_t) t] < c.limit * ws : ww[j] < c.first * ws);
                for (int i = 0; i < t * K; ++i) CHECK(!(id[(size_t) i] == id[j] && can[(size_t) i] && !gn[(size_t) i] && !o[(size_t) i]));
                if (std::find(ex.begin(), ex.end(), id[j]) == ex.end()) ex.push_back(id[j]);
            }
            CHECK(mv == 0 || mv + go <= 0.5 * ws + 1e-6);   // late and gone together
        }
        CHECK(cnt == n && n <= kMaxEntries && (int) ex.size() <= c.most);
        const int m1 = 1 + (int) (g() % (unsigned) m);   // the first m1 rows alone, and with other rows behind them
        choose(id.data(), ww.data(), m1, K, can.data(), gn.data(), sv.data(), c, q.data());
        for (int j = 0; j < m1 * K; ++j) CHECK(q[(size_t) j] == o[(size_t) j]);
    }

    // the streams: with the next layer's attention, mixes and experts held fixed, a late output gives the state of a timely one;
    // the older way (in the next layer's own experts' sum) does not
    const int HC = 4, D = 16;
    for (int it = 0; it < 200; ++it) {
        auto v = [&](size_t n) { std::vector<double> x(n); for (double & q : x) q = 2.0 * u(g) - 1.0; return x; };
        float pf[4], pa[4], pf2[4], cf[16], ca[16], cf2[16];
        for (float * p : { pf, pa, pf2 }) for (int i = 0; i < 4; ++i) p[i] = 2.0f * u(g);
        for (float * p : { cf, ca, cf2 }) for (int i = 0; i < 16; ++i) p[i] = u(g);
        const auto y = v(D), d = v(D), hap = v((size_t) HC * D), att = v(D), y2 = v(D);
        std::vector<double> full(y), y2d(y2);
        for (int i = 0; i < D; ++i) { full[(size_t) i] += d[(size_t) i]; y2d[(size_t) i] += d[(size_t) i]; }
        const auto want = hc_post(y2, hc_post(att, hc_post(full, hap, pf, cf, HC, D), pa, ca, HC, D), pf2, cf2, HC, D);
        const auto h0 = hc_post(att, hc_post(y, hap, pf, cf, HC, D), pa, ca, HC, D);
        std::vector<float> hf(h0.begin(), h0.end()), df(d.begin(), d.end());
        add_late(df.data(), ca, pf, HC, D, hf.data());
        const auto got = hc_post(y2, std::vector<double>(hf.begin(), hf.end()), pf2, cf2, HC, D);
        const auto old = hc_post(y2d, h0, pf2, cf2, HC, D);
        double e = 0, eo = 0;
        for (size_t i = 0; i < want.size(); ++i) { e = std::max(e, std::fabs(got[i] - want[i])); eo = std::max(eo, std::fabs(old[i] - want[i])); }
        CHECK(e < 1e-4 && eo > 1e-2);
    }

    // the times: 1 ms of work, the next layer comes after 0.6 ms, or after 2
    Stats st;
    st.ran(10.0, 11.0, 10.6);
    CHECK(std::fabs(st.under_ms - 0.6) < 1e-9 && std::fabs(st.over_ms - 0.4) < 1e-9 && st.home == 0);
    st.ran(20.0, 21.0, 22.0);
    CHECK(std::fabs(st.under_ms - 1.6) < 1e-9 && std::fabs(st.over_ms - 0.4) < 1e-9 && st.home == 1);
    CHECK(st.minus(st).under_ms == 0.0);

    // a late expert keeps its RAM copy while its own layer reads others from the drive, although it is the oldest there
    {
        int64_t last[6] = { 3, 9, 1, 7, 2, 5 }, tick = 9;   // expert 2 is the oldest; the call will use 1 and 3
        const bool card[6] = { false, false, true, false, false, true };
        auto call = [&](bool dup) {
            ++tick;
            last[1] = last[3] = tick;
            auto usable = [&](int32_t e) { return !ds41_excl::in_use(last[e], tick); };
            auto lu = [&](int32_t e) { return last[e]; };
            return dup ? ds41_excl::victim(6, usable, [&](int32_t e) { return card[e]; }, lu) : ds41_excl::oldest(6, usable, lu);
        };
        CHECK(call(false) == 2);                                   // without the mark it goes
        for (int e : { 2, 5 }) last[e] = ds41_excl::hold(tick);
        CHECK(call(false) == 4);                                   // the oldest of the others
        for (int e : { 2, 5 }) last[e] = ds41_excl::hold(tick);
        CHECK(call(true) == -1);                                   // STRATA_ARENA_EXCLUSIVE's rule leaves them too
        CHECK(call(true) == 2 && call(false) == 4);                // ... and only for the one call: later they give way again
        for (int e = 0; e < 6; ++e) last[e] = ds41_excl::hold(tick);
        CHECK(call(false) == -1);
    }

    // STRATA_SCORE_ARMS
    std::string err;
    const auto ar = parse_arms("today,late:late=0.2/0.13/2,drop:drop=0.2/0.13/2,mix:rows=0.08+late=0.2,no:w=0", err);
    CHECK(ar.size() == 5 && err.empty());
    {
        const auto dv = parse_arms("today,d13:drive=0.13,pen:file=0.3,both:drive=0.16+file=0", err);
        CHECK(dv.size() == 4 && dv[0].drive == 0 && dv[0].file < 0 && dv[1].drive == 0.13f && dv[1].file < 0 && dv[2].file == 0.3f && dv[2].drive == 0 &&
              dv[3].drive == 0.16f && dv[3].file == 0);
        CHECK(parse_arms("a:drive=1", err).empty());
    }
    if (ar.size() == 5) {
        CHECK(ar[0].name == "today" && !ar[0].late.on && ar[0].w < 0 && ar[0].rows == 0);
        CHECK(ar[1].late.on && !ar[1].drop && ar[1].late.first == 0.13f);
        CHECK(ar[2].late.on && ar[2].drop);
        CHECK(ar[3].rows == 0.08f && ar[3].late.limit == 0.2f && !ar[3].drop);
        CHECK(ar[4].w == 0.0f);
    }
    for (const char * v : { "", "a,a", "A", "a:", "a:x=1", "a:late=2", "a:late=0.1+drop=0.1", "a:rows=", "a:rows=0.1x", "a,,b", "a:rows=0.1+" }) {
        err.clear();
        CHECK(parse_arms(v, err).empty() && !err.empty());
    }
    for (int n = 1; n <= 6; ++n) {
        std::vector<int> at((size_t) (n * n), 0);
        for (int t = 0; t < 2 * n; ++t) {
            std::vector<int> seen((size_t) n, 0);
            for (int k = 0; k < n; ++k) { const int a2 = arm_at(t, k, n); CHECK(a2 >= 0 && a2 < n); ++seen[(size_t) a2]; ++at[(size_t) (a2 * n + k)]; }
            for (int c2 : seen) CHECK(c2 == 1);
        }
        for (int c2 : at) CHECK(c2 == 2);
    }

    // STRATA_SPLIT_LIVE sees the processor busy with late work: it copies at least as many, and as before without any
    ds41_split::Speeds sp;
    for (int i = 0; i < 64; ++i) { sp.bus.add(10 + i % 3, 0.043 * (10 + i % 3)); sp.pool[0].add(10 + i % 5, 0.05 * (10 + i % 5)); sp.add_lead(0.1); }
    ds41_split::Call c;
    c.rows = 1; c.mb = 10;
    for (int n = 1; n <= 10; ++n) {
        c.eligible = n; c.pool_rest_ms = 0;
        const auto x = ds41_split::choose(sp, c);
        c.pool_rest_ms = 0.05;
        const auto y = ds41_split::choose(sp, c);
        CHECK(y.copy == x.copy && y.pool_ms == x.pool_ms);   // done before the lead is over
        c.pool_rest_ms = 1.0;
        CHECK(ds41_split::choose(sp, c).copy >= x.copy);
    }
    std::printf("%s\n", bad ? "FAILED" : "test_ds41_late: all checks passed");
    return bad ? 1 : 0;
}
