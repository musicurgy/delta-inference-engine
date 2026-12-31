// test_ds41_state_ring - CPU unit test of STRATA_STATE_RING (ds41_state_ring.hpp): the compressed row of every accepted
// position pair must be pooled from the two ACCEPTED tokens' states, whatever drafts were rejected in between.
//
// A model of the dense half's ratio-2 state: a pass writes [ring | its rows], pools with read_rows, stores with
// write_slots; the state of a row is (position, token), so a stale or foreign row is seen exactly.  The verify loop is
// ds41_generate.cpp's: P the last accepted position, k drafts, a random number accepted, `refeed` as there.
#include "ds41_state_ring.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <utility>

using namespace ds41_state_ring;
using St = std::pair<int64_t, int>;   // (position, token)

struct Model {
    int64_t rows;
    std::vector<St> ring;
    std::map<int64_t, std::pair<St, St>> comp;   // compressed row (group) -> what it was pooled from
    explicit Model(int64_t r) : rows(r), ring((size_t) r, St { -1, -1 }) {}
    void pass(const std::vector<int> & tok, int64_t pos0) {
        const int64_t n = (int64_t) tok.size();
        std::vector<St> src = ring;
        for (int64_t t = 0; t < n; ++t) src.push_back({ pos0 + t, tok[(size_t) t] });
        const auto si = read_rows(rows, pos0, n);
        for (int64_t t = 0; t < n; ++t)
            if ((pos0 + t) & 1) comp[(pos0 + t) / 2] = { src[(size_t) si[(size_t) (2 * t)]], src[(size_t) si[(size_t) (2 * t + 1)]] };
        const auto ss = write_slots(rows, pos0, n);
        const int64_t k = (int64_t) ss.size();
        for (int64_t j = 0; j < k; ++j) ring[(size_t) ss[(size_t) j]] = { pos0 + n - k + j, tok[(size_t) (n - k + j)] };
    }
};

struct Run { long wrong = 0, groups = 0, passes = 0, refeeds = 0, fed = 0; };

static Run run(int64_t rows, bool may_refeed, int seed, int kmax) {
    std::mt19937 rng((unsigned) seed);
    auto R = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    Model m(rows);
    Run r;
    std::vector<int> hist;                      // the accepted tokens by position
    for (int i = R(1, 1300); i > 0; --i) hist.push_back(R(0, 1 << 20));
    for (size_t c = 0; c < hist.size(); c += 512)   // the prompt, in sub-batches (upload_span)
        m.pass({ hist.begin() + (long) c, hist.begin() + (long) std::min(hist.size(), c + 512) }, (int64_t) c);
    int t = R(0, 1 << 20);
    bool dirty = false;
    for (int i = 0; i < 400; ++i) {
        const int64_t P = (int64_t) hist.size() - 1;
        const bool refeed = may_refeed && dirty && ((P + 1) & 1);
        const int k = R(0, std::min(kmax, 15 - (refeed ? 1 : 0)));
        std::vector<int> vt, dr;
        if (refeed) vt.push_back(hist.back());
        vt.push_back(t);
        for (int j = 0; j < k; ++j) { dr.push_back(R(0, 1 << 20)); vt.push_back(dr.back()); }
        m.pass(vt, refeed ? P : P + 1);
        if (R(0, 12) == 0) {                    // STRATA_SINK_REJECT / _REPAIR: nothing of the pass is used, position P + 1 is
            t = R(0, 1 << 20);                  // run again (the loop's `continue`), any number of times in a row
            dirty = true;
            ++r.passes; r.refeeds += refeed; r.fed += (long) vt.size();
            continue;
        }
        const int acc = R(0, k);
        hist.push_back(t);
        for (int j = 0; j < acc; ++j) hist.push_back(dr[(size_t) j]);
        dirty = acc < k;
        t = R(0, 1 << 20);
        ++r.passes; r.refeeds += refeed; r.fed += (long) vt.size();
        if (R(0, 40) == 0) {                    // a live rewind to an even position (a new turn that edits the end)
            const size_t to = (hist.size() - (size_t) R(0, 8)) & ~(size_t) 1;
            if (to >= 2 && to < hist.size()) { hist.resize(to); dirty = false; }
        }
    }
    for (int64_t g = 0; 2 * g + 1 < (int64_t) hist.size(); ++g) {
        const std::pair<St, St> want { { 2 * g, hist[(size_t) (2 * g)] }, { 2 * g + 1, hist[(size_t) (2 * g + 1)] } };
        ++r.groups;
        r.wrong += m.comp[g] != want;
    }
    return r;
}

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); bad += !ok; };
    // the classic ring's maps are the formulas they replaced
    bool same = true;
    for (int64_t p0 = 0; p0 < 9; ++p0)
        for (int64_t n = 1; n <= 40; ++n) {
            const auto si = read_rows(2, p0, n), ss = write_slots(2, p0, n);
            auto row = [&](int64_t q) { return (int32_t) (q >= p0 ? 2 + (q - p0) : q % 2); };
            for (int64_t t = 0; t < n; ++t) {
                const int64_t p = p0 + t, g0 = (p / 2) * 2;
                same &= si[(size_t) (2 * t)] == row(g0) && si[(size_t) (2 * t + 1)] == row(p >= g0 + 1 ? g0 + 1 : g0);
            }
            const int64_t k = std::min<int64_t>(n, 2);
            same &= (int64_t) ss.size() == k;
            for (int64_t j = 0; j < k; ++j) same &= ss[(size_t) j] == (int32_t) ((p0 + n - k + j) % 2);
        }
    check(same, "2 rows: the maps are unchanged");
    check(!keeps_last(kClassic, 16) && keeps_last(kWide, 16), "only the wide ring covers a 16-row pass");
    for (int kmax : { 5, 15 }) {
        Run a, b, c;
        auto add = [](Run & x, const Run & y) { x.wrong += y.wrong; x.groups += y.groups; x.passes += y.passes; x.refeeds += y.refeeds; x.fed += y.fed; };
        for (int s = 0; s < 200; ++s) {
            add(a, run(kClassic, true, s, kmax));
            add(b, run(kWide, false, s, kmax));
            add(c, run(kClassic, false, s, kmax));
        }
        std::printf("up to %d drafts, %ld passes: 2 rows + run again: %ld of %ld groups wrong, %ld tokens run again | 32 rows: %ld "
                    "wrong, %ld again | control, 2 rows and nothing run again: %ld wrong\n",
                    kmax, a.passes, a.wrong, a.groups, a.refeeds, b.wrong, b.refeeds, c.wrong);
        check(a.wrong == 0 && a.refeeds > 0, "2 rows with the last token run again");
        check(b.wrong == 0 && b.refeeds == 0, "32 rows, no token run again");
        check(c.wrong > 0, "the control sees the stale state");
    }
    std::printf(bad ? "FAIL: %d\n" : "all passed\n", bad);
    return bad != 0;
}
