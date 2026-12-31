// STRATA_PF_AHEAD's choices (ds41_ahead.hpp) on the CPU, no model.
#include "ds41_ahead.hpp"

#include <cstdio>

using namespace ds41_ahead;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main() {
    CHECK(!parse(nullptr, nullptr, 6).on() && !parse("0", "2", 6).on() && !parse("", nullptr, 6).on());
    CHECK(!parse("x", nullptr, 6).on() && !parse("0.8x", nullptr, 6).on() && !parse("-1", nullptr, 6).on() && !parse("2", nullptr, 6).on() && !parse("nan", nullptr, 6).on());
    CHECK(parse("0.8", nullptr, 6).p == 0.8f && parse("0.8", nullptr, 6).n == 1 && parse("1", nullptr, 6).on());
    CHECK(parse("0.8", "2", 6).n == 2 && parse("0.8", "0", 6).n == 1 && parse("0.8", "99", 6).n == 6 && parse("0.8", "z", 6).n == 1);

    std::vector<int> out { 9 };
    likely({ { 5, 0.05f }, { 7, 0.2f }, { 1, 0.21f }, { 3, 0.9f } }, 0.8f, out);
    CHECK((out == std::vector<int> { 5, 7 }));        // 0.95 and 0.80 pass, 0.79 does not; order kept
    likely({ { 5, 0.5f } }, 0.8f, out);
    CHECK(out.empty());
    likely({}, 0.8f, out);
    CHECK(out.empty());

    // off: exactly the old rule (what came early plus the layer's own guesses, up to the staging's size)
    for (int early = 0; early <= 6; ++early)
        for (int own = 0; own <= 6; ++own) {
            CHECK(places(early, own, 6, false) == std::min(early + own, 6));
            const int p = places(early, own, 6, true);
            CHECK(p >= early && p <= 6 && p == std::max(early, own));   // on: never more than the larger of the two
        }
    // STRATA_PF_EARLY
    CHECK(early_on("1") && !early_on(nullptr) && !early_on("") && !early_on("0") && !early_on("10"));
    CHECK(!early_needs("1", "1", true) && early_needs(nullptr, "1", true) && early_needs("1", "0", true) && early_needs("1", "1", false));
    Share s;
    for (int i = 0; i < 1000; ++i) { CHECK(s.may()); s.result(i % 10 < 7); }   // 70% used: always on
    CHECK(!s.held && s.used == 700 && s.kept == 0);
    int n = 0;
    while (!s.held && n < 1000) { s.result(false); ++n; }
    CHECK(n > 5 && n < 40);                           // useless copies: off after a few passes, not after one bad layer
    int out_n = 0;
    for (int i = 0; i < 80; ++i)
        if (s.may()) { ++out_n; s.out(1); }
    CHECK(out_n == 10 && s.kept == 70 && s.sent == 10);   // every 8th still goes out ...
    for (int i = 0; i < 7; ++i) CHECK(!s.may());
    for (int i = 0; i < 3; ++i) { CHECK(s.may()); s.out(0); }   // ... and a try that copied nothing is not one of them
    s.out(1);
    CHECK(!s.may());
    n = 0;
    while (s.held && n < 1000) { s.result(true); ++n; }
    CHECK(n > 2 && n < 30 && s.may());                // used ones bring it back
    Share h;
    for (int i = 0; i < 2000; ++i) h.result(i % 100 < 40);
    CHECK(h.held);                                    // 40% used does not pay
    std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad != 0;
}
