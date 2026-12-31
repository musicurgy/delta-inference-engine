// STRATA_SPLIT_LIVE's choice (ds41_split.hpp) on the CPU, no model.
#include "ds41_split.hpp"

#include <cstdio>
#include <random>

using namespace ds41_split;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static Speeds speeds(double bus, double fix, double pool, double lead) {
    Speeds s;
    for (int i = 0; i < 200; ++i) {
        s.bus.add(10, 10 * bus);
        for (int r = 0; r < kRows; ++r) { const double mb = 10.0 * (1 + i % 4); s.pool[r].add(mb, fix + pool * mb); }
        s.add_lead(lead);
    }
    return s;
}
static Call call(int e, double rest = 0) { Call c; c.rows = 3; c.eligible = e; c.mb = 10; c.bus_rest_ms = rest; return c; }

int main() {
    const Speeds s = speeds(0.045, 0.05, 0.03, 0.1);
    CHECK(std::fabs(s.bus.per_mb() - 0.045) < 1e-9 && s.bus.fix() < 1e-9);
    CHECK(std::fabs(s.pool[2].per_mb() - 0.03) < 1e-9 && std::fabs(s.pool[2].fix() - 0.05) < 1e-9);
    CHECK(std::fabs(s.lead_ms - 0.1) < 1e-9);

    // no measurement yet, or not enough of any one of the three, or a row count never seen: the fixed share
    { Speeds z; CHECK(choose(z, call(4)).copy == -1); }
    { Speeds z = s; z.bus.n = kMinBus - 1; CHECK(choose(z, call(4)).copy == -1); }
    { Speeds z = s; z.pool[2].n = kMinPool - 1; CHECK(choose(z, call(4)).copy == -1); Call c = call(4); c.rows = 4; CHECK(choose(z, c).copy >= 0); }
    { Speeds z = s; z.lead_n = 0; CHECK(choose(z, call(4)).copy == -1); }
    { Call c = call(4); c.rows = 9; CHECK(choose(s, c).copy == -1); c.rows = 0; CHECK(choose(s, c).copy == -1); }
    { Call c = call(4); c.mb = 0; CHECK(choose(s, c).copy == -1); }

    CHECK(choose(s, call(0)).copy == 0);                    // nothing missing
    CHECK(choose(Speeds(), call(0)).copy == 0);
    CHECK(choose(s, call(1)).copy == 1);                    // one expert, a free bus: 0.45 copied = 0.45 on the processor
    CHECK(choose(s, call(1, 0.4)).copy == 0);               // ... behind a guessed copy: the processor
    CHECK(choose(s, call(2)).copy == 1);
    // the busier the bus, the fewer copies; never outside 25-75%
    for (int e = 1; e <= 48; ++e) {
        int last = 1 << 30;
        for (double r = 0; r < 20; r += 0.1) {
            const int k = choose(s, call(e, r)).copy;
            CHECK(k <= last && k >= e / 4 && k <= (3 * e + 3) / 4);
            last = k;
        }
        CHECK(last == e / 4);
        const Speeds slow = speeds(0.045, 0.05, 3.0, 0.1);   // a very slow processor: the upper end
        CHECK(choose(slow, call(e)).copy == (3 * e + 3) / 4);
    }
    // experts only one side can take move the rest to the other side
    { Call c = call(4); const int k = choose(s, c).copy; c.cpu_mb = 30; CHECK(choose(s, c).copy > k); }
    { Call c = call(4); const int k = choose(s, c).copy; c.bus_mb = 30; CHECK(choose(s, c).copy < k); }
    // brute force: no other allowed number finishes more than 0.02 ms sooner; the same state gives the same answer
    std::mt19937 rng(5);
    auto u = [&](double a, double b) { return a + (b - a) * (double) rng() / 4294967295.0; };
    for (int it = 0; it < 4000; ++it) {
        const Speeds q = speeds(u(.02, .1), u(0, .3), u(.01, .1), u(0, .4));
        Call c; c.rows = 1 + (int) (rng() % 8); c.eligible = 1 + (int) (rng() % 20); c.mb = u(4, 16);
        c.cpu_mb = rng() % 3 ? 0 : u(4, 60); c.bus_mb = rng() % 3 ? 0 : u(4, 60); c.bus_rest_ms = rng() % 2 ? 0 : u(0, 2);
        const Choice a = choose(q, c), b = choose(q, c);
        CHECK(a.copy == b.copy);
        auto cost = [&](int k) {
            const double p = c.cpu_mb + (c.eligible - k) * c.mb;
            return std::max(c.bus_rest_ms + q.bus.at(c.bus_mb + k * c.mb), p > 0 ? q.lead_ms + q.pool[c.rows - 1].at(p) : 0.0);
        };
        CHECK(std::fabs(cost(a.copy) - std::max(a.card_ms, a.pool_ms)) < 1e-9);
        for (int k = c.eligible / 4; k <= (3 * c.eligible + 3) / 4; ++k) CHECK(cost(a.copy) <= cost(k) + 0.0201);
    }
    // the measured lines: one stall moves little, junk is ignored, a changed speed is learned
    { Line l; for (int i = 0; i < 100; ++i) l.add(10, .45); l.add(10, 500); CHECK(l.per_mb() < .06); const long n = l.n; l.add(0, 1); l.add(10, 0); l.add(10, NAN); CHECK(l.n == n); }
    { Line l; for (int i = 0; i < 200; ++i) l.add(10. * (1 + i % 3), .3 * (1 + i % 3)); for (int i = 0; i < 600; ++i) l.add(10. * (1 + i % 3), .6 * (1 + i % 3)); CHECK(std::fabs(l.per_mb() - .06) < .002); }
    { Line l; CHECK(l.per_mb() == 0 && l.at(10) == 0); for (int i = 0; i < kSeed; ++i) { CHECK(l.at(10) == 0); l.add(10, .4); } CHECK(std::fabs(l.at(10) - .4) < 1e-9); }
    { Line l; for (int i = 0; i < 100; ++i) l.add(10. * (1 + i % 3), i % 3 == 2 ? 2.0 : .1); CHECK(l.fix() >= 0 && l.per_mb() > 0); }
    // a stalled first sample (or three of the first eight): not learned
    for (int stalls = 1; stalls <= 3; ++stalls) {
        Line l;
        for (int i = 0; i < 200; ++i) { l.add(10, i < stalls ? 500 : .45); if (i == kMinBus) CHECK(l.per_mb() < .11); }
        CHECK(l.n == 200 && l.per_mb() < .06);
    }
    // the backlog: a bus line far too high runs away by itself; the first idle moment ends it and the line is measured again
    {
        Speeds q = s;
        q.bus = Line();
        for (int i = 0; i < 40; ++i) q.bus.add(10, 30);          // 30 ms a copy; really 0.45, one layer every 1.4 ms
        Backlog b;
        double now = 1000;
        for (int i = 0; i < 100; ++i, now += 1.4) b.add_guessed(now, q.bus.at(10));
        CHECK(b.busy(now) && b.rest(now, true) > 1000);
        CHECK(!may_time(q, b, now, [] { return false; }) && b.rest(now, true) > 1000);   // something is under way: no timing
        int timed = 0;
        for (int i = 0; i < 1000; ++i, now += 1.4) {
            if (may_time(q, b, now, [] { return true; })) { q.bus.add(10, .45); ++timed; }
            CHECK(b.rest(now, true) == 0);
            b.add_guessed(now, q.bus.at(10));
        }
        CHECK(timed == 1000 && q.bus.at(10) < .5);
        int asked = 0;                                           // steady again: the card is not asked
        for (int i = 0; i < 50; ++i, now += 1.4) { CHECK(may_time(q, b, now, [&] { ++asked; return false; })); b.add_guessed(now, q.bus.at(10)); }
        CHECK(asked == 0);
        Speeds z;                                                // a young line is timed only when the card is idle
        CHECK(!may_time(z, b, now + 100, [] { return false; }) && may_time(z, b, now + 100, [] { return true; }));
    }
    {   // the times add up as the copies queue, and only a guessed copy still open counts
        Backlog b;
        b.add_guessed(10, .5); CHECK(std::fabs(b.rest(10.2, true) - .3) < 1e-9 && b.rest(10.2, false) == 0);
        b.add_needed(10.2, .3, 1.0); CHECK(std::fabs(b.rest(10.2, false) - 1.3) < 1e-9);
        b.add_guessed(10.5, .5); CHECK(std::fabs(b.rest(10.5, true) - 1.5) < 1e-9 && std::fabs(b.rest(10.5, false) - 1.0) < 1e-9);
        CHECK(b.rest(20, true) == 0 && !b.busy(20));
        b.idle(20); CHECK(b.rest(20, true) == 0 && b.guessed < 20);   // a time already past stays
    }
    // the processor was hogged while its line was measured: two missing, all copied, so no sample - until the line is dropped
    {
        Speeds q = speeds(0.045, 0, 3.0, 0.1);
        CHECK(choose(q, call(2)).copy == 2);
        long fixed = 0;
        for (int i = 0; i < 400; ++i) {
            const Choice a = choose(q, call(2));
            if (a.copy >= 0) q.chosen(3, a.copy < 2);
            else ++fixed;
            const int k = a.copy >= 0 ? a.copy : 1;              // the fixed half
            if (k < 2) { q.pool[2].add(10. * (2 - k), .3 * (2 - k)); q.add_lead(.1); }
        }
        CHECK(fixed == kMinPool && choose(q, call(2)).copy == 1);
        CHECK(q.pool[1].n == 200 && q.dry[1] == 0);              // other row counts keep theirs
        q.chosen(0, false); q.chosen(9, false);
    }
    std::printf(bad ? "%d FAILED\n" : "test_ds41_split: ok\n", bad);
    return bad != 0;
}
