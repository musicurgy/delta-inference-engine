// ds41_tier_alloc.hpp: the prompt's expert buffers when the card is full - the first try fails, the second, a run of tries, every
// one - against a toy card that counts its memory.  Pure CPU, no model.
#include "ds41_tier_alloc.hpp"

#include <cstdio>
#include <map>
#include <string>

namespace ta = ds41_tier_alloc;

static long bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; std::printf("line %d: %s\n", __LINE__, #x); } } while (0)

struct Card {   // hands out memory up to `room` bytes; test fails some allocations on purpose
    size_t room = 0, used = 0;
    long calls = 0;
    ta::TestFail test;
    std::map<void*, size_t> live;
    bool get(void** p, size_t b) {
        ++calls;
        if (test.now() || used + b > room) { *p = (void*) 1; return false; }   // garbage in *p: it must not survive
        *p = std::malloc(1);
        live[*p] = b;
        used += b;
        return true;
    }
    void give(void* p) {
        const auto it = live.find(p);
        CHECK(it != live.end());   // freed twice, or never made
        if (it == live.end()) return;
        used -= it->second;
        std::free(p);
        live.erase(it);
    }
};

struct Tier {   // gpu_run_chunk's shape: row buffers (kept while wide enough), then a scratch; then the rows
    Card& c;
    void *x = nullptr, *parts = nullptr, *scratch = nullptr;
    int cap = 0, fit = 0;
    const char* oom = nullptr;
    std::vector<int> ran, out;
    explicit Tier(Card& card, int n) : c(card), ran((size_t) n, 0), out((size_t) n, 0) {}
    const char* make(const std::vector<ta::Want>& w) {
        return ta::all_or_none(w, [&](void** p, size_t b, const char*) { return c.get(p, b); }, [&](void* p) { c.give(p); });
    }
    void drop() {
        for (void** p : {&x, &parts, &scratch}) { if (*p) c.give(*p); *p = nullptr; }
        cap = 0;
    }
    bool call(int s, int n) {
        if (n > cap) {
            for (void** p : {&x, &parts}) { if (*p) c.give(*p); *p = nullptr; }
            cap = 0;
            if (const char* w = make({{&x, (size_t) n * 4, "x"}, {&parts, (size_t) n * 24, "parts"}})) {
                CHECK(!x && !parts);
                oom = w;
                return false;
            }
            cap = n;
        }
        if (!scratch) {
            if (const char* w = make({{&scratch, (size_t) (fit > 0 ? n : 1024), "scratch"}})) { oom = w; return false; }
        }
        CHECK(x && parts && scratch && n <= cap && c.live.count(x) && c.live.count(parts) && c.live.count(scratch));
        for (int i = s; i < s + n; ++i) { ++ran[(size_t) i]; out[(size_t) i] = 3 * i + 1; }
        return true;
    }
    bool run(int n) {
        return ta::in_pieces(0, n, fit, [&](int s, int m) { oom = nullptr; return call(s, m); },
                             [&] { if (!oom) return false; drop(); return true; }, [](int) {});
    }
    bool right() const {
        for (size_t i = 0; i < ran.size(); ++i) if (ran[i] != 1 || out[i] != 3 * (int) i + 1) return false;
        return true;
    }
};

int main() {
    for (int n : {1, 2, 3, 7, 512, 1000, 4097})
        for (long skip = 0; skip < 8; ++skip)
            for (long count : {0L, 1L, 2L, 3L, 5L, 1000000L}) {
                Card c;
                c.room = (size_t) 1 << 30;
                void* other = nullptr;   // another conversation's memory: never touched
                CHECK(c.get(&other, 777));
                Tier t(c, n);
                c.test.skip = skip;
                c.test.count = count;
                const bool ok = t.run(n);
                if (ok) CHECK(t.right());
                if (count == 0) CHECK(ok && t.fit == 0 && c.calls == 4);   // nothing changes when all fits
                if (count == 1 && n > 1) CHECK(ok);                        // one failure is always survived
                if (count == 2 && n > 3) CHECK(ok);
                if (skip == 0 && count >= 1000000) CHECK(!ok && t.oom && std::string(t.oom) == "x");
                for (int r : t.ran) CHECK(r <= 1);                         // no row twice, whatever happened
                // the same engine goes on: the card is free again, the next prompt starts at full width
                t.drop();
                CHECK(c.used == 777 && c.live.count(other) == 1);
                c.test = ta::TestFail{};
                t.fit = 0;
                std::fill(t.ran.begin(), t.ran.end(), 0);
                CHECK(t.run(n) && t.right() && t.fit == 0);
                t.drop();
                CHECK(c.used == 777);
                c.give(other);
            }
    // a card that really is this small: the widest halving that fits; the limit holds for the next layers without a new failure
    for (size_t room : {29u, 100u, 5000u, 40000u, 200000u}) {
        Card c;
        c.room = room;
        Tier t(c, 4097);
        CHECK(t.run(4097) && t.right() && c.used <= room);
        const int fit = t.fit;
        std::fill(t.ran.begin(), t.ran.end(), 0);
        CHECK(t.run(4097) && t.right() && t.fit == fit);
        t.drop();
        CHECK(c.used == 0);
    }
    {   // not even one row fits; and a failure that is not for want of memory is not retried
        Card c;
        c.room = 28;
        Tier t(c, 64);
        CHECK(!t.run(64) && t.oom && c.used == 0 && c.live.empty());
        int fit = 0, calls = 0;
        CHECK(!ta::in_pieces(0, 64, fit, [&](int, int) { ++calls; return false; }, [] { return false; }, [](int) {}));
        CHECK(calls == 1 && fit == 0);
    }
    {
        ta::TestFail a = ta::TestFail::parse("2,1"), b = ta::TestFail::parse(nullptr), d = ta::TestFail::parse("0");
        CHECK(!a.now() && !a.now() && a.now() && !a.now());
        CHECK(!b.now());
        CHECK(d.now() && !d.now());
    }
    {   // the drive's read buffer: fewer slots while RAM is short, none at all when there is none
        const auto fails = [](const char* v) {
            ta::TestFail t = ta::TestFail::parse(v);
            return ta::widest(16, [&](int) { return !t.ram_now(); });
        };
        CHECK(fails("0,0") == 16 && fails("0,0,1") == 8 && fails("0,0,2") == 4 && fails("0,0,4") == 1 && fails("0,0,5") == 0);
        CHECK(ta::widest(16, [](int n) { return n <= 3; }) == 2);
        ta::TestFail t = ta::TestFail::parse("0,0,5");
        CHECK(!t.now());
    }
    {   // the buffer widens again once there is room; it never gets smaller
        CHECK(ta::wider(2, 16, [](int) { return true; }) == 16);
        CHECK(ta::wider(2, 16, [](int n) { return n <= 5; }) == 4);
        int tries = 0;
        CHECK(ta::wider(4, 16, [&](int) { ++tries; return false; }) == 4 && tries == 2);
        CHECK(ta::wider(16, 16, [](int) { return true; }) == 16);
    }
    {   // the pool's read slots: a refused grow keeps the old ones and what is in them
        std::map<void*, size_t> live;
        size_t room = 100;
        const auto get = [&](size_t b) -> void* {
            if (b > room) return nullptr;
            void* const p = std::malloc(b);
            live[p] = b;
            return p;
        };
        const auto give = [&](void* p) { CHECK(live.erase(p) == 1); std::free(p); };
        ta::Slots s;
        CHECK(s.grow(6, 10, get, give) && s.n == 6 && live.size() == 1);
        ((char*) s.p)[59] = 7;
        CHECK(!s.grow(11, 10, get, give) && s.n == 6 && ((char*) s.p)[59] == 7 && live.size() == 1);
        CHECK(s.grow(3, 10, get, give) && s.n == 6);
        CHECK(s.grow(10, 10, get, give) && s.n == 10 && live.size() == 1);
        give(s.p);
        CHECK(live.empty());
    }
    {   // two cards take turns at the layers of a prompt: what a card's kernel reads must lie on that card
        int cur = 0;   // the device in use
        std::map<void*, int> on;
        const auto get = [&](void** p, size_t) { *p = std::malloc(1); on[*p] = cur; return true; };
        const auto give = [&](void* p) { CHECK(on.erase(p) == 1); std::free(p); };
        const auto prompt = [&](ta::CardRows& a, ta::CardRows& b) {   // how many layers read the other card's memory
            int foreign = 0;
            for (int layer = 0; layer < 6; ++layer) {
                cur = layer / 3;
                ta::CardRows& r = cur ? b : a;
                CHECK(r.reserve(10, 60, 16, true, get, give));
                foreign += on.at(r.d) != cur || on.at(r.dj) != cur;
            }
            return foreign;
        };
        ta::CardRows a, b, one;
        CHECK(prompt(a, b) == 0 && a.d != b.d);
        CHECK(!a.reserve(61, 61, 16, false, get, give) && a.cap == 60);   // rows still queued: no grow under them
        a.release(give);
        CHECK(!a.d && a.cap == 0 && b.d && b.cap == 60);                  // one card gives back its own only
        b.release(give);
        CHECK(prompt(one, one) == 3);                                     // one set for both cards (0.95): the second card's layers read the first's
        one.release(give);
        CHECK(on.empty());
        const auto half = [&](void** p, size_t n) { return n > 100 ? get(p, n) : (*p = (void*) 1, false); };
        CHECK(!a.reserve(10, 10, 16, true, half, give) && !a.d && !a.dj && a.cap == 0 && on.empty());
    }
    std::printf(bad ? "FAILED: %ld\n" : "ok\n", bad);
    return bad != 0;
}
