// test_ds41_prompt_share.cpp - STRATA_CHUNK_CPU_SHARE's rule and its speeds (ds41_prompt_share.hpp); no model, no card.
#include "ds41_prompt_share.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace strata::v41::prompt_share;

static int bad = 0;
static void check(bool ok, const char * what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++bad; }
}

int main() {
    auto on = [](const char * v) {
        return parse([&](const char * k) { return std::string(k) == "STRATA_CHUNK_CPU_SHARE" ? v : (const char *) nullptr; });
    };
    check(on(nullptr) == 0 && on("") == 0 && on("0") == 0 && on("1") == 1 && on("2") == 2 && on("7") == 0 && on("x") == 0, "the switch");

    const double GB = 0.0095;
    Cpu p;
    Bus s;
    p.row_ms[0] = p.row_ms[1] = 0.2 / kMargin;   // 0.2 ms a token with the margin
    s.gb_ms = 0.4 / GB;                          // 0.4 ms a pinned copy, 0.84 ms another
    check(choose({}, GB, 1000, p, s).empty(), "nothing missing");
    check(choose({{1, true}}, GB, 1000, p, s)[0] == 1, "one expert of one token: the processor is faster");
    check(choose({{50, true}}, GB, 1000, p, s)[0] == 0, "one expert of fifty tokens: the bus is");

    {   // same tokens: the copy that takes longer goes first
        const auto r = choose({{4, true}, {4, false}, {4, true}, {4, true}}, GB, 1000, p, s);
        check(r[1] == 1 && r[0] + r[2] + r[3] == 0, "not pinned before pinned");
    }
    {   // a whole layer: both sides end together, and no fixed k does better
        std::vector<Item> it;
        for (int i = 0; i < 300; ++i) it.push_back({1 + (i * i) % 97, i % 4 != 3});
        const auto r = choose(it, GB, 1000, p, s);
        auto wall = [&](const std::vector<char> & x) {
            double b = 0, c = 0;
            for (size_t i = 0; i < it.size(); ++i) {
                if (x[i]) c += 0.2 * it[i].rows;
                else b += it[i].pinned ? 0.4 : 0.4 * kUnpinned;
            }
            return std::max(b, c);
        };
        double best = 1e9;
        for (int k = 0; k < 100; ++k) {
            std::vector<char> x;
            for (const Item & e : it) x.push_back(e.rows <= k);
            best = std::min(best, wall(x));
        }
        check(wall(r) <= best * 1.01, "a fixed k is better");
        check(wall(r) < wall(std::vector<char>(it.size(), 0)), "worse than all copies");
        Cpu slow = p;
        slow.row_ms[1] = 50;
        int n = 0;
        for (char c : choose(it, GB, 1000, slow, s)) n += c;
        check(n <= 2, "a very slow processor still got work");
        check(choose(it, GB, 1000, p, s) == r, "the same input, another split");
    }
    {   // learning: towards the measured speed, a rate for each kind of layer, nonsense left out or bounded
        Cpu q;
        Bus b;
        for (int i = 0; i < 60; ++i) q.took(2000, 500, 500 * 0.3);
        check(std::fabs(q.row_ms[1] - 0.3) < 0.01 && q.row_ms[0] == kRowMs[0], "the processor's rate");
        for (int i = 0; i < 60; ++i) b.took(1.0, 1.0, (1 + kUnpinned) * 60);
        check(std::fabs(b.gb_ms - 60) < 0.5, "the bus's rate");
        const Cpu q0 = q;
        const Bus b0 = b;
        q.took(2000, 3, 100);
        q.took(2000, 500, 0);
        q.took(2000, 500, NAN);
        b.took(0, 0, 5);
        b.took(1, 0, -1);
        check(q.row_ms[1] == q0.row_ms[1] && b.gb_ms == b0.gb_ms, "nonsense was learned");
        q.took(2000, 100, 1e9);
        b.took(1, 0, 1e9);
        check(q.row_ms[1] < 1.0 && b.gb_ms < 150, "one outlier moved a rate too far");
    }
    {   // rated far too slow by bad layers, the processor gets work again, and a good rate does not drift
        std::vector<Item> it(100, Item{2, true});
        Cpu q;
        for (int i = 0; i < 20; ++i) q.took(135, 100, 1e9);
        int n = 0;
        for (int layer = 0; layer < 200 && n < kLearnRows; ++layer) {
            q.idle(135);
            n = 0;
            for (char c : choose(it, GB, 135, q, s)) n += 2 * c;
        }
        check(n >= kLearnRows, "a processor rated too slow stays without work");
        Cpu fast;
        for (int i = 0; i < 60; ++i) fast.took(135, 100, 10);
        const double r = fast.row_ms[0];
        fast.idle(135);
        check(fast.row_ms[0] == r, "a fast rate drifted");
    }
    {   // STRATA_STAGE_AHEAD: what is on its way already stays on the card, and the rest is shared as if it were not there
        const Cpu p;
        const Bus s;
        check(choose({{1, true, true}}, GB, 1000, p, s)[0] == 0, "one expert sent already");
        std::vector<Item> all, rest;
        for (int i = 0; i < 40; ++i) {
            const Item e{1 + i % 9, i % 5 != 0, i % 2 == 0};
            all.push_back(e);
            if (!e.sent) rest.push_back(e);
        }
        const auto a = choose(all, GB, 1000, p, s), r = choose(rest, GB, 1000, p, s);
        size_t k = 0;
        bool same = true;
        for (size_t i = 0; i < all.size(); ++i) same = same && (all[i].sent ? !a[i] : a[i] == r[k++]);
        check(same && k == rest.size(), "experts sent already change the others' share");
    }
    std::printf(bad ? "%d FAILED\n" : "test_ds41_prompt_share: all passed\n", bad);
    return bad != 0;
}
