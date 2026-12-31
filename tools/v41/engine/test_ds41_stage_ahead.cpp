// test_ds41_stage_ahead.cpp - STRATA_STAGE_AHEAD's plan against a memory model: whatever was predicted and however much of it was
// copied, every slot must hold its expert's bytes when its batch is computed.  No GPU, no model.
#include "ds41_stage_ahead.hpp"
#include <cstdio>
#include <random>

using namespace strata::v41::stage_ahead;

int main() {
    std::mt19937 rng(7);
    auto R = [&](int a, int b) { return (int) (rng() % (unsigned) (b - a + 1)) + a; };
    long used = 0, placed = 0, streamed = 0;
    for (int t = 0; t < 20000; ++t) {
        const int NX = R(1, 60), half = R(1, 9), region = R(0, 20);
        std::vector<uint8_t> ram((size_t) NX + 1);
        std::vector<Item> list;
        std::vector<int32_t> real;
        for (int e = 0; e < NX; ++e) {
            const bool pred = R(0, 9) > 0;          // not predicted: it was on the card then
            if (pred) list.push_back({ e, R(0, 3) ? &ram[(size_t) e] : nullptr });
            if (R(0, 9) > (pred ? 1 : 7)) real.push_back(e);
        }
        Plan p;
        p.make(3, list, NX, half, region, 1);
        std::vector<int> slot((size_t) (2 * half), -1), reg((size_t) region + 1, -1);
        const int spans = R(1, 12), stop = R(0, 3) ? spans : R(0, spans);     // the routing may come before all are queued
        for (int s = 0; p.open() && s < stop; ++s)
            for (size_t k = p.step(spans - s, (size_t) R(1, 8)); k > 0; --k) {
                const Put& x = p.put[p.sent++];
                (x.at >= 0 ? reg[(size_t) x.at] : slot[(size_t) x.pos]) = x.e;
            }
        const int moved = R(0, 5) ? -1 : R(0, NX - 1);      // this expert's RAM changed hands: it may not be used
        for (size_t b0 = 0, b = 0; b0 < real.size(); b0 += (size_t) half, ++b) {
            const size_t h = b % 2 * (size_t) half, b1 = std::min(real.size(), b0 + (size_t) half);
            for (size_t i = b0; i < b1; ++i) {
                const int32_t e = real[i];
                const int j = p.open() ? p.take(e, (int64_t) i, e == moved ? &ram[(size_t) NX] : &ram[(size_t) e]) : -1;
                int& to = slot[h + i - b0];
                if (j < 0) { to = e; ++streamed; continue; }
                if (e == moved) { std::printf("FAIL: a moved expert was used (case %d)\n", t); return 1; }
                ++used;
                if (p.in_place(j, (int64_t) i)) { ++placed; continue; }      // nothing is copied: the slot must hold it
                const Put& x = p.put[(size_t) j];
                to = x.at >= 0 ? reg[(size_t) x.at] : slot[(size_t) x.pos];
            }
            for (size_t i = b0; i < b1; ++i)
                if (slot[h + i - b0] != real[i]) { std::printf("FAIL: case %d batch %zu slot %zu holds %d, not %d\n", t, b, i - b0, slot[h + i - b0], real[i]); return 1; }
        }
    }
    Plan p;
    p.make(1, { { 0, nullptr } }, 4, 2, 0, 1);
    if (p.open() || p.left() != 0 || p.take(0, 0, nullptr) >= 0) { std::printf("FAIL: an empty plan is open\n"); return 1; }
    if (used < 1000 || placed < 1000 || streamed < 1000) { std::printf("FAIL: too little was tried (%ld %ld %ld)\n", used, placed, streamed); return 1; }
    std::printf("test_ds41_stage_ahead: PASS (%ld used, %ld of them in place, %ld streamed)\n", used, placed, streamed);
    return 0;
}
