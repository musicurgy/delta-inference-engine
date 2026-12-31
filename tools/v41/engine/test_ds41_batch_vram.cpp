// ds41_batch_vram.hpp: the width rule and its inverse agree, and the kept cache's top-up reaches the width whatever part of
// the freed VRAM went elsewhere.  Pure CPU, no model.
#include "ds41_batch_vram.hpp"

#include <cstdio>
#include <random>

namespace bv = ds41_batch_vram;

int main() {
    std::mt19937_64 rng(11);
    auto rnd = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    long bad = 0, split_before = 0, split_after = 0, topups = 0;
    const double q = 128 * bv::kMiB, seg = 64 * bv::kMiB;
    auto quant = [&](double x) { return (double) ((int64_t) x / (int64_t) q * (int64_t) q); };
    for (int i = 0; i < 200000; ++i) {
        bv::Rule r;
        r.graph_bytes = i % 3 ? 0.6 * bv::kGiB : rnd(0.5, 9.0) * bv::kGiB;
        r.graph = i % 7 != 0;
        r.margin = rnd(0.3, 3.0) * bv::kGiB;
        const int b = 513 + (int) (rng() % 12000);
        const double n = bv::need(r, b);
        if (bv::fit(r, n) < b) ++bad;                          // the inverse is enough ...
        if (bv::fit(r, n - 3 * bv::kMiB) >= b + 1) ++bad;      // ... and not generous
        // a kept cache: the first reserve (the line + one quant step + one segment), a freed amount up to a segment short, and
        // up to 200 MiB that another program or the driver took between the two readings
        double free = rnd(0, 700) * bv::kMiB;
        const double first = bv::kLineGib * bv::kGiB + r.mib_line * bv::kMiB * b + r.margin + q + seg;
        auto shrink = [&](double want) {
            const double deficit = want - quant(free);
            if (deficit > 0) free += deficit - rnd(0, 1) * seg;
        };
        shrink(first);
        free -= rnd(0, 200) * bv::kMiB;
        if (bv::fit(r, quant(free)) < b) {
            ++split_before;
            ++topups;
            shrink(bv::need(r, b) + q + seg);
            if (bv::fit(r, quant(free)) < b) ++split_after;
        }
    }
    // the logged case: a 567-token turn, margin 0.6 GiB, 5.38 GiB free -> 512 of the 567; 5.62 GiB -> 781
    bv::Rule r;
    r.graph_bytes = 0.6 * bv::kGiB;
    r.margin = 0.6 * bv::kGiB;
    if (bv::fit(r, 5504 * bv::kMiB) != 512 || bv::fit(r, 5760 * bv::kMiB) != 781) ++bad;
    // STRATA_KEEP_COUNT: every traced turn (rows, GiB used with 1 GiB halves and a 0.6 GiB graph) leaves 1 GiB free and more, for any
    // context's graph; it never asks for more than the rule it replaces; the first reserve gives the whole turn's width
    {
        const double S = 2 * (bv::kGiB + bv::kMiB), Q = 0.55 * bv::kGiB;
        const double seen[][2] = { { 383, 3.28 }, { 462, 3.40 }, { 1043, 3.89 }, { 1327, 4.08 }, { 1680, 4.36 }, { 2181, 4.82 }, { 3017, 5.37 }, { 4476, 6.47 }, { 5327, 7.12 }, { 6076, 7.69 } };
        int counted = 0;
        for (double g = 0.4; g < 9; g += 0.2)
            for (double half : { 1024.0, 256.0, 64.0 })
                for (double margin : { 0.3, 0.6, 2.0, 3.0 }) {
                    bv::Rule today;
                    today.graph_bytes = g * bv::kGiB;
                    today.margin = margin * bv::kGiB;
                    const double s = 2 * (half + 1) * bv::kMiB;
                    for (const auto & t : seen) {
                        const bv::Rule k = bv::kept_rule(today, (int) t[0], s, Q, g * bv::kGiB);
                        const double n = bv::need(k, (int) t[0]), used = (t[1] + std::max(0.0, g - 0.6)) * bv::kGiB - (S - s);
                        if (n > bv::need(today, (int) t[0])) ++bad;
                        if (k.graph) continue;   // today's rule asks for less
                        ++counted;
                        if (n - used < bv::kKeptFree) ++bad;
                    }
                    for (int b = 513; b < 12000; b += 97) {
                        const bv::Rule k = bv::kept_rule(today, b, s, Q, g * bv::kGiB);
                        if (bv::fit(k, quant(bv::need(k, b) + q + seg)) < b) ++bad;
                    }
                }
        if (counted < 1000) ++bad;
    }
    // the drafter rule.  15.12 GiB free without the drafter: 11,021 columns; its 2.67 GiB leave 8,140 (margin 0.6 GiB)
    {
        bv::Rule d;
        d.graph_bytes = 1.16 * bv::kGiB;
        d.margin = 0.6 * bv::kGiB;
        const int wo = bv::fit(d, 15.12 * bv::kGiB), wi = bv::fit(d, (15.12 - 2.67) * bv::kGiB);
        if (wo < 11000 || wo > 11030 || wi < 8100 || wi > 8160) ++bad;
        bv::Cut c;
        c.seed = true;
        if (!bv::keep_drafter(c, 1, 4096, 16384, wi, wo, 1000) || !bv::keep_drafter(c, 1, 7000, 16384, wi, wo, 1000)) ++bad;
        if (bv::keep_drafter(c, 1, 8196, 16384, wi, wo, 1000) || bv::keep_drafter(c, 2, 8196, 16384, wi, wo, 1000)) ++bad;   // one batch -> two
        if (bv::keep_drafter(c, 1, 12000, 16384, wi, wo, 1000) || !bv::keep_drafter(c, 2, 12000, 16384, wi, wo, 1000)) ++bad;   // two either way
        if (bv::keep_drafter(c, 0, 4096, 16384, wi, wo, 1000) || bv::keep_drafter(c, 1, 7000, 4096, wi, wo, 1000)) ++bad;
        if (bv::keep_drafter(c, 2, 4096, 16384, 1200, wo, 1000)) ++bad;   // hardly any room beside it
        // the cuts: every row once, the last wide batch holds the replay window, more room never costs a batch
        bv::Cut w;
        w.wide = true;
        w.replay = 2560;
        if (bv::batches(w, 20000, 16896) != 2 || bv::batches(w, 16896, 16896) != 1 || bv::batches(c, 8193, 8192) != 2) ++bad;
        for (int i = 0; i < 100000; ++i) {
            bv::Cut x;
            x.wide = rng() & 1;
            x.replay = rng() & 1 ? 128 : 2560;
            x.seed = rng() & 1;
            const int n = 2 + (int) (rng() % 60000), pb = 16384 << (rng() % 2);
            const int cw = (int) (rng() % 20000), co = cw + (int) (rng() % 9000), mode = (int) (rng() % 3), sp = (int) (rng() % 1500);
            if (!bv::keep_drafter(x, mode, n, pb, cw, co, sp)) continue;
            // the width the turn then gets (no spare taken off) needs no more batches than the freed card's
            if (bv::batches(x, n, std::min(pb, cw)) > bv::batches(x, n, std::min(pb, std::max(x.sub, co)))) ++bad;
            if (mode == 1 && bv::batches(x, n, std::min(pb, cw)) != 1) ++bad;
        }
    }
    std::printf("batch vram: %ld wrong; %ld of 200000 short after the first reserve, %ld after the top-up\n", bad, split_before, split_after);
    return bad == 0 && split_before > 0 && split_after == 0 ? 0 : 1;
}
