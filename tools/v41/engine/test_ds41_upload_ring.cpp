// ds41_upload_ring.hpp: every byte of a scattered source reaches its place on the device once, whatever the segment sizes,
// and no slot is refilled while the device may still read it.  The device here is the worst one allowed: it copies only
// when it is waited for.  Pure CPU, no model.
#include "ds41_upload_ring.hpp"

#include <cstdio>
#include <random>

namespace ur = ds41_upload_ring;

int main() {
    std::mt19937_64 rng(7);
    auto pick = [&](size_t a, size_t b) { return a + (size_t) (rng() % (b - a + 1)); };
    long bad = 0, chunks = 0, copies = 0;
    for (int it = 0; it < 400; ++it) {
        const size_t chunk = it % 5 == 0 ? pick(1, 300) : 256 * pick(1, 64);
        const int slots = (int) pick(1, 8), workers = (int) pick(0, 6);
        const int nt = (int) pick(0, 12);
        std::vector<std::vector<uint8_t>> src((size_t) nt), dst((size_t) nt), want((size_t) nt);
        std::vector<ur::Seg> segs;
        size_t total = 0;
        for (int t = 0; t < nt; ++t) {
            // a tensor of k units taken from scattered places of the source (the kept experts), or one plain block
            const size_t unit = pick(1, 5000), k = pick(1, 9), nsrc = k + pick(0, 9);
            src[(size_t) t].resize(unit * nsrc);
            for (auto & x : src[(size_t) t]) x = (uint8_t) rng();
            size_t at = pick(0, nsrc - k);
            for (size_t i = 0; i < k; ++i) {
                const uint8_t * p = src[(size_t) t].data() + at * unit;
                segs.push_back({ t, i * unit, p, unit });
                want[(size_t) t].insert(want[(size_t) t].end(), p, p + unit);
                if (at + (k - i) < nsrc && (rng() & 1)) ++at;
                ++at;
            }
            dst[(size_t) t].assign(unit * k, 0xEE);
            total += unit * k;
        }
        for (const auto & c : ur::plan(segs, chunk)) {
            size_t end = 0;
            for (const auto & p : c) { if (p.at < end || p.n == 0) ++bad; end = p.at + p.n; }
            if (c.empty() || end > chunk) ++bad;
        }
        std::vector<uint8_t> ring(chunk * (size_t) slots);
        struct Op { int t; size_t off; const uint8_t * p; size_t n; };
        std::vector<Op> queue;
        std::vector<size_t> marks((size_t) slots, 0);   // queue length at the slot's mark
        size_t ran = 0;
        const ur::Stats st = ur::run(segs, ring.data(), chunk, slots, workers,
            [&](int t, size_t off, const uint8_t * p, size_t n) { queue.push_back({ t, off, p, n }); },
            [&](int s) { marks[(size_t) s] = queue.size(); },
            [&](int s) {
                for (; ran < marks[(size_t) s]; ++ran) {
                    const Op & o = queue[ran];
                    std::memcpy(dst[(size_t) o.t].data() + o.off, o.p, o.n);
                }
            });
        if (ran != queue.size() || st.bytes != total || dst != want) ++bad;
        chunks += (long) st.chunks;
        copies += (long) queue.size();
    }
    std::printf("upload ring: %ld wrong; 400 plans, %ld chunks, %ld device copies\n", bad, chunks, copies);
    return bad == 0 ? 0 : 1;
}
