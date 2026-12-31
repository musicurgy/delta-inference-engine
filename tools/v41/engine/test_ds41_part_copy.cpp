// STRATA_FG_PART_DMA next to STRATA_D3_DMA_EARLY (ds41_part_copy.hpp) on the CPU, no model: every part is copied once, never
// before it is home, in few copies - with single steps, then with reader threads and the wait the engine uses.
#include "ds41_part_copy.hpp"

#include <cstdio>
#include <random>
#include <thread>
#include <utility>
#include <vector>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { if (bad++ < 10) std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
    using namespace ds41_parts;
    using Runs = std::vector<std::pair<int, int>>;
    auto look = [](Blob& b) { Runs r; send(b, [&](int p, int q) { r.push_back({ p, q }); }); return r; };
    {
        std::vector<std::atomic<int>> h(8);
        for (auto& x : h) x = 0;
        Blob b{ h.data(), 8 };
        CHECK(look(b).empty() && !b.done());
        h[3] = 1;
        CHECK(look(b).empty());                          // one part of eight: wait for more
        h[4] = 1; h[7] = 1;
        CHECK((look(b) == Runs{ { 3, 5 }, { 7, 8 } }));  // neighbours in one copy
        CHECK(look(b).empty());                          // nothing twice
        h[0] = h[1] = h[2] = h[5] = 1;
        CHECK((look(b) == Runs{ { 0, 3 }, { 5, 6 } }) && !b.done());
        h[6] = 1;
        CHECK((look(b) == Runs{ { 6, 7 } }) && b.done());   // the last part goes alone
        CHECK(look(b).empty());
    }
    for (int parts : { 1, 2, 3, 64 }) {                  // all home at once: one copy
        std::vector<std::atomic<int>> h((size_t) parts);
        for (auto& x : h) x = 1;
        Blob b{ h.data(), parts };
        CHECK((look(b) == Runs{ { 0, parts } }) && b.done());
    }
    // readers against the copying thread: `total` counts parts home, the copier sleeps on it when a look sent nothing
    std::mt19937 rng(1);
    for (int round = 0; round < 300; ++round) {
        const int nb = 1 + (int) (rng() % 5), parts = 1 + (int) (rng() % 32), n = nb * parts;
        std::vector<std::atomic<int>> h((size_t) n);
        for (auto& x : h) x = 0;
        std::vector<int> from((size_t) n, 0), to((size_t) n, 0);
        std::atomic<int> total{ 0 }, nx{ 0 };
        std::vector<std::thread> th;
        for (int t = 0; t < 6; ++t)
            th.emplace_back([&]() {
                for (int r; (r = nx.fetch_add(1)) < n;) {
                    if ((r * 7 + round) % 5 == 0) std::this_thread::yield();
                    from[(size_t) r] = r + 1;
                    h[(size_t) r].store(1, std::memory_order_release);
                    total.fetch_add(1, std::memory_order_release);
                    total.notify_one();
                }
            });
        std::vector<Blob> bl((size_t) nb);
        for (int i = 0; i < nb; ++i) { bl[(size_t) i].home = &h[(size_t) (i * parts)]; bl[(size_t) i].parts = parts; }
        for (int left = nb; left > 0;) {
            const int seen = total.load(std::memory_order_acquire);
            bool any = false;
            for (int i = 0; i < nb; ++i) {
                Blob& b = bl[(size_t) i];
                if (b.done() || !send(b, [&](int p, int q) {
                        for (int k = i * parts + p; k < i * parts + q; ++k) { CHECK(to[(size_t) k] == 0); to[(size_t) k] = from[(size_t) k]; }
                    })) continue;
                any = true;
                if (b.done()) --left;
            }
            if (!any && left > 0) total.wait(seen, std::memory_order_acquire);
        }
        for (auto& t : th) t.join();
        for (int r = 0; r < n; ++r) CHECK(to[(size_t) r] == r + 1);
    }
    std::printf(bad ? "FAILED: %d checks\n" : "ds41_part_copy: all ok\n", bad);
    return bad != 0;
}
