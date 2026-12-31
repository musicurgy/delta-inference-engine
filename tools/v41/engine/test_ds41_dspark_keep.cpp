// The drafter's read-ahead (ds41_dspark_keep.hpp) on the CPU, no model: it pages in the bytes the load reads - every one of
// them, and no expert the load leaves out.
#include "ds41_dspark_keep.hpp"

#include <random>
#include <set>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace dk = ds41_dspark_keep;

int main() {
    CHECK(dk::part_of("mtp.0.ffn.experts.w1.weight") == 1 && dk::part_of("mtp.2.ffn.gate.weight") == 2);
    CHECK(dk::part_of("mtp.1.ffn.gate.bias") == 3 && dk::part_of("mtp.1.attn.q.weight") == 0 && dk::part_of("output.weight") == 0);
    CHECK(dk::block_of("mtp.2.ffn.gate.bias") == 2 && dk::block_of("output.weight") == -1);

    dk::Keep keep;
    std::string e;
    CHECK(dk::read(nullptr, 3, keep, e) && keep.empty());
    CHECK(!dk::read("nofile.txt:4", 3, keep, e) && !dk::read("nocolon", 3, keep, e));
    const char * path = "test_ds41_dspark_keep.tmp";
    if (FILE * f = std::fopen(path, "w")) { std::fputs("5 1 9 0 9 2\n1 2 3 4 5 6\n\n6 5 4 3 2 1\n", f); std::fclose(f); }
    CHECK(dk::read((std::string(path) + ":4,3").c_str(), 3, keep, e) && keep.size() == 3);
    CHECK((keep == dk::Keep{ { 0, 2, 4, 5 }, { 3, 4, 5 }, { 0, 1, 2 } }));
    CHECK(!dk::read((std::string(path) + ":2").c_str(), 3, keep, e) && !dk::read((std::string(path) + ":7").c_str(), 3, keep, e));
    std::remove(path);

    std::mt19937 rng(3);
    const uintptr_t PG = 4096;
    for (int it = 0; it < 300; ++it) {
        const int ne = 16;
        const uint64_t unit = 1 + rng() % 60000, chunk = (1 + rng() % 40) * PG;
        const uintptr_t base = 1000000 + rng() % 100000;
        std::vector<int32_t> k;
        for (int i = 0; i < ne; ++i) if (rng() % 2) k.push_back(i);
        std::vector<dk::Span> s;
        dk::add(s, base, unit * ne, &k, unit);
        dk::add(s, base + unit * ne + 50000, 7000, nullptr, 0);   // a tensor that is never cut
        const std::vector<dk::Span> want = s;
        std::set<uintptr_t> need, got;
        for (const auto & x : want) for (uintptr_t p = x.a / PG; p <= (x.b - 1) / PG; ++p) need.insert(p);
        for (const auto & g : dk::groups(s, PG, chunk)) {
            uint64_t n = 0;
            for (const auto & x : g) {
                CHECK(x.a % PG == 0 && x.b % PG == 0 && x.a < x.b);
                n += x.b - x.a;
                for (uintptr_t p = x.a / PG; p < x.b / PG; ++p) CHECK(got.insert(p).second);   // each page once
            }
            CHECK(n > 0 && n <= chunk);
        }
        CHECK(got == need);
    }
    // the 1214 drafter's shape: 112 / 80 / 48 of 128 experts a block (2.87 of 4.19 GB with the parts that are never cut)
    std::vector<dk::Span> s;
    uint64_t all = 0, paged = 0;
    const uint64_t unit = 3041280;
    for (int b = 0; b < 3; ++b) {
        std::vector<int32_t> k;
        for (int i = 0; i < (b == 0 ? 112 : b == 1 ? 80 : 48); ++i) k.push_back(i * 8 / 7);   // gaps, and one run where they touch
        dk::add(s, (uintptr_t) (4096 + b * 128 * unit), 128 * unit, &k, unit);
        all += 128 * unit;
    }
    for (const auto & g : dk::groups(s, PG, 32 << 20)) for (const auto & x : g) paged += x.b - x.a;
    CHECK(paged >= 240 * unit && paged < all * 65 / 100);   // 240 of 384 experts, and the page edges
    // a list that does not fit the tensor pages in all of it
    const std::vector<int32_t> wrong = { 1, 99 };
    s.clear();
    dk::add(s, 8192, 40960, &wrong, 4096);
    CHECK(s.size() == 1 && s[0].b - s[0].a == 40960);
    std::printf(bad ? "test_ds41_dspark_keep: %d FAILED\n" : "test_ds41_dspark_keep: PASS\n", bad);
    return bad != 0;
}
