// test_ds41_last_layer - which rows of a prompt batch run the last layer's experts (ds41_last_layer.hpp).  CPU only,
// header only.
//   test_ds41_last_layer
// A small model of the prompt read (ds41_generate.cpp feed()): a prompt cut into batches, the enc-skip cut in the last
// ones, 40 layers.  Checked: off is the old rule; on, every layer but the last runs the rows it ran, and the last layer
// runs exactly the prompt's last row, once.
#include "ds41_last_layer.hpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace strata::v41;

static int n_bad = 0;
#define CHECK(x) do { if (!(x)) { if (++n_bad < 20) std::printf("FAILED line %d: %s\n", __LINE__, #x); } } while (0)

int main() {
    auto on = [](const char * v) {
        return last_layer::parse([&](const char * k) { return std::string(k) == "STRATA_LAST_LAYER_SKIP" ? v : (const char *) nullptr; });
    };
    CHECK(!on(nullptr) && !on("") && !on("0") && !on("x") && on("1"));

    CHECK(last_layer::first_col(true, 39, 40, 384, 567, true) == 566);
    CHECK(last_layer::first_col(true, 39, 40, 384, 567, false) == 567);   // not the prompt's last batch: no row
    CHECK(last_layer::first_col(true, 38, 40, 384, 567, true) == 384);
    CHECK(last_layer::first_col(false, 39, 40, 384, 567, true) == 384);
    CHECK(last_layer::first_col(true, 39, 40, 567, 567, false) == 567);   // a batch before the replay runs nothing there
    CHECK(last_layer::first_col(true, 39, 40, 0, 1, true) == 0);

    std::mt19937 rng(11);
    auto pick = [&](int a, int b) { return a + (int) (rng() % (unsigned) (b - a + 1)); };
    const int L = 40, CL = 20;
    for (int i = 0; i < 300; ++i) {
        const int n = pick(2, 5000), cap = pick(2, 3000), replay = i % 3 ? 128 + pick(0, 63) : n;
        for (bool skip : { false, true }) {
            std::vector<int> ran((size_t) (n * L), 0);
            for (int c0 = 0; c0 < n; ) {
                const int B = std::min(cap, n - c0), cut = std::max(0, std::min(B, n - replay - c0));
                for (int l = 0; l < L; ++l) {
                    const int d0 = cut > 0 && l >= CL ? cut : 0, e0 = last_layer::first_col(skip, l, L, d0, B, c0 + B == n);
                    CHECK(e0 >= d0 && e0 <= B);
                    for (int s = e0; s < B; ++s) ++ran[(size_t) ((c0 + s) * L + l)];
                }
                c0 += B;
            }
            bool ok = true;
            for (int t = 0; t < n; ++t)
                for (int l = 0; l < L; ++l) {
                    const bool replayed = l < CL || t >= n - replay;
                    ok = ok && ran[(size_t) (t * L + l)] == (skip && l == L - 1 ? t == n - 1 : replayed);
                }
            CHECK(ok);
        }
    }
    std::printf(n_bad ? "%d FAILED\n" : "test_ds41_last_layer: ok\n", n_bad);
    return n_bad ? 1 : 0;
}
