// test_ds41_fewrow - STRATA_FEWROW_IL's hand-over (ds41_fewrow.hpp) without a card: which products it takes, that the
// scratch is never overrun, and that a failing kernel gives the product back.  The kernels here are stand-ins; the real
// ones are compared in bench_ds41_fewrow.
#include "ds41_fewrow.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

static int g_quant = 0, g_inter = 0, g_prod = 0, g_bad = 0;
static bool g_throw = false;
static char * g_lo = nullptr, * g_hi = nullptr;   // the scratch
static void inside(const void * p, size_t n) { if ((char *) p < g_lo || (char *) p + n > g_hi) { ++g_bad; std::printf("outside the scratch\n"); } }
static size_t il_bytes(int n_in, int nc) { return (size_t) (n_in / 32) * (nc <= 2 ? 2 : 4) * (32 + 32 + 4); }

namespace strata::kernels {
std::size_t native_q8_1_bytes(int n_in, int ncols) { return (size_t) (n_in / 32) * 36 * ncols; }
std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return il_bytes(n_in, ncols); }
bool native_mmvq_il_supported(int type, int ncols, int n_out) { return type == 13 && ncols <= 4 && n_out >= 4096; }
void quantize_q8_1_rows(const float *, int64_t rows, int64_t cols, void * y, void *) { ++g_quant; inside(y, native_q8_1_bytes((int) cols, (int) rows)); }
void native_q8_1_interleave(const void *, void * il, int n_in, int ncols, void *) { ++g_inter; inside(il, il_bytes(n_in, ncols)); }
void native_mmvq_il(int, const void *, const void *, const void *, float *, int, int, int, void *) { ++g_prod; if (g_throw) throw std::runtime_error("no"); }
}

typedef bool (*fn_t)(int, const void *, const float *, const void *, float *, int, int, int, void *, size_t, void *);
static fn_t g_set = nullptr;
static bool g_has = true;
static void set_fn(fn_t f) { g_set = f; }
extern "C" {
ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t b) { return (ggml_backend_dev_t) b; }
ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t d) { return (ggml_backend_reg_t) d; }
void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t, const char *) { return g_has ? (void *) set_fn : nullptr; }
}

int main() {
    auto check = [](const char * what, bool ok) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); g_bad += !ok; };
    ggml_backend_t be = (ggml_backend_t) &g_quant;
    check("no backend", !ds41_fewrow::install(nullptr));
    g_has = false; check("a ggml without the hook", !ds41_fewrow::install(be) && !g_set);
    g_has = true;  check("installed", ds41_fewrow::install(be) && g_set == &ds41_fewrow::run);
    float x = 0, y = 0;
    for (int n_in : { 1280, 2304, 4096, 5120, 6144, 8192 })
        for (int nc = 1; nc <= 6; ++nc) {
            std::vector<char> s((size_t) 2 * 4 * (n_in / 32) * 64);   // what the ggml side hands over (mmvq.cu)
            g_lo = s.data(); g_hi = g_lo + s.size();
            for (int have = 0; have < 2; ++have) {                    // have: ggml's q8_1 image has no padding and is reused
                g_quant = g_inter = g_prod = 0;
                const bool took = g_set(13, &x, &x, have ? &y : nullptr, &y, n_in, 8192, nc, s.data(), s.size(), nullptr);
                const bool want = nc >= 2 && nc <= 4;
                if (took != want || g_prod != want || g_inter != want || g_quant != (want && !have)) { check("which products are taken", false); std::printf("  %d x %d have %d\n", n_in, nc, have); }
            }
        }
    std::vector<char> s(1 << 20);
    g_lo = s.data(); g_hi = g_lo + s.size();
    auto go = [&](int type, int n_in, int n_out, size_t bytes) { return g_set(type, &x, &x, nullptr, &y, n_in, n_out, 3, s.data(), bytes, nullptr); };
    check("a type or height outside the table stays with ggml", !go(8, 4096, 8192, s.size()) && !go(13, 4096, 1024, s.size()));
    check("rows that are not whole blocks stay with ggml", !go(13, 4100, 8192, s.size()) && !go(13, 0, 8192, s.size()));
    check("too little scratch stays with ggml", !go(13, 4096, 8192, 1000));
    const long long n = ds41_fewrow::taken();
    g_throw = true;  check("a failing kernel gives the product back", !go(13, 4096, 8192, s.size()));
    g_throw = false; check("... and is not tried again", !go(13, 4096, 8192, s.size()) && ds41_fewrow::taken() == n);
    check("taken back", ds41_fewrow::install(be, false) && !g_set);
    std::printf(g_bad ? "FAILED\n" : "all passed\n");
    return g_bad != 0;
}
