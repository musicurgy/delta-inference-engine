// test_ds41_hostscan [--rows FILE] [--bench-only] - CPU unit test + microbenchmark of STRATA_HOST_SIMD (ds41_hostscan.hpp).
// Every AVX2 scan is compared with the plain loop it stands in for, bit for bit, on random rows and on rows with ties,
// NaN, infinities, signed zeros and values over 1.  --rows FILE: also on recorded cumulative rows (raw float32, 129,280 a
// row).  Then the cost of both on 129,280 entries, warm and with the row flushed from the CPU's caches (as after a DMA).
// Exit 0 = every comparison equal (or no AVX2 here: nothing to test).  No GPU, no model.
#include "ds41_hostscan.hpp"
#include "ds41_lgate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(DS41_HOSTSCAN_X86)
int main() { std::printf("test_ds41_hostscan: not an x64 build, nothing to test\n"); return 0; }
#else
namespace {

constexpr int kV = 129280;
long g_bad = 0, g_n = 0;
volatile double g_sink = 0.0;
std::mt19937_64 rng(20240607);

double uni() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
void check(bool ok, const char * what, int V, int kind) {
    ++g_n;
    if (ok) return;
    if (++g_bad <= 20) std::printf("  DIFFERS: %s, V %d, kind %d\n", what, V, kind);
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void flush(const void * p, size_t n) {
    for (size_t i = 0; i < n; i += 64) _mm_clflush((const char *) p + i);
    _mm_mfence();
}
template <class F> double median_ms(const void * p, size_t bytes, bool cold, F && f) {
    std::vector<double> t;
    for (int i = 0; i < 41; ++i) {
        if (cold) flush(p, bytes);
        const double t0 = now_ms();
        f();
        t.push_back(now_ms() - t0);
    }
    std::nth_element(t.begin(), t.begin() + 20, t.end());
    return t[20];
}
template <class A, class B> void bench(const char * what, const void * p, size_t bytes, A && plain, B && simd) {
    const double pw = median_ms(p, bytes, false, plain), pc = median_ms(p, bytes, true, plain);
    const double sw = median_ms(p, bytes, false, simd), sc = median_ms(p, bytes, true, simd);
    std::printf("%-44s plain %.4f / %.4f ms, AVX2 %.4f / %.4f ms (warm / cold): x%.1f / x%.1f\n", what, pw, pc, sw, sc,
                pw / std::max(sw, 1e-9), pc / std::max(sc, 1e-9));
}

// logits like the model's: a normal bulk and a few high ones
std::vector<float> logits_row(int V, double spread, int peaks, double top) {
    std::normal_distribution<double> N(0.0, 1.0);
    std::vector<float> r((size_t) V);
    for (float & x : r) x = (float) (spread * N(rng));
    for (int i = 0; i < peaks; ++i) r[(size_t) (rng() % (uint64_t) V)] = (float) (top + 3.0 * N(rng));
    return r;
}
// the drafter's row: softmax(logits / temp), summed up in float as the card does
std::vector<float> cdf_row(const std::vector<float> & lg, double temp) {
    const double mx = *std::max_element(lg.begin(), lg.end());
    double z = 0.0;
    for (float x : lg) z += std::exp((x - mx) / temp);
    std::vector<float> c(lg.size());
    float s = 0.0f;
    for (size_t i = 0; i < lg.size(); ++i) { s += (float) (std::exp((lg[i] - mx) / temp) / z); c[i] = s; }
    return c;
}

bool same(const ds41_lgate::SlotFeat & a, const ds41_lgate::SlotFeat & b) {
    return !std::memcmp(&a.q1, &b.q1, 8) && !std::memcmp(&a.margin, &b.margin, 8) && !std::memcmp(&a.H, &b.H, 8);
}
void check_cdf(const float * c, int V, int kind) {
    check(same(ds41_lgate::slot_features_plain(c, V), ds41_lgate::slot_features_avx2(c, V)), "slot_features", V, kind);
}
void test_cdf() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const int sizes[] = { 1, 2, 3, 7, 31, 32, 33, 34, 40, 41, 42, 100, 1000, 2049, 2050, 2057, 4099, 20001, kV };
    long one = 0, none = 0, many = 0;
    for (int V : sizes)
        for (int rep = 0; rep < (V > 5000 ? 24 : 200); ++rep) {
            const double temp[] = { 0.05, 0.2, 0.35, 0.5, 1.0, 3.0 };
            std::vector<float> c = cdf_row(logits_row(V, 2.2, 1 + (int) (rng() % 40), 8.0 + 10.0 * uni()), temp[rep % 6]);
            check_cdf(c.data(), V, 0);
            if (V == kV) {
                long h = 0;
                for (int x = 1; x < V; ++x) h += (double) c[(size_t) x] - c[(size_t) x - 1] > 1e-6;
                (h == 0 ? none : h == 1 ? one : many)++;
            }
            std::vector<float> e = c;
            for (int i = 0; i < 6; ++i) {   // broken rows: NaN, infinities, over 1, a step back
                const float odd[] = { nan, inf, -inf, 1.5f, 0.0f, -0.0f, 1.0f, (float) uni() };
                e[(size_t) (rng() % (uint64_t) V)] = odd[rng() % 8];
            }
            check_cdf(e.data(), V, 1);
            // exactly 0, 1 or 2 steps above 1e-6 at random places (the ends included), tiny steps elsewhere
            for (int hits = 0; hits <= 2; ++hits) {
                std::vector<double> q((size_t) V, 0.0);
                for (double & x : q) x = rng() % 3 ? 0.0 : 1e-7 * uni() * (V > 5000 ? 0.05 : 1.0);
                for (int h = 0; h < hits; ++h) q[(size_t) (rep % 4 == 0 ? 0 : rep % 4 == 1 ? V - 1 : (int) (rng() % (uint64_t) V))] = 0.3 + 0.1 * uni();
                double s = 0.0;
                for (int x = 0; x < V; ++x) { s += q[(size_t) x]; e[(size_t) x] = (float) s; }
                check_cdf(e.data(), V, 2 + hits);
            }
            // steps right at the 1e-6 limit
            float s = 0.0f;
            for (int x = 0; x < V; ++x) {
                if (rng() % 16 == 0) s += (float) (1e-6 * (1.0 + 1e-6 * (uni() - 0.5)));
                e[(size_t) x] = s;
            }
            check_cdf(e.data(), V, 5);
        }
    std::printf("draft rows of %d: %ld with several steps above 1e-6, %ld with one, %ld with none (besides the made-up ones)\n",
                kV, many, one, none);
}
void bench_cdf() {
    for (double temp : { 0.35, 0.1 }) {   // several candidates; one sure token
        std::vector<float> c;
        for (int j = 0; j < 5; ++j) {
            const std::vector<float> r = cdf_row(logits_row(kV, 2.2, temp < 0.2 ? 1 : 40, temp < 0.2 ? 22.0 : 12.0), temp);
            c.insert(c.end(), r.begin(), r.end());
        }
        auto run = [&](auto fn) { return [&, fn] { for (int j = 0; j < 5; ++j) g_sink = g_sink + fn(c.data() + (size_t) j * kV, kV).H; }; };
        bench(temp < 0.2 ? "slot_features, 5 slots (one sure token)" : "slot_features, 5 slots", c.data(), c.size() * 4,
              run(ds41_lgate::slot_features_plain), run(ds41_lgate::slot_features_avx2));
    }
}

// the plain loops of top_candidates (ds41_generate.cpp)
void block_max_plain(const float * row, int nb, int bs, float * out) {
    for (int b = 0; b < nb; ++b) {
        const float * r = row + (size_t) b * (size_t) bs;
        float m = -INFINITY;
        for (int j = 0; j < bs; ++j) m = r[j] > m ? r[j] : m;
        out[b] = m;
    }
}
int at_least_plain(const float * row, int n, float t, std::vector<int32_t> & out) {
    out.clear();
    for (int i = 0; i < n; ++i) {
        const float v = row[i];
        if (v >= t) out.push_back(i);
        else if (v != v) return -1;
    }
    return (int) out.size();
}
// logits with ties, NaN, infinities and signed zeros
std::vector<float> odd_logits(int V, int kind) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> r = logits_row(V, 2.2, 10, 12.0);
    if (kind == 1) for (float & x : r) x = (float) std::round(x * 2.0f) / 2.0f;   // ties everywhere
    if (kind == 2) r[(size_t) (rng() % (uint64_t) V)] = nan;
    if (kind == 3) for (int i = 0; i < 5; ++i) r[(size_t) (rng() % (uint64_t) V)] = i & 1 ? inf : -inf;
    if (kind == 4) for (float & x : r) x = rng() & 1 ? 0.0f : -0.0f;
    if (kind == 5) std::fill(r.begin(), r.end(), -inf);
    if (kind == 6) std::fill(r.begin(), r.end(), nan);
    return r;
}
void test_topk() {
    for (int V : { 8, 9, 100, 2048, 4097, 20001, kV })
        for (int rep = 0; rep < 70; ++rep) {
            const int kind = rep % 7;
            const std::vector<float> r = odd_logits(V, kind);
            for (int bs : { 8, 9, 15, 252 }) {
                const int nb = V / bs;
                if (nb < 1) continue;
                std::vector<float> a((size_t) nb), b((size_t) nb);
                block_max_plain(r.data(), nb, bs, a.data());
                ds41_hostscan::block_max_avx2(r.data(), nb, bs, b.data());
                bool eq = true;   // (as values: +0 and -0 make the same threshold)
                for (int i = 0; i < nb; ++i) eq = eq && a[(size_t) i] == b[(size_t) i];
                check(eq, "block_max", V, kind);
            }
            for (float t : { r[(size_t) (rng() % (uint64_t) V)], 6.0f, 0.0f, -0.0f, -INFINITY }) {
                const int n8 = V & ~7;
                std::vector<int32_t> a, b((size_t) n8);
                const int na = at_least_plain(r.data(), n8, t, a), n2 = ds41_hostscan::at_least_avx2(r.data(), 0, n8, t, b.data());
                check(na == n2 && (na <= 0 || !std::memcmp(a.data(), b.data(), (size_t) na * 4)), "at_least", V, kind);
            }
        }
}
void test_argmax() {
    for (int V : { 32, 33, 39, 40, 41, 63, 64, 65, 100, 2048, 4097, 20001, kV })
        for (int rep = 0; rep < 210; ++rep) {
            const int kind = rep % 7;
            std::vector<float> r = odd_logits(V, kind);
            if (rep % 3 == 0) {   // the maximum (and an equal one after it) at a chosen place, the ends included
                const int at = rep % 2 ? (int) (rng() % (uint64_t) V) : rep % 4 ? V - 1 : 0;
                r[(size_t) at] = 60.0f;
                r[(size_t) std::min<int>(V - 1, at + (int) (rng() % 40))] = 60.0f;
            }
            bool nan = false;
            for (float x : r) nan = nan || x != x;
            const int want = nan ? -1 : (int) (std::max_element(r.begin(), r.end()) - r.begin());
            check(ds41_hostscan::argmax_avx2(r.data(), V) == want, "argmax", V, kind);
        }
}
// the drafter's input: the mean of the 4 residual streams, dst += src / 4 (pass_v in ds41_generate.cpp)
volatile size_t g_hc = 4;   // (known at run time only, as in the engine)
void mean_plain(float * dst, const float * src, int64_t n, size_t HC) {
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i] / (float) HC;
}
void test_mean() {
    const float odd[] = { std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), 1e-45f, -3e-45f,
                          1.2e-38f, 3.4e38f, -0.0f, 0.0f };
    for (int rep = 0; rep < 400; ++rep) {
        const int n = 8 * (1 + (int) (rng() % 640));
        const std::vector<float> x = logits_row(4 * n, rep % 5 == 0 ? 1e-41 : 30.0, 3, 90000.0);
        std::vector<float> src = x, a((size_t) n, 0.0f), b((size_t) n, 0.0f);
        if (rep % 2) for (int i = 0; i < 12; ++i) src[(size_t) (rng() % src.size())] = odd[rng() % 8];
        for (int h = 0; h < 4; ++h) {
            mean_plain(a.data(), src.data() + (size_t) h * n, n, g_hc);
            ds41_hostscan::add_scaled_avx2(b.data(), src.data() + (size_t) h * n, n, 0.25f);
        }
        bool eq = true;   // (inf - inf: a NaN on both sides)
        for (int i = 0; i < n; ++i)
            eq = eq && (!std::memcmp(&a[(size_t) i], &b[(size_t) i], 4) || (a[(size_t) i] != a[(size_t) i] && b[(size_t) i] != b[(size_t) i]));
        check(eq, "stream mean", n, rep % 5);
    }
}
// the route bias of 40 layers x 384 experts (apply_bias in ds41_generate.cpp): a call per expert against one row read
struct Tier {
    static constexpr int NL = 40, NE = 384;
    std::vector<int32_t> vram, arena;
#if defined(_MSC_VER)
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    bool has(const std::vector<int32_t> & v, int64_t l, int64_t e) const {
        return l >= 0 && l < NL && e >= 0 && e < NE && v[(size_t) (l * NE + e)] >= 0;
    }
    void plain(int64_t l, float b, float f, float * out) const {
        for (int64_t e = 0; e < NE; ++e)
            out[e] = (b != 0.0f && has(vram, l, e)) ? b : (f != 0.0f && !has(vram, l, e) && !has(arena, l, e)) ? -f : 0.0f;
    }
    void rows(int64_t l, float b, float f, float * out) const {
        ds41_hostscan::bias_row(vram.data() + l * NE, arena.data() + l * NE, NE, b, f != 0.0f ? -f : 0.0f, out);
    }
    explicit Tier(int arena_pct) : vram((size_t) NL * NE, -1), arena((size_t) NL * NE, -1) {
        for (size_t i = 0; i < vram.size(); ++i) {
            if (rng() % 6 == 0) vram[i] = (int32_t) i;
            if ((int) (rng() % 100) < arena_pct) arena[i] = (int32_t) i;
        }
    }
};
void test_bias() {
    for (int pct : { 0, 50, 100 }) {
        const Tier t(pct);
        for (float b : { 0.0f, 0.2f, -0.1f })
            for (float f : { 0.0f, 0.3f })
                for (int l = 0; l < Tier::NL; ++l) {
                    float x[Tier::NE], y[Tier::NE];
                    t.plain(l, b, f, x);
                    t.rows(l, b, f, y);
                    check(!std::memcmp(x, y, sizeof(x)), "route bias", pct, l);
                }
    }
}
void bench_bias() {
    const Tier t(80);
    float x[Tier::NE];
    for (float f : { 0.3f, 0.0f })
        bench(f != 0.0f ? "route bias refresh, thinking (file penalty)" : "route bias refresh, answer (no penalty)", t.vram.data(),
              t.vram.size() * 4, [&] { for (int l = 0; l < Tier::NL; ++l) { t.plain(l, 0.2f, f, x); g_sink = g_sink + x[5]; } },
              [&] { for (int l = 0; l < Tier::NL; ++l) { t.rows(l, 0.2f, f, x); g_sink = g_sink + x[5]; } });
}
void bench_mean() {
    const int D = 5120, rows = 3 * 3;   // 3 verified rows, 3 tapped layers
    const std::vector<float> src = logits_row(4 * D * rows, 30.0, 3, 90000.0);
    std::vector<float> dst((size_t) D * rows, 0.0f);
    auto run = [&](auto fn) { return [&, fn] {
        for (int r = 0; r < rows; ++r) for (int h = 0; h < 4; ++h) fn(dst.data() + (size_t) r * D, src.data() + (size_t) (r * 4 + h) * D);
        g_sink = g_sink + dst[7]; }; };
    bench("drafter input: stream mean, 3 rows", src.data(), src.size() * 4, run([](float * d, const float * s) { mean_plain(d, s, D, g_hc); }),
          run([](float * d, const float * s) { ds41_hostscan::add_scaled_avx2(d, s, D, 0.25f); }));
}
void bench_argmax() {
    std::vector<float> r = logits_row(kV, 2.2, 40, 12.0);
    r[kV * 3 / 4] = 60.0f;
    bench("largest entry (temperature 0), 1 row", r.data(), r.size() * 4,
          [&] { g_sink = g_sink + (double) (std::max_element(r.begin(), r.end()) - r.begin()); },
          [&] { g_sink = g_sink + ds41_hostscan::argmax_avx2(r.data(), kV); });
}
void bench_topk() {
    const std::vector<float> r = logits_row(kV, 2.2, 40, 12.0);
    const int bs = kV / 512;
    std::vector<float> bm(512);
    std::vector<int32_t> hit((size_t) kV);
    bench("top-256 candidates: the two scans, 1 row", r.data(), r.size() * 4,
          [&] { block_max_plain(r.data(), 512, bs, bm.data()); g_sink = g_sink + at_least_plain(r.data(), kV, 6.0f, hit); },
          [&] { ds41_hostscan::block_max_avx2(r.data(), 512, bs, bm.data());
                g_sink = g_sink + ds41_hostscan::at_least_avx2(r.data(), 0, kV, 6.0f, hit.data()); });
}

}  // namespace

int main(int argc, char ** argv) {
    std::string rows;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows = argv[++i];
        else if (!std::strcmp(argv[i], "--bench-only")) bench_only = true;
    }
    if (!ds41_hostscan::cpu_ok()) { std::printf("test_ds41_hostscan: no AVX2 on this CPU, nothing to test\n"); return 0; }
    if (!bench_only) {
        test_cdf();
        test_topk();
        test_argmax();
        test_mean();
        test_bias();
        if (!rows.empty()) {
            std::ifstream f(rows, std::ios::binary);
            std::vector<float> r((size_t) kV);
            long n = 0;
            while (f.read((char *) r.data(), (std::streamsize) (r.size() * 4))) { check_cdf(r.data(), kV, 100); ++n; }
            std::printf("%ld recorded rows\n", n);
            if (n == 0) { std::printf("  no row read from %s\n", rows.c_str()); ++g_bad; }
        }
        std::printf("%ld comparisons, %ld differ\n", g_n, g_bad);
    }
    bench_cdf();
    bench_topk();
    bench_argmax();
    bench_mean();
    bench_bias();
    std::printf("test_ds41_hostscan: %s\n", g_bad == 0 ? "PASS" : "FAIL");
    return g_bad == 0 ? 0 : 1;
}
#endif
