// test_ds41_hcmix [--cuda] (built with -DSTRATA_DSV41_HC_MIX=ON on a patched llama.cpp) - the fused
// GGML_OP_DSV41_HC_MIXES vs the stock-op composite ds41_dense.cpp hc_mixes builds (mul, add, sigmoid, ggml_scale_bias
// / ggml_scale) on the same backend, bit for bit, over ~1M mix values per shape: normal mixes from 1e-30 to 1e30 in
// scale, zeros, -0, subnormals, values that saturate the sigmoid at both ends, and scale/base taken from the model's
// own weight ranges plus 0 / +-1 / powers of two and round-off-prone odd values.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

#include "ds41_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

static const float NEG_INF = -INFINITY;

static std::vector<float> synth_mixes(int64_t n) {
    std::mt19937_64 rng(20261013);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> kind(0, 11), ex(-40, 30);
    std::vector<float> x((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const float sc = std::ldexp(1.0f, ex(rng));
        switch (kind(rng)) {
            case 0:  x[i] = 0.0f; break;
            case 1:  x[i] = (i & 1) ? -0.0f : 0.0f; break;
            case 2:  x[i] = nd(rng) * 1e-40f; break;                       // subnormal
            case 3:  x[i] = std::ldexp((i & 1) ? -1.0f : 1.0f, ex(rng)); break;
            case 4:  x[i] = nd(rng) * sc; break;                           // sigmoid saturation
            case 5:  x[i] = 88.0f * ((i & 1) ? -1.0f : 1.0f); break;       // expf overflows / underflows
            case 6:  x[i] = (float) (i % 8) - 4.0f; break;                 // exact small integers
            case 7:  x[i] = 0.5f * ((i & 1) ? -1.0f : 1.0f); break;
            case 8:  x[i] = nd(rng) * 1e30f; break;
            case 9:  x[i] = 1e-30f; break;
            default: x[i] = nd(rng); break;
        }
    }
    return x;
}

static std::vector<float> synth_w(int64_t n) {
    std::mt19937_64 rng(20261014);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> ex(-8, 4);
    std::vector<float> x((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        switch (i % 8) {
            case 0:  x[i] = 0.0f; break;
            case 1:  x[i] = 1.0f; break;
            case 2:  x[i] = -1.0f; break;
            case 3:  x[i] = std::ldexp((i & 1) ? -1.0f : 1.0f, ex(rng)); break;
            case 4:  x[i] = 0.1f; break;
            case 5:  x[i] = -0.0f; break;
            case 6:  x[i] = 3.1415927f; break;
            default: x[i] = nd(rng); break;
        }
    }
    return x;
}

#if defined(GGML_USE_CUDA)
// --cuda --one: STRATA_HC_ONE's op against the separate ops (norm, matrix, mixes, comb) on model-sized data: both against the
// same steps in double, then the time of a pass's 80 mixes each way.  Not bit for bit: the sums are added in another order.
// The inputs have a buffer of their own, as the engine's weights and state do.  In the graph's buffer the allocator hands their
// place on after their last use (an input flag only places a tensor first), and a second run of the graph reads what is there then.
// Each run starts from a graph buffer full of NaN; every mix of every run is compared; at the end the inputs must be as uploaded.
static int one_kernel() {
    using namespace strata::v41;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { std::printf("no card\n"); return 1; }
    const int64_t HC = 4, D = 5120, N = HC * D, NR = 24;
    const float eps = 1e-6f, rms = 1e-6f;
    const int iters = 20, copies = 80;
    // largest error allowed: of the separate ops, of the one op.  The separate ops may be off by more: ggml sets cuBLAS to
    // CUBLAS_TF32_TENSOR_OP_MATH, which lets the matrix product round its F32 inputs to 10 bits of mantissa (RTX 30 and later);
    // it does so from 4 rows on (measured: 2e-7 up to 3 rows, 2.5e-4 to 6.9e-4 at 4 to 16, the same on every run).
    const double BAR[2] = { 1e-3, 5e-6 };
    int fails = 0;
    std::mt19937_64 rng(20261228);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w((size_t) (N * NR)), sc = { 0.7f, 1.3f, 0.9f }, bs((size_t) NR);
    for (float & v : w) v = nd(rng) * 0.01f;
    for (float & v : bs) v = nd(rng);
    for (const int64_t nt : { (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 4, (int64_t) 6, (int64_t) 16 }) {
        std::vector<float> x((size_t) (N * nt));
        for (int64_t t = 0; t < nt; ++t) for (int64_t i = 0; i < N; ++i) x[(size_t) (t * N + i)] = nd(rng) * std::ldexp(1.0f, (int) (3 * t) - 6) * (i % 997 == 5 ? 40.0f : 1.0f);
        std::vector<double> ref;   // pre | post | comb
        std::vector<double> pre, post, comb;
        for (int64_t t = 0; t < nt; ++t) {
            double m[24], ss = 0.0;
            for (int64_t i = 0; i < N; ++i) ss += (double) x[(size_t) (t * N + i)] * x[(size_t) (t * N + i)];
            const double f = 1.0 / std::sqrt(ss / (double) N + rms);
            for (int64_t r = 0; r < NR; ++r) { m[r] = 0.0; for (int64_t i = 0; i < N; ++i) m[r] += (double) w[(size_t) (r * N + i)] * x[(size_t) (t * N + i)]; m[r] *= f; }
            for (int h = 0; h < 4; ++h) pre.push_back(1.0 / (1.0 + std::exp(-(m[h] * sc[0] + bs[(size_t) h]))) + eps);
            for (int h = 0; h < 4; ++h) post.push_back(2.0 / (1.0 + std::exp(-(m[4 + h] * sc[1] + bs[(size_t) (4 + h)]))));
            double c[16];
            for (int s = 0; s < 4; ++s) {
                double mx = -1e300, sum = 0.0;
                for (int d = 0; d < 4; ++d) mx = std::max(mx, c[d + 4 * s] = m[8 + d + 4 * s] * sc[2] + bs[(size_t) (8 + d + 4 * s)]);
                for (int d = 0; d < 4; ++d) sum += c[d + 4 * s] = std::exp(c[d + 4 * s] - mx);
                for (int d = 0; d < 4; ++d) c[d + 4 * s] = c[d + 4 * s] / sum + eps;
            }
            auto norm = [&](int a, int b) { for (int k = 0; k < 4; ++k) { double s = eps; for (int j = 0; j < 4; ++j) s += c[k * a + j * b]; for (int j = 0; j < 4; ++j) c[k * a + j * b] /= s; } };
            norm(1, 4);                                                  // each target over the sources
            for (int i = 1; i < iters; ++i) { norm(4, 1); norm(1, 4); }
            comb.insert(comb.end(), c, c + 16);
        }
        ref = pre; ref.insert(ref.end(), post.begin(), post.end()); ref.insert(ref.end(), comb.begin(), comb.end());
        double us[2] = {}, err[2] = {};
        for (int way = 0; way < 2; ++way) {
            ggml_init_params ip = { ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
            ggml_init_params wp = { ggml_tensor_overhead() * 8, nullptr, true };
            ggml_context * c = ggml_init(ip), * wc = ggml_init(wp);
            ggml_tensor * in = ggml_new_tensor_2d(wc, GGML_TYPE_F32, N, nt), * fn = ggml_new_tensor_2d(wc, GGML_TYPE_F32, N, NR);
            ggml_tensor * tsc = ggml_new_tensor_1d(wc, GGML_TYPE_F32, 3), * tbs = ggml_new_tensor_1d(wc, GGML_TYPE_F32, NR);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wc, be);
            if (!wbuf) { std::printf("no memory\n"); return 1; }
            const std::vector<std::pair<ggml_tensor *, const std::vector<float> *>> inputs = { { in, &x }, { fn, &w }, { tsc, &sc }, { tbs, &bs } };
            for (const auto & p : inputs) ggml_backend_tensor_set(p.first, p.second->data(), 0, p.second->size() * 4);
            ggml_cgraph * gf = ggml_new_graph_custom(c, 4096, false);
            ggml_tensor * out[3] = {};
            std::vector<ggml_tensor *> mixes, combs;   // of every copy
            for (int k = 0; k < copies; ++k) {
                if (way) {
                    if (!ds41_hc_one_fits(in, fn, HC)) { std::printf("does not fit\n"); return 1; }
                    out[0] = out[1] = out[2] = ds41_hc_one(c, in, fn, tsc, tbs, eps, iters, rms);
                } else {
                    ggml_tensor * m = ggml_mul_mat(c, fn, ggml_rms_norm(c, in, rms));
                    ggml_mul_mat_set_prec(m, GGML_PREC_F32);
                    out[0] = out[1] = ggml_dsv41_hc_mixes(c, m, ggml_view_1d(c, tsc, 2, 0), ggml_view_1d(c, tbs, 2 * HC, 0), eps);
                    out[2] = ggml_dsv4_hc_comb(c, m, tsc, tbs, eps, iters);
                }
                for (ggml_tensor * t : out) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
                mixes.push_back(out[0]);
                combs.push_back(out[2]);
            }
            ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            if (!ggml_gallocr_alloc_graph(al, gf)) { std::printf("no memory\n"); return 1; }
            const size_t one = (size_t) (NR * nt), mix = (size_t) (2 * HC * nt) * 4, cb = (size_t) (HC * HC * nt) * 4;
            std::vector<float> a(one * (size_t) copies), b;
            for (int rep = 0; rep < 3; ++rep) {   // the same bits every time, and each time the right ones
                ggml_backend_buffer_clear(out[0]->buffer, 0xff);
                if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { std::printf("the graph failed\n"); return 1; }
                for (size_t k = 0; k < (size_t) copies; ++k) {
                    ggml_backend_tensor_get(mixes[k], a.data() + k * one, 0, mix);
                    ggml_backend_tensor_get(combs[k], a.data() + k * one + 2 * HC * nt, way ? mix : 0, cb);
                }
                if (rep && std::memcmp(a.data(), b.data(), a.size() * 4)) { std::printf("  nt=%lld way %d: run %d differs from the one before\n", (long long) nt, way, rep + 1); ++fails; }
                double e = 0.0;
                for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::isfinite(a[i]) ? std::fabs(a[i] - ref[i % one]) : 1e9);
                if (e > BAR[way]) { std::printf("  nt=%lld way %d: run %d is off by %.2e\n", (long long) nt, way, rep + 1, e); }
                err[way] = std::max(err[way], e);
                b = a;
            }
            for (int k = 0; k < 20; ++k) ggml_backend_graph_compute(be, gf);
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < 50; ++k) ggml_backend_graph_compute(be, gf);
            us[way] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50.0;
            for (const auto & p : inputs) {
                std::vector<float> v(p.second->size());
                ggml_backend_tensor_get(p.first, v.data(), 0, v.size() * 4);
                if (std::memcmp(v.data(), p.second->data(), v.size() * 4)) { std::printf("  nt=%lld way %d: an input was overwritten\n", (long long) nt, way); ++fails; }
            }
            ggml_gallocr_free(al);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wc);
            ggml_free(c);
        }
        const bool ok = err[0] <= BAR[0] && err[1] <= BAR[1];   // each way by itself: the separate ops are not the measure
        fails += !ok;
        std::printf("nt=%-2lld largest error: separate ops %.2e, one op %.2e%s;  %d mixes: %.0f us -> %.0f us (%+.2f ms a pass)\n", (long long) nt,
                    err[0], err[1], ok ? "" : "  TOO LARGE", copies, us[0], us[1], (us[1] - us[0]) / 1000.0);
    }
    ggml_backend_free(be);
    std::printf(fails ? "HC_ONE: FAILED\n" : "HC_ONE: ok\n");
    return fails ? 1 : 0;
}
#endif

int main(int argc, char ** argv) {
#if defined(GGML_USE_CUDA)
    if (argc > 2 && std::string(argv[1]) == "--cuda" && std::string(argv[2]) == "--one") return one_kernel();
#endif
    bool cuda = argc > 1 && std::string(argv[1]) == "--cuda";
    ggml_backend_t be = nullptr;
#if defined(GGML_USE_CUDA)
    if (cuda) be = ggml_backend_cuda_init(0);
#endif
    if (!be) { be = ggml_backend_cpu_init(); cuda = false; }

    const int64_t HC = 4;                       // the model's hc (kernel constant DSV4_HC)
    const int64_t NROW = 2 * HC + HC * HC;      // the real mixes->ne[0]: the pre/post rows + the comb rows
    const float eps = 1e-6f;
    int fails = 0;
    for (int64_t nt : { (int64_t) 131072, (int64_t) 1, (int64_t) 3, (int64_t) 257 }) {
        const std::vector<float> mx = synth_mixes(NROW * nt);
        const std::vector<float> sc = synth_w(2), bs = synth_w(2 * HC);

        ggml_init_params ip = { ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * in = ggml_new_tensor_2d(c, GGML_TYPE_F32, NROW, nt);
        ggml_tensor * tsc = ggml_new_tensor_1d(c, GGML_TYPE_F32, 2);
        ggml_tensor * tbs = ggml_new_tensor_1d(c, GGML_TYPE_F32, 2 * HC);
        ggml_set_input(in);
        ggml_set_input(tsc);
        ggml_set_input(tbs);

        // the composite, exactly as ds41_dense.cpp hc_mixes builds it
        ggml_tensor * m_pre  = ggml_view_2d(c, in, HC, nt, in->nb[1], 0);
        ggml_tensor * m_post = ggml_view_2d(c, in, HC, nt, in->nb[1], (size_t) HC * in->nb[0]);
        ggml_tensor * pre  = ggml_add(c, ggml_mul(c, m_pre, ggml_view_1d(c, tsc, 1, 0)), ggml_view_1d(c, tbs, HC, 0));
        pre = ggml_scale_bias(c, ggml_sigmoid(c, pre), 1.0f, eps);
        ggml_tensor * post = ggml_add(c, ggml_mul(c, m_post, ggml_view_1d(c, tsc, 1, sizeof(float))),
                                      ggml_view_1d(c, tbs, HC, (size_t) HC * sizeof(float)));
        post = ggml_scale(c, ggml_sigmoid(c, post), 2.0f);

        // the fused op + the two views the engine takes of it
        ggml_tensor * mix = ggml_dsv41_hc_mixes(c, in, tsc, tbs, eps);
        ggml_tensor * f_pre  = ggml_view_2d(c, mix, HC, nt, mix->nb[1], 0);
        ggml_tensor * f_post = ggml_view_2d(c, mix, HC, nt, mix->nb[1], (size_t) nt * mix->nb[1]);

        ggml_tensor * outs[4] = { pre, post, f_pre, f_post };
        for (ggml_tensor * t : outs) ggml_set_output(t);
        ggml_cgraph * gf = ggml_new_graph(c);
        for (ggml_tensor * t : outs) ggml_build_forward_expand(gf, t);
        ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(al, gf);
        ggml_backend_tensor_set(in, mx.data(), 0, mx.size() * 4);
        ggml_backend_tensor_set(tsc, sc.data(), 0, sc.size() * 4);
        ggml_backend_tensor_set(tbs, bs.data(), 0, bs.size() * 4);
        ggml_backend_graph_compute(be, gf);

        int64_t bad = 0;
        for (int half = 0; half < 2; ++half) {
            const size_t sz = (size_t) HC * nt;
            std::vector<float> a(sz), b(sz);
            ggml_backend_tensor_get(outs[half], a.data(), 0, sz * 4);
            ggml_backend_tensor_get(outs[2 + half], b.data(), 0, sz * 4);
            for (size_t i = 0; i < sz; ++i) {
                if (std::memcmp(&a[i], &b[i], 4) == 0) continue;
                if (++bad <= 4) std::printf("  %s [%zu] mix %.9g sc %.9g bs %.9g composite %.9g fused %.9g\n",
                                            half ? "post" : "pre", i, mx[i], sc[half], bs[i % HC + half * HC], a[i], b[i]);
            }
        }
        std::printf("%s hc=%lld nt=%lld mixes[%lld]: %lld values x2, %lld differ bitwise\n",
                    cuda ? "cuda" : "cpu", (long long) HC, (long long) nt, (long long) NROW,
                    (long long) (2 * HC * nt), (long long) bad);
        fails += bad > 0;
        ggml_gallocr_free(al);
        ggml_free(c);
    }
    (void) NEG_INF;
    ggml_backend_free(be);
    std::printf("%s\n", fails ? "DIFFERENCES" : "fused == composite, bit for bit");
    return fails ? 1 : 0;
}
