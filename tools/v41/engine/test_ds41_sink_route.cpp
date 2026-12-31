// test_ds41_sink_route - ds41_sink_route.hpp on the CPU backend: a pass at position 0 routes its first row with that row's
// own bias and the rest with the guarded one, each row exactly as a pass of its own.  Text, vision and margin forms, widths
// 1..17, into plain destinations and into a packed one (ds41_route_pack.hpp).  No GPU, no model.  Exit 0 = PASS.
#include "ds41_route_pack.hpp"
#include "ds41_sink.hpp"
#include "ds41_sink_route.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int NE = 384, NU = 6, D = 5120;

int main() {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 2);
    std::mt19937 rng(7);
    std::normal_distribution<float> N(0.0f, 1.0f);
    const int layer = 29, sinks[2] = { 18, 243 };   // two listed experts in one layer
    int bad = 0, used0 = 0, runs = 0;
    for (int n = 1; n <= 17; ++n)
        for (int vl = 0; vl < 2; ++vl)
            for (int mg = 0; mg < 2; ++mg)
                for (int packed = 0; packed < (n <= 16 ? 2 : 1); ++packed) {
                    std::vector<float> lg((size_t) NE * n), bs(NE), bv(NE), own(NE), im((size_t) n);
                    for (float & x : lg) x = N(rng);
                    for (float & x : bs) x = 0.1f * N(rng);
                    for (float & x : bv) x = 0.1f * N(rng);
                    for (float & x : own) x = rng() % 3 ? 0.0f : 0.2f;     // a decode bias
                    for (int r = 0; r < n; ++r) {
                        im[(size_t) r] = r > 0 && rng() % 4 == 0 ? 1.0f : 0.0f;
                        for (int s : sinks) lg[(size_t) (r * NE + s)] = 9.0f;   // every row wants them
                    }
                    const std::vector<float> guard = ds41_sink::without(own, ds41_sink::bos_sinks_1214(), layer, NE);
                    const float margin = mg ? 0.0f : -1.0f;
                    // one run: rows [r0, r0 + m); from0 = through route_from_zero, else one op with the bias rb
                    std::vector<int32_t> ids; std::vector<float> wts;
                    auto run = [&](int r0, int m, bool from0, const std::vector<float> & rb) {
                        ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                        ggml_context * c = ggml_init(p);
                        auto v1 = [&](int64_t k) { return ggml_new_tensor_1d(c, GGML_TYPE_F32, k); };
                        ggml_tensor * tl = ggml_new_tensor_2d(c, GGML_TYPE_F32, NE, m), * tb = v1(NE), * tv = v1(NE), * ti = v1(m), * tr = v1(NE), * t0 = v1(NE);
                        ggml_tensor * fn = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, 18);
                        ggml_tensor * oi = ggml_new_tensor_2d(c, GGML_TYPE_I32, NU, m), * ow = ggml_new_tensor_2d(c, GGML_TYPE_F32, NU, m);
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
                        ggml_init_params p2 = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                        ggml_context * g = ggml_init(p2);
                        strata::v41::RoutePack pk; pk.D = D; pk.NU = NU;
                        ggml_tensor * di = packed && from0 ? pk.view(g, fn, strata::v41::RoutePack::IDS, m) : oi;
                        ggml_tensor * dw = packed && from0 ? pk.view(g, fn, strata::v41::RoutePack::WTS, m) : ow;
                        std::vector<ggml_tensor *> outs;
                        if (from0) ds41_sink::route_from_zero(g, tl, tb, vl ? tv : nullptr, vl ? ti : nullptr, tr, t0, dw, di, true, 1.5f, margin, outs);
                        else {
                            ggml_tensor * x = vl ? ggml_dsv4_route_vl(g, tl, tb, tv, ti, tr, dw, NU, true, 1.5f) : ggml_dsv4_route(g, tl, tb, tr, dw, NU, true, 1.5f);
                            if (margin >= 0.0f) ggml_dsv4_route_set_margin(x, margin);
                            outs.push_back(ggml_cpy(g, x, di));
                        }
                        ggml_cgraph * gf = ggml_new_graph(g);
                        for (ggml_tensor * t : outs) ggml_build_forward_expand(gf, t);
                        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
                        ggml_gallocr_alloc_graph(ga, gf);
                        ggml_backend_tensor_set(tl, lg.data() + (size_t) r0 * NE, 0, (size_t) NE * m * 4);
                        ggml_backend_tensor_set(tb, bs.data(), 0, NE * 4);
                        ggml_backend_tensor_set(tv, bv.data(), 0, NE * 4);
                        ggml_backend_tensor_set(ti, im.data() + r0, 0, (size_t) m * 4);
                        ggml_backend_tensor_set(tr, rb.data(), 0, NE * 4);
                        ggml_backend_tensor_set(t0, own.data(), 0, NE * 4);
                        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) ++bad;
                        ids.resize((size_t) NU * m); wts.resize((size_t) NU * m);
                        if (packed && from0) {
                            ggml_backend_tensor_get(fn, ids.data(), pk.off(strata::v41::RoutePack::IDS, m), ids.size() * 4);
                            ggml_backend_tensor_get(fn, wts.data(), pk.off(strata::v41::RoutePack::WTS, m), wts.size() * 4);
                        } else {
                            ggml_backend_tensor_get(oi, ids.data(), 0, ids.size() * 4);
                            ggml_backend_tensor_get(ow, wts.data(), 0, wts.size() * 4);
                        }
                        ggml_gallocr_free(ga); ggml_free(g); ggml_backend_buffer_free(buf); ggml_free(c);
                    };
                    run(0, n, true, guard);
                    const std::vector<int32_t> gi = ids; const std::vector<float> gw = wts;
                    ++runs;
                    for (int r = 0; r < n; ++r) {
                        run(r, 1, false, r == 0 ? own : guard);
                        if (std::memcmp(ids.data(), gi.data() + (size_t) r * NU, NU * 4) || std::memcmp(wts.data(), gw.data() + (size_t) r * NU, NU * 4)) {
                            std::printf("FAILED n %d row %d vl %d margin %d packed %d\n", n, r, vl, mg, packed); ++bad;
                        }
                        int hit = 0;
                        for (int j = 0; j < NU; ++j) for (int s : sinks) hit += gi[(size_t) (r * NU + j)] == s;
                        if (r == 0) used0 += hit == 2;
                        else if (hit && !mg) { std::printf("FAILED n %d row %d: a listed expert was picked\n", n, r); ++bad; }
                    }
                }
    if (used0 != runs) { std::printf("FAILED: position 0 kept its experts in %d of %d runs\n", used0, runs); ++bad; }
    ggml_backend_free(be);
    std::printf(bad ? "%d FAILED\n" : "test_ds41_sink_route: ok (%d passes)\n", bad ? bad : runs);
    return bad ? 1 : 0;
}
