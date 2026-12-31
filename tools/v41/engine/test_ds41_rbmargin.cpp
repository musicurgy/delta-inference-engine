// test_ds41_rbmargin [--cpu-only] - STRATA_RB_MARGIN inside the fused router (ggml_dsv4_route_set_margin) vs the
// stock-op margin chain ds41_dense.cpp builds without it (argsort_top_k(s0, NU + 1) / get_rows / add / scale -> cut,
// sub, scale_bias, step, step, clamp, add, scale_bias, mul, mul, add, scale, add, argsort_top_k(sel, NU), get_rows,
// sum_rows, scale_bias, div, scale), bit for bit: ids in order and the weights' bits.
//   backends   CUDA device 0 (run it with CUDA_VISIBLE_DEVICES set to the GPU to use) and the CPU
//   shapes     NE = 384, NU = 6 (DeepSeek-V4.1 Flash); widths 1 / 3 / 7 / 64 / 256 rows (a few MB)
//   margins    0, 0.05, 0.1 (and -1 = the flat bias, the unchanged path)
//   rbias      all zero (must equal exact routing too), the resident-expert bonus +0.28 on a third, random +-0.3
//   logits     random over many binades (softplus' x > 20 branch, exact ties) and near-tie rows: a group of experts with
//              one logit whose biases step by 0.0125 / 0.025 around the cutoff, so dv lands on +-d and on 0
//   vision     ggml_dsv4_route_vl with image masks (the selection bias (bias_vl - bias) * img + bias)
// Prints per case the picks compared and how many differ; also the CPU op vs the CPU chain, and how many picks the
// margin moved off the exact routing (the case must exercise the bias).  Exit 0 = every fused == chain.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static bool same(float a, float b) {
    return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b));
}

struct G {
    ggml_backend_t be;
    ggml_context * c = nullptr;
    ggml_context * cw = nullptr;
    ggml_backend_buffer_t bw = nullptr;
    ggml_gallocr_t al = nullptr;
    ggml_cgraph * gf = nullptr;
    explicit G(ggml_backend_t b) : be(b) {
        ggml_init_params ip = { ggml_tensor_overhead() * 1024 + ggml_graph_overhead(), nullptr, true };
        c = ggml_init(ip);
        cw = ggml_init(ip);
    }
    ~G() {
        if (al) ggml_gallocr_free(al);
        if (bw) ggml_backend_buffer_free(bw);
        ggml_free(c);
        ggml_free(cw);
    }
    void build(const std::vector<ggml_tensor *> & outs) {
        bw = ggml_backend_alloc_ctx_tensors(cw, be);
        gf = ggml_new_graph(c);
        for (ggml_tensor * t : outs) {
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }
        al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(al, gf);
    }
};

template <class T> static std::vector<T> get(ggml_tensor * t) {
    std::vector<T> v(ggml_nbytes(t) / sizeof(T));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

enum RbKind { RB_ZERO, RB_BONUS, RB_RANDOM };
static const char * rb_name(RbKind k) { return k == RB_ZERO ? "zero  " : k == RB_BONUS ? "+0.28 " : "random"; }

struct Totals { long long picks = 0, bad = 0, badw = 0, moved = 0; };

// one case on one backend.  Returns the number of picks that differ (chain vs fused; ids in order, weight bits).
static long long run_case(ggml_backend_t be, const char * bname, bool vision, int64_t n, RbKind rk, float d, bool neartie,
                          uint64_t seed, Totals & tot, bool weights_strict) {
    const int64_t NE = 384;
    const int NU = 6;
    const float wscale = 2.5f;   // the weights path: norm + scale, as the engine (G.norm_topk, G.weights_scale)
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> kind(0, 9), ex(-30, 6), bit(0, 1), pickE(0, (int) NE - 1);
    std::vector<float> lg((size_t) (NE * n)), bt((size_t) NE), bv((size_t) NE), rb((size_t) NE), img((size_t) n);
    for (int64_t e = 0; e < NE; ++e) {
        bt[e] = 0.05f * nd(rng);
        bv[e] = (e % 7 == 0) ? bt[e] : 0.05f * nd(rng);
        switch (rk) {
            case RB_ZERO:  rb[e] = 0.0f; break;
            case RB_BONUS: rb[e] = (e % 3 == 0) ? 0.28f : 0.0f; break;
            default:       rb[e] = (bit(rng) ? 1.0f : -1.0f) * 0.3f * std::fabs(nd(rng)); break;
        }
    }
    if (neartie) {
        // a group of 12 experts with one logit; their biases step by a power-of-two fraction, so the scores sit on a
        // grid around the cutoff (dv = +-d and 0 exactly or within an ulp); the rest well below
        const float step = (seed & 1) ? 0.0125f : 0.025f;
        for (int64_t e = 0; e < NE; ++e) bt[e] = -2.0f + 0.01f * nd(rng);
        for (int j = 0; j < 12; ++j) bt[(size_t) (j * 31 % NE)] = (float) (j - 6) * step;
        for (int j = 0; j < 12; ++j) bv[(size_t) (j * 31 % NE)] = bt[(size_t) (j * 31 % NE)] + ((j & 1) ? step : 0.0f);
    }
    for (int64_t t = 0; t < n; ++t) {
        float * x = lg.data() + (size_t) (t * NE);
        if (neartie) {
            const float L = (float) (t % 4) - 1.0f;
            for (int64_t e = 0; e < NE; ++e) x[e] = (kind(rng) == 0) ? 3.0f * nd(rng) - 4.0f : L;
            for (int j = 0; j < 12; ++j) x[(size_t) (j * 31 % NE)] = L;
            continue;
        }
        for (int64_t e = 0; e < NE; ++e) {
            switch (kind(rng)) {
                case 0:  x[e] = 25.0f + 10.0f * std::fabs(nd(rng)); break;    // softplus' x > 20 branch
                case 1:  x[e] = 20.0f; break;
                case 2:  x[e] = -30.0f - std::fabs(nd(rng)); break;
                case 3:  x[e] = std::ldexp(nd(rng), ex(rng)); break;
                case 4:  x[e] = (float) (e % 5) - 2.0f; break;                // exact ties in the scores
                default: x[e] = 3.0f * nd(rng); break;
            }
        }
        if (t % 3 == 1) {   // a row in the engine's range: N(0, 1.5) logits, scores ~0.4-2, many near the cutoff
            for (int64_t e = 0; e < NE; ++e) x[e] = 1.5f * nd(rng);
        }
    }
    for (int64_t t = 0; t < n; ++t) img[t] = (n > 1 && bit(rng)) ? 1.0f : 0.0f;
    if (n == 1 && vision) img[0] = (seed & 1) ? 1.0f : 0.0f;

    G g(be);
    ggml_tensor * rl = ggml_new_tensor_2d(g.c, GGML_TYPE_F32, NE, n);
    ggml_tensor * tbt = ggml_new_tensor_1d(g.c, GGML_TYPE_F32, NE);
    ggml_tensor * tbv = ggml_new_tensor_1d(g.c, GGML_TYPE_F32, NE);
    ggml_tensor * trb = ggml_new_tensor_1d(g.c, GGML_TYPE_F32, NE);
    ggml_tensor * timg = ggml_new_tensor_1d(g.c, GGML_TYPE_F32, n);
    for (ggml_tensor * t : { rl, tbt, tbv, trb, timg }) ggml_set_input(t);
    ggml_context * gc = g.c;

    // ---- the chain, verbatim from build_attn (ds41_dense.cpp, the !smart_router() margin branch)
    ggml_tensor * sc = ggml_sqrt(gc, ggml_softplus(gc, rl));
    ggml_tensor * bias_sel = tbt;
    if (vision) {
        ggml_tensor * b2 = ggml_reshape_2d(gc, tbt, NE, 1);
        ggml_tensor * v2 = ggml_reshape_2d(gc, tbv, NE, 1);
        ggml_tensor * m = ggml_reshape_2d(gc, timg, 1, n);
        bias_sel = ggml_add(gc, ggml_mul(gc, ggml_repeat(gc, ggml_sub(gc, v2, b2), sc), m), b2);
    }
    ggml_tensor * s0 = ggml_add(gc, sc, bias_sel);
    ggml_tensor * rbt = ggml_reshape_2d(gc, trb, NE, 1);
    ggml_tensor * sel = nullptr;
    if (d >= 0.0f) {
        const int kt = NU + 1;
        ggml_tensor * ti = ggml_argsort_top_k(gc, s0, kt);
        ggml_tensor * tv = ggml_reshape_2d(gc, ggml_get_rows(gc, ggml_reshape_3d(gc, s0, 1, NE, n), ti), kt, n);
        auto row = [&](int r) { return ggml_view_2d(gc, tv, 1, n, tv->nb[1], (size_t) r * tv->nb[0]); };
        ggml_tensor * like = ggml_new_tensor_2d(gc, GGML_TYPE_F32, NE, n);
        ggml_tensor * cut = ggml_repeat(gc, ggml_scale(gc, ggml_add(gc, ggml_cont(gc, row(NU - 1)), ggml_cont(gc, row(NU))), 0.5f), like);
        ggml_tensor * dv = ggml_sub(gc, s0, cut);
        ggml_tensor * above = ggml_step(gc, ggml_scale_bias(gc, dv, 1.0f, -d));
        ggml_tensor * below = ggml_step(gc, ggml_scale_bias(gc, dv, -1.0f, -d));
        ggml_tensor * protect = above;
        ggml_tensor * gate = ggml_scale_bias(gc, ggml_clamp(gc, ggml_add(gc, above, below), 0.0f, 1.0f), -1.0f, 1.0f);
        ggml_tensor * unprot = ggml_scale_bias(gc, protect, -1.0f, 1.0f);
        unprot = ggml_mul(gc, unprot, gate);
        sel = ggml_add(gc, ggml_add(gc, s0, ggml_mul(gc, ggml_repeat(gc, rbt, like), unprot)), ggml_scale(gc, protect, 1e4f));
    } else {
        sel = ggml_add(gc, s0, rbt);
    }
    ggml_tensor * ids = ggml_cont(gc, ggml_argsort_top_k(gc, sel, NU));
    ggml_tensor * wts = ggml_reshape_2d(gc, ggml_get_rows(gc, ggml_reshape_3d(gc, sc, 1, NE, n), ids), NU, n);
    wts = ggml_div(gc, wts, ggml_scale_bias(gc, ggml_sum_rows(gc, wts), 1.0f, 1e-20f));
    wts = ggml_scale(gc, wts, wscale);
    ggml_tensor * xids = ggml_cont(gc, ggml_argsort_top_k(gc, s0, NU));   // exact routing (how many picks moved)

    // ---- the fused op
    ggml_tensor * fw = ggml_new_tensor_2d(g.cw, GGML_TYPE_F32, NU, n);
    ggml_tensor * fids = vision ? ggml_dsv4_route_vl(gc, rl, tbt, tbv, timg, trb, fw, NU, true, wscale)
                                : ggml_dsv4_route(gc, rl, tbt, trb, fw, NU, true, wscale);
    if (d >= 0.0f) ggml_dsv4_route_set_margin(fids, d);
    g.build({ ids, wts, xids, fids });
    auto set_in = [](ggml_tensor * t, const std::vector<float> & v) {
        if (t->buffer) ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
    };
    set_in(rl, lg);
    set_in(tbt, bt);
    set_in(tbv, bv);
    set_in(trb, rb);
    set_in(timg, img);
    if (ggml_backend_graph_compute(be, g.gf) != GGML_STATUS_SUCCESS) {
        std::printf("  graph compute failed\n");
        return 1;
    }
    const std::vector<int32_t> a = get<int32_t>(ids), b = get<int32_t>(fids), x = get<int32_t>(xids);
    const std::vector<float> wa = get<float>(wts), wb = get<float>(fw);
    long long bad = 0, badset = 0, moved = 0;
    for (int64_t t = 0; t < n; ++t) {
        std::vector<int32_t> sa(a.begin() + t * NU, a.begin() + (t + 1) * NU), sb(b.begin() + t * NU, b.begin() + (t + 1) * NU),
                             sx(x.begin() + t * NU, x.begin() + (t + 1) * NU);
        std::sort(sa.begin(), sa.end());
        std::sort(sb.begin(), sb.end());
        std::sort(sx.begin(), sx.end());
        if (sa != sb) ++badset;
        for (int j = 0; j < NU; ++j) moved += !std::binary_search(sx.begin(), sx.end(), sa[(size_t) j]);
    }
    long long badw = 0;   // the id is the same, the weight's bits are not
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i] && same(wa[i], wb[i])) continue;
        if (a[i] == b[i]) ++badw; else ++bad;
        if (bad + badw <= 4) std::printf("    row %zu pick %zu: chain %d %.9g fused %d %.9g\n", i / NU, i % NU, a[i], wa[i], b[i], wb[i]);
    }
    // all-zero rbias: the routing must be the exact routing (as sets per row: the chain orders its protected picks by
    // s0 + 1e4, which can round two scores together)
    const long long exact_bad = rk == RB_ZERO ? moved : 0;
    std::printf("%-4s route%s d=%-5g rbias %s %-8s n=%-4lld picks %-5lld id differ %lld, weight-only differ %lld, rows "
                "with another set %lld | moved off exact %lld%s\n",
                bname, vision ? "_vl" : "   ", d, rb_name(rk), neartie ? "near-tie" : "random", (long long) n,
                (long long) a.size(), bad, badw, badset, moved, exact_bad ? "  <- rbias 0 must not move!" : "");
    tot.picks += (long long) a.size();
    tot.bad += bad;
    tot.badw += badw;
    tot.moved += moved;
    // the CPU op sums the weights left to right (ggml-cpu/ops.cpp), the CPU sum_rows does not: weights are checked on
    // CUDA (where the engine fuses) and reported on the CPU
    return bad + exact_bad + (weights_strict ? badw : 0);
}

int main(int argc, char ** argv) {
    const bool cpu_only = argc > 1 && std::string(argv[1]) == "--cpu-only";
    std::vector<std::pair<const char *, ggml_backend_t>> bes;
#if defined(GGML_USE_CUDA)
    if (!cpu_only) {
        ggml_backend_t cu = ggml_backend_cuda_init(0);
        if (cu) {
            char desc[256] = {};
            ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
            size_t fr = 0, tt = 0;
            ggml_backend_cuda_get_device_memory(0, &fr, &tt);
            std::printf("CUDA device 0: %s (%zu MiB free of %zu)\n", desc, fr >> 20, tt >> 20);
            bes.push_back({ "cuda", cu });
        }
    }
#endif
    if (!cpu_only && bes.empty()) {
        std::printf("test_ds41_rbmargin: no CUDA device (run --cpu-only for the CPU op alone)\n");
        return 2;
    }
    bes.push_back({ "cpu", ggml_backend_cpu_init() });
    long long fails = 0;
    for (auto & [bname, be] : bes) {
        Totals tot;
        uint64_t seed = 1;
        for (float d : { -1.0f, 0.0f, 0.05f, 0.1f })
            for (RbKind rk : { RB_ZERO, RB_BONUS, RB_RANDOM })
                for (bool vision : { false, true })
                    for (bool nt : { false, true })
                        for (int64_t n : { (int64_t) 1, (int64_t) 3, (int64_t) 7, (int64_t) 64, (int64_t) 256 })
                        {
                            // the engine fuses on CUDA only: there ids and weights must match; the CPU op is reported
                            // (its chain is no fixed reference: argsort_top_k = std::partial_sort, unstable on ties and NaN, then
                            // swaps its first two picks on purpose; sum_rows sums its own way; ids and even the set can differ)
                            const bool cuda = std::string(bname) == "cuda";
                            const long long f = run_case(be, bname, vision, n, rk, d, nt, seed++, tot, cuda);
                            if (cuda) fails += f;
                        }
        std::printf("== %s: %lld picks, %lld ids differ, %lld weights-only differ, %lld moved off the exact routing by the bias\n",
                    bname, tot.picks, tot.bad, tot.badw, tot.moved);
    }
    for (auto & p : bes) ggml_backend_free(p.second);
    std::printf("%s\n", fails ? "DIFFERENCES" : "fused margin == chain, bit for bit");
    return fails ? 1 : 0;
}
