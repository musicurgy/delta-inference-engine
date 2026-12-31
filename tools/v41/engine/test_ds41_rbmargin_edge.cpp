// test_ds41_rbmargin_edge - the adversarial companion of test_ds41_rbmargin (from the independent review of the fused
// margin): ggml_dsv4_route(_vl) + ggml_dsv4_route_set_margin vs the engine's stock-op margin chain (a copy of
// ds41_dense.cpp build_attn's rb_margin >= 0, !smart_router branch - keep the two in step), ids in order + weight bits.
//   A  exact boundaries: sc = 0 (logit -100) or 20 / 20+ulp (logit 400 / 400.0001), biases on {+-0.05f, +-0.1f, 0}
//      so cut and dv land exactly on +-d (counted on the host: "boundary-hits"), ties at the cut for d = 0, protected
//      experts that collapse at +1e4, and rbias on the same grid (exact ties in the final selection)
//   B  non-finite: NaN / +inf logits, -inf biases, rows with fewer than NU+1 finite scores
//   C  wide: n = 2048 random rows (prefill-sized)
// Exit 0 = CUDA fused == chain everywhere.  The CPU rows are information only: the engine never runs the CPU op
// (fuse_router() is CUDA only), and the CPU chain is no fixed reference - its argsort_top_k is std::partial_sort
// (unstable on ties, undefined with NaN) and then swaps its first two outputs on purpose (ggml-cpu/ops.cpp top_k).
// Run it with CUDA_VISIBLE_DEVICES picking the GPU; it allocates a few MB.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static const int64_t NE = 384;
static const int NU = 6;

static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b)); }

struct Res { long long picks = 0, bad = 0, badw = 0, badset = 0, hits = 0; };

static void run(ggml_backend_t be, const char * tag, int64_t n, float d, bool vision, const std::vector<float> & lg,
                const std::vector<float> & bt, const std::vector<float> & bv, const std::vector<float> & rb,
                const std::vector<float> & img, Res & R) {
    ggml_init_params ip = { ggml_tensor_overhead() * 1024 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gc = ggml_init(ip), * cw = ggml_init(ip);
    ggml_tensor * rl = ggml_new_tensor_2d(gc, GGML_TYPE_F32, NE, n);
    ggml_tensor * tbt = ggml_new_tensor_1d(gc, GGML_TYPE_F32, NE);
    ggml_tensor * tbv = ggml_new_tensor_1d(gc, GGML_TYPE_F32, NE);
    ggml_tensor * trb = ggml_new_tensor_1d(gc, GGML_TYPE_F32, NE);
    ggml_tensor * timg = ggml_new_tensor_1d(gc, GGML_TYPE_F32, n);
    for (ggml_tensor * t : { rl, tbt, tbv, trb, timg }) ggml_set_input(t);
    // ---- engine chain (build_attn, rb_margin >= 0, !smart_router)
    ggml_tensor * sc = ggml_sqrt(gc, ggml_softplus(gc, rl));
    ggml_tensor * bias_sel = tbt;
    if (vision) {
        ggml_tensor * bt2 = ggml_reshape_2d(gc, tbt, NE, 1);
        ggml_tensor * bv2 = ggml_reshape_2d(gc, tbv, NE, 1);
        ggml_tensor * m = ggml_reshape_2d(gc, timg, 1, n);
        bias_sel = ggml_add(gc, ggml_mul(gc, ggml_repeat(gc, ggml_sub(gc, bv2, bt2), sc), m), bt2);
    }
    ggml_tensor * s0 = ggml_add(gc, sc, bias_sel);
    ggml_tensor * rbt = ggml_reshape_2d(gc, trb, NE, 1);
    const int kt = NU + 1;
    ggml_tensor * ti = ggml_argsort_top_k(gc, s0, kt);
    ggml_tensor * tv = ggml_reshape_2d(gc, ggml_get_rows(gc, ggml_reshape_3d(gc, s0, 1, NE, n), ti), kt, n);
    auto row = [&](int r) { return ggml_view_2d(gc, tv, 1, n, tv->nb[1], (size_t) r * tv->nb[0]); };
    ggml_tensor * like = ggml_new_tensor_2d(gc, GGML_TYPE_F32, NE, n);
    ggml_tensor * protect = nullptr;
    ggml_tensor * gate = nullptr;
    {
        ggml_tensor * cut = ggml_repeat(gc, ggml_scale(gc, ggml_add(gc, ggml_cont(gc, row(NU - 1)), ggml_cont(gc, row(NU))), 0.5f), like);
        ggml_tensor * dv = ggml_sub(gc, s0, cut);
        ggml_tensor * above = ggml_step(gc, ggml_scale_bias(gc, dv, 1.0f, -d));
        ggml_tensor * below = ggml_step(gc, ggml_scale_bias(gc, dv, -1.0f, -d));
        protect = protect ? ggml_clamp(gc, ggml_add(gc, protect, above), 0.0f, 1.0f) : above;
        gate = ggml_scale_bias(gc, ggml_clamp(gc, ggml_add(gc, above, below), 0.0f, 1.0f), -1.0f, 1.0f);
    }
    ggml_tensor * unprot = ggml_scale_bias(gc, protect, -1.0f, 1.0f);
    if (gate) unprot = ggml_mul(gc, unprot, gate);
    ggml_tensor * sel = ggml_add(gc, ggml_add(gc, s0, ggml_mul(gc, ggml_repeat(gc, rbt, like), unprot)), ggml_scale(gc, protect, 1e4f));
    ggml_tensor * ids = ggml_cont(gc, ggml_argsort_top_k(gc, sel, NU));
    ggml_tensor * wts = ggml_reshape_2d(gc, ggml_get_rows(gc, ggml_reshape_3d(gc, sc, 1, NE, n), ids), NU, n);
    wts = ggml_div(gc, wts, ggml_scale_bias(gc, ggml_sum_rows(gc, wts), 1.0f, 1e-20f));
    wts = ggml_scale(gc, wts, 2.5f);
    // ---- fused
    ggml_tensor * fw = ggml_new_tensor_2d(cw, GGML_TYPE_F32, NU, n);
    ggml_tensor * fids = vision ? ggml_dsv4_route_vl(gc, rl, tbt, tbv, timg, trb, fw, NU, true, 2.5f)
                                : ggml_dsv4_route(gc, rl, tbt, trb, fw, NU, true, 2.5f);
    ggml_dsv4_route_set_margin(fids, d);
    ggml_tensor * s0c = ggml_cont(gc, s0);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_cgraph * gf = ggml_new_graph(gc);
    for (ggml_tensor * t : { ids, wts, fids, s0c }) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(al, gf);
    auto set = [](ggml_tensor * t, const std::vector<float> & v) { if (t->buffer) ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); };
    set(rl, lg); set(tbt, bt); set(tbv, bv); set(trb, rb); set(timg, img);
    ggml_backend_graph_compute(be, gf);
    std::vector<int32_t> a(NU * n), b(NU * n);
    std::vector<float> wa(NU * n), wb(NU * n), s(NE * n);
    ggml_backend_tensor_get(ids, a.data(), 0, a.size() * 4);
    ggml_backend_tensor_get(fids, b.data(), 0, b.size() * 4);
    ggml_backend_tensor_get(wts, wa.data(), 0, wa.size() * 4);
    ggml_backend_tensor_get(fw, wb.data(), 0, wb.size() * 4);
    ggml_backend_tensor_get(s0c, s.data(), 0, s.size() * 4);
    long long bad = 0, badw = 0, badset = 0, hits = 0;
    for (int64_t t = 0; t < n; ++t) {
        // exact-boundary hits: dv - d == 0 or -dv - d == 0 for some expert (host float, same steps)
        std::vector<float> v(s.begin() + t * NE, s.begin() + (t + 1) * NE);
        std::vector<float> srt = v;
        std::sort(srt.begin(), srt.end(), [](float x, float y) { return x > y; });
        const volatile float sum = srt[NU - 1] + srt[NU];
        const float cut = sum * 0.5f;
        for (float x : v) {
            const volatile float dv = x - cut;
            const volatile float p = dv - d, q = -dv - d;
            hits += (p == 0.0f) || (q == 0.0f);
        }
        std::vector<int32_t> sa(a.begin() + t * NU, a.begin() + (t + 1) * NU), sb(b.begin() + t * NU, b.begin() + (t + 1) * NU);
        std::sort(sa.begin(), sa.end()); std::sort(sb.begin(), sb.end());
        badset += sa != sb;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i] && same(wa[i], wb[i])) continue;
        if (a[i] == b[i]) ++badw; else ++bad;
        if (bad + badw <= 3) std::printf("    %s row %zu pick %zu: chain %d %.9g fused %d %.9g\n", tag, i / NU, i % NU, a[i], wa[i], b[i], wb[i]);
    }
    std::printf("%-26s d=%-5g vis=%d n=%-5lld picks %-6zu id differ %lld weight-only %lld rows-other-set %lld boundary-hits %lld\n",
                tag, d, (int) vision, (long long) n, a.size(), bad, badw, badset, hits);
    R.picks += a.size(); R.bad += bad; R.badw += badw; R.badset += badset; R.hits += hits;
    ggml_gallocr_free(al); ggml_backend_buffer_free(bw); ggml_free(gc); ggml_free(cw);
}

int main() {
    ggml_backend_t bes[2] = { ggml_backend_cuda_init(0), ggml_backend_cpu_init() };
    const char * bn[2] = { "cuda", "cpu" };
    if (!bes[0]) { std::printf("test_ds41_rbmargin_edge: no CUDA device\n"); return 2; }
    long long fails = 0;
    char desc[256] = {};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    std::printf("CUDA device 0: %s\n", desc);
    const float INF = std::numeric_limits<float>::infinity(), QNAN = std::numeric_limits<float>::quiet_NaN();
    for (int bi = 0; bi < 2; ++bi) {
        Res RA, RB, RC;
        uint64_t seed = 7;
        for (float d : { 0.0f, 0.05f, 0.1f })
            for (int rk = 0; rk < 4; ++rk)
                for (int vision = 0; vision < 2; ++vision) {
                    std::mt19937_64 rng(seed++);
                    std::uniform_int_distribution<int> pe(0, 15), coin(0, 1), k5(0, 9);
                    std::normal_distribution<float> nd(0, 1);
                    const int64_t n = 512;
                    std::vector<float> lg(NE * n), bt(NE), bv(NE), rb(NE), img(n);
                    const float grid[8] = { 0.05f, -0.05f, 0.1f, -0.1f, 0.0f, 0.0f, 0.05f, -0.05f };
                    for (int64_t e = 0; e < NE; ++e) {
                        bt[e] = e < 16 ? grid[e % 8] : -1.0f;
                        bv[e] = e < 16 ? grid[(e + 3) % 8] : -1.0f;
                        rb[e] = rk == 0 ? 0.0f : rk == 1 ? ((e % 3 == 0) ? 0.28f : 0.0f)
                              : rk == 2 ? 0.3f * nd(rng)
                              : grid[(e * 5) % 8];   // rk 3: rbias on the same grid -> exact ties in sel
                    }
                    for (int64_t t = 0; t < n; ++t) {
                        float * x = lg.data() + t * NE;
                        for (int64_t e = 0; e < NE; ++e) x[e] = -100.0f;
                        const int np = k5(rng) % 7;   // 0..6 promoted experts, some from the boundary group
                        for (int j = 0; j < np; ++j) {
                            const int e = coin(rng) ? pe(rng) : 16 + (int) (rng() % (NE - 16));
                            x[e] = coin(rng) ? 400.0f : 400.0001f;   // sc 20 or 20 + an ulp: collapse at +1e4
                        }
                        img[t] = (float) coin(rng);
                    }
                    run(bes[bi], "A boundary", n, d, vision, lg, bt, bv, rb, img, RA);
                }
        for (float d : { 0.0f, 0.05f, 0.1f })
            for (int vision = 0; vision < 4; ++vision) {   // bit 1: only 4 finite biases
                const bool few = vision & 2;
                std::mt19937_64 rng(seed++);
                std::normal_distribution<float> nd(0, 1.5f);
                std::uniform_int_distribution<int> kind(0, 19);
                const int64_t n = 256;
                std::vector<float> lg(NE * n), bt(NE), bv(NE), rb(NE), img(n);
                for (int64_t e = 0; e < NE; ++e) {
                    bt[e] = (e % 50 == 0) ? 0.0f : (e % 2 ? -INF : 0.05f * nd(rng));   // half the experts -inf
                    if (few) bt[e] = (e % 100 == 0) ? 0.05f * nd(rng) : -INF;
                    bv[e] = bt[e];
                    rb[e] = (e % 3 == 0) ? 0.28f : 0.0f;
                }
                for (int64_t t = 0; t < n; ++t) {
                    float * x = lg.data() + t * NE;
                    const int mode = (int) (t % 4);
                    for (int64_t e = 0; e < NE; ++e) {
                        x[e] = nd(rng);
                        if (mode == 1 && kind(rng) == 0) x[e] = QNAN;
                        if (mode == 2 && kind(rng) == 0) x[e] = INF;
                        if (mode == 3 && e % 50 != 0) x[e] = nd(rng);   // with -inf biases: only 8 + ~half finite
                    }
                    if (mode == 0) for (int64_t e = 0; e < NE; ++e) if (e % 50 != 0) x[e] = -INF;   // s0 = 0 or -inf
                    img[t] = 0.0f;
                }
                // mode 0 rows: only e % 50 == 0 (8 experts) finite and the even ones; make most -inf: bias -inf on odd
                run(bes[bi], few ? "B nonfinite <NU+1 finite" : "B nonfinite", n, d, vision & 1, lg, bt, bv, rb, img, RB);
            }
        for (float d : { 0.0f, 0.05f, 0.1f }) {
            std::mt19937_64 rng(seed++);
            std::normal_distribution<float> nd(0, 1);
            const int64_t n = 2048;
            std::vector<float> lg(NE * n), bt(NE), bv(NE), rb(NE), img(n, 0.0f);
            for (int64_t e = 0; e < NE; ++e) { bt[e] = 0.05f * nd(rng); bv[e] = bt[e]; rb[e] = (e % 3 == 0) ? 0.28f : 0.0f; }
            for (auto & v : lg) v = 1.5f * nd(rng);
            run(bes[bi], "C wide", n, d, false, lg, bt, bv, rb, img, RC);
        }
        std::printf("== %s A: picks %lld id %lld w %lld set %lld hits %lld | B: picks %lld id %lld w %lld set %lld | C: picks %lld id %lld w %lld set %lld\n",
                    bn[bi], RA.picks, RA.bad, RA.badw, RA.badset, RA.hits, RB.picks, RB.bad, RB.badw, RB.badset, RC.picks, RC.bad, RC.badw, RC.badset);
        if (bi == 0) {
            fails += RA.bad + RA.badw + RB.bad + RB.badw + RC.bad + RC.badw;
            if (RA.hits == 0) { std::printf("case A hit no exact boundary: the test no longer exercises +-d\n"); ++fails; }
        }
    }
    for (ggml_backend_t be : bes) ggml_backend_free(be);
    std::printf("%s\n", fails ? "DIFFERENCES (cuda)" : "cuda: fused margin == chain, bit for bit (cpu rows: information only)");
    return fails ? 1 : 0;
}
