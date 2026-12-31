// test_ds41_rowbias - STRATA_ROUTE_BIAS_ROWS (ds41_rowbias.hpp): one route bias a row through ggml_dsv4_route_vl.  Bias 0 is
// the model's own choice bit for bit, the flat bias in every row is today's choice but for rounding at a tie, and each row
// chooses as in a pass of its own.  No model.  On the CPU backend; --cuda: on the first card.  Exit 0 = PASS.
// --model <file.gguf>: instead, the size of a prompt's graph asked for right after a writing pass that routed by row is the
// size without the switch.  On the CPU backend: the file is mapped, no layer is computed.  Exit 3 = the file could not be opened.
#include "ds41_dense.hpp"
#include "ds41_rowbias.hpp"
#include "ds41_sink.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ds41_rowbias;
static constexpr int NE = 384, NU = 6;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct Out { std::vector<int32_t> ids; std::vector<float> wts; };
using V = std::vector<float>;

// on != null: the row form (rb = the penalties, row = a bias a row), else today's op with rb
static Out route(ggml_backend_t be, const V & lg, int n, const V & bias, const V & rb, const V * on, const V * row) {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * c = ggml_init(p), * g = ggml_init(p);
    auto v1 = [&](int64_t k) { return ggml_new_tensor_1d(c, GGML_TYPE_F32, k); };
    ggml_tensor * tl = ggml_new_tensor_2d(c, GGML_TYPE_F32, NE, n), * tb = v1(NE), * tr = v1(NE);
    ggml_tensor * to = on ? v1(NE) : nullptr, * tf = on ? v1(n) : nullptr;
    ggml_tensor * tw = ggml_new_tensor_2d(c, GGML_TYPE_F32, NU, n), * ti = ggml_new_tensor_2d(c, GGML_TYPE_I32, NU, n);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    auto up = [](ggml_tensor * t, const V & v) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); };
    up(tl, lg); up(tb, bias); up(tr, rb);
    if (on) { up(to, *on); up(tf, *row); }
    ggml_tensor * x = on ? ggml_dsv4_route_vl(g, tl, tb, to, tf, tr, tw, NU, true, 1.5f) : ggml_dsv4_route(g, tl, tb, tr, tw, NU, true, 1.5f);
    ggml_cgraph * gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, ggml_cpy(g, x, ti));
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(al, gf);
    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
    Out o;
    o.ids.resize((size_t) NU * n);
    o.wts.resize((size_t) NU * n);
    ggml_backend_tensor_get(ti, o.ids.data(), 0, o.ids.size() * 4);
    ggml_backend_tensor_get(tw, o.wts.data(), 0, o.wts.size() * 4);
    ggml_gallocr_free(al); ggml_backend_buffer_free(buf); ggml_free(g); ggml_free(c);
    return o;
}

static void rows_env(const char * v) {
#ifdef _WIN32
    _putenv_s("STRATA_ROUTE_BIAS_ROWS", v);
#else
    setenv("STRATA_ROUTE_BIAS_ROWS", v, 1);
#endif
}

// the serve loop sizes a prompt's batch before it begins: the last pass's row biases (at most 16) are still set then
static int prompt_size(const std::string & file) {
    static const int kAsk[] = { 512, 71, 16, 3 };
    size_t want[4] = {}, got[4] = {};
    for (int on = 0; on < 2; ++on) {
        rows_env(on ? "0.05/0.40" : "");
        Ds41DenseConfig cfg;
        cfg.ctx_max = 4096;
        cfg.max_pass = 512;
        Ds41Dense d;
        std::string err;
        if (!d.init(file, cfg, err)) { std::printf("model: %s\n", err.c_str()); return 3; }
        const V flat((size_t) d.geom().n_expert, 0.0f), b(16, 0.2f);
        for (int l = 0; l < (int) d.n_layer(); ++l) d.set_route_bias(l, flat.data());
        CHECK(d.set_route_rows(b.data(), 16) == (on == 1));
        const std::vector<int> ids(16, 100);
        if (!d.begin(ids.data(), 16, 1)) { std::printf("model: %s\n", d.last_error().c_str()); return 3; }
        CHECK(d.route_rows() == (on ? 16 : 0));
        for (int k = 0; k < 4; ++k) (on ? got : want)[k] = d.span_graph_bytes(4096, kAsk[k]);
        CHECK(d.route_rows() == (on ? 16 : 0));   // the pass's own state is back
        std::printf("model: sizes %s the switch: %zu %zu %zu %zu\n", on ? "with" : "without", (on ? got : want)[0], (on ? got : want)[1],
                    (on ? got : want)[2], (on ? got : want)[3]);
        std::fflush(stdout);
    }
    for (int k = 0; k < 4; ++k) CHECK(want[k] > 0 && got[k] == want[k]);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc > 2 && std::string(argv[1]) == "--model") return prompt_size(argv[2]);
    CHECK(!parse(nullptr).on && !parse("").on && !parse("x").on && !parse("0.1,").on && !parse("0.1,0.2,").on && !parse("-0.1,0.2").on);
    CHECK(!parse("0.1,1.5").on && !parse("nan").on && !parse("0.1 0.2").on);
    const Ends e = parse("0.05,0.25"), one = parse("0.1"), zero = parse("0,0");
    CHECK(parse("0.05/0.25").b1 == 0.25f && !parse("0.05/").on && !parse("/0.1").on);
    CHECK(e.on && e.b0 == 0.05f && e.b1 == 0.25f && one.on && one.b0 == 0.1f && one.b1 == 0.1f && zero.on && zero.b1 == 0.0f);
    CHECK(value(e, 1.0f, 1.0f) == 0.05f && value(e, 2.0f, 1.0f) == 0.05f && value(e, NAN, 1.0f) == 0.05f);
    CHECK(std::fabs(value(e, 0.5f, 1.0f) - 0.15f) < 1e-6f && std::fabs(value(e, 0.0f, 2.0f) - 0.5f) < 1e-6f);
    CHECK(copied(e, 0.1f, 1.0f) == 0.1f && copied(e, 0.02f, 1.0f) == 0.05f && copied(e, 0.2f, 2.0f) == 0.2f && copied(zero, 0.1f, 1.0f) == 0.1f);
    for (float c : { 0.0f, 0.3f, 0.77f, 1.0f }) CHECK(value(one, c, 1.0f) == 0.1f && value(zero, c, 1.0f) == 0.0f);
    // 0/0: a request's bias says how far the skips go, then how much bias comes on top
    CHECK(bare(zero) && !bare(one) && !bare(e) && !bare(parse("0/0.1")) && !bare(parse(nullptr)));
    auto is = [](Level l, float b, float s) { return std::fabs(l.bias - b) < 1e-6f && std::fabs(l.skip - s) < 1e-6f; };
    CHECK(level(0.0f, 0.1f).bias == 0.0f && level(0.0f, 0.1f).skip == 0.0f && level(NAN, 0.1f).skip == 0.0f);   // exact: nothing is skipped
    CHECK(level(0.1f, 0.1f).bias == 0.0f && level(0.1f, 0.1f).skip == 1.0f);                                    // the start's own: bit for bit
    CHECK(is(level(0.05f, 0.1f), 0.0f, 0.75f) && is(level(0.2f, 0.1f), 0.1f, 1.0f) && is(level(0.1f, 0.0f), 0.1f, 1.0f));
    for (float x = 0.005f; x < 0.5f; x += 0.005f) {   // more never gives up less
        const Level p = level(x, 0.1f), q = level(x + 0.005f, 0.1f);
        CHECK(p.bias <= q.bias && p.skip <= q.skip && p.skip >= 0.5f && q.skip <= 1.0f);
    }

    ggml_backend_t be = argc > 1 && std::string(argv[1]) == "--cuda" ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr) : ggml_backend_cpu_init();
    if (!be) { std::printf("no such backend\n"); return 2; }
    std::mt19937 rng(11);
    std::normal_distribution<float> N(0.0f, 1.0f);
    long long picks = 0, flips = 0, moved = 0, rows = 0;
    const int layer = 29;   // two listed experts
    for (int it = 0; it < 400; ++it) {
        const int n = 1 + it % 16;
        V lg((size_t) NE * n), model(NE), flat(NE), none(NE), rest(NE), on(NE);
        for (float & x : lg) x = 1.5f * N(rng);
        for (float & x : model) x = 0.1f * N(rng);
        for (float & x : flat) { const int k = (int) (rng() % 10); x = k < 2 ? 0.1f : k == 2 && it % 2 ? -0.3f : 0.0f; }
        if (it % 5 == 0) flat = ds41_sink::without(flat, ds41_sink::bos_sinks_1214(), layer, NE);
        for (int x = 0; x < NE; ++x) none[(size_t) x] = std::min(flat[(size_t) x], 0.0f);
        split(flat.data(), model.data(), NE, rest.data(), on.data());
        CHECK(rest == none);
        const V zeros((size_t) n, value(zero, 0.4f, 1.0f)), tens((size_t) n, value(one, 0.4f, 1.0f));
        const Out exact = route(be, lg, n, model, none, nullptr, nullptr), z = route(be, lg, n, model, rest, &on, &zeros);
        CHECK(exact.ids == z.ids && std::memcmp(exact.wts.data(), z.wts.data(), z.wts.size() * 4) == 0);
        const Out today = route(be, lg, n, model, flat, nullptr, nullptr), t = route(be, lg, n, model, rest, &on, &tens);
        V mix((size_t) n);
        for (int r = 0; r < n; ++r) mix[(size_t) r] = value(e, r ? 1.0f / (float) (r + 1) : 1.0f, 1.0f);
        const Out mx = route(be, lg, n, model, rest, &on, &mix);
        for (int r = 0; r < n; ++r) {
            const auto a = today.ids.begin() + r * NU, b = t.ids.begin() + r * NU, x = exact.ids.begin() + r * NU;
            ++rows; picks += NU;
            for (int k = 0; k < NU; ++k) { flips += std::find(b, b + NU, a[k]) == b + NU; moved += std::find(x, x + NU, a[k]) == x + NU; }
            // a row of its own chooses the same: nothing of the rows beside it enters
            const V l1(lg.begin() + r * NE, lg.begin() + (r + 1) * NE), m1(1, mix[(size_t) r]);
            const Out s = route(be, l1, 1, model, rest, &on, &m1);
            CHECK(std::equal(s.ids.begin(), s.ids.end(), mx.ids.begin() + r * NU) && std::memcmp(s.wts.data(), mx.wts.data() + r * NU, NU * 4) == 0);
        }
    }
    CHECK(moved * 50 > picks);           // the flat bias does something in these scores
    CHECK(flips * 1000 <= picks);        // ... and the same bias by row chooses the same but for ties
    std::printf("%lld rows, %lld picks: 0.10 flat moves %lld of them; 0.10 in every row against 0.10 flat: %lld differ\n", rows, picks, moved, flips);
    ggml_backend_free(be);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
