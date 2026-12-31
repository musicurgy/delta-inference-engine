// test_ds41_route_pack [--cuda] - the packed routing readback (ds41_route_pack.hpp: STRATA_ROUTE_PACK / STRATA_ROUTE_ZC)
// against one copy per tensor, byte for byte, for every pass width 1..16, with and without the route meter's two arrays.
// The graph writes what build_attn writes: fn, the argsort ids and their weights into tensors of their own AND packed
// behind the fn rows of a second o_fn; then the packed block is read as one piece (PACK) and out of the host tensor the
// graph's last copy wrote (ZC).  Also checked: the columns behind the block stay untouched, and so do the host bytes
// past the push.  Default: the CPU backend (layout and views); --cuda: CUDA device 0 (CUDA_VISIBLE_DEVICES picks it),
// every graph run three times, so that ggml-cuda runs it directly, captures it and replays it.  A few MB.  Exit 0 = PASS.
#include "ds41_route_pack.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif
#include "ggml-impl.h"   // ggml_cgraph::uid

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using strata::v41::RoutePack;

static std::vector<uint8_t> bytes_of(ggml_tensor * t, size_t n, size_t off = 0) {
    std::vector<uint8_t> v(n);
    ggml_backend_tensor_get(t, v.data(), off, n);
    return v;
}

static int run(ggml_backend_t be, ggml_backend_buffer_type_t host_type, int64_t D, int64_t n, bool meter, bool cuda) {
    const int64_t NU = 6, NE = 384, NC = 20;
    RoutePack P;
    P.D = D;
    P.NU = NU;
    if (!P.fits() || !P.fits_push()) { std::printf("D %lld: does not fit\n", (long long) D); return 1; }
    ggml_init_params ip = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip), * ch = ggml_init(ip), * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, D, n), * sc = ggml_new_tensor_2d(cw, GGML_TYPE_F32, NE, n);
    ggml_tensor * sc2 = ggml_new_tensor_2d(cw, GGML_TYPE_F32, NE, n);
    ggml_tensor * fn_a = ggml_new_tensor_2d(cw, GGML_TYPE_F32, D, NC), * fn_b = ggml_new_tensor_2d(cw, GGML_TYPE_F32, D, NC);
    ggml_tensor * own[4] = { ggml_new_tensor_2d(cw, GGML_TYPE_I32, NU, NC), ggml_new_tensor_2d(cw, GGML_TYPE_F32, NU, NC),
                             ggml_new_tensor_2d(cw, GGML_TYPE_I32, NU, NC), ggml_new_tensor_2d(cw, GGML_TYPE_F32, NU, NC) };
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_buffer_t bh = ggml_backend_buft_alloc_buffer(host_type, P.host_bytes());
    ggml_tensor * host = ggml_new_tensor_1d(ch, GGML_TYPE_F32, (int64_t) (P.host_bytes() / 4));
    if (!bw || !bh || ggml_backend_buffer_get_type(bh) != host_type ||
        ggml_backend_tensor_alloc(bh, host, ggml_backend_buffer_get_base(bh)) != GGML_STATUS_SUCCESS) {
        std::printf("allocation failed\n");
        return 1;
    }
    char * hp = (char *) ggml_backend_buffer_get_base(bh);

    ggml_cgraph * gf = ggml_new_graph(c);
    auto cols = [&](ggml_tensor * t) { return ggml_view_2d(c, t, t->ne[0], n, t->nb[1], 0); };
    ggml_tensor * fn = ggml_scale(c, x, 0.5f);
    ggml_tensor * r[4] = {};
    auto route = [&](ggml_tensor * s, int at) {
        r[at] = ggml_cont(c, ggml_argsort_top_k(c, s, (int) NU));
        r[at + 1] = ggml_scale(c, ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, s, 1, NE, n), r[at]), NU, n), 1.7f);
    };
    route(sc, 0);
    if (meter) route(sc2, 2);
    ggml_build_forward_expand(gf, ggml_cpy(c, fn, cols(fn_a)));
    ggml_build_forward_expand(gf, ggml_cpy(c, fn, cols(fn_b)));
    const int ns = meter ? 4 : 2;
    for (int s = 0; s < ns; ++s) {
        ggml_build_forward_expand(gf, ggml_cpy(c, r[s], cols(own[s])));
        ggml_build_forward_expand(gf, ggml_cpy(c, r[s], P.view(c, fn_b, (RoutePack::Sec) s, n)));
    }
    ggml_build_forward_expand(gf, P.push(c, fn_b, host, n));
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    int bad = ggml_gallocr_alloc_graph(al, gf) ? 0 : 1;
    gf->uid = ggml_graph_next_uid();

    std::mt19937 rng((unsigned) (n * 7 + meter));
    std::uniform_real_distribution<float> U(-3.0f, 3.0f);
    const int reps = cuda ? 3 : 1;
    for (int rep = 0; rep < reps && !bad; ++rep) {
        for (ggml_tensor * t : { x, sc, sc2 }) {
            std::vector<float> v((size_t) ggml_nelements(t));
            for (float & f : v) f = U(rng);
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
        }
        const std::vector<uint8_t> mark(ggml_nbytes(fn_b), 0x5a);
        ggml_backend_tensor_set(fn_b, mark.data(), 0, mark.size());
        std::memset(hp, 0x33, P.host_bytes());
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { bad = 1; break; }
        const size_t fb = (size_t) (D * n) * 4, rb = (size_t) (NU * n) * 4;
        std::vector<uint8_t> pack(P.bytes(n, meter));
        ggml_backend_tensor_get_async(be, fn_b, pack.data(), 0, pack.size());
        ggml_backend_synchronize(be);
        const std::vector<uint8_t> want_fn = bytes_of(fn_a, fb);
        bad += std::memcmp(want_fn.data(), pack.data(), fb) != 0;
        bad += std::memcmp(want_fn.data(), hp, fb) != 0;
        for (int s = 0; s < ns; ++s) {
            const std::vector<uint8_t> w = bytes_of(own[s], rb);
            const size_t o = P.off((RoutePack::Sec) s, n);
            bad += o + rb > pack.size() || std::memcmp(w.data(), pack.data() + o, rb) != 0;
            bad += std::memcmp(w.data(), hp + o, rb) != 0;
        }
        const size_t end = P.off(RoutePack::XWTS, n) + P.sec_bytes(n), pushed = (size_t) (D * n + D / 8) * 4;
        for (uint8_t v : bytes_of(fn_b, ggml_nbytes(fn_b) - end, end)) if (v != 0x5a) { ++bad; break; }
        for (size_t i = pushed; i < P.host_bytes(); ++i) if ((uint8_t) hp[i] != 0x33) { ++bad; break; }
        bad += end > pushed;   // (everything a pass writes behind its fn rows is inside the push)
    }
    ggml_gallocr_free(al);
    ggml_backend_buffer_free(bw);
    ggml_backend_buffer_free(bh);
    ggml_free(c);
    ggml_free(ch);
    ggml_free(cw);
    return bad;
}

int main(int argc, char ** argv) {
    const bool cuda = argc > 1 && std::string(argv[1]) == "--cuda";
    ggml_backend_t be = nullptr;
    ggml_backend_buffer_type_t ht = ggml_backend_cpu_buffer_type();
    if (cuda) {
#if defined(GGML_USE_CUDA)
        be = ggml_backend_cuda_init(0);
        ht = ggml_backend_cuda_host_buffer_type();
#endif
    } else {
        be = ggml_backend_cpu_init();
        if (be) ggml_backend_cpu_set_n_threads(be, 1);
    }
    if (!be) { std::printf("no %s backend\n", cuda ? "CUDA" : "CPU"); return 2; }
    int bad = 0, cases = 0;
    for (int64_t D : { (int64_t) 5120, (int64_t) 4096 })
        for (int64_t n = 1; n <= RoutePack::kRows; ++n)
            for (bool meter : { false, true }) {
                const int b = run(be, ht, D, n, meter, cuda);
                if (b) std::printf("FAIL: D %lld, %lld rows, meter %d: %d differences\n", (long long) D, (long long) n, (int) meter, b);
                bad += b != 0;
                ++cases;
            }
    std::printf("%s: %d cases on %s, %d failed\n", bad ? "FAIL" : "PASS", cases, cuda ? "CUDA" : "the CPU", bad);
    ggml_backend_free(be);
    return bad ? 1 : 0;
}
