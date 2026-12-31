// bench_ds41_fewrow [--quick] - DeepSeek-V4.1's dense matrices with 1 to 6 rows a pass: ggml's kernel (what the engine
// runs) against native_mmvq_il (native_mmvq.hpp), which reads the rows interleaved and exists for 1 to 4 rows.
// Needs an NVIDIA card (about 1 GB of VRAM), no model: random weights in the real shapes and types.  About 2 minutes.
//
// Per shape and row count: the time of one product with its input quantization, ggml's and the interleaved kernel's with
// 1, 2 and 4 matrix rows a warp, and how the two outputs differ.  Then the sum over a pass (every shape times its count
// in the model) and what the fastest choice a shape would save.  Exit 0 = every output matches to 1e-5 of its size.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include "ds41_fewrow.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;

struct Shape { const char * name; int n_in, n_out, q5, q6; };   // q5 / q6: how many a pass reads as Q5_K / Q6_K
// UD-IQ2_XXS as the engine loads it (Q8_0 matrices become Q5_K); the grouped attn_output_a is timed as one matrix
const Shape SHAPES[] = {
    { "attn_q_b",      1280,  32768, 27, 13 },
    { "attn_output_b", 8192,   5120, 27, 13 },
    { "attn_output_a", 4096,   8192, 27, 13 },
    { "shexp gate/up", 5120,   2304, 80,  0 },
    { "shexp down",    2304,   5120, 40,  0 },
    { "attn_q_a",      5120,   1280, 27, 13 },
    { "attn_kv",       5120,    512, 27, 13 },
    { "engram_kv",     6144,  25600,  0,  2 },
    { "output",        5120, 129280,  0,  1 },
};
const int kMaxT = 6;
bool g_ok = true;

void ck(cudaError_t e, const char * what) {
    if (e == cudaSuccess) return;
    std::printf("bench_ds41_fewrow: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// random blocks with normal fp16 scales (no inf / NaN)
std::vector<uint8_t> weights(ggml_type type, int64_t n_in, int64_t n_out) {
    std::vector<uint8_t> w(ggml_row_size(type, n_in) * (size_t) n_out);
    uint64_t s = 0x9e3779b97f4a7c15ull ^ (uint64_t) (n_in * 31 + n_out);
    auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (size_t i = 0; i + 8 <= w.size(); i += 8) { const uint64_t v = next(); std::memcpy(&w[i], &v, 8); }
    const size_t bb = ggml_type_size(type);
    const int at[2] = { type == GGML_TYPE_Q6_K ? 208 : 0, type == GGML_TYPE_Q6_K ? -1 : 2 };
    for (size_t b = 0; b < w.size(); b += bb)
        for (int a : at) {
            if (a < 0) continue;
            const uint64_t r = next();
            const uint16_t h = (uint16_t) (((r >> 31 & 1) << 15) | ((5 + (r >> 10) % 5) << 10) | (r & 0x3ff));
            std::memcpy(&w[b + (size_t) a], &h, 2);
        }
    return w;
}

struct Times { double ggml = 0, il[5] = {}; };

// `loops` runs of `run` (each queues n products), waited for once; the best of 3, per product
template <class F> double per_product(int n, int loops, F && run) {
    double best = 1e30;
    for (int r = 0; r < 4; ++r) {   // r 0 warms up
        ck(cudaDeviceSynchronize(), "sync");
        const double t = now_us();
        for (int l = 0; l < loops; ++l) run();
        ck(cudaDeviceSynchronize(), "sync");
        if (r) best = std::min(best, (now_us() - t) / ((double) n * loops));
    }
    return best;
}

std::vector<Times> bench(ggml_backend_t be, cudaStream_t s, const Shape & sh, ggml_type type, int max_loops) {
    std::vector<Times> out((size_t) kMaxT + 1);
    const std::vector<uint8_t> w = weights(type, sh.n_in, sh.n_out);
    // enough copies that a product never finds its weights in the card's cache, as in a pass
    const int copies = (int) std::max<size_t>(1, std::min<size_t>(24, ((size_t) 192 << 20) / w.size()));
    ggml_init_params ip = { ggml_tensor_overhead() * 64, nullptr, true };
    ggml_context * cw = ggml_init(ip);
    std::vector<ggml_tensor *> tw;
    for (int i = 0; i < copies; ++i) tw.push_back(ggml_new_tensor_2d(cw, type, sh.n_in, sh.n_out));
    ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, sh.n_in, kMaxT);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    if (!bw) { std::printf("bench_ds41_fewrow: not enough VRAM for %s\n", sh.name); std::exit(2); }
    for (ggml_tensor * t : tw) ggml_backend_tensor_set(t, w.data(), 0, w.size());
    std::vector<float> xv((size_t) sh.n_in * kMaxT);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & v : xv) v = nd(rng);
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);

    void *xq = nullptr, *xil = nullptr;
    float * y = nullptr;
    ck(cudaMalloc(&xq, native_q8_1_bytes(sh.n_in, 4)), "malloc");
    ck(cudaMalloc(&xil, native_q8_1_il_bytes(sh.n_in, 4)), "malloc");
    ck(cudaMalloc((void **) &y, (size_t) sh.n_out * 4 * 4), "malloc");
    for (int T = 1; T <= kMaxT; ++T) {
        ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_tensor * xt = ggml_view_2d(c, x, sh.n_in, T, x->nb[1], 0);
        ggml_tensor * first = nullptr;
        for (int i = 0; i < copies; ++i) {
            ggml_tensor * m = ggml_mul_mat(c, tw[(size_t) i], xt);
            if (!first) { first = m; ggml_set_output(m); }
            ggml_build_forward_expand(gf, m);
        }
        ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        if (!ggml_gallocr_alloc_graph(al, gf)) { std::printf("bench_ds41_fewrow: no VRAM for the graph\n"); std::exit(2); }
        ggml_backend_graph_compute(be, gf);
        std::vector<float> a((size_t) sh.n_out * T), b(a.size());
        ggml_backend_tensor_get(first, a.data(), 0, a.size() * 4);
        // about 30 ms a timing, whatever the shape
        const double probe = per_product(copies, 1, [&] { ggml_backend_graph_compute_async(be, gf); });
        const int loops = std::max(1, std::min(max_loops, (int) (30000.0 / (probe * copies))));
        Times & t = out[(size_t) T];
        t.ggml = per_product(copies, loops, [&] { ggml_backend_graph_compute_async(be, gf); });
        char diff[64] = "";
        for (int r : { 1, 2, 4 }) {
            if (T > 4) break;
            native_mmvq_il_tune(r);
            auto one = [&](int i) {
                quantize_q8_1_rows((const float *) x->data, T, sh.n_in, xq, s);
                if (T >= 2) native_q8_1_interleave(xq, xil, sh.n_in, T, s);
                native_mmvq_il((int) type, tw[(size_t) i]->data, xq, xil, y, sh.n_in, sh.n_out, T, s);
            };
            one(0);
            ck(cudaStreamSynchronize(s), "sync");
            ck(cudaMemcpy(b.data(), y, b.size() * 4, cudaMemcpyDeviceToHost), "read");
            size_t bits = 0;
            double worst = 0, big = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                bits += std::memcmp(&a[i], &b[i], 4) != 0;
                const double d = std::fabs((double) a[i] - b[i]);
                worst = std::isfinite(d) ? std::max(worst, d) : 1e30;
                big = std::max(big, (double) std::fabs(a[i]));
            }
            if (worst > 1e-5 * big) g_ok = false;
            std::snprintf(diff, sizeof diff, "%s", bits == 0 ? "same bits" : "differs in the last bits");
            if (worst > 1e-5 * big) std::snprintf(diff, sizeof diff, "WRONG: off by %.3g of %.3g", worst, big);
            t.il[r] = per_product(copies, loops, [&] { for (int i = 0; i < copies; ++i) one(i); });
        }
        // STRATA_FEWROW_IL's way in: ggml itself hands the product over, and must return the kernel's own bits
        // (a new backend: this one may replay the graph it recorded with ggml's kernels)
        if (T >= 2 && T <= 4) {
            native_mmvq_il_tune(1);
            const long long before = ds41_fewrow::taken().load();
            ggml_backend_t b2 = ggml_backend_cuda_init(0);
            std::vector<float> h(a.size());
            const bool in = b2 && ds41_fewrow::install(b2);
            if (in) {
                ggml_init_params p2 = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
                ggml_context * c2 = ggml_init(p2);
                ggml_cgraph * g2 = ggml_new_graph(c2);
                ggml_tensor * m = ggml_mul_mat(c2, tw[0], ggml_view_2d(c2, x, sh.n_in, T, x->nb[1], 0));
                ggml_build_forward_expand(g2, m);
                ggml_gallocr_t a2 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b2));
                if (ggml_gallocr_alloc_graph(a2, g2)) {
                    ggml_backend_graph_compute(b2, g2);
                    ggml_backend_tensor_get(m, h.data(), 0, h.size() * 4);
                }
                ds41_fewrow::install(b2, false);
                ggml_gallocr_free(a2);
                ggml_free(c2);
            }
            quantize_q8_1_rows((const float *) x->data, T, sh.n_in, xq, s);
            native_q8_1_interleave(xq, xil, sh.n_in, T, s);
            native_mmvq_il((int) type, tw[0]->data, xq, xil, y, sh.n_in, sh.n_out, T, s);
            ck(cudaStreamSynchronize(s), "sync");
            ck(cudaMemcpy(b.data(), y, b.size() * 4, cudaMemcpyDeviceToHost), "read");
            const bool same = in && ds41_fewrow::taken().load() > before && std::memcmp(h.data(), b.data(), b.size() * 4) == 0;
            if (!same) { g_ok = false; std::snprintf(diff, sizeof diff, "WRONG through ggml's hook"); }
            if (b2) ggml_backend_free(b2);
        }
        native_mmvq_il_tune(0);
        const double mb = (double) w.size() / 1e6;
        if (T <= 4)
            std::printf("%-14s %s %d rows: ggml %7.1f us (%4.0f GB/s) | interleaved 1: %7.1f  2: %7.1f  4: %7.1f us | %s\n", sh.name,
                        ggml_type_name(type), T, t.ggml, mb / t.ggml * 1e3, t.il[1], t.il[2], t.il[4], diff);
        else
            std::printf("%-14s %s %d rows: ggml %7.1f us (%4.0f GB/s)\n", sh.name, ggml_type_name(type), T, t.ggml, mb / t.ggml * 1e3);
        std::fflush(stdout);
        ggml_gallocr_free(al);
        ggml_free(c);
    }
    cudaFree(xq); cudaFree(xil); cudaFree(y);
    ggml_backend_buffer_free(bw);
    ggml_free(cw);
    return out;
}
}  // namespace

// STRATA_SUM_ONE: a pass's weighted sums, a copy a processor row + a launch a token against one launch
void sums(cudaStream_t s) {
    constexpr int K = 6, MT = 8;
    constexpr int64_t H = 5120;
    float *d, *h, *o1, *o2, *hw, *dw;
    const size_t n = (size_t) MT * K * H;
    ck(cudaMalloc((void **) &d, n * 4), "malloc");
    ck(cudaMalloc((void **) &o1, (size_t) MT * H * 4), "malloc");
    ck(cudaMalloc((void **) &o2, (size_t) MT * H * 4), "malloc");
    ck(cudaMalloc((void **) &dw, MT * K * 4), "malloc");
    ck(cudaMallocHost((void **) &h, n * 4), "malloc");
    ck(cudaMallocHost((void **) &hw, MT * K * 4), "malloc");
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) h[i] = nd(rng);
    std::vector<float> a((size_t) MT * H), b(a.size());
    for (int T = 1; T <= MT; ++T) {
        uint8_t on[MT * K] = {};
        for (int j = 0; j < T * K; ++j) { hw[j] = j % 7 == 3 ? 0.0f : std::fabs(nd(rng)); on[j] = rng() % 4 == 0; }
        ck(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice), "copy");
        for (int j = 0; j < T * K; ++j)   // the card's copy of a processor row is stale in the one-launch way
            if (on[j]) ck(cudaMemset(d + (size_t) j * H, 0x41, (size_t) H * 4), "set");
        auto one = [&] { decode_rows_sum_pass(d, h, hw, on, T, K, H, o2, s); };
        one();
        ck(cudaStreamSynchronize(s), "sync");
        auto old = [&] {
            for (int j = 0; j < T * K; ++j)
                if (on[j] && hw[j] != 0.0f)
                    ck(cudaMemcpyAsync(d + (size_t) j * H, h + (size_t) j * H, (size_t) H * 4, cudaMemcpyHostToDevice, s), "row");
            ck(cudaMemcpyAsync(dw, hw, (size_t) (T * K) * 4, cudaMemcpyHostToDevice, s), "weights");
            for (int t = 0; t < T; ++t) decode_rows_sum(d + (size_t) (t * K) * H, dw + t * K, K, H, o1 + (size_t) t * H, s);
        };
        old();
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(a.data(), o1, (size_t) T * H * 4, cudaMemcpyDeviceToHost), "read");
        ck(cudaMemcpy(b.data(), o2, (size_t) T * H * 4, cudaMemcpyDeviceToHost), "read");
        const bool same = std::memcmp(a.data(), b.data(), (size_t) T * H * 4) == 0;
        if (!same) g_ok = false;
        auto timed = [&](auto && f) {   // from the first call to the end on the card, as a layer waits for it
            std::vector<double> v;
            for (int i = 0; i < 300; ++i) { const double t0 = now_us(); f(); ck(cudaStreamSynchronize(s), "sync"); v.push_back(now_us() - t0); }
            std::nth_element(v.begin(), v.begin() + 150, v.end());
            return v[150];
        };
        const double t1 = timed(old), t2 = timed(one);
        std::printf("SUM %d rows: a launch a row %.1f us, one launch %.1f us, a pass of 40 layers saves %.2f ms | %s\n", T, t1, t2,
                    (t1 - t2) * 40 / 1e3, same ? "same bits" : "WRONG: the sums differ");
    }
    cudaFree(d); cudaFree(o1); cudaFree(o2); cudaFree(dw); cudaFreeHost(h); cudaFreeHost(hw);
}

int main(int argc, char ** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { std::printf("bench_ds41_fewrow: needs an NVIDIA card\n"); return 2; }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    sums(s);
    double now[kMaxT + 1] = {}, best[kMaxT + 1] = {}, bytes = 0;
    for (const Shape & sh : SHAPES)
        for (ggml_type type : { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
            const int n = type == GGML_TYPE_Q5_K ? sh.q5 : sh.q6;
            if (!n) continue;
            const std::vector<Times> t = bench(be, s, sh, type, quick ? 1 : 1000);
            bytes += (double) n * (double) ggml_row_size(type, sh.n_in) * sh.n_out;
            for (int T = 1; T <= kMaxT; ++T) {
                double b = t[(size_t) T].ggml;
                for (int r : { 1, 2, 4 })
                    if (t[(size_t) T].il[r] > 0) b = std::min(b, t[(size_t) T].il[r]);
                now[T] += n * t[(size_t) T].ggml / 1e3;
                best[T] += n * b / 1e3;
            }
        }
    std::printf("dense matrices of a pass: %.2f GB, at 900 GB/s %.1f ms\n", bytes / 1e9, bytes / 900e6);
    for (int T = 1; T <= kMaxT; ++T)
        std::printf("PASS %d rows: ggml %.2f ms, fastest choice a shape %.2f ms, saves %.2f ms\n", T, now[T], best[T], now[T] - best[T]);
    std::printf("bench_ds41_fewrow: %s\n", g_ok ? "ok" : "FAIL (an output is wrong)");
    ggml_backend_free(be);
    return g_ok ? 0 : 1;
}
