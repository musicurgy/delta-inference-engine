// tools/v41/engine/test_ds41_mmqfuse.cpp - STRATA_MMQ_FUSE (ds41_moe.cpp mmq_launch) must be BIT-EXACT: every buffer
// the fused sub-run writes is compared byte for byte with the one gpu_run_chunk's classic MMQ sub-run writes, on random
// expert blobs at DeepSeek-V4.1-Flash's shape (H 5120, n_ff 2304: the down input is padded to 2560, so the zero
// padding is covered too).
//
//   classic: quantize(x, tok -> xg, gt) [+ quantize(x, tok -> xu, ut)], gate product, up product, swiglu(_clamp) -> h,
//            quantize(h -> xd, dt), down product
//   fused:   (iii) quantize(x -> xl, n rows) once, gather_q8(xl, tok -> xg)
//            (i)   gate+up as one product of 2 n_ff rows (gate type == up type, rows contiguous)
//            (ii)  swiglu_quantize(gu -> xd, dt)
// Checked per type pair: xg, gu (the [gate | up] FP32 rows), xd and the down output (FP32, through a shuffled row
// map), with the SwiGLU clamp at 10 (gate values large enough to hit it) and without a clamp (swiglu).  Also: two
// types of one q8_1 layout get the same quantize bytes (the fusion lets gate and up share one input).  Experts of
// 1 / 37 / 64 / 129 / 300 rows (partial tiles, a one-row expert), rows gathered from 200 random tokens.  Every pair
// covers the three q8_1 layouts between them (D4: IQ2_XXS / Q8_0 / Q2_0, DS4: IQ1_S / Q4_K, D2S6: Q2_K).
//
//   test_ds41_mmqfuse        exit 0 = PASS, 1 = a byte differs, 2 = no CUDA / no MMQ in this build
#include "strata/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace mmq = strata::prefill::mmq;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "test_ds41_mmqfuse: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int64_t H = 5120, FF = 2304;

uint16_t f2h(float f) {   // float -> IEEE half bits (normal range, round to nearest)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7C00u);
    uint32_t h = s | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1))) ++h;
    return (uint16_t) h;
}

// byte offsets of a block's fp16 super-scales (d, and dmin for the K-quants with mins)
std::vector<size_t> scale_offsets(int t) {
    switch (t) {
        case GGML_TYPE_Q2_K: return {80, 82};   // scales[16] qs[64] d dmin
        case GGML_TYPE_Q4_K: return {0, 2};     // d dmin scales[12] qs[128]
        default: return {0};                    // d first (Q8_0, Q2_0, the i-quants)
    }
}

// random block bytes with finite fp16 scales, scaled so that the weights' RMS is about `rms`
std::vector<uint8_t> random_matrix(int type, int64_t rows, int64_t cols, float rms, std::mt19937& rng) {
    const size_t rb = ggml_row_size((ggml_type) type, cols), bs = ggml_type_size((ggml_type) type);
    const int64_t nb = (int64_t) (rb / bs) * rows;
    const std::vector<size_t> so = scale_offsets(type);
    std::vector<uint8_t> m(rb * (size_t) rows);
    for (auto& b : m) b = (uint8_t) (rng() & 0xFF);
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    std::vector<float> fac((size_t) nb);
    for (auto& f : fac) f = u(rng);
    auto set_d = [&](float d) {
        for (int64_t i = 0; i < nb; ++i)
            for (size_t o : so) {
                const uint16_t hb = f2h(d * fac[(size_t) i] * (o == so[0] ? 1.0f : 0.25f));
                std::memcpy(m.data() + (size_t) i * bs + o, &hb, 2);
            }
    };
    set_d(1.0f);
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    double cur = 1.0;
    if (tr && tr->to_float) {
        std::vector<float> row((size_t) cols);
        double ss = 0;
        const int64_t probe = std::min<int64_t>(rows, 8);
        for (int64_t r = 0; r < probe; ++r) {
            tr->to_float(m.data() + (size_t) r * rb, row.data(), cols);
            for (float v : row) ss += (double) v * v;
        }
        cur = std::sqrt(ss / (double) (probe * cols));
        if (!(cur > 0) || !std::isfinite(cur)) cur = 1.0;
    }
    set_d((float) (rms / cur));
    return m;
}

template <class T> std::vector<T> d2h(const void* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return v;
}
bool same_bytes(const char* what, const void* a, const void* b, size_t bytes) {
    const std::vector<uint8_t> x = d2h<uint8_t>(a, bytes), y = d2h<uint8_t>(b, bytes);
    if (x == y) return true;
    size_t i = 0;
    while (i < bytes && x[i] == y[i]) ++i;
    size_t nd = 0;
    for (size_t j = 0; j < bytes; ++j) nd += x[j] != y[j];
    std::printf("    %s: %zu of %zu bytes differ (first at %zu: %02x vs %02x)\n", what, nd, bytes, i, x[i], y[i]);
    return false;
}

bool run_pair(int gt, int dt, mmq::Context& ctx) {
    if (!mmq::fits(gt, FF) || !mmq::fits(gt, 2 * FF) || !mmq::fits(dt, H) || mmq::q8_layout(gt) < 0 || mmq::q8_layout(dt) < 0) {
        std::printf("  %-8s / %-8s: not covered by this build's MMQ, skipped\n", ggml_type_name((ggml_type) gt),
                    ggml_type_name((ggml_type) dt));
        return true;
    }
    std::mt19937 rng(4321u + 131u * (unsigned) gt + (unsigned) dt);
    const int NX = 5;
    const int cnt[NX] = {1, 37, 64, 129, 300};
    const int T = 200;
    std::vector<int32_t> off(NX + 1, 0);
    for (int q = 0; q < NX; ++q) off[q + 1] = off[q] + cnt[q];
    const int64_t R = off[NX];
    const int max_rows = *std::max_element(cnt, cnt + NX);

    // blobs [gate rows | up rows | down rows], `stride` apart (whole blocks of both types and 16 bytes, as mmq_plan)
    const size_t gu_row = ggml_row_size((ggml_type) gt, H), d_row = ggml_row_size((ggml_type) dt, FF);
    const size_t up_off = (size_t) FF * gu_row, down_off = 2 * up_off, blob = down_off + (size_t) H * d_row;
    if (mmq::matrix_bytes(gt, 1, H) != gu_row) { std::printf("  matrix_bytes disagrees with ggml_row_size\n"); return false; }
    auto gcd = [](size_t a, size_t b) { while (b) { const size_t t = a % b; a = b; b = t; } return a; };
    size_t lcm = 16;
    for (size_t b : {ggml_type_size((ggml_type) gt), ggml_type_size((ggml_type) dt)}) lcm = lcm / gcd(lcm, b) * b;
    const size_t stride = (blob + lcm - 1) / lcm * lcm;
    std::vector<uint8_t> hb(stride * NX, 0);
    for (int q = 0; q < NX; ++q) {
        const auto g = random_matrix(gt, FF, H, 0.12f, rng), u = random_matrix(gt, FF, H, 0.12f, rng);
        const auto d = random_matrix(dt, H, FF, 0.02f, rng);
        std::memcpy(hb.data() + q * stride, g.data(), up_off);
        std::memcpy(hb.data() + q * stride + up_off, u.data(), up_off);
        std::memcpy(hb.data() + q * stride + down_off, d.data(), (size_t) H * d_row);
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * H);
    for (auto& v : x) v = nd(rng);
    for (int i = 0; i < 64; ++i) x[(size_t) (rng() % x.size())] = 0.0f;   // a few zeros
    for (int64_t j = 0; j < 128; ++j) x[(size_t) 7 * H + (size_t) j] = 0.0f;  // and one all-zero 128-block (amax 0)
    std::vector<int32_t> tok((size_t) R), dst((size_t) R);
    for (auto& t : tok) t = (int32_t) (rng() % T);
    std::iota(dst.begin(), dst.end(), 0);
    std::shuffle(dst.begin(), dst.end(), rng);

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    int32_t *d_tok = nullptr, *d_dst = nullptr, *d_bnd = nullptr, *d_iota = nullptr;
    ck(cudaMalloc(&d_w, hb.size() + (1 << 20)), "w");
    ck(cudaMemset(d_w, 0, hb.size() + (1 << 20)), "w0");
    ck(cudaMemcpy(d_w, hb.data(), hb.size(), cudaMemcpyHostToDevice), "w h2d");
    ck(cudaMalloc(&d_x, x.size() * 4), "x");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x h2d");
    ck(cudaMalloc(&d_tok, 4 * (R + 128)), "tok");
    ck(cudaMemset(d_tok, 0, 4 * (R + 128)), "tok0");
    ck(cudaMemcpy(d_tok, tok.data(), 4 * R, cudaMemcpyHostToDevice), "tok h2d");
    ck(cudaMalloc(&d_dst, 4 * (R + 128)), "dst");
    ck(cudaMemset(d_dst, 0, 4 * (R + 128)), "dst0");
    ck(cudaMemcpy(d_dst, dst.data(), 4 * R, cudaMemcpyHostToDevice), "dst h2d");
    ck(cudaMalloc(&d_bnd, 4 * (NX + 1)), "bnd");
    ck(cudaMemcpy(d_bnd, off.data(), 4 * (NX + 1), cudaMemcpyHostToDevice), "bnd h2d");
    ck(cudaMalloc(&d_iota, 4 * (R + 128)), "iota");
    mmq::iota(d_iota, R + 128, s);
    // two sets of buffers (classic A, fused B); filled with different junk so an unwritten byte shows
    const size_t xg_b = mmq::q8_bytes(R, H), xd_b = mmq::q8_bytes(R, FF), xl_b = mmq::q8_bytes(T, H);
    void *xgA, *xgB, *xuA, *xdA, *xdB, *xl;
    float *guA, *guB, *hA, *outA, *outB;
    ck(cudaMalloc(&xgA, xg_b), "xgA"); ck(cudaMalloc(&xgB, xg_b), "xgB"); ck(cudaMalloc(&xuA, xg_b), "xuA");
    ck(cudaMalloc(&xdA, xd_b), "xdA"); ck(cudaMalloc(&xdB, xd_b), "xdB"); ck(cudaMalloc(&xl, xl_b), "xl");
    ck(cudaMalloc(&guA, 4 * R * 2 * FF), "guA"); ck(cudaMalloc(&guB, 4 * R * 2 * FF), "guB");
    ck(cudaMalloc(&hA, 4 * R * FF), "hA");
    ck(cudaMalloc(&outA, 4 * R * H), "outA"); ck(cudaMalloc(&outB, 4 * R * H), "outB");
    // the q8_1 slack past the rows is never written by either path: same fill, so the whole buffer can be compared
    for (void* p : {xgA, xgB, xuA}) ck(cudaMemset(p, 0x5A, xg_b), "fill xg");
    for (void* p : {xdA, xdB}) ck(cudaMemset(p, 0x5A, xd_b), "fill xd");
    ck(cudaMemset(guA, 0x11, 4 * R * 2 * FF), "fill guA"); ck(cudaMemset(guB, 0x22, 4 * R * 2 * FF), "fill guB");
    ck(cudaMemset(outA, 0x11, 4 * R * H), "fill outA"); ck(cudaMemset(outB, 0x22, 4 * R * H), "fill outB");

    bool ok = true;
    for (const float lim : {10.0f, INFINITY}) {
        // ---- classic (gpu_run_chunk's mmq_launch with STRATA_MMQ_FUSE unset)
        mmq::Product p;
        p.n = NX; p.bounds = d_bnd; p.total_rows = R; p.max_rows = max_rows;
        mmq::quantize(d_x, d_tok, xgA, gt, H, H, R, s);
        p.w = d_w; p.expert_bytes = stride; p.type = gt; p.w_rows = FF; p.w_cols = H; p.xq = xgA;
        p.ids = d_iota; p.dst = guA; p.ld_dst = 2 * FF;
        ctx.run(p, s);
        p.w = d_w + up_off; p.dst = guA + FF;
        ctx.run(p, s);
        if (std::isfinite(lim)) mmq::swiglu_clamp(guA, hA, R, FF, false, lim, s);
        else mmq::swiglu(guA, hA, R, FF, false, s);
        mmq::quantize(hA, nullptr, xdA, dt, FF, FF, R, s);
        p.w = d_w + down_off; p.type = dt; p.w_rows = H; p.w_cols = FF; p.xq = xdA; p.ids = d_dst; p.dst = outA; p.ld_dst = H;
        ctx.run(p, s);
        // ---- fused
        mmq::quantize(d_x, nullptr, xl, gt, H, H, T, s);
        mmq::gather_q8(xl, T, d_tok, xgB, H, R, s);
        p = mmq::Product{};
        p.n = NX; p.bounds = d_bnd; p.total_rows = R; p.max_rows = max_rows;
        p.w = d_w; p.expert_bytes = stride; p.type = gt; p.w_rows = 2 * FF; p.w_cols = H; p.xq = xgB;
        p.ids = d_iota; p.dst = guB; p.ld_dst = 2 * FF;
        ctx.run(p, s);
        mmq::swiglu_quantize(guB, xdB, dt, R, FF, lim, s);
        p.w = d_w + down_off; p.type = dt; p.w_rows = H; p.w_cols = FF; p.xq = xdB; p.ids = d_dst; p.dst = outB; p.ld_dst = H;
        ctx.run(p, s);
        ck(cudaStreamSynchronize(s), "run");

        const bool a = same_bytes("xg (gather vs quantize)", xgA, xgB, xg_b);
        const bool b = same_bytes("gu (merged vs two products)", guA, guB, 4 * (size_t) R * 2 * FF);
        const bool c = same_bytes("xd (swiglu_quantize vs swiglu + quantize)", xdA, xdB, xd_b);
        const bool d = same_bytes("down output", outA, outB, 4 * (size_t) R * H);
        const std::vector<float> o = d2h<float>(outA, (size_t) R * H);
        double ss = 0;
        int64_t clamped = 0, nonfin = 0;
        for (float v : o) { if (std::isfinite(v)) ss += (double) v * v; else ++nonfin; }
        if (std::isfinite(lim)) {
            const std::vector<float> g = d2h<float>(guA, (size_t) R * 2 * FF);
            for (float v : g) clamped += std::fabs(v) > lim;
        }
        std::printf("  %-8s / %-8s %s: xg %s  gu %s  xd %s  out %s  (out rms %.3g, %lld non-finite; %lld gate/up values past the clamp)\n",
                    ggml_type_name((ggml_type) gt), ggml_type_name((ggml_type) dt), std::isfinite(lim) ? "clamp 10" : "no clamp",
                    a ? "==" : "DIFF", b ? "==" : "DIFF", c ? "==" : "DIFF", d ? "==" : "DIFF",
                    std::sqrt(ss / (double) o.size()), (long long) nonfin, (long long) clamped);
        ok = ok && a && b && c && d && nonfin == 0;
    }
    for (void* q : {(void*) d_w, (void*) d_x, (void*) d_tok, (void*) d_dst, (void*) d_bnd, (void*) d_iota, xgA, xgB, xuA,
                    xdA, xdB, xl, (void*) guA, (void*) guB, (void*) hA, (void*) outA, (void*) outB})
        cudaFree(q);
    cudaStreamDestroy(s);
    return ok;
}

// quantize's type argument only picks the q8_1 layout: two types of one layout give the same bytes (so gate and up
// of different types but one layout can share the gate's input)
bool same_layout_same_bytes(int t1, int t2) {
    if (mmq::q8_layout(t1) < 0 || mmq::q8_layout(t1) != mmq::q8_layout(t2)) return true;
    const int64_t T = 97, R = 211;
    std::mt19937 rng(77u + (unsigned) t1 * 7u + (unsigned) t2);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x((size_t) T * H);
    for (auto& v : x) v = nd(rng);
    std::vector<int32_t> tok((size_t) R);
    for (auto& t : tok) t = (int32_t) (rng() % T);
    float* d_x;
    int32_t* d_tok;
    void *a, *b;
    const size_t qb = mmq::q8_bytes(R, H);
    ck(cudaMalloc(&d_x, x.size() * 4), "x");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x h2d");
    ck(cudaMalloc(&d_tok, 4 * R), "tok");
    ck(cudaMemcpy(d_tok, tok.data(), 4 * R, cudaMemcpyHostToDevice), "tok h2d");
    ck(cudaMalloc(&a, qb), "a"); ck(cudaMalloc(&b, qb), "b");
    ck(cudaMemset(a, 0, qb), "a0"); ck(cudaMemset(b, 0, qb), "b0");
    mmq::quantize(d_x, d_tok, a, t1, H, H, R, nullptr);
    mmq::quantize(d_x, d_tok, b, t2, H, H, R, nullptr);
    ck(cudaDeviceSynchronize(), "q");
    const bool ok = same_bytes("quantize by layout", a, b, qb);
    std::printf("  layout %d: quantize for %s == for %s: %s\n", mmq::q8_layout(t1), ggml_type_name((ggml_type) t1),
                ggml_type_name((ggml_type) t2), ok ? "yes" : "NO");
    for (void* q : {(void*) d_x, (void*) d_tok, a, b}) cudaFree(q);
    return ok;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::fprintf(stderr, "test_ds41_mmqfuse: no CUDA device\n");
        return 2;
    }
    if (const char* v = std::getenv("GGML_CUDA_MMQ_STREAM_K_MOE"); v && v[0] == '1')
        std::fprintf(stderr, "test_ds41_mmqfuse: GGML_CUDA_MMQ_STREAM_K_MOE=1 is set: the merged product may differ "
                             "(the engine does not merge then)\n");
    if (!mmq::built()) {
        std::fprintf(stderr, "test_ds41_mmqfuse: no MMQ in this build\n");
        return 2;
    }
    mmq::Context ctx;
    const int Q2_0 = 42;   // GGML_TYPE_Q2_0 (the PTQ1_0 experts' transcode)
    const int pairs[][2] = {
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_S},
        {GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K},    {GGML_TYPE_Q2_K, GGML_TYPE_IQ3_XXS},  {Q2_0, Q2_0},
        {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K},       {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0},     {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS},
    };
    int fails = 0, n = 0;
    for (const auto& p : pairs) {
        ++n;
        fails += run_pair(p[0], p[1], ctx) ? 0 : 1;
    }
    const int lay_pairs[][2] = {{GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS}, {GGML_TYPE_IQ2_XXS, Q2_0},
                                {GGML_TYPE_IQ1_S, GGML_TYPE_Q4_K},       {GGML_TYPE_Q8_0, GGML_TYPE_IQ2_S}};
    for (const auto& p : lay_pairs) {
        ++n;
        fails += same_layout_same_bytes(p[0], p[1]) ? 0 : 1;
    }
    std::printf("%s (%d of %d checks failed)\n", fails ? "FAIL" : "PASS", fails, n);
    return fails ? 1 : 0;
}
