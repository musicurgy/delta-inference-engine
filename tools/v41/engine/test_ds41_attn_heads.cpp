// STRATA_ATTN_HEADS (ds41_attn_heads.hpp) - two parts.
//   (no argument)   the rules, CPU only: which spans take the wider blocks, and that a resumed read ends up with the rows a
//                   full read of the same prompt has.  A model of the serve loop's reads (sub-batches from the resume point,
//                   STRATA_ENC_BOUND's replay, a conversation's rows reused by a longer or shorter prompt) stores for every row
//                   the span and the kernel that wrote it.  Control: without resume_point() wrong rows must show up.
//   --cuda [--n N]  the kernels, on the GPU (an estimated 2 - 2.5 GB of VRAM and 1.2 GB of RAM at the default
//                   N = 512, a fifth of that at --n 64: not beside a running engine): 8 / 16 / 32 heads a block against the
//                   same attention in FP64, for each of the three ways ds41_dense.cpp gathers the keys (the stock chain, STRATA_KGATHER=1's single gather,
//                   STRATA_KV_GATHER=1's op).  The three must agree byte for byte at each width, a wider block must be no
//                   further from FP64 than the usual one (x1.5), and must be another kernel (some output differs).  Prints the
//                   median time per width.
#include "ds41_attn_heads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#if defined(DS41_ATTN_HEADS_GPU)
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#endif

namespace ah = strata::v41::attn_heads;

static int fails = 0;
static void check(bool ok, const char * what) {
    if (!ok) { ++fails; std::printf("FAIL %s\n", what); }
}

// ---------------------------------------------------------------- the rules
namespace {
struct Row { int64_t span = -1, len = 0; int heads = 0; bool operator==(const Row & o) const { return span == o.span && len == o.len && heads == o.heads; } };
struct Reads { std::vector<Row> low, high; };   // the layers up to the last kv source / past it (rows below the cut: none)

// what feed() does with tokens [from, n): sub-batches of sb from `from`, the layers past the last kv source from the cut on
void read(Reads & r, int heads, int64_t from, int64_t n, int64_t sb, int64_t er) {
    r.low.resize((size_t) n);
    r.high.assign((size_t) n, Row {});
    const int64_t cut = from + std::max<int64_t>(0, n - er - from) / sb * sb;
    for (int64_t s = from; s < n; s += sb) {
        const int64_t len = std::min(sb, n - s);
        const Row w { s, len, ah::for_span(heads, len, s + len, n) };
        for (int64_t p = s; p < s + len; ++p) { r.low[(size_t) p] = w; if (s >= cut) r.high[(size_t) p] = w; }
    }
}

int64_t mismatches(int heads, bool step_back, int cases, int64_t & resumes, int64_t & wide) {
    std::mt19937 rng(20261224);
    int64_t bad = 0;
    for (int i = 0; i < cases; ++i) {
        const int64_t sb = rng() % 4 ? 512 : 1024, er = rng() % 4 ? 128 : 256;
        const int64_t na = 1024 + rng() % 8000, nb = 1024 + rng() % 8000;
        const int64_t lcp = std::min({ na, nb - 1, (int64_t) (rng() % 2 ? na - rng() % 600 : 1 + rng() % 9000) }) & ~(int64_t) 1;
        if (lcp <= 0) continue;
        const int64_t f = (nb - er) / sb * sb;   // tail_point()
        if (f <= 0) continue;
        int64_t rs = lcp >= f ? f : lcp / sb * sb;
        if (step_back) rs = ah::resume_point(heads, rs, na, sb);
        if (rs <= 0) continue;
        ++resumes;
        Reads a, full;
        read(a, heads, 0, na, sb, er);
        read(full, heads, 0, nb, sb, er);
        for (const Row & w : full.low) wide += w.heads > 0;
        a.low.resize((size_t) rs);               // the rows the resume keeps
        read(a, heads, rs, nb, sb, er);
        bool ok = true;
        for (int64_t p = 0; p < nb; ++p) ok = ok && a.low[(size_t) p] == full.low[(size_t) p] && a.high[(size_t) p] == full.high[(size_t) p];
        for (int64_t p = nb - 128; p < nb; ++p) ok = ok && full.low[(size_t) p].heads == 0;   // the prompt's last tokens
        if (er == 128) for (const Row & w : full.high) ok = ok && w.heads == 0;                // the whole replay
        bad += !ok;
    }
    return bad;
}
}

static void rules() {
    bool bad = false;
    check(ah::parse(nullptr) == 0 && ah::parse("") == 0 && ah::parse("8", &bad) == 0 && !bad && ah::parse("0", &bad) == 0 && !bad, "off by default");
    check(ah::parse("16") == 16 && ah::parse("32", &bad) == 32 && !bad, "16 and 32");
    check(ah::parse("64", &bad) == 0 && bad && ah::parse("32x", &bad) == 0 && bad, "anything else is refused");
    for (int64_t n : { 1, 2, 6, 16, 63 }) check(ah::for_span(32, n, 1000, 100000) == 0, "a pass under 64 rows keeps 8 heads");
    check(ah::for_span(32, 64, 1000, 100000) == 32 && ah::for_span(16, 512, 512, 640) == 16, "a prompt span takes them");
    check(ah::for_span(32, 512, 513, 640) == 0 && ah::for_span(32, 512, 640, 640) == 0, "not into the last 128 tokens");
    check(ah::for_span(32, 512, 512, -1) == 0, "not when the prompt's end is unknown");
    check(ah::for_span(0, 512, 512, 100000) == 0, "off: never");
    check(ah::resume_point(0, 1024, 1024, 512) == 1024 && ah::resume_point(32, 1024, 1152, 512) == 1024 &&
          ah::resume_point(32, 1024, 1151, 512) == 512 && ah::resume_point(32, 512, 512, 512) == 0, "resume_point");
    for (int h : { 0, 16, 32 }) {
        int64_t resumes = 0, wide = 0, r2 = 0, w2 = 0;
        const int64_t with = mismatches(h, true, 4000, resumes, wide), without = mismatches(h, false, 4000, r2, w2);
        std::printf("rules, %2d heads: %lld resumes, %lld rows on wide blocks; resumed != full read: %lld (control without the step back: %lld)\n",
                    h ? h : 8, (long long) resumes, (long long) wide, (long long) with, (long long) without);
        check(resumes > 1000 && with == 0, "a resumed read equals a full read");
        check(h ? (without > 0 && wide > 0) : (without == 0 && wide == 0), "the control");
    }
}

// ---------------------------------------------------------------- the kernels
#if defined(DS41_ATTN_HEADS_GPU) && defined(GGML_FLASH_ATTN_BLOCK_HEADS) && defined(GGML_DSV41_KV_GATHER)
static ggml_tensor * rows16(ggml_context * c, ggml_tensor * a, ggml_tensor * idx) {   // ds41_dense.cpp rows_as(.., true)
    ggml_tensor * t = ggml_get_rows(c, a, idx);
    if (t->type == GGML_TYPE_F32) {
        t->type = GGML_TYPE_F16;
        t->nb[0] = ggml_type_size(GGML_TYPE_F16);
        for (int i = 1; i < GGML_MAX_DIMS; ++i) t->nb[i] = t->nb[i - 1] * t->ne[i - 1];
    }
    return t;
}

static void kernels(int64_t n, int64_t K, ggml_type comp_t, bool sinks_on) {
    const int64_t DH = 512, NH = 64, SWA = 128, RAW = 144, CAP = 2048, M0 = SWA + K, MP = (M0 + 255) / 256 * 256, pad = MP - M0;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { check(false, "no CUDA device"); return; }
    ggml_init_params ip = { ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ci = ggml_init(ip), * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(ci, GGML_TYPE_F32, DH, NH, n);
    ggml_tensor * ring = ggml_new_tensor_2d(ci, GGML_TYPE_F32, DH, RAW), * rows = ggml_new_tensor_2d(ci, GGML_TYPE_F32, DH, n);
    ggml_tensor * comp = ggml_new_tensor_2d(ci, comp_t, DH, CAP), * zpad = ggml_new_tensor_2d(ci, GGML_TYPE_F16, DH, 1);
    ggml_tensor * widx = ggml_new_tensor_2d(ci, GGML_TYPE_I32, SWA, n), * sel = K ? ggml_new_tensor_2d(ci, GGML_TYPE_I32, K, n) : nullptr;
    ggml_tensor * mw = ggml_new_tensor_2d(ci, GGML_TYPE_F32, SWA, n), * selm = K ? ggml_new_tensor_2d(ci, GGML_TYPE_F32, K, n) : nullptr;
    ggml_tensor * one = ggml_new_tensor_2d(ci, GGML_TYPE_I32, MP, n);          // KGATHER's index list
    ggml_tensor * zidx = ggml_new_tensor_1d(ci, GGML_TYPE_I32, std::max<int64_t>(1, pad * n)), * iota = ggml_new_tensor_1d(ci, GGML_TYPE_I32, CAP);
    ggml_tensor * sinks = ggml_new_tensor_1d(ci, GGML_TYPE_F32, NH);
    ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors(ci, be);
    if (!bi) { check(false, "input allocation"); return; }

    std::mt19937_64 rng(4141 + (uint64_t) n + (uint64_t) K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill = [&](ggml_tensor * t, float s) {
        std::vector<float> v((size_t) ggml_nelements(t));
        for (auto & x : v) x = nd(rng) * s;
        if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }
        else {   // any packed type: random bytes with sane scales (NVFP4: 4 UE4M3 scales, then 32 bytes of E2M1 pairs)
            std::vector<uint8_t> b(ggml_nbytes(t));
            for (auto & x : b) x = (uint8_t) rng();
            for (size_t o = 0; o + 36 <= b.size(); o += 36) for (int j = 0; j < 4; ++j) b[o + (size_t) j] = (uint8_t) (0x28 + rng() % 12);
            ggml_backend_tensor_set(t, b.data(), 0, b.size());
        }
    };
    fill(q, 0.6f); fill(ring, 0.8f); fill(rows, 0.8f); fill(comp, 0.8f); fill(sinks, sinks_on ? 1.0f : 0.0f);
    const std::vector<uint8_t> z((size_t) DH * 2, 0);
    ggml_backend_tensor_set(zpad, z.data(), 0, z.size());
    std::vector<int32_t> iw((size_t) (SWA * n)), is((size_t) (K * n)), i1((size_t) (MP * n)), iz((size_t) zidx->ne[0], 0), io((size_t) CAP);
    std::vector<float> fw((size_t) (SWA * n)), fs((size_t) (K * n));
    for (int64_t i = 0; i < CAP; ++i) io[(size_t) i] = (int32_t) i;
    for (int64_t t = 0; t < n; ++t) for (int64_t j = 0; j < MP; ++j) {
        const bool off = rng() % 16 == 0 && j != 0;
        int32_t g = (int32_t) (RAW + n + CAP);                                     // the zero row
        if (j < SWA) { iw[(size_t) (t * SWA + j)] = g = (int32_t) (rng() % (uint64_t) (RAW + n)); fw[(size_t) (t * SWA + j)] = off ? -INFINITY : 0.0f; }
        else if (j < M0) {
            const int32_t s = (int32_t) (rng() % (uint64_t) CAP);
            is[(size_t) (t * K + j - SWA)] = s; fs[(size_t) (t * K + j - SWA)] = off ? -INFINITY : 0.0f; g = (int32_t) (RAW + n) + s;
        }
        i1[(size_t) (t * MP + j)] = g;
    }
    ggml_backend_tensor_set(widx, iw.data(), 0, iw.size() * 4); ggml_backend_tensor_set(mw, fw.data(), 0, fw.size() * 4);
    if (K) { ggml_backend_tensor_set(sel, is.data(), 0, is.size() * 4); ggml_backend_tensor_set(selm, fs.data(), 0, fs.size() * 4); }
    ggml_backend_tensor_set(one, i1.data(), 0, i1.size() * 4); ggml_backend_tensor_set(zidx, iz.data(), 0, iz.size() * 4);
    ggml_backend_tensor_set(iota, io.data(), 0, io.size() * 4);

    // ---- the key block and the mask as build_attn makes them: 0 the stock chain, 1 STRATA_KGATHER, 2 STRATA_KV_GATHER
    ggml_tensor * k[3], * m[3];
    ggml_tensor * wsrc = ggml_concat(c, ring, rows, 1);
    k[0] = ggml_reshape_3d(c, rows16(c, wsrc, ggml_reshape_1d(c, widx, SWA * n)), DH, SWA, n);
    ggml_tensor * mall = mw;
    if (K) {
        k[0] = ggml_concat(c, k[0], ggml_reshape_3d(c, rows16(c, comp, ggml_reshape_1d(c, sel, K * n)), DH, K, n), 1);
        mall = ggml_concat(c, mall, selm, 0);
    }
    if (pad) {
        k[0] = ggml_concat(c, k[0], ggml_reshape_3d(c, rows16(c, zpad, zidx), DH, pad, n), 1);
        mall = ggml_concat(c, mall, ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, pad, n), -INFINITY), 0);
    }
    m[0] = m[1] = ggml_cast(c, ggml_reshape_4d(c, mall, MP, 1, 1, n), GGML_TYPE_F16);
    ggml_tensor * src = ggml_concat(c, ggml_concat(c, ggml_cast(c, wsrc, GGML_TYPE_F16), rows16(c, comp, iota), 1), zpad, 1);
    k[1] = ggml_reshape_3d(c, rows16(c, src, ggml_reshape_1d(c, one, MP * n)), DH, MP, n);
    k[2] = ggml_dsv41_kv_gather(c, ring, rows, widx, K ? comp : nullptr, sel, MP);
    m[2] = ggml_reshape_4d(c, ggml_dsv41_kv_mask(c, mw, selm, MP), MP, 1, 1, n);

    const int width[3] = { 0, 16, 32 };
    ggml_tensor * q4 = ggml_permute(c, ggml_reshape_4d(c, q, DH, NH, 1, n), 0, 2, 1, 3), * out[3][3];
    ggml_cgraph * gf = ggml_new_graph_custom(c, 512, false);
    for (int g = 0; g < 3; ++g) for (int w = 0; w < 3; ++w) {
        ggml_tensor * k4 = ggml_reshape_4d(c, k[g], DH, MP, 1, n);
        ggml_tensor * o = out[g][w] = ggml_flash_attn_ext(c, q4, k4, k4, m[g], 1.0f / std::sqrt((float) DH), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o, sinks);
        if (width[w]) ggml_flash_attn_ext_set_block_heads(o, width[w]);
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
    }
    ggml_set_output(k[2]);
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(al, gf) || ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { check(false, "graph"); return; }

    std::vector<float> r[3][3];
    for (int g = 0; g < 3; ++g) for (int w = 0; w < 3; ++w) {
        r[g][w].resize((size_t) (DH * NH * n));
        ggml_backend_tensor_get(out[g][w], r[g][w].data(), 0, r[g][w].size() * 4);
    }
    // ---- the reference: FP64 over the F16 keys the kernels read, for up to 6 of the queries
    std::vector<ggml_fp16_t> kh((size_t) (DH * MP * n));
    ggml_backend_tensor_get(k[2], kh.data(), 0, kh.size() * 2);
    std::vector<float> qh((size_t) (DH * NH * n)), sk((size_t) NH);
    ggml_backend_tensor_get(q, qh.data(), 0, qh.size() * 4);
    ggml_backend_tensor_get(sinks, sk.data(), 0, sk.size() * 4);
    double e2[3] = { 0, 0, 0 }, ref2 = 0;
    std::vector<double> kd((size_t) (DH * MP)), sc((size_t) MP), o((size_t) DH);
    for (int64_t t = 0; t < n; t += std::max<int64_t>(1, (n + 5) / 6)) {
        for (int64_t i = 0; i < DH * MP; ++i) kd[(size_t) i] = ggml_fp16_to_fp32(kh[(size_t) (t * DH * MP + i)]);
        for (int64_t h = 0; h < NH; ++h) {
            const float * qp = qh.data() + (t * NH + h) * DH;
            double top = sk[(size_t) h], sum = 0;
            for (int64_t j = 0; j < MP; ++j) {
                const bool on = j < SWA ? std::isfinite(fw[(size_t) (t * SWA + j)]) : j < M0 && std::isfinite(fs[(size_t) (t * K + j - SWA)]);
                double d = 0;
                for (int64_t i = 0; on && i < DH; ++i) d += (double) qp[i] * kd[(size_t) (j * DH + i)];
                sc[(size_t) j] = on ? d / std::sqrt((double) DH) : -INFINITY;
                top = std::max(top, sc[(size_t) j]);
            }
            std::fill(o.begin(), o.end(), 0.0);
            sum = std::exp(sk[(size_t) h] - top);
            for (int64_t j = 0; j < MP; ++j) {
                const double p = std::exp(sc[(size_t) j] - top);
                sum += p;
                if (p > 0) for (int64_t i = 0; i < DH; ++i) o[(size_t) i] += p * kd[(size_t) (j * DH + i)];
            }
            for (int64_t i = 0; i < DH; ++i) {
                const double v = o[(size_t) i] / sum;
                ref2 += v * v;
                for (int w = 0; w < 3; ++w) { const double e = r[0][w][(size_t) ((t * NH + h) * DH + i)] - v; e2[w] += e * e; }
            }
        }
    }
    double err[3];
    for (int w = 0; w < 3; ++w) err[w] = std::sqrt(e2[w] / ref2);
    char what[160];
    for (int w = 0; w < 3; ++w) {
        std::snprintf(what, sizeof what, "n %lld K %lld, %d heads: the three gathers give the same bytes", (long long) n, (long long) K, w ? width[w] : 8);
        check(r[0][w] == r[1][w] && r[0][w] == r[2][w], what);
        std::snprintf(what, sizeof what, "n %lld K %lld, %d heads: error %.3g (8 heads: %.3g)", (long long) n, (long long) K, w ? width[w] : 8, err[w], err[0]);
        check(std::isfinite(err[w]) && err[w] < 1e-2 && err[w] <= err[0] * 1.5, what);
        if (w) check(r[0][w] != r[0][0], "the wider block is another kernel (its output is bit-equal to 8 heads: the hint did not arrive)");
    }
    // ---- the time: one flash-attn alone, on the gathered keys
    double med[3];
    for (int w = 0; w < 3; ++w) {
        ggml_context * ct = ggml_init(ip);
        ggml_tensor * kk = ggml_new_tensor_4d(ct, GGML_TYPE_F16, DH, MP, 1, n), * mm = ggml_new_tensor_4d(ct, GGML_TYPE_F16, MP, 1, 1, n);
        ggml_tensor * ot = ggml_flash_attn_ext(ct, ggml_permute(ct, ggml_reshape_4d(ct, q, DH, NH, 1, n), 0, 2, 1, 3), kk, kk, mm,
                                               1.0f / std::sqrt((float) DH), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(ot, sinks);
        if (width[w]) ggml_flash_attn_ext_set_block_heads(ot, width[w]);
        ggml_cgraph * gt = ggml_new_graph_custom(ct, 32, false);
        ggml_build_forward_expand(gt, ot);
        ggml_backend_buffer_t bt = ggml_backend_alloc_ctx_tensors(ct, be);
        if (!bt) { check(false, "timing allocation"); return; }
        ggml_backend_tensor_set(kk, kh.data(), 0, kh.size() * 2);
        std::vector<ggml_fp16_t> mh((size_t) (MP * n), ggml_fp32_to_fp16(0.0f));
        ggml_backend_tensor_set(mm, mh.data(), 0, mh.size() * 2);
        std::vector<double> ms;
        for (int i = 0; i < 25; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gt);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        med[w] = ms[ms.size() / 2];
        ggml_backend_buffer_free(bt);
        ggml_free(ct);
    }
    std::printf("n %4lld keys %4lld (%s, sinks %s): error vs FP64 8 / 16 / 32 heads %.2e / %.2e / %.2e; median ms %.3f / %.3f / %.3f\n", (long long) n,
                (long long) MP, ggml_type_name(comp_t), sinks_on ? "random" : "0", err[0], err[1], err[2], med[0], med[1], med[2]);
    ggml_gallocr_free(al);
    ggml_backend_buffer_free(bi);
    ggml_free(c); ggml_free(ci);
    ggml_backend_free(be);
}
#endif

int main(int argc, char ** argv) {
    bool cuda = false;
    int64_t n_max = 512;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cuda") cuda = true;
        else if (std::string(argv[i]) == "--n" && i + 1 < argc) n_max = std::max(64, std::atoi(argv[++i]));
    }
    rules();
    if (cuda) {
#if defined(DS41_ATTN_HEADS_GPU) && defined(GGML_FLASH_ATTN_BLOCK_HEADS) && defined(GGML_DSV41_KV_GATHER)
        for (int64_t n : { (int64_t) 64, (int64_t) 100, n_max }) {
            kernels(n, 512, GGML_TYPE_NVFP4, true);
            kernels(n, 0, GGML_TYPE_NVFP4, true);      // a window-only layer
        }
        kernels(n_max, 128, GGML_TYPE_F32, false);     // no padding
#else
        std::printf("--cuda: built without the CUDA backend or against a ggml without this repository's patch\n");
        return 2;
#endif
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
