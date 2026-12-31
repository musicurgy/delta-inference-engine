// tools/v41/engine/test_ds41_engram_src.cpp - the Engram rows from two sources must be identical: DeepSeek's safetensors
// shards (--engram DIR) vs a GGUF that carries the tables inline (--engram FILE.gguf, packed rows).  CPU + disk only.
//
//   test_ds41_engram_src --gguf MODEL.gguf --a SRC --b SRC --seq tokens.i32 [--rows 20000] [--threads 16] [--approx TOL]
//
// --dump FILE: also write --b's dequantized batch rows for positions 0..63 as records (u32 slot, u64 row of the slot's
// table, u64 row of the combined per_layer_token_embd tensor, then dim f32), for an outside decoder to compare bit for
// bit (tools/v41/engram_q5k_check.py: gguf-py's reference Q5_K dequantizer on the same blocks).
// --time K: then K decode-sized batches (3 tokens at random positions, no row cache, no hot set) through --a and --b,
// interleaved, start + wait timed: the read + dequantize cost a pass waits on.  --unmap: drop the backbone GGUF's mappings
// first (the engine keeps every shard mapped - a table inside a model shard is read while its file is mapped).
// --time-seq FILE: time positions after the checks' tokens, from another token file - rows the checks did not read (cold).
// --approx TOL: the sources hold different formats (DeepSeek's FP8 vs a re-quantized IQ4_NL table): no raw check; the
// batch rows of --b against --a's as relative L2 error per row (median / p99 / max printed, max must stay under TOL),
// and --b's own paths (batch reader, row cache, reference reader) still byte for byte against each other.
//
// SRC: a shard folder or a .gguf.  Checks, all byte for byte (memcmp of the raw rows / the dequantized floats):
//   1. read_raw on --rows random rows per slot (plus the first and last row);
//   2. the batch reader (start + wait) over the token file, n = 1, 7, 512, 4096 at several positions, no row cache;
//   3. the same through the row cache (every batch twice: the second pass is served from the cached raw rows);
//   4. the reference reader (rows_reference) on --b against the batch reader on --a;
//   5. STRATA_ENGRAM_READAHEAD's blocked batches (start blk = 256 / 100 / 7) on --b and its row cache: each block's columns
//      already final when wait_cols hands them over (64 columns at a time, table by table), the whole batch equal to the
//      plain one; and a cancelled batch's wait() returns without an error.
// Exit 0 and "IDENTICAL" when every check matches.
#include "ds41_engram.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <chrono>
#include <memory>
#include <vector>

using namespace strata;
using namespace strata::v41;

namespace {

std::vector<std::string> split_src(const std::string & s) {
#ifdef _WIN32
    const char sep = ';';
#else
    const char sep = ':';
#endif
    std::vector<std::string> v;
    for (size_t a = 0, b; a <= s.size(); a = b + 1) {
        b = s.find(sep, a);
        if (b == std::string::npos) b = s.size();
        if (b > a) v.push_back(s.substr(a, b - a));
    }
    return v;
}

bool same(const std::vector<std::vector<float>> & x, const std::vector<std::vector<float>> & y) {
    if (x.size() != y.size()) return false;
    for (size_t e = 0; e < x.size(); ++e)
        if (x[e].size() != y[e].size() || std::memcmp(x[e].data(), y[e].data(), x[e].size() * sizeof(float)) != 0) return false;
    return true;
}

// per row of `dim` floats: |x - y| / |x| (rows where x is all zero are skipped)
void row_errs(const std::vector<std::vector<float>> & x, const std::vector<std::vector<float>> & y, int64_t dim,
              std::vector<double> & errs) {
    for (size_t e = 0; e < x.size() && e < y.size(); ++e)
        for (size_t r = 0; r + (size_t) dim <= x[e].size() && r + (size_t) dim <= y[e].size(); r += (size_t) dim) {
            double nd = 0, nx = 0;
            for (int64_t i = 0; i < dim; ++i) {
                const double a = x[e][r + (size_t) i], b = y[e][r + (size_t) i];
                nd += (a - b) * (a - b);
                nx += a * a;
            }
            if (nx > 0) errs.push_back(std::sqrt(nd / nx));
        }
}

}  // namespace

int main(int argc, char ** argv) {
    std::string gguf, a_src, b_src, seq, dump, time_seq;
    int rows_n = 20000, threads = 16, time_k = 0;
    bool unmap = false;
    double tol = -1;   // --approx
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nxt = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (k == "--gguf") gguf = nxt();
        else if (k == "--a") a_src = nxt();
        else if (k == "--b") b_src = nxt();
        else if (k == "--seq") seq = nxt();
        else if (k == "--rows") rows_n = std::atoi(nxt().c_str());
        else if (k == "--threads") threads = std::atoi(nxt().c_str());
        else if (k == "--approx") tol = std::atof(nxt().c_str());
        else if (k == "--dump") dump = nxt();
        else if (k == "--time") time_k = std::atoi(nxt().c_str());
        else if (k == "--unmap") unmap = true;
        else if (k == "--time-seq") time_seq = nxt();
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2; }
    }
    if (gguf.empty() || a_src.empty() || b_src.empty() || seq.empty()) {
        std::fprintf(stderr, "usage: test_ds41_engram_src --gguf MODEL.gguf --a SRC --b SRC --seq tokens.i32\n");
        return 2;
    }
    auto mp = std::make_unique<GgufModel>(GgufModel::open(gguf));
    GgufModel & m = *mp;
    Ds41Geometry G;
    const std::string ge = ds41_read_geometry(m, G);
    if (!ge.empty()) { std::fprintf(stderr, "geometry: %s\n", ge.c_str()); return 1; }
    std::vector<int32_t> toks;
    {
        std::ifstream f(seq, std::ios::binary);
        int32_t x;
        while (f.read(reinterpret_cast<char *>(&x), 4)) if (x >= 0) toks.push_back(x);
    }
    if (toks.size() < 9000) { std::fprintf(stderr, "%s: need 9000+ tokens, got %zu\n", seq.c_str(), toks.size()); return 2; }
    toks.resize(std::min<size_t>(toks.size(), 20000));

    ds41_sys::setenv("STRATA_ENGRAM_HOT", "0", 1);
    ds41_sys::setenv("STRATA_ENGRAM_CACHE_ROWS", "0", 1);
    Ds41Engram A, B, C;   // C: --b with the row cache on
    std::string err;
    if (!A.open(G, split_src(a_src), threads, err)) { std::fprintf(stderr, "open --a: %s\n", err.c_str()); return 1; }
    if (!B.open(G, split_src(b_src), threads, err)) { std::fprintf(stderr, "open --b: %s\n", err.c_str()); return 1; }
    ds41_sys::setenv("STRATA_ENGRAM_CACHE_ROWS", "2000000", 1);
    if (!C.open(G, split_src(b_src), threads, err)) { std::fprintf(stderr, "open --b (cache): %s\n", err.c_str()); return 1; }
    int fails = 0;

    // 1. raw rows
    const int64_t rsz = std::max(A.raw_row_bytes(), B.raw_row_bytes());
    std::vector<uint8_t> ra((size_t) rsz), rb((size_t) rsz);
    std::mt19937_64 rng(1234);
    int64_t raw_checked = 0;
    for (size_t e = 0; tol < 0 && e < G.engram_layers.size(); ++e) {
        const int64_t rows = G.engram_rows[e];
        for (int k = 0; k < rows_n + 2; ++k) {
            const uint32_t r = k == 0 ? 0u : k == 1 ? (uint32_t) (rows - 1) : (uint32_t) (rng() % (uint64_t) rows);
            if (!A.read_raw((int) e, r, ra.data()) || !B.read_raw((int) e, r, rb.data())) {
                std::fprintf(stderr, "read_raw failed: slot %zu row %u\n", e, r);
                return 1;
            }
            if (std::memcmp(ra.data(), rb.data(), (size_t) rsz) != 0) {
                if (++fails <= 5) std::fprintf(stderr, "RAW DIFFERS: slot %zu row %u\n", e, r);
            }
            ++raw_checked;
        }
    }
    if (tol < 0) std::printf("1. read_raw: %" PRId64 " rows compared, %d differ\n", raw_checked, fails);
    else std::printf("1. read_raw: skipped (--approx: the sources hold different formats)\n");
    std::vector<double> errs;

    // 2-4. the batch reader over real tokens
    for (int64_t p = 0; p < (int64_t) toks.size(); ++p) { A.set_token(p, toks[(size_t) p]); B.set_token(p, toks[(size_t) p]); C.set_token(p, toks[(size_t) p]); }
    struct Case { int64_t pos0; int n; };
    const Case cases[] = { {0, 1}, {1, 1}, {100, 7}, {0, 512}, {777, 512}, {0, 4096}, {4096, 4096}, {8192, 4096},
                           {(int64_t) toks.size() - 1, 1}, {(int64_t) toks.size() - 512, 512} };
    int batches = 0, bfail = 0;
    std::vector<std::vector<float>> oa, ob, oc, orf, ok5;
    for (const Case & c : cases) {
        auto ba = A.start(c.pos0, c.n, oa, err);
        if (!ba || !A.wait(ba, err)) { std::fprintf(stderr, "A batch: %s\n", err.c_str()); return 1; }
        auto bb = B.start(c.pos0, c.n, ob, err);
        if (!bb || !B.wait(bb, err)) { std::fprintf(stderr, "B batch: %s\n", err.c_str()); return 1; }
        // exact mode: every --b path against --a; --approx: --b's batch rows near --a's, its other paths equal to it
        const std::vector<std::vector<float>> & ref = tol < 0 ? oa : ob;
        bool s2 = true;
        if (tol < 0) s2 = same(oa, ob);
        else {
            const size_t e0 = errs.size();
            row_errs(oa, ob, A.row_dim(), errs);
            for (size_t i = e0; i < errs.size(); ++i) s2 = s2 && errs[i] < tol;
        }
        bool s3 = true;
        for (int rep = 0; rep < 2; ++rep) {   // the second pass comes from the row cache
            auto bc = C.start(c.pos0, c.n, oc, err);
            if (!bc || !C.wait(bc, err)) { std::fprintf(stderr, "C batch: %s\n", err.c_str()); return 1; }
            s3 = s3 && same(ref, oc);
        }
        if (!B.rows_reference(c.pos0, c.n, orf, err)) { std::fprintf(stderr, "B reference: %s\n", err.c_str()); return 1; }
        const bool s4 = same(ref, orf);
        // 5. blocked batches: the columns wait_cols hands over are final, and the whole batch is the plain one's
        bool s5 = true;
        const std::vector<std::vector<float>> & pref = tol < 0 ? oa : ob;   // the plain batch rows of --b's format
        for (int blk : { 256, 100, 7 }) {
            for (int rep = 0; rep < 2; ++rep) {   // --b (no cache), then C (row cache: hits + reads mixed)
                Ds41Engram & X = rep ? C : B;
                auto bk = X.start(c.pos0, c.n, ok5, err, blk);
                if (!bk) { std::fprintf(stderr, "blocked batch: %s\n", err.c_str()); return 1; }
                const size_t per = (size_t) (X.n_cols() * X.row_dim());
                for (size_t e = 0; e < pref.size(); ++e)
                    for (int t0 = 0; t0 < c.n; t0 += 64) {
                        const int t1 = std::min(c.n, t0 + 64);
                        if (!X.wait_cols(bk, (int) e, t0, t1, err)) { std::fprintf(stderr, "wait_cols: %s\n", err.c_str()); return 1; }
                        s5 = s5 && std::memcmp(ok5[e].data() + (size_t) t0 * per, pref[e].data() + (size_t) t0 * per,
                                               (size_t) (t1 - t0) * per * sizeof(float)) == 0;
                    }
                if (!X.wait(bk, err)) { std::fprintf(stderr, "blocked wait: %s\n", err.c_str()); return 1; }
                s5 = s5 && same(pref, ok5);
            }
        }
        {   // a cancelled read-ahead: wait() returns, no error
            auto bk = B.start(c.pos0, c.n, ok5, err, 256);
            Ds41Engram::cancel(bk);
            if (!bk || !B.wait(bk, err)) { std::fprintf(stderr, "cancelled batch: %s\n", err.c_str()); return 1; }
        }
        ++batches;
        if (!s2 || !s3 || !s4 || !s5) {
            ++bfail;
            std::fprintf(stderr, "BATCH DIFFERS at pos %" PRId64 " n %d: batch %s, cached %s, reference %s, blocked %s\n", c.pos0, c.n,
                         s2 ? "same" : "DIFF", s3 ? "same" : "DIFF", s4 ? "same" : "DIFF", s5 ? "same" : "DIFF");
        }
    }
    std::printf("2-5. batches: %d cases (batch reader, row cache x2, reference reader, blocked x6 + cancel), %d differ; --b row cache: %" PRIu64
                " hits, %" PRIu64 " misses\n", batches, bfail, C.cache_hits(), C.cache_misses());
    if (tol >= 0 && !errs.empty()) {
        std::sort(errs.begin(), errs.end());
        std::printf("   --b vs --a, relative L2 error per row over %zu rows: median %.4f, p99 %.4f, max %.4f (tolerance %.3f)\n",
                    errs.size(), errs[errs.size() / 2], errs[errs.size() * 99 / 100], errs.back(), tol);
    }
    if (!dump.empty()) {   // --b's batch rows of positions 0..63 with their row ids
        const int n = 64;
        auto bd = B.start(0, n, ob, err);
        if (!bd || !B.wait(bd, err)) { std::fprintf(stderr, "dump batch: %s\n", err.c_str()); return 1; }
        std::FILE * f = std::fopen(dump.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", dump.c_str()); return 1; }
        const int64_t cols = B.n_cols(), dim = B.row_dim();
        std::vector<int64_t> ids((size_t) cols);
        int64_t recs = 0;
        uint64_t base = 0;
        for (size_t e = 0; e < G.engram_layers.size(); ++e) {
            for (int i = 0; i < n; ++i) {
                B.hash(i, (int) e, ids.data());
                for (int64_t c = 0; c < cols; ++c) {
                    if (ids[(size_t) c] < 0) continue;
                    const uint32_t slot = (uint32_t) e;
                    const uint64_t row = (uint64_t) ids[(size_t) c], abs = base + row;
                    std::fwrite(&slot, 4, 1, f);
                    std::fwrite(&row, 8, 1, f);
                    std::fwrite(&abs, 8, 1, f);
                    std::fwrite(&ob[e][(size_t) ((i * cols + c) * dim)], 4, (size_t) dim, f);
                    ++recs;
                }
            }
            base += (uint64_t) G.engram_rows[e];
        }
        std::fclose(f);
        std::printf("dump: %" PRId64 " rows of --b to %s\n", recs, dump.c_str());
    }
    if (time_k > 0) {
        if (unmap) mp.reset();   // m is not used below
        std::mt19937_64 tr(99);
        int64_t base = 16, span = (int64_t) toks.size() - 20;
        if (!time_seq.empty()) {   // fresh positions: tokens from another file, after the checks' range
            std::ifstream f2(time_seq, std::ios::binary);
            std::vector<int32_t> t2;
            int32_t x2;
            while (f2.read(reinterpret_cast<char *>(&x2), 4)) if (x2 >= 0) t2.push_back(x2);
            const int64_t b0 = (int64_t) toks.size();
            for (size_t q = 0; q < t2.size(); ++q) { A.set_token(b0 + (int64_t) q, t2[q]); B.set_token(b0 + (int64_t) q, t2[q]); }
            base = b0 + 16;
            span = (int64_t) t2.size() - 20;
        }
        std::vector<double> ta, tb;
        std::vector<std::vector<float>> o;
        for (int k = 0; k < time_k; ++k) {
            const int64_t p0 = base + (int64_t) (tr() % (uint64_t) span);
            for (int s2 = 0; s2 < 2; ++s2) {
                Ds41Engram & X = s2 ? B : A;
                const auto t0 = std::chrono::steady_clock::now();
                auto bt = X.start(p0, 3, o, err);
                if (!bt || !X.wait(bt, err)) { std::fprintf(stderr, "time batch: %s\n", err.c_str()); return 1; }
                (s2 ? tb : ta).push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        auto stat = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (double x : v) sum += x;
            std::printf("mean %.3f ms, median %.3f, p90 %.3f", sum / (double) v.size(), v[v.size() / 2], v[v.size() * 9 / 10]);
        };
        std::printf("time: %d batches of 3 tokens, threads %d, STRATA_ENGRAM_DIRECT=%s, backbone %s\n  --a: ", time_k, threads,
                    std::getenv("STRATA_ENGRAM_DIRECT") ? std::getenv("STRATA_ENGRAM_DIRECT") : "unset", unmap ? "unmapped" : "mapped");
        stat(ta);
        std::printf("\n  --b: ");
        stat(tb);
        std::printf("\n");
    }
    if (fails || bfail) { std::printf("DIFFERENT\n"); return 1; }
    std::printf(tol < 0 ? "IDENTICAL\n" : "CLOSE (within tolerance; --b's own paths identical)\n");
    return 0;
}
