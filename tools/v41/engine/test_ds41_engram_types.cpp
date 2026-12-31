// tools/v41/engine/test_ds41_engram_types.cpp - the Engram row reader against ggml's own dequantizers, bit for bit, for
// every ggml format it takes: IQ4_NL, Q5_K, Q6_K and Q8_0.  No model needed: per format a small GGUF with a made-up
// per_layer_token_embd (two tables, random blocks; their 16-bit scale factors run through all 65,536 values) is written to
// a scratch file, opened with Ds41Engram and read through hashed tokens.  CPU + ~20 MB of disk.  Exit 0 = PASS.
//
//   test_ds41_engram_types [SCRATCH.gguf]     (default: test_ds41_engram_types.tmp.gguf in the temp folder; removed at the end)
//
// Per format: the batch reader without and with the row cache (the second pass comes from it), the blocked batches of
// STRATA_ENGRAM_READAHEAD and the reference reader; all of it again with STRATA_ENGRAM_EARLY=1 (unbuffered reads, threads), on
// 1/14 of the rows: Windows does unbuffered reads one at a time, ~10,000 a second, while a file has pages in its cache, as
// this one, just written (the engine keeps no such file open: STRATA_FILE_TIER_UNMAP).
// A cancelled batch must not hurt the next one.  Q6_K and Q8_0 are refused by name without STRATA_ENGRAM_Q6Q8=1; a file
// that ends inside the tables is refused.
#include "ds41_engram.hpp"

#include "ds41_sys.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::v41;

namespace {

constexpr int64_t kDim = 256;
int fails = 0;

void check(const std::string & what, bool ok, const std::string & why = {}) {
    std::printf("%s  %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), ok || why.empty() ? "" : ": ", ok ? "" : why.c_str());
    if (!ok) ++fails;
}

struct Fmt { ggml_type type; const char * name; size_t block; int64_t n; std::vector<size_t> f16; };   // f16: offsets of its fp16 factors

template <class T> void put(std::string & s, T v) { s.append((const char *) &v, sizeof v); }
void put_str(std::string & s, const std::string & x) { put<uint64_t>(s, x.size()); s += x; }

/// a one-tensor GGUF; cut: bytes missing at the end
void write_gguf(const std::string & path, const Fmt & f, uint64_t rows, const std::vector<uint8_t> & data, size_t cut) {
    std::string h = "GGUF";
    put<uint32_t>(h, 3); put<uint64_t>(h, 1); put<uint64_t>(h, 1);
    put_str(h, "general.architecture"); put<uint32_t>(h, 8); put_str(h, "deepseek41");
    put_str(h, "per_layer_token_embd.weight"); put<uint32_t>(h, 2); put<uint64_t>(h, (uint64_t) kDim); put<uint64_t>(h, rows);
    put<uint32_t>(h, (uint32_t) f.type); put<uint64_t>(h, 0);
    h.resize((h.size() + 31) / 32 * 32, 0);
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o.write(h.data(), (std::streamsize) h.size());
    o.write((const char *) data.data(), (std::streamsize) (data.size() - cut));
}

bool same_bits(const float * a, const float * b, int64_t n) {   // two NaNs are equal: a NaN's payload is not a value
    for (int64_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, 4) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]))) return false;
    return true;
}

void test_formats(const std::string & path, bool early) {
    ds41_sys::setenv("STRATA_ENGRAM_HOT", "0", 1);
    ds41_sys::setenv("STRATA_FILE_TIER_UNMAP", "1", 1);   // STRATA_ENGRAM_EARLY reads unbuffered only with it

    // a small hash geometry of V4.1's shape: 2 tables, 3 n-gram orders x 8 heads
    Ds41Geometry G;
    G.engram_layers = { 1, 14 };
    G.engram_heads = 8; G.engram_dim = kDim; G.engram_ngram = 4; G.engram_pad = 0;
    std::mt19937_64 rng(41);
    for (int e = 0; e < 2; ++e) {
        int64_t rows = 0;
        for (int c = 0; c < 24; ++c) {
            const uint64_t p = (early ? (e ? 94 : 106) : (e ? 1500 : 1700)) + 2 * c + 1;
            G.engram_primes.push_back(p);
            rows += (int64_t) p;
        }
        G.engram_rows.push_back(rows);
        for (int i = 0; i < 4; ++i) G.engram_mult.push_back((int64_t) (rng() % 1000000007) | 1);
    }
    const int kVocab = 4096;
    for (int i = 0; i < kVocab; ++i) G.engram_token_map.push_back((uint32_t) (1 + rng() % 100000));
    const int64_t rows0 = G.engram_rows[0], total = rows0 + G.engram_rows[1];
    std::vector<int> toks(20000);
    for (int & t : toks) t = (int) (rng() % kVocab);

    const std::vector<Fmt> fmts = {
        { GGML_TYPE_IQ4_NL, "IQ4_NL", 18, 32, { 0 } },
        { GGML_TYPE_Q5_K, "Q5_K", 176, 256, { 0, 2 } },
        { GGML_TYPE_Q6_K, "Q6_K", 210, 256, { 208 } },
        { GGML_TYPE_Q8_0, "Q8_0", 34, 32, { 0 } },
    };
    for (const Fmt & f : fmts) {
        const std::string nm = f.name;
        const ggml_type_traits * tr = ggml_get_type_traits(f.type);
        const size_t row = (size_t) (kDim / f.n) * f.block;
        check(nm + ": ggml's block is " + std::to_string(f.block) + " bytes / " + std::to_string(f.n) + " values",
              tr->to_float && ggml_type_size(f.type) == f.block && ggml_blck_size(f.type) == f.n);
        std::vector<uint8_t> data((size_t) total * row);
        for (size_t i = 0; i + 8 <= data.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&data[i], &r, 8); }
        const size_t nblk = data.size() / f.block;
        for (size_t b = 0; b < nblk; ++b)
            for (size_t k = 0; k < f.f16.size(); ++k) {   // every 16-bit value: normal, subnormal, zero, inf, NaN, both signs
                const uint16_t v = (uint16_t) (b * (k ? 40503u : 1u));
                std::memcpy(&data[b * f.block + f.f16[k]], &v, 2);
            }
        write_gguf(path, f, (uint64_t) total, data, 0);
        std::vector<float> ref((size_t) (total * kDim));
        tr->to_float(data.data(), ref.data(), total * kDim);

        std::string err;
        if (!early && (f.type == GGML_TYPE_Q6_K || f.type == GGML_TYPE_Q8_0)) {   // (the switch stays on for the rest)
            for (const char * v : { "", "0", "10" }) {
                ds41_sys::setenv("STRATA_ENGRAM_Q6Q8", v, 1);
                Ds41Engram off;
                err.clear();
                const bool opened = off.open(G, { path }, 2, err);
                check(nm + ": refused by name with STRATA_ENGRAM_Q6Q8='" + v + "'",
                      !opened && err.find(nm) != std::string::npos && err.find("STRATA_ENGRAM_Q6Q8=1") != std::string::npos, err);
            }
            ds41_sys::setenv("STRATA_ENGRAM_Q6Q8", "1", 1);
        }
        for (int way = 0; way < 3; ++way) {
            const char * cache = way == 0 ? "0" : way == 1 ? "200000" : early ? "600" : "9000";   // (the last one fills up)
            const std::string with = early ? ", STRATA_ENGRAM_EARLY" : "";
            ds41_sys::setenv("STRATA_ENGRAM_EARLY", early ? "1" : "0", 1);
            ds41_sys::setenv("STRATA_ENGRAM_CACHE_ROWS", cache, 1);
            Ds41Engram E;
            err.clear();
            if (!E.open(G, { path }, 4, err)) { check(nm + ": opens", false, err); break; }
            check(nm + ": raw row " + std::to_string(row) + " bytes", E.raw_row_bytes() == (int64_t) row && !E.fp8_rows());
            for (int64_t p = 0; p < (int64_t) toks.size(); ++p) E.set_token(p, toks[(size_t) p]);
            std::set<int64_t> seen;
            int64_t compared = 0, bad = 0;
            bool io = true;
            auto run = [&](int64_t pos, int n, int mode) {   // mode 0: batch, 1: blocked batch, 2: the reference reader
                std::vector<std::vector<float>> out;
                if (mode == 2) io = io && E.rows_reference(pos, n, out, err);
                else {
                    auto b = E.start(pos, n, out, err, mode ? 256 : 0);
                    io = io && b && E.wait(b, err);
                }
                if (!io) return;
                std::vector<int64_t> ids(24);
                for (int e = 0; e < 2; ++e)
                    for (int t = 0; t < n; ++t) {
                        E.hash(pos + t, e, ids.data());
                        for (int c = 0; c < 24; ++c) {
                            const int64_t r = (e ? rows0 : 0) + ids[(size_t) c];
                            seen.insert(r);
                            ++compared;
                            if (!same_bits(&out[(size_t) e][(size_t) ((t * 24 + c) * kDim)], &ref[(size_t) (r * kDim)], kDim)) ++bad;
                        }
                    }
            };
            for (int rep = 0; rep < 2; ++rep)   // the second time from the row cache, when it is on
                for (int64_t p = 0; p + 4096 <= (int64_t) toks.size(); p += 4096) { E.direct_again(); run(p, 4096, 0); }
            run(100, 1, 0); run(5000, 3, 0); run(2000, early ? 1024 : 4096, 1);
            run(9000, early ? 801 : 4001, 1); run(300, 257, 1); run(300, 256, 1);
            run(7000, early ? 64 : 512, 2);   // the reference reader: row by row, one thread
            {   // two batches at once, and one given up: the others' rows stay right, table by table and block by block
                std::vector<std::vector<float>> x, y, z;
                auto bx = E.start(1000, 3000, x, err, 256);
                auto by = E.start(4000, 3000, y, err, 256);
                auto bz = E.start(8000, 3000, z, err, 256);
                Ds41Engram::cancel(bz);
                io = io && bx && by && bz && E.wait_cols(bx, 0, 0, 700, err) && E.wait(bz, err) && E.wait(by, err) && E.wait(bx, err);
                std::vector<int64_t> ids(24);
                for (int e = 0; io && e < 2; ++e)
                    for (int t = 0; t < 6000; ++t) {
                        E.hash(1000 + t, e, ids.data());
                        const std::vector<float> & o = (t < 3000 ? x : y)[(size_t) e];
                        for (int c = 0; c < 24; ++c, ++compared)
                            if (!same_bits(&o[(size_t) ((t % 3000 * 24 + c) * kDim)], &ref[(size_t) (((e ? rows0 : 0) + ids[(size_t) c]) * kDim)], kDim)) ++bad;
                    }
            }
            check(nm + with + (cache[0] == '0' ? ", no row cache: " : ", row cache: ") + std::to_string(compared) + " rows (" +
                      std::to_string(seen.size()) + " of the " + std::to_string(total) + ") equal ggml's, bit for bit",
                  io && bad == 0 && seen.size() > (size_t) total * 95 / 100 && (cache[0] == '0') == (E.cache_hits() == 0),
                  io ? std::to_string(bad) + " differ" : err);
        }
        if (early) continue;
        write_gguf(path, f, (uint64_t) total, data, 40);
        Ds41Engram cut;
        err.clear();
        check(nm + ": a file that ends inside the tables is refused", !cut.open(G, { path }, 2, err) && !err.empty(), "opened");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string path = argc > 1 ? argv[1] : (std::filesystem::temp_directory_path() / "test_ds41_engram_types.tmp.gguf").string();
    test_formats(path, false);
    test_formats(path, true);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
