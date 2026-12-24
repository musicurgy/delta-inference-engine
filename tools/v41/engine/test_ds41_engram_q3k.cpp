// tools/v41/engine/test_ds41_engram_q3k.cpp - Q3_K and Q2_K Engram tables (1214 GSQ-RCO "-Engram-Q3_K" / "-Engram-Q2_K"
// GSQ-RCO builds) through Ds41Engram, no model file needed: synthetic GGUFs of random rows, read back and compared bit for
// bit against decodes of ggml's block_q3_K / block_q2_K written here from the layouts (index by index, not dequant.hpp's
// loops).
//
//   test_ds41_engram_q3k [work dir]      (default: the current directory; its test files are removed at the end)
//
// Cases: per_layer_token_embd Q3_K and Q2_K in shard 3 of a 3-shard split (the 1214 layout); blk.{L}.engram_embd Q3_K and
// Q2_K per layer; blk.{L}.engram_embd IQ4_NL per layer (the existing path, whose size check now goes through row_of); a
// Q6_K table and a truncated Q3_K table refused at open.  Each readable case: read_raw on every row, the batch reader, the
// reference reader and a second batch from the row cache, all against the expected rows.  Exit 0 and "PASS" when every
// check holds.
#include "ds41_engram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::v41;

namespace {

constexpr uint32_t kQ3K = 11, kQ2K = 10, kQ6K = 14, kIq4nl = 20, kF32 = 0;
constexpr int64_t kDim = 512;   // two Q3_K blocks a row: the block stride inside a row is exercised too
int g_fails = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}

struct Tensor { std::string name; std::vector<uint64_t> shape; uint32_t type; std::vector<uint8_t> data; };
struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };

template <class T> void put(std::vector<uint8_t> & b, T v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof v);
}
void put_str(std::vector<uint8_t> & b, const std::string & s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
Kv kv_str(const std::string & k, const std::string & v) { Kv x { k, 8, {} }; put_str(x.val, v); return x; }
Kv kv_u16(const std::string & k, uint16_t v) { Kv x { k, 2, {} }; put(x.val, v); return x; }
Kv kv_i32(const std::string & k, int32_t v) { Kv x { k, 5, {} }; put(x.val, v); return x; }

// a GGUF v3 file, alignment 32; `cut` bytes dropped from the end (a truncated download)
void write_gguf(const std::string & path, const std::vector<Kv> & kvs, const std::vector<Tensor> & ts, size_t cut = 0) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, kvs.size());
    for (const Kv & k : kvs) { put_str(b, k.key); put<uint32_t>(b, k.type); b.insert(b.end(), k.val.begin(), k.val.end()); }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const Tensor & t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, (uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put<uint64_t>(b, d);
        put<uint32_t>(b, t.type);
        put<uint64_t>(b, off);
        offs.push_back(off);
        off = (off + t.data.size() + 31) / 32 * 32;
    }
    b.resize((b.size() + 31) / 32 * 32, 0);
    const size_t data0 = b.size();
    for (size_t i = 0; i < ts.size(); ++i) {
        b.resize(data0 + offs[i], 0);
        b.insert(b.end(), ts[i].data.begin(), ts[i].data.end());
    }
    b.resize(b.size() - std::min(cut, b.size()));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
}

float half_to_float(uint16_t h) {   // normal values only (the generator below makes no others)
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}

// ggml block_q3_K: hmask[32] | qs[64] | scales[12] | fp16 d.  Value i of the block: half n = i / 128, k = i % 128,
// shift group j = k / 32, sub = (k % 32) / 16, l = k % 16; scale index n * 8 + j * 2 + sub; 2-bit code from
// qs[n * 32 + sub * 16 + l] >> 2j; minus 4 unless bit (n * 4 + j) of hmask[sub * 16 + l] is set.
void ref_q3k(const uint8_t * blk, float * out) {
    const uint8_t * hm = blk, * qs = blk + 32, * s = blk + 96;
    uint16_t dh;
    std::memcpy(&dh, blk + 108, 2);
    const float d = half_to_float(dh);
    int sc[16];
    for (int j = 0; j < 16; ++j) {
        const int lo = j < 8 ? (s[j] & 15) : (s[j - 8] >> 4);
        const int hi = (s[8 + j % 4] >> (2 * (j / 4))) & 3;
        sc[j] = (lo | (hi << 4)) - 32;
    }
    for (int i = 0; i < 256; ++i) {
        const int n = i / 128, k = i % 128, j = k / 32, sub = (k % 32) / 16, l = k % 16;
        const int q = (qs[n * 32 + sub * 16 + l] >> (2 * j)) & 3;
        const int v = q - ((hm[sub * 16 + l] >> (n * 4 + j)) & 1 ? 0 : 4);
        const float dl = d * (float) sc[n * 8 + j * 2 + sub];
        out[i] = dl * (float) v;
    }
}

// ggml block_q2_K: scales[16] | qs[64] | fp16 d | fp16 dmin.  Value i: n, j, sub, l as for Q3_K; scale byte n * 8 + j * 2 +
// sub (low nibble scale, high nibble min); 2-bit code from qs[n * 32 + sub * 16 + l] >> 2j; value d * sc * q - dmin * m.
void ref_q2k(const uint8_t * blk, float * out) {
    const uint8_t * sc = blk, * qs = blk + 16;
    uint16_t dh, mh;
    std::memcpy(&dh, blk + 80, 2);
    std::memcpy(&mh, blk + 82, 2);
    const float d = half_to_float(dh), dmin = half_to_float(mh);
    for (int i = 0; i < 256; ++i) {
        const int n = i / 128, k = i % 128, j = k / 32, sub = (k % 32) / 16, l = k % 16;
        const uint8_t s = sc[n * 8 + j * 2 + sub];
        const int q = (qs[n * 32 + sub * 16 + l] >> (2 * j)) & 3;
        out[i] = d * (float) (s & 15) * (float) q - dmin * (float) (s >> 4);
    }
}

const int8_t kIq4nlValues[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
void ref_iq4nl(const uint8_t * blk, float * out) {   // fp16 d | 16 bytes: low nibble value j, high nibble j + 16
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const float d = half_to_float(dh);
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (float) kIq4nlValues[blk[2 + j] & 15];
        out[j + 16] = d * (float) kIq4nlValues[blk[2 + j] >> 4];
    }
}

int64_t blk_bytes(uint32_t ty) { return ty == kIq4nl ? 18 : ty == kQ2K ? 84 : ty == kQ6K ? 210 : 110; }
int64_t blk_elems(uint32_t ty) { return ty == kIq4nl ? 32 : 256; }
int64_t row_bytes(uint32_t ty) { return kDim / blk_elems(ty) * blk_bytes(ty); }

// random rows with valid normal fp16 scales per block (random bytes there could be inf / NaN)
std::vector<uint8_t> random_rows(uint32_t ty, int64_t rows, std::mt19937 & rng) {
    std::vector<uint8_t> v((size_t) (rows * row_bytes(ty)));
    for (auto & x : v) x = (uint8_t) rng();
    const int64_t bb = blk_bytes(ty), dpos = ty == kIq4nl ? 0 : ty == kQ2K ? 80 : ty == kQ6K ? 208 : 108;
    auto half = [&] { return (uint16_t) (((rng() & 1) << 15) | ((8 + rng() % 8) << 10) | (rng() & 1023)); };
    for (size_t at = 0; at < v.size(); at += (size_t) bb) {
        const uint16_t h = half();
        std::memcpy(&v[at + (size_t) dpos], &h, 2);
        if (ty == kQ2K) { const uint16_t m = half(); std::memcpy(&v[at + 82], &m, 2); }
    }
    return v;
}

Ds41Geometry geometry() {
    Ds41Geometry G;
    G.engram_layers = { 1, 14 };
    G.engram_heads = 2;
    G.engram_ngram = 3;
    G.engram_dim = kDim;
    G.engram_pad = 0;
    G.engram_primes = { 11, 13, 17, 19, 23, 29, 31, 37 };   // (ngram - 1) * heads = 4 a layer
    G.engram_rows = { 11 + 13 + 17 + 19, 23 + 29 + 31 + 37 };
    G.engram_mult = { 3, 5, 7, 11, 13, 17 };
    for (uint32_t t = 0; t < 50; ++t) G.engram_token_map.push_back(t % 40);
    return G;
}

// read the tables of `src` back every way the engine does and compare with the expected rows (tables[e] = raw rows)
void verify(const std::string & label, const Ds41Geometry & G, const std::string & src, uint32_t ty,
            const std::vector<std::vector<uint8_t>> & tables) {
    ds41_sys::setenv("STRATA_ENGRAM_HOT", "0", 1);
    ds41_sys::setenv("STRATA_ENGRAM_CACHE_ROWS", "1000", 1);
    Ds41Engram E;
    std::string err;
    if (!E.open(G, { src }, 4, err)) { check(false, label + ": open (" + err + ")"); return; }
    const int64_t rb = row_bytes(ty), bl = blk_elems(ty), bb = blk_bytes(ty);
    auto expect = [&](size_t e, int64_t r, float * o) {
        for (int64_t b = 0; b < kDim / bl; ++b) {
            const uint8_t * blk = &tables[e][(size_t) (r * rb + b * bb)];
            if (ty == kIq4nl) ref_iq4nl(blk, o + b * bl);
            else if (ty == kQ2K) ref_q2k(blk, o + b * bl);
            else ref_q3k(blk, o + b * bl);
        }
    };
    bool raw = true;
    std::vector<uint8_t> got((size_t) (kDim + kDim / 32));
    for (size_t e = 0; e < tables.size(); ++e)
        for (int64_t r = 0; r < G.engram_rows[e]; ++r)
            raw = raw && E.read_raw((int) e, (uint32_t) r, got.data()) &&
                  std::memcmp(got.data(), &tables[e][(size_t) (r * rb)], (size_t) rb) == 0;
    check(raw, label + ": read_raw, every row byte for byte");

    std::mt19937 rng(7);
    const int n = 300;
    for (int p = 0; p < n; ++p) E.set_token(p, (int) (rng() % 50));
    std::vector<std::vector<float>> batch, cached, reference;
    auto b1 = E.start(0, n, batch, err);
    const bool ok1 = b1 && E.wait(b1, err);
    auto b2 = E.start(0, n, cached, err);   // every row is in the row cache now
    const bool ok2 = b2 && E.wait(b2, err);
    const bool ok3 = E.rows_reference(0, n, reference, err);
    if (!ok1 || !ok2 || !ok3) { check(false, label + ": batch reads (" + err + ")"); return; }
    const int64_t cols = E.n_cols();
    std::vector<int64_t> ids((size_t) cols);
    std::vector<float> want((size_t) kDim);
    bool rows_ok = true;
    for (size_t e = 0; e < tables.size(); ++e)
        for (int t = 0; t < n; ++t) {
            E.hash(t, (int) e, ids.data());
            for (int64_t c = 0; c < cols; ++c) {
                expect(e, ids[(size_t) c], want.data());
                rows_ok = rows_ok && std::memcmp(&batch[e][(size_t) ((t * cols + c) * kDim)], want.data(), want.size() * sizeof(float)) == 0;
            }
        }
    check(rows_ok, label + ": batch rows equal the reference decode, bit for bit");
    check(batch == cached, label + ": the row cache's batch equals the first");
    check(batch == reference, label + ": the reference reader equals the batch reader");
}

void refused(const std::string & label, const Ds41Geometry & G, const std::string & src, const std::string & says) {
    Ds41Engram E;
    std::string err;
    const bool opened = E.open(G, { src }, 1, err);
    check(!opened && err.find(says) != std::string::npos, label + " (" + (opened ? std::string("opened") : err) + ")");
}

}  // namespace

int main(int argc, char ** argv) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(argc > 1 ? argv[1] : ".") / "ds41_engram_q3k_test";
    fs::create_directories(dir);
    const Ds41Geometry G0 = geometry();
    std::mt19937 rng(1214);
    const int64_t r1 = G0.engram_rows[0], r14 = G0.engram_rows[1];
    const std::vector<Kv> arch = { kv_str("general.architecture", "deepseek41") };

    for (const uint32_t ty : { kQ3K, kQ2K }) {
        const std::string tn = ty == kQ3K ? "Q3_K" : "Q2_K", stem = (dir / (ty == kQ3K ? "q3k" : "q2k")).string();
        {   // 1. the 1214 layout: both tables in one per_layer_token_embd, in shard 3 of 3
            const auto t1 = random_rows(ty, r1, rng), t14 = random_rows(ty, r14, rng);
            std::vector<uint8_t> both = t1;
            both.insert(both.end(), t14.begin(), t14.end());
            auto split = [&](int i) {
                return std::vector<Kv>{ kv_str("general.architecture", "deepseek41"), kv_u16("split.no", (uint16_t) i),
                                        kv_u16("split.count", 3), kv_i32("split.tensors.count", 2) };
            };
            write_gguf(stem + "-00001-of-00003.gguf", split(0), {});
            write_gguf(stem + "-00002-of-00003.gguf", split(1), { { "output_norm.weight", { 32 }, kF32, std::vector<uint8_t>(128, 0) } });
            write_gguf(stem + "-00003-of-00003.gguf", split(2),
                       { { "per_layer_token_embd.weight", { (uint64_t) kDim, (uint64_t) (r1 + r14) }, ty, both } });
            verify("split per_layer_token_embd " + tn, G0, stem + "-00001-of-00003.gguf", ty, { t1, t14 });
        }
        {   // 2. one tensor a layer
            const auto t1 = random_rows(ty, r1, rng), t14 = random_rows(ty, r14, rng);
            const std::string p = stem + "-layers.gguf";
            write_gguf(p, arch, { { "blk.1.engram_embd.weight", { (uint64_t) kDim, (uint64_t) r1 }, ty, t1 },
                                  { "blk.14.engram_embd.weight", { (uint64_t) kDim, (uint64_t) r14 }, ty, t14 } });
            verify("blk.L.engram_embd " + tn, G0, p, ty, { t1, t14 });
        }
    }
    {   // 3. the existing IQ4_NL per-layer path
        const auto t1 = random_rows(kIq4nl, r1, rng), t14 = random_rows(kIq4nl, r14, rng);
        const std::string p = (dir / "iq4nl-layers.gguf").string();
        write_gguf(p, arch, { { "blk.1.engram_embd.weight", { (uint64_t) kDim, (uint64_t) r1 }, kIq4nl, t1 },
                              { "blk.14.engram_embd.weight", { (uint64_t) kDim, (uint64_t) r14 }, kIq4nl, t14 } });
        verify("blk.L.engram_embd IQ4_NL", G0, p, kIq4nl, { t1, t14 });
    }
    {   // 4. refused: Q6_K tables (no reader for them), and a Q3_K table cut short
        const auto t = random_rows(kQ6K, r1 + r14, rng);
        const std::string p = (dir / "q6k.gguf").string();
        write_gguf(p, arch, { { "per_layer_token_embd.weight", { (uint64_t) kDim, (uint64_t) (r1 + r14) }, kQ6K, t } });
        refused("Q6_K per_layer_token_embd refused", G0, p, "is not IQ4_NL / MXFP8 / Q5_K / Q3_K / Q2_K");
        const auto t1 = random_rows(kQ3K, r1, rng), t14 = random_rows(kQ3K, r14, rng);
        const std::string q = (dir / "q3k-cut.gguf").string();
        write_gguf(q, arch, { { "blk.1.engram_embd.weight", { (uint64_t) kDim, (uint64_t) r1 }, kQ3K, t1 },
                              { "blk.14.engram_embd.weight", { (uint64_t) kDim, (uint64_t) r14 }, kQ3K, t14 } }, 100);
        refused("truncated Q3_K table refused", G0, q, "truncated");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("%s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
