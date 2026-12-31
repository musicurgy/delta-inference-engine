// src/kernels/native_expert_bench.cpp - the grouped native experts on real GGUF rows: one kernel layout against
// another, bit for bit, and each one's time.
//
//     native_expert_bench <any shard.gguf> <layer[,layer...]> <groups> <tokens per group> <ref> <new> [iters]
//     native_expert_bench synth <gu type>/<down type>[,...] <groups> <tokens per group> <ref> <new> [iters]
//     native_expert_bench --bytes
//
// <ref> and <new> name a layout: a number is a STRATA_EXP_MODE value (0 = the CUDA layout), "d72" is layout 0 with the
// four-rows-per-warp down kernel (STRATA_DOWN72), "gu2" / "gu3" is layout 0 with two gate/up rows per warp (STRATA_GU2=1
// / 2); "d72+gu2" is both.  <tokens per group> 0 = mixed groups, 1-3 tokens as a writing pass has them (1.6 on average).
// The expert shape is the tensors' own (DeepSeek-V4.1: 5120 / 2304); "synth" takes random blocks
// at that shape and needs no model.
//
// A group is one expert (distinct blobs, ~2 to 11 MB each, so G >= 8 does not fit in L2); its entries read distinct
// tokens of an 8-token window.  The output must be bitwise equal to the reference layout's: the verify window's text
// depends on it.
//
// --bytes: the byte comparison alone, at 5120 / 2304 on random blocks: the down kernel for types 10, 16, 17, 18, 19
// and 22, and STRATA_GU2's two gate/up variants for 16, 19 and 22, at 1-8 entries and 1, 2, 8 and 24 groups, then groups of mixed
// sizes with empty and unused ones.  Exit code 1 when a byte differs.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {

constexpr int NTOK = 8;
constexpr int64_t DS41_EMBD = 5120, DS41_FF = 2304;
enum Phase { ALL = 0, GU_ACT = 1, DOWN = 2, GU = 3 };   // native_expert_set_mode's phases

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "native_expert_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}

struct Buf {   // device memory
    void* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t bytes) : n(bytes) { ck(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    template<typename T> T* as() const { return (T*) p; }
    void put(const void* src, size_t bytes, size_t at = 0) {
        if (bytes) ck(cudaMemcpy((uint8_t*) p + at, src, bytes, cudaMemcpyHostToDevice), "upload");
    }
};

struct Variant {
    std::string name;
    int mode = 0;
    bool d72 = false;
    int gu2 = 0;   // STRATA_GU2's variant
};

bool parse_variant(const std::string& s, Variant& v) {
    v.name = s;
    std::string t = s;
    if (t.rfind("d72+", 0) == 0) { v.d72 = true; t = t.substr(4); }
    if (t == "d72") { v.d72 = true; return true; }
    if (t == "gu2" || t == "gu3") {
#ifdef STRATA_GU2_BENCH
        v.gu2 = t == "gu2" ? 1 : 2;
        return true;
#else
        std::fprintf(stderr, "this build has no STRATA_GU2\n");
        return false;
#endif
    }
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) {
        std::fprintf(stderr, "layout '%s': a STRATA_EXP_MODE number, d72, gu2, gu3, d72+gu2 or d72+gu3\n", s.c_str());
        return false;
    }
    v.mode = std::atoi(s.c_str());
    return true;
}

// `bytes` of random blocks of format t with a finite fp16 scale in each: random bytes are valid codes in every format here
void random_blocks(int t, uint8_t* w, size_t bytes, std::mt19937_64& rng) {
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        const uint64_t r = rng();
        std::memcpy(w + i, &r, 8);
    }
    for (; i < bytes; ++i) w[i] = (uint8_t) rng();
    const size_t bs = K::iq_row_bytes(t, 256);
    auto scale = [&](size_t at) {   // +- 2^-13 .. 2^-6
        const uint64_t r = rng();
        const uint16_t h = (uint16_t) (((r & 3) == 0 ? 0x8000 : 0) | ((2 + (r >> 8) % 7) << 10) | ((r >> 16) & 1023));
        std::memcpy(w + at, &h, 2);
    };
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        if (t == 10) { scale(o + 80); scale(o + 82); }   // Q2_K: scales[16], qs[64], d, dmin
        else scale(o);
    }
}

// one call: G groups with their entries, on the device
struct Case {
    K::NativeExpertLayout L;
    int G, NE, cap_g, cap_e;
    Buf blobs, x, xq, scr, out, ptr, start, n, dst, tok;
    cudaStream_t s;

    // counts: entries per group; the call has `spare` more group and entry slots than it uses
    template<typename Fill>
    Case(const K::NativeExpertLayout& layout, const std::vector<int>& counts, int spare, bool shuffle_dst, uint32_t seed,
         cudaStream_t stream, Fill&& fill)
        : L(layout), G((int) counts.size()), NE(std::accumulate(counts.begin(), counts.end(), 0)), cap_g(G + spare),
          cap_e(NE + spare), blobs((size_t) G * L.bytes), x((size_t) NTOK * L.n_embd * 4),
          xq((size_t) NTOK * L.n_embd / 32 * 36), scr(K::native_expert_scratch_bytes(cap_e, L.n_ff)),
          out((size_t) cap_e * L.n_embd * 4), ptr((size_t) cap_g * 8), start((size_t) (cap_g + 1) * 4), n(4),
          dst((size_t) cap_e * 4), tok((size_t) cap_e * 4), s(stream) {
        std::vector<unsigned long long> hp;
        std::vector<int32_t> hs(1, 0), hd((size_t) NE), ht;
        std::vector<uint8_t> blob(L.bytes);
        for (int g = 0; g < G; ++g) {
            fill(g, blob.data());
            blobs.put(blob.data(), L.bytes, (size_t) g * L.bytes);
            hp.push_back((unsigned long long) (blobs.as<uint8_t>() + (size_t) g * L.bytes));
            hs.push_back(hs.back() + counts[(size_t) g]);
            for (int j = 0; j < counts[(size_t) g]; ++j) ht.push_back((g * 3 + j) % NTOK);
        }
        std::iota(hd.begin(), hd.end(), 0);
        std::mt19937 rng(seed);
        if (shuffle_dst) std::shuffle(hd.begin(), hd.end(), rng);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> hx((size_t) NTOK * L.n_embd);
        for (auto& v : hx) v = nd(rng);
        if (shuffle_dst) std::fill(hx.end() - L.n_embd, hx.end(), 0.0f);   // the byte test: one token is all zeros
        x.put(hx.data(), hx.size() * 4);
        ptr.put(hp.data(), hp.size() * 8);
        start.put(hs.data(), hs.size() * 4);
        n.put(&G, 4);
        dst.put(hd.data(), hd.size() * 4);
        tok.put(ht.data(), ht.size() * 4);
        K::quantize_q8_1_rows(x.as<float>(), NTOK, L.n_embd, xq.p, s);
    }
    size_t part() const { return ((size_t) cap_e * L.n_ff * 4 + 255) & ~(size_t) 255; }   // gate | up in the scratch
    float* gate() const { return scr.as<float>(); }
    float* up() const { return (float*) (scr.as<uint8_t>() + part()); }

    bool run(const Variant& v, int phase, int64_t grid_groups = 0) {   // false: the layout has no such kernel
        const auto* gp = ptr.as<unsigned long long>();
#ifdef STRATA_GU2_BENCH
        if (v.gu2 && (K::iq_old_kernels() || !K::native_gu2_covers(L))) return false;   // it would be the old kernel again
        const long long before = K::native_gu2_launches();
#endif
        K::native_expert_set_gu2(v.gu2);
        K::native_expert_set_down72(v.d72 ? 1 : 0);
        K::native_expert_set_mode(v.mode, phase);
        K::native_expert_grouped(L, gp, start.as<int32_t>(), n.as<int32_t>(), dst.as<int32_t>(), tok.as<int32_t>(), cap_g,
                                 cap_e, xq.p, scr.p, out.as<float>(), s, grid_groups);
#ifdef STRATA_GU2_BENCH
        if (v.gu2 && phase != DOWN && K::native_gu2_launches() == before) {   // STRATA_EXP_MODE_T<type> goes first
            std::fprintf(stderr, "native_expert_bench: %s: another gate/up kernel ran (STRATA_EXP_MODE_T%d set?)\n",
                         v.name.c_str(), L.gu_type);
            std::exit(2);
        }
#endif
        return true;
    }
    // the floats a layout writes: the output rows, or the gate and up rows; 0xff where nothing is
    std::vector<uint32_t> result(const Variant& v, bool gu, int64_t grid_groups = 0) {
        ck(cudaMemsetAsync(out.p, 0xff, out.n, s), "memset");
        ck(cudaMemsetAsync(scr.p, 0xff, scr.n, s), "memset");
        if (!run(v, gu ? GU : ALL, grid_groups)) {
            std::fprintf(stderr, "native_expert_bench: %s does not take type %d at %lld / %lld\n", v.name.c_str(), L.gu_type,
                         (long long) L.n_embd, (long long) L.n_ff);
            std::exit(2);
        }
        std::vector<uint32_t> o((gu ? 2 * part() : out.n) / 4);
        ck(cudaMemcpyAsync(o.data(), gu ? scr.p : out.p, o.size() * 4, cudaMemcpyDeviceToHost, s), "read back");
        ck(cudaStreamSynchronize(s), "kernels");
        return o;
    }
};

struct Diff { size_t n = 0, total = 0, written = 0, nonfinite = 0; double worst = 0; };
Diff compare(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    Diff d;
    d.total = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        float x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (a[i] != 0xffffffffu) { ++d.written; d.nonfinite += !std::isfinite(x); }
        if (a[i] == b[i]) continue;
        ++d.n;
        d.worst = std::fmax(d.worst, std::fabs((double) x - y) / (std::fabs((double) x) + 1e-6));
    }
    return d;
}

int bytes_test(cudaStream_t s) {
    Variant ref, d72, gu2, gu3;
    ref.name = "0";
    parse_variant("d72", d72);
#ifdef STRATA_GU2_BENCH
    parse_variant("gu2", gu2);
    parse_variant("gu3", gu3);
#endif
    int bad = 0, cases = 0;
    size_t floats = 0;
    for (int d_type : {10, 16, 17, 18, 19, 22})   // or the comparison would be the old kernel against itself
        if (!K::native_expert_down72_covers(d_type, DS41_FF)) {
            std::fprintf(stderr, "native_expert_bench: d72 does not run for down type %d (STRATA_OLD_IQ_MMVQ set?)\n", d_type);
            return 2;
        }
    auto sweep = [&](int gu_type, int d_type, const Variant& v, bool gu) {
        K::NativeExpertLayout L = K::native_expert_layout(gu_type, d_type, DS41_EMBD, DS41_FF);
        L.swiglu_limit = 10.0f;   // DeepSeek-V4.1's experts clamp; the value only has to be the same in both runs
        size_t differ = 0, nonfinite = 0;
        int n_cases = 0;
        auto one = [&](const std::vector<int>& counts, int spare, int64_t grid_groups, const char* what) {
            std::mt19937_64 rng(1000 * (uint64_t) gu_type + d_type + 7 * counts.size() + counts[0]);
            Case c(L, counts, spare, true, 17 + (uint32_t) counts.size(), s, [&](int, uint8_t* b) {
                random_blocks(L.gu_type, b, L.down_off, rng);
                random_blocks(L.d_type, b + L.down_off, L.bytes - L.down_off, rng);
            });
            const Diff d = compare(c.result(ref, gu, grid_groups), c.result(v, gu, grid_groups));
            const size_t want = (size_t) c.NE * (size_t) (gu ? 2 * L.n_ff : L.n_embd);
            ++n_cases;
            differ += d.n;
            nonfinite += d.nonfinite;
            floats += d.written;
            if (d.n || d.written != want)
                std::printf("  %s, %zu groups of %d..: %zu of %zu floats differ (worst rel %.2e), %zu written, %zu expected\n",
                            what, counts.size(), counts[0], d.n, d.total, d.worst, d.written, want);
            if (d.written != want) ++differ;
        };
        for (int G : {1, 2, 8, 24})
            for (int T = 1; T <= (gu ? 8 : 5); ++T) one(std::vector<int>((size_t) G, T), 0, 0, "even");
        one({1, 5, 0, 3, 2, 4, 8, 0, 7}, 3, 0, "mixed");
        one({1, 5, 0, 3, 2, 4, 8, 0, 7}, 3, 2, "mixed, two group rows");
        std::printf("%-7s %-8s type %2d vs layout 0: %d cases: %s%s\n", v.name.c_str(), gu ? "gate/up" : "down",
                    gu ? gu_type : d_type, n_cases, differ ? "DIFFERS" : "every byte equal",
                    nonfinite ? "  (some outputs are not finite)" : "");
        bad += differ != 0;
        cases += n_cases;
    };
    for (int d_type : {10, 16, 17, 18, 19, 22}) sweep(16, d_type, d72, false);
    if (gu2.gu2)
        for (int gu_type : {16, 19, 22}) {
            sweep(gu_type, 16, gu2, true);
            sweep(gu_type, 16, gu3, true);
        }
    std::printf("native_expert_bench --bytes: %d cases, %zu floats, %d format(s) differing\n", cases, floats, bad);
    return bad ? 1 : 0;
}

struct Job {   // one line of the timing table
    std::string label;
    K::NativeExpertLayout L;
    const uint8_t* src[3] = {};   // gate, up, down tensors; null = random blocks
    int64_t n_exp = 0;
};

int time_job(const Job& j, int G, int T, const Variant& vr, const Variant& vn, int iters, cudaStream_t s, cudaEvent_t e0,
             cudaEvent_t e1) {
    const auto& L = j.L;
    const size_t dsz = L.bytes - L.down_off;
    std::mt19937_64 rng(17);
    static const int mixed[10] = {1, 1, 2, 1, 1, 3, 1, 2, 1, 3};
    std::vector<int> counts((size_t) G, T);
    if (T == 0) for (int g = 0; g < G; ++g) counts[(size_t) g] = mixed[g % 10];
    Case c(L, counts, 0, false, 17, s, [&](int g, uint8_t* b) {
        if (j.src[0]) {
            const size_t E = (size_t) ((g * 37 + 5) % j.n_exp);
            std::memcpy(b, j.src[0] + E * L.up_off, L.up_off);
            std::memcpy(b + L.up_off, j.src[1] + E * L.up_off, L.up_off);
            std::memcpy(b + L.down_off, j.src[2] + E * dsz, dsz);
        } else {
            random_blocks(L.gu_type, b, L.down_off, rng);
            random_blocks(L.d_type, b + L.down_off, dsz, rng);
        }
    });
    Diff d = compare(c.result(vr, true), c.result(vn, true));   // gate and up rows, then the output rows
    const Diff d_out = compare(c.result(vr, false), c.result(vn, false));
    d.n += d_out.n;
    d.total += d_out.total;
    d.worst = std::fmax(d.worst, d_out.worst);
    c.result(vr, false);   // the down phase alone reads the activations this leaves in the scratch
    auto time = [&](const Variant& x, int phase) {
        for (int i = 0; i < 10; ++i) c.run(x, phase);
        ck(cudaEventRecord(e0, s), "event");
        for (int i = 0; i < iters; ++i) c.run(x, phase);
        ck(cudaEventRecord(e1, s), "event");
        ck(cudaEventSynchronize(e1), "kernels");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "event time");
        return 1e3 * ms / iters;
    };
    const int phases[4] = {GU, GU_ACT, DOWN, ALL};
    const char* names[4] = {"gate/up", "gate/up+act", "down", "all"};
    const double weight_bytes[4] = {(double) G * L.down_off, (double) G * L.down_off, (double) G * dsz, (double) G * L.bytes};
    const int np = 4;
    double us[2][4];
    for (auto& row : us) std::fill(row, row + 4, 1e30);
    // interleaved, the minimum: the clocks wander between runs.  The two swap places every round and run side by side
    // within a phase: with the new one always second, a phase both share read up to 23% slower for it (12-24)
    for (int round = 0; round < 4; ++round)
        for (int p = 0; p < np; ++p)
            for (int i = 0; i < 2; ++i) {
                const int k = i ^ (round & 1);
                us[k][p] = std::fmin(us[k][p], time(k ? vn : vr, phases[p]));
            }
    std::printf("%-9s %-7s/%-7s %lld/%lld G %d T %d | %s -> %s |", j.label.c_str(), ggml_type_name((ggml_type) L.gu_type),
                ggml_type_name((ggml_type) L.d_type), (long long) L.n_embd, (long long) L.n_ff, G, T, vr.name.c_str(),
                vn.name.c_str());
    for (int p = 0; p < np; ++p)
        std::printf(" %s %.1f -> %.1f us (%+.1f%%, %.0f -> %.0f GB/s) |", names[p], us[0][p], us[1][p],
                    100.0 * (us[1][p] / us[0][p] - 1.0), weight_bytes[p] / us[0][p] / 1e3, weight_bytes[p] / us[1][p] / 1e3);
    std::printf(" %s\n", d.n ? "DIFFERS" : "bitwise equal");
    if (d.n) std::printf("          %zu of %zu floats differ, worst rel %.2e\n", d.n, d.total, d.worst);
    return d.n != 0;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bytes = argc == 2 && std::string(argv[1]) == "--bytes";
    if (!bytes && argc < 7) {
        std::fprintf(stderr,
                     "usage: native_expert_bench <shard.gguf> <layer[,layer]> <groups> <tokens> <ref> <new> [iters]\n"
                     "       native_expert_bench synth <gate/up type>/<down type>[,...] <groups> <tokens> <ref> <new> [iters]\n"
                     "       native_expert_bench --bytes\n"
                     "       <ref>, <new>: a STRATA_EXP_MODE number, d72, gu2, gu3, d72+gu2 or d72+gu3; tokens 0 = mixed\n");
        return 2;
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    if (bytes) return bytes_test(s);

    const bool synth = std::string(argv[1]) == "synth";
    std::vector<std::string> items;
    {
        std::stringstream ss(argv[2]);
        std::string t;
        while (std::getline(ss, t, ',')) items.push_back(t);
    }
    const int G = std::atoi(argv[3]), T = std::atoi(argv[4]);
    const int iters = argc > 7 ? std::atoi(argv[7]) : 200;
    Variant vr, vn;
    if (!parse_variant(argv[5], vr) || !parse_variant(argv[6], vn)) return 2;
    if (T < 0 || T > NTOK || G < 1 || iters < 1) { std::fprintf(stderr, "tokens 0..8, groups >= 1, iters >= 1\n"); return 2; }
    std::unique_ptr<strata::GgufModel> model;
    if (!synth) model = std::make_unique<strata::GgufModel>(strata::gguf_split_paths(argv[1]));
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    int failures = 0;
    for (const auto& it : items) {
        Job j;
        int gu_type = 0, d_type = 0;
        int64_t H = DS41_EMBD, FF = DS41_FF;
        if (synth) {
            if (std::sscanf(it.c_str(), "%d/%d", &gu_type, &d_type) != 2) { std::fprintf(stderr, "synth types: '%s'\n", it.c_str()); return 2; }
            j.label = "synth";
        } else {
            j.label = "layer " + it;
            const char* roles[3] = {"gate", "up", "down"};
            const strata::TensorInfo* t[3] = {};
            bool ok = true;
            for (int r = 0; r < 3; ++r) {
                size_t shard = 0;
                t[r] = model->find("blk." + it + ".ffn_" + roles[r] + "_exps.weight", &shard);
                ok = ok && t[r] != nullptr && t[r]->shape.size() == 3 && model->in_bounds(*t[r], shard);
                if (ok) j.src[r] = (const uint8_t*) model->shard(shard).tensor_data(*t[r]);
            }
            if (!ok) { std::printf("%s: no expert tensors\n", j.label.c_str()); ++failures; continue; }
            H = (int64_t) t[0]->shape[0];
            FF = (int64_t) t[0]->shape[1];
            j.n_exp = (int64_t) t[0]->shape[2];
            gu_type = (int) t[0]->type;
            d_type = (int) t[2]->type;
            if (t[1]->type != t[0]->type || t[1]->shape != t[0]->shape || (int64_t) t[2]->shape[0] != FF ||
                (int64_t) t[2]->shape[1] != H || (int64_t) t[2]->shape[2] != j.n_exp) {
                std::printf("%s: gate, up and down do not match in type or shape\n", j.label.c_str());
                ++failures;
                continue;
            }
        }
        if (!K::native_expert_supported(gu_type, d_type, H, FF)) {
            std::printf("%s: no kernels for types %d / %d at %lld / %lld\n", j.label.c_str(), gu_type, d_type, (long long) H,
                        (long long) FF);
            ++failures;
            continue;
        }
        if ((vr.d72 || vn.d72) && !K::native_expert_down72_covers(d_type, FF)) {   // it would time the old kernel twice
            std::printf("%s: d72 does not take down type %d at n_ff %lld\n", j.label.c_str(), d_type, (long long) FF);
            ++failures;
            continue;
        }
        j.L = K::native_expert_layout(gu_type, d_type, H, FF);
#ifdef STRATA_GU2_BENCH
        if ((vr.gu2 || vn.gu2) && !K::native_gu2_covers(j.L)) {
            std::printf("%s: STRATA_GU2 does not take gate/up type %d at %lld / %lld\n", j.label.c_str(), gu_type,
                        (long long) H, (long long) FF);
            ++failures;
            continue;
        }
#endif
        failures += time_job(j, G, T, vr, vn, iters, s, e0, e1);
    }
    K::native_expert_set_mode(-1, 0);
    K::native_expert_set_down72(-1);
    K::native_expert_set_gu2(-1);
    std::printf("native_expert_bench: %d layer(s) failed or differing\n", failures);
    return failures ? 1 : 0;
}
