// tools/v41/engine/bench_ds41_pool.cpp - what the CPU expert pool itself costs, without the engine or a GPU.
//
// Layer calls as a verify pass makes them (N distinct cold experts, 1..k tokens each, a gap between the calls) through
// ExpertPool::run_split_multi_native, on random blobs of DeepSeek-V4.1-Flash's shapes (5120 / 2304), with the pool's
// switches interleaved call by call so other load on the PC hits every arm alike.  Per arm: median / p90 of the call
// times and the paired difference against the first arm.  Every arm's outputs are compared with the first arm's, bit for
// bit.  "kernel" is the time the same rows need on one P-core and one E-core, and from them the time a perfect split
// over the pool's cores would need (no memory limit): the difference to it is what a better pool could still win.
//
//   bench_ds41_pool [--gu T] [--down T] (ggml type numbers: 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 22 IQ2_S, 19 IQ1_S)
//                   [--experts 1,2,4] [--tokens 1] [--calls 300] [--gap 300 (us)] [--tasks 256] [--blobs 32]
//                   [--arms base,aa,fast,dep,dep+fast] [--seconds 15]   exit 1 = an arm's bits differ
// Any arm name without dep / fast is the unmodified pool: "aa" shows the noise.
// Run it with no engine loaded.  An engine at above-normal priority (DS41_PRIORITY) busy-waits on the same cores, and Windows
// then leaves these threads waiting for seconds at a time: a call can take 2.6 s instead of 0.3 ms.  That is not a hang of
// the pool; --seconds ends such a row early and says so.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace kc = strata::kernels::cpu;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t) (v.size() / 2), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    int gu = 16, dn = 16, tokens = 1, calls = 300, gap = 300, tasks = 256, blobs = 32, workers = 0;
    double seconds = 15;
    std::string experts = "1,2,4", arms = "base,fast,dep,dep+fast";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--gu") gu = std::atoi(v);
        else if (k == "--down") dn = std::atoi(v);
        else if (k == "--tokens") tokens = std::max(1, std::min(kc::MAXT, std::atoi(v)));
        else if (k == "--calls") calls = std::max(1, std::atoi(v));
        else if (k == "--gap") gap = std::atoi(v);
        else if (k == "--tasks") tasks = std::atoi(v);
        else if (k == "--blobs") blobs = std::max(1, std::atoi(v));
        else if (k == "--workers") workers = std::atoi(v);
        else if (k == "--seconds") seconds = std::max(1.0, std::atof(v));
        else if (k == "--experts") experts = v;
        else if (k == "--arms") arms = v;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    ggml_cpu_init();
    const int64_t H = 5120, FF = 2304;
    kc::NativeFmt f;
    std::string err;
    if (!kc::native_fmt(gu, dn, H, FF, f, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    // random indices and signs (every bit pattern is valid in the i-quants), each block's scale a small normal half
    std::mt19937_64 rng(7);
    const size_t stride = (f.bytes + 63) / 64 * 64;
    std::vector<uint8_t> mem(stride * (size_t) blobs + 64);
    uint8_t* base = (uint8_t*) (((uintptr_t) mem.data() + 63) / 64 * 64);
    auto fill = [&](uint8_t* p, size_t n, int type) {
        for (size_t i = 0; i + 8 <= n; i += 8) { const uint64_t v = rng(); std::memcpy(p + i, &v, 8); }
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t o = 0; o + bs <= n; o += bs) {
            const uint16_t d = (uint16_t) ((rng() & 0x83FF) | ((5 + (rng() & 7)) << 10));
            std::memcpy(p + o, &d, 2);
        }
    };
    for (int b = 0; b < blobs; ++b) {
        uint8_t* p = base + stride * (size_t) b;
        fill(p, f.up_off, gu);
        fill(p + f.up_off, f.down_off - f.up_off, gu);
        fill(p + f.down_off, f.bytes - f.down_off, dn);
    }
    std::vector<std::vector<uint8_t>> act((size_t) kc::MAXT, std::vector<uint8_t>(kc::kNativeActBytes));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) H);
    for (auto& a : act) {
        for (auto& v : x) v = nd(rng);
        kc::native_quant_act(f, x.data(), a.data());
    }
    std::printf("%s / %s, %.2f MB an expert, %d tokens each\n", ggml_type_name((ggml_type) gu), ggml_type_name((ggml_type) dn),
                (double) f.bytes / 1e6, tokens);
    std::fflush(stdout);

    // ---- one core's time for one expert, on the first P-core and the last core of the pool's list ----
    const kc::CpuTopology topo = kc::detect_cpu_topology(true);
    auto one_core = [&](int core, double out[2], bool hot) {   // hot: the same 32 rows again and again, from the caches
        std::thread([&] {
            kc::pin_current_thread(core);
            std::vector<double> tg, td;
            std::vector<std::vector<float>> ff((size_t) tokens, std::vector<float>((size_t) kc::kNativeFFMax)),
                y((size_t) tokens, std::vector<float>((size_t) H));
            std::vector<std::vector<uint8_t>> hq((size_t) tokens, std::vector<uint8_t>(kc::kNativeHBytes));
            for (int b = 0; b < std::min(blobs, 24); ++b) {
                const void *a[kc::MAXT], *h[kc::MAXT];
                float *fp[kc::MAXT], *yp[kc::MAXT];
                for (int t = 0; t < tokens; ++t) { a[t] = act[(size_t) t].data(); fp[t] = ff[(size_t) t].data(); yp[t] = y[(size_t) t].data(); h[t] = hq[(size_t) t].data(); }
                const uint8_t* p = base + stride * (size_t) b;
                const double t0 = now_us();
                if (hot) for (int k = 0; k < (int) FF; k += 32) kc::native_gu_rows(f, p, a, tokens, fp, 0, 32);
                else kc::native_gu_rows(f, p, a, tokens, fp, 0, (int) FF);
                const double t1 = now_us();
                for (int t = 0; t < tokens; ++t) kc::native_quant_h(f, fp[t], hq[(size_t) t].data());
                const double t2 = now_us();
                if (hot) for (int k = 0; k < (int) H; k += 32) kc::native_down_rows(f, p, h, tokens, yp, 0, 32);
                else kc::native_down_rows(f, p, h, tokens, yp, 0, (int) H);
                const double t3 = now_us();
                tg.push_back(t1 - t0);
                td.push_back(t3 - t2);
            }
            out[0] = median(tg);
            out[1] = median(td);
        }).join();
    };
    const int np = topo.is_hybrid ? topo.p_cores : (int) topo.worker_cores.size() + 1, ne = topo.is_hybrid ? topo.e_cores : 0;
    for (int fast = 0; fast < 2 && topo.host_core >= 0 && !topo.worker_cores.empty(); ++fast) {
        kc::set_iq_fast(fast);
        double tp[2] = {}, te[2] = {}, hp[2] = {}, he[2] = {}, ideal = 0;
        one_core(topo.host_core, tp, false);
        one_core(topo.worker_cores.back(), te, false);
        one_core(topo.host_core, hp, true);
        one_core(topo.worker_cores.back(), he, true);
        for (int k = 0; k < 2; ++k) ideal += 1.0 / (np / tp[k] + (ne ? ne / te[k] : 0));
        std::printf("kernel%s, us an expert (gate+up / down), first core: %.0f / %.0f, %.0f / %.0f with the rows cached; last core: "
                    "%.0f / %.0f, cached %.0f / %.0f; %d + %d cores, a perfect split takes %.0f us\n", fast ? " (fast)" : "",
                    tp[0], tp[1], hp[0], hp[1], te[0], te[1], he[0], he[1], np, ne, ideal);
    }

    // ---- the pool ----
    struct Arm { std::string name; bool dep = false; bool fast = false; };
    std::vector<Arm> as;
    {
        std::stringstream ss(arms);
        for (std::string a; std::getline(ss, a, ',');) {
            Arm r;
            r.name = a;
            r.dep = a.find("dep") != std::string::npos;
            r.fast = a.find("fast") != std::string::npos;
            as.push_back(r);
        }
    }
    kc::ExpertPool pool(workers, true, true, kc::PoolAffinity::All, tasks);
    const kc::ThreadAffinity prev = kc::pin_current_thread(topo.host_core);
    int bad = 0;
    std::stringstream es(experts);
    for (std::string tok; std::getline(es, tok, ',');) {
        const int n = std::max(1, std::atoi(tok.c_str()));
        std::vector<kc::ExpertJobMulti> jobs((size_t) n);
        const size_t nout = (size_t) n * (size_t) tokens * (size_t) H;
        std::vector<float> out(nout), ref(nout);
        std::vector<std::vector<double>> t(as.size()), d(as.size());
        int blob = 0;
        const double row0 = now_us();
        for (int c = 0; c < calls + 10; ++c) {
            if (c > 10 && now_us() - row0 > seconds * 1e6) {
                std::printf("%d experts a call: only %d of %d calls in %.0f s - other load holds these cores, the times below do not count\n",
                            n, c - 10, calls, seconds);
                break;
            }
            // the next experts of the ring for every call, so each is cold (the ring is far larger than the L3)
            for (size_t k = 0; k < as.size(); ++k) {
                const size_t a = (k + (size_t) c) % as.size();
                for (int e = 0; e < n; ++e) {
                    kc::ExpertJobMulti& j = jobs[(size_t) e];
                    j = {};
                    j.blob = base + stride * (size_t) ((blob + e) % blobs);
                    j.nt = tokens;
                    for (int i = 0; i < tokens; ++i) {
                        j.nact[i] = act[(size_t) ((i + e) % kc::MAXT)].data();
                        j.out[i] = out.data() + ((size_t) e * (size_t) tokens + (size_t) i) * (size_t) H;
                    }
                }
                blob = (blob + n) % blobs;
                pool.set_pool_dep(as[a].dep);
                kc::set_iq_fast(as[a].fast ? 1 : 0);
                const double g0 = now_us();
                while (now_us() - g0 < gap) _mm_pause();
                const double t0 = now_us();
                pool.run_split_multi_native(f, jobs.data(), n);
                const double dt = now_us() - t0;
                if (c >= 10) t[a].push_back(dt);
            }
        }
        // the bits: every arm on the same experts
        for (size_t a = 0; a < as.size(); ++a)
            for (int rep = 0; rep < 20; ++rep) {
                pool.set_pool_dep(as[a].dep);
                kc::set_iq_fast(as[a].fast ? 1 : 0);
                std::fill(out.begin(), out.end(), -7.f);
                pool.run_split_multi_native(f, jobs.data(), n);
                if (a == 0 && rep == 0) ref = out;
                else if (std::memcmp(ref.data(), out.data(), nout * sizeof(float)) != 0) { ++bad; break; }
            }
        for (size_t a = 0; a < as.size(); ++a)
            for (size_t c = 0; c < t[a].size(); ++c) d[a].push_back(t[a][c] - t[0][c]);
        std::printf("%d experts a call:", n);
        for (size_t a = 0; a < as.size(); ++a) {
            std::vector<double> s = t[a];
            std::sort(s.begin(), s.end());
            std::printf(" | %s med %.0f p90 %.0f (%.0f us an expert) %+.1f%%", as[a].name.c_str(), median(t[a]),
                        s[s.size() * 9 / 10], median(t[a]) / n, 100.0 * median(d[a]) / median(t[0]));
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    kc::restore_thread_affinity(prev);
    std::printf("bits: %s\n", bad == 0 ? "every arm the same as the first" : "AN ARM DIFFERS");
    return bad != 0;
}
