// tools/v41/engine/test_ds41_pooldep.cpp - STRATA_POOL_DEP (Strata edef565b9 / 902ea2328): the CPU pool's one-batch
// native layer call (mode 7: a down task waits only for its own expert's gate/up tasks) gives the two-phase batch's bits.
//
// Real ggml-quantized experts at DeepSeek-V4.1-Flash's shapes (4096 / 2048; random F32 weights through
// ggml_quantize_chunk), for each format pair: 1 / 3 / 7 workers x batches of 1 / 6 / 14 experts x 1..8 tokens per expert.
// Reference: run_split_multi_native with the switch off.  Compared bit for bit (memcmp of every output row, plus an FNV
// hash per configuration): run_split_multi_native with the switch on, and start_split_multi_native + finish with it on
// and off.  The one-batch path must actually run (dep_batches grows).  CPU only.  Exit 0 = pass.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"   // q2_native_kernels

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace kc = strata::kernels::cpu;

namespace {

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

struct Expert { std::vector<uint8_t> blob; };

bool make_expert(const kc::NativeFmt& f, std::mt19937& rng, Expert& x) {
    x.blob.assign(f.bytes, 0);
    std::normal_distribution<float> nd(0.f, 1.0f / std::sqrt((float) f.n_embd));
    std::vector<float> src((size_t) (f.n_embd * f.n_ff));
    std::vector<float> ones((size_t) std::max(f.n_embd, f.n_ff), 1.0f);
    for (int role = 0; role < 2; ++role) {   // gate, up: n_ff rows of n_embd
        for (auto& v : src) v = nd(rng);
        ggml_quantize_chunk((ggml_type) f.gu_type, src.data(), x.blob.data() + (role ? f.up_off : 0), 0, f.n_ff, f.n_embd,
                            ones.data());
    }
    for (auto& v : src) v = nd(rng);         // down: n_embd rows of n_ff
    ggml_quantize_chunk((ggml_type) f.d_type, src.data(), x.blob.data() + f.down_off, 0, f.n_embd, f.n_ff, ones.data());
    return true;
}

}  // namespace

int main() {
    ggml_cpu_init();
    const int64_t n_embd = 4096, n_ff = 2048;
    const int pairs[][2] = { { GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K }, { GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K },
                             { GGML_TYPE_IQ3_XXS, GGML_TYPE_Q3_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 } };
    std::printf("test_ds41_pooldep: STRATA_POOL_DEP in the environment: %s (the test sets the switch per pool itself)\n",
                std::getenv("STRATA_POOL_DEP") ? std::getenv("STRATA_POOL_DEP") : "unset");
    {
        kc::ExpertPool p(1, false, true);
        const char* v = std::getenv("STRATA_POOL_DEP");
        const bool want = v != nullptr && v[0] == '1';
        if (p.pool_dep() != want) { std::printf("FAIL: the constructor's switch reads %d, want %d\n", p.pool_dep(), want); return 1; }
    }
    std::mt19937 rng(20261121);
    int fails = 0, checks = 0;
    for (const auto& pr : pairs) {
        kc::NativeFmt f;
        std::string err;
        if (!kc::native_fmt(pr[0], pr[1], n_embd, n_ff, f, err)) {
            std::printf("skip %s / %s: %s\n", ggml_type_name((ggml_type) pr[0]), ggml_type_name((ggml_type) pr[1]), err.c_str());
            continue;
        }
        ggml_quantize_init((ggml_type) f.gu_type);
        ggml_quantize_init((ggml_type) f.d_type);
        const bool q2gu = kc::q2_native_kernels(f.gu_type);
        if (q2gu) { std::printf("skip %s: Q2_0 activations are not built here\n", ggml_type_name((ggml_type) pr[0])); continue; }
        std::vector<Expert> ex(3);
        for (auto& x : ex) make_expert(f, rng, x);
        for (int nb : { 1, 6, 14 }) {
            // jobs: expert e uses blob e % 3, nt tokens (1..MAXT), its own activations and outputs
            std::vector<kc::ExpertJobMulti> jobs((size_t) nb);
            std::vector<std::vector<uint8_t>> acts;
            std::vector<std::vector<float>> outs;
            std::normal_distribution<float> xd(0.f, 1.f);
            std::vector<float> x((size_t) n_embd);
            for (int e = 0; e < nb; ++e) {
                kc::ExpertJobMulti& j = jobs[(size_t) e];
                j.blob = ex[(size_t) (e % 3)].blob.data();
                j.nt = 1 + (e * 3 + nb) % kc::MAXT;
                for (int t = 0; t < j.nt; ++t) {
                    for (auto& v : x) v = xd(rng);
                    acts.emplace_back(f.act_bytes);
                    kc::native_quant_act(f, x.data(), acts.back().data());
                    outs.emplace_back((size_t) n_embd);
                }
            }
            {   // pointers after the vectors stopped growing
                size_t ai = 0;
                for (int e = 0; e < nb; ++e)
                    for (int t = 0; t < jobs[(size_t) e].nt; ++t, ++ai) {
                        jobs[(size_t) e].nact[t] = acts[ai].data();
                        jobs[(size_t) e].out[t] = outs[ai].data();
                    }
            }
            auto snapshot = [&]() { std::vector<std::vector<float>> s = outs; return s; };
            auto clear = [&]() { for (auto& o : outs) std::fill(o.begin(), o.end(), std::nanf("")); };
            for (int nw : { 1, 3, 7 }) {
                kc::ExpertPool pool(nw, false, true);
                pool.set_pool_dep(false);
                clear();
                pool.run_split_multi_native(f, jobs.data(), nb);
                const auto ref = snapshot();
                uint64_t href = 0;
                for (const auto& o : ref) href = fnv(o.data(), o.size() * 4, href ? href : 1469598103934665603ull);
                struct Arm { const char* name; bool dep; bool split; } arms[] = {
                    { "dep run", true, false }, { "dep start/finish", true, true }, { "two-phase start/finish", false, true } };
                for (const auto& a : arms) {
                    pool.set_pool_dep(a.dep);
                    const int64_t db0 = pool.dep_batches;
                    clear();
                    if (a.split) { pool.start_split_multi_native(f, jobs.data(), nb); pool.finish_split_multi_native(); }
                    else pool.run_split_multi_native(f, jobs.data(), nb);
                    uint64_t h = 0;
                    bool same = true;
                    for (size_t k = 0; k < outs.size(); ++k) {
                        h = fnv(outs[k].data(), outs[k].size() * 4, h ? h : 1469598103934665603ull);
                        if (std::memcmp(outs[k].data(), ref[k].data(), outs[k].size() * 4) != 0) same = false;
                    }
                    const bool engaged = !a.dep || pool.dep_batches > db0;
                    ++checks;
                    if (!same || h != href || !engaged) {
                        ++fails;
                        std::printf("FAIL %s / %s, %d experts, %d workers, %s: %s%s (hash %016llx vs %016llx)\n",
                                    ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type), nb, nw, a.name,
                                    same ? "" : "outputs differ", engaged ? "" : " the one-batch path did not run",
                                    (unsigned long long) h, (unsigned long long) href);
                    }
                }
            }
        }
        std::printf("%s / %s: done\n", ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type));
    }
    std::printf("test_ds41_pooldep: %d of %d configurations bit-identical -> %s\n", checks - fails, checks,
                fails == 0 && checks > 0 ? "PASS" : "FAIL");
    return fails == 0 && checks > 0 ? 0 : 1;
}
