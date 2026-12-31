// tools/v41/engine/test_ds41_dspark.cpp - the engine's DSpark draft stack on the offline harness's records.
//
//   test_ds41_dspark --sidecar V41-MTP-Vision.gguf -m V41-GSQ.gguf --main main.bin --gen gen.txt [--max N] [--dump F] [--park 1|2] [--ring]
//
// main.bin / gen.txt = what tools/v41/dspark_accept.py reads (engine STRATA_DUMP_MAIN records {int32 token, int32 pos,
// 3 x n_embd f32}: the first 128 are the prompt tail that seeds the window, the rest decode steps).  The same loop as
// the harness: step j appends record j's main_hidden at its position and drafts with bonus = the next token; drafts are
// scored against the tokens that followed (accepted length = the matching prefix).  --dump writes one line per scored
// step: "j pos d0..d4 c0..c4" (compare with dspark_accept.py --dump-drafts).
// --park 1|2 (STRATA_DSPARK_PARK, A7): after the first 64 seed records, park the stack (1 = pageable host copy, 2 =
// pinned), unpark it and start again from record 0 - the --dump must be byte-identical to a run without --park (the
// same weights, a cleared state and an empty window, as a freshly loaded stack).
// --tap F instead of --main / --gen: a recording of a live server (STRATA_DSPARK_TAP).  Every drafting call is made again with a
// window built fresh from the last 128 kept rows, and with the live call's coins: the same drafts and confidences must come out,
// whatever the live window went through (rejected drafts, a new prompt, a reused one, a pause).  --dump then lists the differences.
// --ring (STRATA_DSPARK_RING): the weights go up through the pinned ring - the --dump must be byte-identical too.
#include "ds41_dspark.hpp"
#include "ds41_dspark_tap.hpp"

#include "ggml-backend.h"
#ifdef DS41_HAVE_CUDA
#include "ggml-cuda.h"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static int replay_tap(Ds41DSpark & ds, const std::string & path, const std::string & dump, int max) {
    struct Row { std::vector<float> v; long chain; };
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    std::FILE * df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "w");
    const int64_t MD = ds.main_dim();
    std::map<int, Row> rows;   // position -> the row the live window got for it last
    long chain = 0, calls = 0, skipped = 0, same = 0, mixed = 0, mixed_same = 0, gaps = 0, resets = 0, first[6] = { 0 };
    int last = -2;
    bool unknown = false;      // a saved window came back: its rows are not in the file
    double cd_max = 0, cd_sum = 0;
    long cd_n = 0;
    std::vector<uint8_t> b;
    int32_t h[3];
    while (std::fread(h, 4, 3, f) == 3) {
        if (h[0] != ds41_tap::MAGIC || h[2] < 0) { std::fprintf(stderr, "%s: not a tap file, or damaged\n", path.c_str()); return 1; }
        b.resize((size_t) h[2]);
        if (h[2] && std::fread(b.data(), 1, b.size(), f) != b.size()) break;   // the last record was cut off
        if (h[1] == ds41_tap::RESET) { rows.clear(); unknown = false; last = -2; ++resets; continue; }
        if (h[1] == ds41_tap::WINDOW) { rows.clear(); unknown = true; last = -2; continue; }
        if (h[1] != ds41_tap::STEP) continue;
        int32_t s[4];
        float ft[6];
        std::memcpy(s, b.data(), 16);
        std::memcpy(ft, b.data() + 16, 24);
        const int k = s[0], bonus = s[1], mode = s[2];
        if (s[3] != MD) { std::fprintf(stderr, "another model's recording\n"); return 1; }
        const int32_t * pos = (const int32_t *) (b.data() + 40);
        const float * mh = (const float *) (pos + k);
        if (pos[0] != last + 1) ++chain;
        last = pos[k - 1];
        for (int i = 0; i < k; ++i) rows[pos[i]] = { std::vector<float>(mh + (size_t) i * MD, mh + (size_t) (i + 1) * MD), chain };
        if (bonus < 0) continue;
        const int p = last;
        std::vector<int> ps;
        bool old = false;
        for (auto it = rows.lower_bound(p - 127); it != rows.end() && it->first <= p; ++it) { ps.push_back(it->first); old = old || it->second.chain != chain; }
        if (mode > 2 || (unknown && ps.size() < 128)) { ++skipped; continue; }   // penalties, or rows this file does not have
        gaps += ps.back() - ps.front() + 1 != (int) ps.size();
        const int32_t * lid = (const int32_t *) (mh + (size_t) k * MD);
        const float * lcf = (const float *) (lid + 5);
        ds.reset();
        int ids[8];
        float conf[8];
        std::vector<float> in, cdf((size_t) 5 * (size_t) ds.vocab());
        for (size_t o = 0; o < ps.size();) {
            const size_t n = std::min<size_t>(8, ps.size() - o);
            const bool end = o + n == ps.size();
            in.clear();
            for (size_t i = 0; i < n; ++i) { const auto & v = rows[ps[o + i]].v; in.insert(in.end(), v.begin(), v.end()); }
            const bool ok = end && mode == 2 ? ds.step_sampled(in.data(), &ps[o], (int) n, bonus, ids, conf, ft + 1, ft[0], cdf.data())
                                             : ds.step(in.data(), &ps[o], (int) n, end ? bonus : -1, ids, conf);
            if (!ok) { std::fprintf(stderr, "replay: %s\n", ds.last_error().c_str()); return 1; }
            o += n;
        }
        ++calls;
        int at = 0;
        while (at < 5 && ids[at] == lid[at]) ++at;
        ++first[at];
        same += at == 5;
        mixed += old;
        mixed_same += old && at == 5;
        double worst = 0;
        for (int i = 0; i < std::min(5, at + 1); ++i) {   // slot i's confidence reads the drafts before it only
            const double d = std::fabs((double) conf[i] - lcf[i]);
            worst = std::max(worst, d); cd_sum += d; ++cd_n;
        }
        cd_max = std::max(cd_max, worst);
        if (df && (at < 5 || worst > 0.05))
            std::fprintf(df, "call %ld pos %d rows %zu%s: first difference at draft %d, live %d, replay %d, confidence off by up to %.4f\n", calls, p,
                         ps.size(), old ? " (some from before a jump)" : "", at + 1, at < 5 ? lid[at] : -1, at < 5 ? ids[at] : -1, worst);
        if (max && calls >= max) break;
    }
    std::fclose(f);
    if (df) std::fclose(df);
    if (!calls) { std::fprintf(stderr, "no drafting call in %s\n", path.c_str()); return 1; }
    std::printf("RESULT live against fresh: %ld calls, all five drafts equal in %ld (%.2f%%); first difference at draft 1..5: %ld %ld %ld %ld %ld; "
                "confidence off by %.5f on average, %.4f at most; %ld calls had rows from before a jump (equal in %ld), %ld a gap in the window; "
                "%ld resets; %ld calls not checked\n", calls, same, 100.0 * same / calls, first[0], first[1], first[2], first[3], first[4],
                cd_sum / std::max(1L, cd_n), cd_max, mixed, mixed_same, gaps, resets, skipped);
    return 0;
}

int main(int argc, char ** argv) {
    std::string side, model, mainf, genf, dump, tap;
    int max = 0, park = 0;
    bool ring = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--sidecar") side = nx();
        else if (a == "-m") model = nx();
        else if (a == "--main") mainf = nx();
        else if (a == "--gen") genf = nx();
        else if (a == "--max") max = std::atoi(nx().c_str());
        else if (a == "--dump") dump = nx();
        else if (a == "--park") park = std::atoi(nx().c_str());
        else if (a == "--ring") ring = true;
        else if (a == "--tap") tap = nx();
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (side.empty() || model.empty() || (tap.empty() && (mainf.empty() || genf.empty()))) {
        std::fprintf(stderr, "usage: test_ds41_dspark --sidecar F -m F --main main.bin --gen gen.txt [--max N] [--dump F] [--park 1|2] [--ring]\n"
                             "       test_ds41_dspark --sidecar F -m F --tap F [--max N] [--dump F]\n");
        return 2;
    }
#ifdef DS41_HAVE_CUDA
    ggml_backend_t be = ggml_backend_cuda_init(0);
#else
    ggml_backend_t be = nullptr;
#endif
    if (!be) { std::fprintf(stderr, "no CUDA backend\n"); return 1; }
    Ds41DSparkConfig cfg;
    cfg.backend = be;
    cfg.sidecar = side;
    cfg.main_gguf = model;
    std::string err;
    if (ring && !(cfg.ring = Ds41UploadRing::create(be, 4, err))) { std::fprintf(stderr, "ring: %s\n", err.c_str()); return 1; }
    Ds41DSpark ds;
    if (!ds.init(cfg, err)) { std::fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    const int64_t MD = ds.main_dim();
    std::fprintf(stderr, "DSpark stack: %.2f GB of weights on the device\n", ds.weight_bytes() / 1e9);
    if (!tap.empty()) { const int rc = replay_tap(ds, tap, dump, max); ggml_backend_free(be); return rc; }

    // records
    std::ifstream f(mainf, std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t rs = 8 + (size_t) MD * 4;
    if (raw.empty() || raw.size() % rs) { std::fprintf(stderr, "%s: not a whole number of records\n", mainf.c_str()); return 1; }
    const int n = (int) (raw.size() / rs);
    std::vector<int> tok((size_t) n), pos((size_t) n);
    for (int j = 0; j < n; ++j) {
        std::memcpy(&tok[(size_t) j], raw.data() + (size_t) j * rs, 4);
        std::memcpy(&pos[(size_t) j], raw.data() + (size_t) j * rs + 4, 4);
    }
    std::vector<int> gen;
    {
        std::ifstream g(genf);
        std::string w;
        while (g >> w) {
            bool num = !w.empty();
            for (size_t i = (w[0] == '-'); i < w.size(); ++i) num = num && std::isdigit((unsigned char) w[i]);
            if (num) gen.push_back(std::atoi(w.c_str()));
        }
    }
    std::vector<int> seq(tok);
    seq.push_back(gen.back());
    const int BS = cfg.block, n_seed = std::min(128, n);
    FILE * df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "w");
    std::vector<int> acc;
    int first_ok = 0;
    double ms_sum = 0;
    int ms_n = 0;
    for (int j = 0; j < n; ++j) {
        const float * mh = (const float *) (raw.data() + (size_t) j * rs + 8);
        const bool score = j >= n_seed && j + 1 + BS < (int) seq.size();
        int ids[8];
        float conf[8];
        if (!ds.step(mh, &pos[(size_t) j], 1, score ? seq[(size_t) j + 1] : -1, ids, conf)) {
            std::fprintf(stderr, "step %d: %s\n", j, ds.last_error().c_str());
            return 1;
        }
        if (park > 0 && j == 63) {   // --park: still seeding (no step scored yet), so restarting at 0 changes nothing
            const auto t0 = std::chrono::steady_clock::now();
            if (!ds.park(park >= 2, 0, err)) { std::fprintf(stderr, "park: %s\n", err.c_str()); return 1; }
            const auto t1 = std::chrono::steady_clock::now();
            if (!ds.unpark(err)) { std::fprintf(stderr, "unpark: %s\n", err.c_str()); return 1; }
            const auto t2 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "park (%s, %.2f GB host copy) %.1f ms, unpark %.1f ms\n", ds.host_pinned() ? "pinned" : "pageable",
                         ds.host_bytes() / 1e9, std::chrono::duration<double, std::milli>(t1 - t0).count(),
                         std::chrono::duration<double, std::milli>(t2 - t1).count());
            park = 0;
            j = -1;
            continue;
        }
        if (!score) continue;
        ms_sum += ds.last_ms();
        ++ms_n;
        int k = 0;
        while (k < BS && ids[k] == seq[(size_t) j + 2 + k]) ++k;
        acc.push_back(k);
        first_ok += ids[0] == seq[(size_t) j + 2];
        if (df) {
            std::fprintf(df, "%d %d", j, pos[(size_t) j]);
            for (int i = 0; i < BS; ++i) std::fprintf(df, " %d", ids[i]);
            for (int i = 0; i < BS; ++i) std::fprintf(df, " %.4f", conf[i]);
            std::fprintf(df, "\n");
        }
        if (max && (int) acc.size() >= max) break;
    }
    if (df) std::fclose(df);
    double mean = 0;
    std::vector<int> hist((size_t) BS + 1, 0);
    for (int a : acc) { mean += a; ++hist[(size_t) a]; }
    mean /= std::max<size_t>(1, acc.size());
    std::printf("engine DSpark over %zu steps: mean accepted %.3f -> tokens per verify pass %.3f; first draft %.1f%%; "
                "draft %.2f ms/step\n", acc.size(), mean, 1 + mean, 100.0 * first_ok / std::max<size_t>(1, acc.size()),
                ms_sum / std::max(1, ms_n));
    std::printf("  distribution:");
    for (int k = 0; k <= BS; ++k) std::printf(" %d:%.1f%%", k, 100.0 * hist[(size_t) k] / std::max<size_t>(1, acc.size()));
    std::printf("\n");
    for (int d = 1; d <= BS; ++d) {
        double t = 0;
        for (int a : acc) t += std::min(a, d);
        std::printf("  verify depth %d: tokens per pass %.3f\n", d, 1 + t / std::max<size_t>(1, acc.size()));
    }
    ggml_backend_free(be);
    return 0;
}
