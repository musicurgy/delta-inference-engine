#pragma once
// Which part of a reply is being written, and what the route bias should be there.  CPU only, header only; the engine's
// serve loop and its --score-cases path both use it (test_ds41_think_phase).  Off by default:
//   STRATA_THINK_FIRST=N            the first N thinking tokens of a reply decode with a gentler route bias (0 = off) ...
//   STRATA_THINK_FIRST_BIAS=x       ... this one (default 0.10) - never more than the bias the request would get anyway
//   STRATA_THINK_FIRST_BIAS_FILE=y  ... and this penalty on experts that sit on the drive (default: unchanged)
// A request that names its own route bias keeps it.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace ds41_think {

struct Rule {
    int first_n = 0;
    float first_bias = 0.10f;
    float first_file = -1.0f;          // < 0: the request's own penalty

    bool on() const { return first_n > 0; }

    // get: getenv, or a test's table
    template <class Get> static Rule read(Get && get) {
        Rule r;
        auto num = [&](const char * k, float dflt) {
            const char * e = get(k);
            if (!e || !*e) return dflt;
            const float v = (float) std::atof(e);
            return std::isfinite(v) ? v : dflt;
        };
        const char * n = get("STRATA_THINK_FIRST");
        r.first_n = n ? std::max(0, std::atoi(n)) : 0;
        r.first_bias = std::max(0.0f, num("STRATA_THINK_FIRST_BIAS", 0.10f));
        r.first_file = num("STRATA_THINK_FIRST_BIAS_FILE", -1.0f);
        return r;
    }
    static const Rule & env() {
        static const Rule r = read([](const char * k) { return (const char *) std::getenv(k); });
        return r;
    }
};

// One reply.  start() with the prompt, token() with every token of the reply before it is fed.
struct State {
    bool answer = true;    // past its thinking, or a prompt without thinking
    long n = 0;            // thinking tokens so far (a prompt that holds some of them counts them)

    template <class Ids> void start(const Ids & ids, int beg, int end) {
        long b = -1, e = -1;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == beg) b = (long) i;
            else if (ids[i] == end) e = (long) i;
        }
        answer = e >= b;   // equal: no thinking tag at all, which counts as an answer (as the answer-phase bias does)
        n = answer ? 0 : (long) ids.size() - 1 - b;
    }
    void token(int tok, int end) {
        if (answer) return;
        if (tok == end) answer = true;
        else ++n;
    }
    bool first(const Rule & r) const { return !answer && r.first_n > 0 && n < r.first_n; }
};

struct Bias {
    float vram = 0.0f, file = 0.0f;
    bool operator==(const Bias & o) const { return vram == o.vram && file == o.file; }
};

// the gentler bias of the first N tokens; never above the one it replaces, so an exact request stays exact
inline Bias first_bias(const Rule & r, const Bias & normal) {
    return { std::min(r.first_bias, normal.vram), r.first_file < 0.0f ? normal.file : std::min(r.first_file, normal.file) };
}

// the answer's bias (STRATA_ANSWER_ROUTE_BIAS / _FILE = `own`) for a request that decodes with `req`: a part that the
// request named itself holds in the answer too, a part that it left out is the answer phase's own
inline Bias answer_bias(const Bias & req, bool named_vram, bool named_file, const Bias & own) {
    return { named_vram ? req.vram : own.vram, named_file ? req.file : own.file };
}

}  // namespace ds41_think
