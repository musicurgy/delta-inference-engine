// STRATA_ACCEPT_LENIENT: a draft the exact test refuses is kept anyway when the main model gives it at least X times the
// chance of its most likely word (ds41_generate.cpp's serve loop; test_ds41_lenient.cpp).  CHANGES THE OUTPUT: more drafts a
// pass, and the text leans towards the drafter.  A second chance after the exact test, so it draws no random numbers itself.
// The idea of a ratio to the best word is from CSD (arXiv 2604.13634).  Plain numbers: no device, no I/O.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace ds41_lenient {

/// X in (0, 1], to three decimals; anything else is off (0)
inline double value(double x) { return x > 0.0 && x <= 1.0 ? std::round(x * 1000.0) / 1000.0 : 0.0; }

inline double parse(const char * v, double unset = 0.0) {
    if (!v || !*v) return unset;
    char * e = nullptr;
    const double x = std::strtod(v, &e);
    return e != v && !*e ? value(x) : 0.0;
}

/// While thinking / in the answer
struct Values {
    double think = 0.0, answer = 0.0;
    double of(bool in_answer) const { return in_answer ? answer : think; }
};

/// A request's own values (below 0 = not given) over the start-up ones.  One value alone holds for both.
inline Values pick(Values env, double req, double req_answer) {
    if (req >= 0.0) env.think = env.answer = value(req);
    if (req_answer >= 0.0) env.answer = value(req_answer);
    return env;
}

/// The chance of token d in a row's distribution (after temperature, top_k / top_p / min_p, penalties and a grammar's mask)
template <class Dist>
inline double chance(const Dist & dist, int d) {
    for (const auto & c : dist) if (c.first == d) return c.second;
    return 0.0;
}

/// The rule.  A token the row does not allow has no chance there and is never kept.
template <class Dist>
inline bool keep(const Dist & dist, int d, double x) {
    if (!(x > 0.0)) return false;
    const double p = chance(dist, d);
    if (!(p > 0.0)) return false;
    double top = 0.0;
    for (const auto & c : dist) top = std::max(top, (double) c.second);
    return p >= x * top;
}

/// Does the text go on in the answer?  True when no thinking is open (also without any thinking tag).
inline bool in_answer(const std::vector<int> & ids, int think_beg, int think_end) {
    for (size_t i = ids.size(); i-- > 0; ) {
        if (ids[i] == think_end) return true;
        if (ids[i] == think_beg) return false;
    }
    return true;
}

}  // namespace ds41_lenient
