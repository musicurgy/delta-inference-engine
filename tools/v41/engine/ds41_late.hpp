// STRATA_LATE: light missing experts that finish one layer late (ds41_generate.cpp drop_miss, ds41_moe.cpp late_begin /
// late_add; test_ds41_late.cpp).  Plain choices and sums: no device, no I/O.
//
// A layer normally waits for all of its experts.  With this switch a missing expert that carries little of a row's weight is
// worked out by the processor while the card already runs the next layer's attention, where the processor has nothing else to
// do.  Its output d must still reach the state as layer l's own would have.  The state has HC streams:
//     x(l+1)[h] = post_f(l)[h] y + sum_s comb_f(l)[h][s] hap(l)[s]           (y: the experts' sum, d is missing in it)
//     hap(l+1)[h] = post_a[h] attention + sum_s comb_a(l+1)[h][s] x(l+1)[s]
// so what is missing in hap(l+1) is c[h] d with c[h] = sum_s comb_a(l+1)[h][s] post_f(l)[s].  It is added there, before layer
// l+1's finish multiplies hap by its own comb_f.  What did not see d: layer l+1's attention, with the keys and values it stores
// for later words, its router and mixes, and the input of all its experts, which was formed from hap before d came.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ds41_late {

constexpr int kMaxExperts = 8;    ///< late experts a layer at most
constexpr int kMaxEntries = 32;   ///< (row, expert) pairs of them

/// STRATA_LATE=<limit>[/<first>[/<experts>]]
struct Cfg {
    bool on = false;
    float limit = 0.0f;   ///< a drafted row: weight share x the row's chance to be kept below this is late
    float first = 0.0f;   ///< a row sure to be kept: weight share below this (default: half of the limit)
    int most = 2;         ///< late experts a layer
};

/// Anything that is not one to three numbers in range leaves it off.
inline Cfg parse(const char * v) {
    Cfg c;
    if (!v || !*v) return c;
    char * e = nullptr;
    const double a = std::strtod(v, &e);
    if (e == v || !(a > 0.0 && a < 1.0)) return c;
    double b = 0.5 * a;
    long n = c.most;
    if (*e == '/') {
        const char * s = e + 1;
        b = std::strtod(s, &e);
        if (e == s || !(b >= 0.0 && b < 1.0)) return c;
        if (*e == '/') {
            s = e + 1;
            n = std::strtol(s, &e, 10);
            if (e == s || n < 1 || n > kMaxExperts) return c;
        }
    }
    if (*e) return c;
    c.on = true; c.limit = (float) a; c.first = (float) b; c.most = (int) n;
    return c;
}

/// Which entries (m rows of K) are late.  can: the expert has no place on the card and is in RAM; gone: left out already
/// (STRATA_EXPERTS_SKIP_W / _SKIP_ROWS, which go first: under their limit an expert is skipped, between the two it is late);
/// surv: each row's chance to be kept (>= 1: sure).  A row looks at itself and at the rows BEFORE it only, as in
/// ds41_rowskip::choose.  An expert that an earlier row works out in time stays in time; one that is late for an earlier row
/// and heavy in this one is worked out in time for this row as well.  A row's heaviest expert is never late, and never more
/// than half of its weight is late or gone.  Returns the number of late entries.
inline int choose(const int * ids, const float * w, int m, int K, const char * can, const char * gone, const float * surv, const Cfg & c,
                  char * late) {
    std::vector<int> timely, lt, ord;
    int n = 0;
    for (int t = 0; t < m; ++t) {
        const size_t at = (size_t) t * (size_t) K;
        double ws = 0.0, moved = 0.0;
        ord.clear();
        for (int k = 0; k < K; ++k) {
            late[at + k] = 0;
            if (ids[at + k] >= 0) { ws += w[at + k]; ord.push_back(k); if (gone[at + k]) moved += w[at + k]; }
        }
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return w[at + a] > w[at + b]; });
        const bool sure = !(surv[t] < 1.0f);
        const double lim = (sure ? c.first : c.limit) * ws, by = sure ? 1.0 : surv[t];
        const size_t before = timely.size();
        for (int p = (int) ord.size() - 1; p >= 0; --p) {   // the lightest first
            const size_t j = at + (size_t) ord[(size_t) p];
            if (!can[j] || gone[j]) continue;
            const int e = ids[j];
            const auto tb = timely.begin() + (std::ptrdiff_t) before;
            const bool known = std::find(lt.begin(), lt.end(), e) != lt.end();
            if (p > 0 && w[j] * by < lim && moved + w[j] <= 0.5 * ws && n < kMaxEntries && (known || (int) lt.size() < c.most) &&
                std::find(timely.begin(), tb, e) == tb) {
                late[j] = 1;
                moved += w[j];
                ++n;
                if (!known) lt.push_back(e);
            } else {
                timely.push_back(e);
            }
        }
    }
    return n;
}

/// hap[h] += (sum_s comb[h + s HC] post[s]) d, d = the weighted sum of one token's late rows: the arithmetic of the card's
/// kernel (late_rows_add), for the tests.
inline void add_late(const float * d, const float * comb, const float * post, int HC, int D, float * hap) {
    for (int h = 0; h < HC; ++h) {
        float c = 0.0f;
        for (int s = 0; s < HC; ++s) c += comb[h + s * HC] * post[s];
        for (int i = 0; i < D; ++i) hap[h * D + i] += c * d[i];
    }
}

/// What the late work did (since the start; ms on the host's clock).
struct Stats {
    long long passes = 0, layers = 0, experts = 0, entries = 0, home = 0, stale = 0, gone = 0;   ///< home: done before the next layer's experts were known; stale: layers of a failed pass; gone: entries without a RAM copy
    double start_ms = 0;   ///< the host's time to hand it over
    double under_ms = 0;   ///< the work's time under the next layer's attention
    double over_ms = 0;    ///< the rest of it, beside the next layer's experts
    double wait_ms = 0;    ///< the host stood still for it
    Stats minus(const Stats & o) const {
        Stats d = *this;
        d.passes -= o.passes; d.layers -= o.layers; d.experts -= o.experts; d.entries -= o.entries; d.home -= o.home; d.stale -= o.stale; d.gone -= o.gone;
        d.start_ms -= o.start_ms; d.under_ms -= o.under_ms; d.over_ms -= o.over_ms; d.wait_ms -= o.wait_ms;
        return d;
    }
    void add(const Stats & o) {
        passes += o.passes; layers += o.layers; experts += o.experts; entries += o.entries; home += o.home; stale += o.stale; gone += o.gone;
        start_ms += o.start_ms; under_ms += o.under_ms; over_ms += o.over_ms; wait_ms += o.wait_ms;
    }
    /// one layer's late work: started, finished, and when the next layer's routing was home (0: it never came)
    void ran(double begin, double end, double next) {
        if (!(next > 0)) next = end;
        under_ms += std::max(0.0, std::min(end, next) - begin);
        over_ms += std::max(0.0, end - std::max(begin, next));
        home += end <= next;
    }
};

/// STRATA_SCORE_ARMS (ds41_generate.cpp's scorer): settings compared text by text in one start.
struct Arm {
    std::string name;
    float w = -1.0f;      ///< STRATA_EXPERTS_SKIP_W (< 0: the start's own)
    float rows = 0.0f;    ///< STRATA_EXPERTS_SKIP_ROWS
    float drive = 0.0f;   ///< STRATA_EXPERTS_SKIP_DRIVE
    float file = -1.0f;   ///< --route-bias-file, while thinking and in the answer (< 0: the start's own)
    Cfg late;             ///< STRATA_LATE
    bool drop = false;    ///< STRATA_LATE_DROP
};

/// "today,late:late=0.2/0.13/2,mix:rows=0.08+late=0.2": name[:key=value[+key=value]], keys w, rows, drive, file, late, drop (late's value, but
/// those experts are never computed).  Without a key: the start's settings.  Empty and err set when a word is wrong.
inline std::vector<Arm> parse_arms(const std::string & s, std::string & err) {
    std::vector<Arm> out;
    auto bad = [&](const std::string & x) { err = "'" + x + "' is not name[:key=value[+key=value]] with the keys w, rows, drive, file, late or drop, or stands twice"; return std::vector<Arm>(); };
    for (size_t i = 0; i <= s.size();) {
        const size_t j = std::min(s.find(',', i), s.size());
        const std::string word = s.substr(i, j - i);
        i = j + 1;
        const size_t c = std::min(word.find(':'), word.size());
        Arm a;
        a.name = word.substr(0, c);
        if (a.name.empty() || a.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789") != std::string::npos) return bad(word);
        for (const Arm & o : out) if (o.name == a.name) return bad(word);
        for (size_t p = c + 1; c < word.size() && p <= word.size();) {
            const size_t q = std::min(word.find('+', p), word.size()), e = word.find('=', p);
            if (e == std::string::npos || e >= q) return bad(word);
            const std::string k = word.substr(p, e - p), v = word.substr(e + 1, q - e - 1);
            p = q + 1;
            if (k == "late" || k == "drop") {
                if (a.late.on) return bad(word);
                a.late = parse(v.c_str());
                a.drop = k == "drop";
                if (!a.late.on) return bad(word);
            } else if (k == "w" || k == "rows" || k == "drive" || k == "file") {
                char * end = nullptr;
                const double x = std::strtod(v.c_str(), &end);
                if (v.empty() || *end || !(x >= 0.0 && x < 1.0)) return bad(word);
                (k == "w" ? a.w : k == "rows" ? a.rows : k == "drive" ? a.drive : a.file) = (float) x;
            } else {
                return bad(word);
            }
        }
        out.push_back(a);
    }
    return out;
}

/// The arm that reads text number `text` as the k-th of n: each arm takes each place equally often, forwards and backwards.
inline int arm_at(int text, int k, int n) { return (text % n + ((text / n) % 2 ? n - 1 - k : k)) % n; }

}  // namespace ds41_late
