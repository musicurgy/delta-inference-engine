// STRATA_EXPERTS_SKIP_ROWS: the light-expert skip weighed by how likely each row of a verify pass is to be kept
// (ds41_generate.cpp drop_miss; test_ds41_rowskip.cpp).  Plain choices: no device, no I/O.
//
// A verify pass checks the next token's row and a few drafted ones.  A missing expert costs the same whichever row asks for
// it, but a drafted row is often thrown away.  So a missing expert is left out for a drafted row when its share of the row's
// routing weight x the row's chance to be kept is below the limit.  Rows sure to be kept follow STRATA_EXPERTS_SKIP_W alone.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ds41_rowskip {

/// STRATA_EXPERTS_SKIP_ROWS: anything that is no number in (0, 1) leaves it off (0).
inline float parse(const char * v) {
    if (!v) return 0.0f;
    char * e = nullptr;
    const double x = std::strtod(v, &e);
    return e != v && !*e && x > 0.0 && x < 1.0 ? (float) x : 0.0f;
}

/// How often a drafted row is kept, by the product of the drafter's confidences up to it: learned while writing, from a
/// start fitted on recorded passes (0.27 + 0.73 x, worth 30 rows a bin).
struct Kept {
    static constexpr int kBins = 8;
    double n[kBins] = {}, k[kBins] = {}, x[kBins] = {};
    static int bin(double p) { return std::max(0, std::min(kBins - 1, (int) (p * kBins))); }
    static double start(double p) { return 0.27 + 0.73 * p; }
    float prob(double p) const {
        p = p >= 0.0 && p <= 1.0 ? p : 1.0;
        const int b = bin(p);
        return (float) std::max(0.05, std::min(0.999, start(p) + (k[b] - x[b]) / (n[b] + 30.0)));
    }
    void add(double p, bool kept) {
        if (!(p >= 0.0 && p <= 1.0)) return;
        const int b = bin(p);
        n[b] += 1.0; k[b] += kept ? 1.0 : 0.0; x[b] += start(p);
        if (n[b] > 2048.0) { n[b] *= 0.5; k[b] *= 0.5; x[b] *= 0.5; }
    }
};

/// --score-cases feeds one known token a step, so no row has a chance of its own: the chances the kept rows of recorded
/// passes had, in a fixed mixed order (just under half of them are the sure row or as good as sure).
inline float score_chance(size_t i) {
    static const float c[20] = { 0.46f, 0.57f, 0.62f, 0.67f, 0.75f, 0.80f, 0.85f, 0.92f, 0.97f, 0.99f,
                                 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    return c[(i * 7) % 20];
}

/// All the rules together leave out at most half of a row's routing weight.  (A hair more, so that no rounding touches a limit of
/// 0.10: five entries below that never reach half.)
constexpr double kHalf = 0.500001;

/// One row of K: the entries a rule wants to leave out (light), the lightest first, as long as no more than half of the row's
/// weight is gone; gone: left out already by another rule (null: none).  The rest come back.
inline void at_most_half(const int * ri, const float * rw, int K, const char * gone, char * light) {
    double ws = 0.0, lost = 0.0, want = 0.0;
    int ord[16], n = 0;
    for (int k = 0; k < K; ++k) {
        if (ri[k] < 0) continue;
        ws += rw[k];
        if (gone && gone[k]) lost += rw[k];
        else if (light[k]) { want += rw[k]; if (n < 16) ord[n++] = k; }
    }
    if (lost + want <= kHalf * ws) return;
    std::stable_sort(ord, ord + n, [&](int a, int b) { return rw[a] > rw[b]; });
    for (int p = n - 1; p >= 0; --p) {
        if (lost + rw[ord[p]] <= kHalf * ws) lost += rw[ord[p]];
        else light[ord[p]] = 0;
    }
}

/// Which entries (m rows of K) are left out.  miss: the expert is not on the card; light: STRATA_EXPERTS_SKIP_W's choice;
/// surv: each row's chance to be kept (>= 1: sure); limit: STRATA_EXPERTS_SKIP_ROWS; keep_min: a row's heaviest entries
/// that always stay.  A row looks at itself and at the rows BEFORE it only: a row's result must not depend on the drafts
/// it is about to judge.  An expert an earlier row computes anyway costs a later row nothing, so it stays there.  light,
/// the limit and gone (left out already by another rule, null: none; miss is 0 there) together never take more than half of a
/// row's weight.
inline void choose(const int * ids, const float * w, int m, int K, const char * miss, const char * light, const float * surv,
                   float limit, int keep_min, char * drop, const char * gone = nullptr) {
    std::vector<int> have, ord;
    for (int t = 0; t < m; ++t) {
        const int * ri = ids + (size_t) t * K;
        const float * rw = w + (size_t) t * K;
        const size_t at = (size_t) t * K;
        double ws = 0.0, lost = 0.0;
        ord.clear();
        for (int k = 0; k < K; ++k) {
            drop[at + k] = 0;
            if (ri[k] >= 0) { ws += rw[k]; ord.push_back(k); if (gone && gone[at + k]) lost += rw[k]; }
        }
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rw[a] > rw[b]; });
        const bool sure = !(surv[t] < 1.0f);
        const size_t before = have.size();
        for (int p = (int) ord.size() - 1; p >= 0; --p) {   // the lightest first
            const int k = ord[(size_t) p];
            if (!miss[at + k]) continue;
            if (!sure && std::find(have.begin(), have.begin() + (std::ptrdiff_t) before, ri[k]) != have.begin() + (std::ptrdiff_t) before) continue;
            const bool d = (light[at + k] || (!sure && p >= keep_min && rw[k] * surv[t] < limit * ws)) && lost + rw[k] <= kHalf * ws;
            if (d) { drop[at + k] = 1; lost += rw[k]; }
            else have.push_back(ri[k]);
        }
    }
}

/// STRATA_EXPERTS_SKIP_DRIVE, one row of K: which experts on the drive are light enough to be left out.  drive: neither on the
/// card nor in RAM; gone: already left out by another rule; limit: the share of the row's weight; keep_min: the row's heaviest
/// entries that always stay.  The lightest go first, and with this rule no more than half of the row's weight is gone.
inline void drive_light(const int * ri, const float * rw, int K, const char * drive, const char * gone, float limit, int keep_min, char * light) {
    int ord[16], n = 0;
    double ws = 0.0, lost = 0.0;
    for (int k = 0; k < K; ++k) {
        light[k] = 0;
        if (ri[k] < 0) continue;
        ws += rw[k];
        if (gone[k]) lost += rw[k];
        if (n < 16) ord[n++] = k;
    }
    std::stable_sort(ord, ord + n, [&](int a, int b) { return rw[a] > rw[b]; });
    for (int p = n - 1; p >= std::max(1, keep_min); --p) {
        const int k = ord[p];
        if (!drive[k] || gone[k] || !(rw[k] < limit * ws) || lost + rw[k] > kHalf * ws) continue;
        light[k] = 1;
        lost += rw[k];
    }
}

/// STRATA_EXPERTS_SKIP_DRIVE, the pass: an entry that only drive_light left out (light) comes back when an EARLIER row reads
/// that expert anyway - it costs the later row nothing.  Never because of a later row.
inline void drive_free(const int * ids, int m, int K, const char * light, const char * gone, char * drop) {
    std::vector<int> have;
    for (int t = 0; t < m; ++t) {
        const size_t before = have.size();
        for (int k = 0; k < K; ++k) {
            const size_t j = (size_t) t * K + k;
            if (ids[j] < 0 || gone[j]) continue;
            if (drop[j] && light[j] && std::find(have.begin(), have.begin() + (std::ptrdiff_t) before, ids[j]) != have.begin() + (std::ptrdiff_t) before) drop[j] = 0;
            if (!drop[j]) have.push_back(ids[j]);
        }
    }
}

/// STRATA_SKIP_SOUND=2: the copies that would have been guessed from the rows up to t alone, for every row t (out: m x slots,
/// -1 = none).  pred: m rows of `width` predicted experts, best first; the first `win` count; p[i]: how often rank i is used.
/// The ranking is the one of the real guesses (P(at least one row uses it), at least pmin), so the last row's are those.
/// ok(e): e could be copied (not held, and in RAM where the card can fetch it).
template <class Ok>
inline void guesses(const int * pred, int m, int width, int win, const float * p, float pmin, int slots, Ok ok, std::vector<int> & out) {
    out.assign((size_t) m * slots, -1);
    std::vector<std::pair<int, float>> no;   // expert -> P(no row so far uses it)
    std::vector<char> fit, took;
    for (int t = 0; t < m; ++t) {
        for (int i = 0; i < win && i < width; ++i) {
            const int e = pred[(size_t) t * width + i];
            if (e < 0) continue;
            size_t at = 0;
            while (at < no.size() && no[at].first != e) ++at;
            if (at < no.size()) no[at].second *= 1.0f - p[i];
            else { no.push_back({ e, 1.0f - p[i] }); fit.push_back(ok(e) ? 1 : 0); }
        }
        took.assign(no.size(), 0);
        for (int s = 0; s < slots; ++s) {
            int best = -1;
            for (size_t j = 0; j < no.size(); ++j)
                if (fit[j] && !took[j] && 1.0f - no[j].second >= pmin && (best < 0 || no[j].second < no[(size_t) best].second)) best = (int) j;
            if (best < 0) break;
            took[(size_t) best] = 1;
            out[(size_t) t * slots + s] = no[(size_t) best].first;
        }
    }
}

/// STRATA_SKIP_SOUND_STATS: the light experts without a place on the card, for the first row [0] and the later ones [1]
struct SoundStats {
    long long rows[2] = {}, n[2][4] = {}, row_n[2][4] = {};
    double w[2][4] = {};   // summed share of the row's weight
    /// kind: 0 guessed, the rows up to this one alone would have guessed it too; 1 guessed only because of later rows;
    /// 2 not guessed, though the rows up to this one alone would have; 3 neither
    static int kind(bool guessed, bool own) { return guessed ? (own ? 0 : 1) : (own ? 2 : 3); }
};

}  // namespace ds41_rowskip
