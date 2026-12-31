// STRATA_ROUTE_BIAS_ROWS=<b0>/<b1>: the route bias of each row of a writing pass (ds41_generate.cpp arm_rows,
// ds41_dense.cpp set_route_rows; test_ds41_rowbias.cpp).  Plain numbers: no device, no I/O.
//
// The route bias is what an expert on the card gets on top of its score.  A pass checks the next token's row and a few
// drafted ones: the sure row takes b0, a drafted one moves towards b1 as its chance to be kept falls.  The chance knows the
// drafts up to that row only, and the experts on the card are those of the last apply_bias, before the pass: a row's choice
// never depends on a draft it is about to judge.
#pragma once

#include <cstdlib>

namespace ds41_rowbias {

struct Ends {
    float b0 = 0.0f, b1 = 0.0f;
    bool on = false;
};

/// Two numbers from 0 to 1 with / or a comma between them (or one for both); anything else leaves it off.
inline Ends parse(const char * v) {
    Ends r;
    if (!v || !*v) return r;
    char * e = nullptr;
    const double x = std::strtod(v, &e);
    if (e == v) return r;
    double y = x;
    if (*e == ',' || *e == '/') {
        const char * s = e + 1;
        y = std::strtod(s, &e);
        if (e == s) return r;
    }
    if (*e || !(x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0)) return r;
    r.b0 = (float) x; r.b1 = (float) y; r.on = true;
    return r;
}

/// The bias of a row that is kept with this chance; scale: the request's bias over the one the engine was started with.
inline float value(const Ends & r, float chance, float scale) {
    const float c = chance >= 0.0f && chance < 1.0f ? chance : 1.0f;
    return (r.b0 + (r.b1 - r.b0) * (1.0f - c)) * scale;
}

/// 0/0: no bias at all, the light-expert skips save the copies alone.  Then a request's route_bias has nothing to scale, so it
/// says how much may be given up: at the start's value the start's settings; below it the skips' limits shrink with it, to
/// half, where hardly anything is left out; above it the rest comes on top as a flat bias; 0 = nothing is skipped.
inline bool bare(const Ends & r) { return r.on && r.b0 == 0.0f && r.b1 == 0.0f; }

struct Level {
    float bias;    ///< every row's bias, a copied draft's too
    float skip;    ///< what the skips' limits are multiplied by
};
inline Level level(float request, float start) {
    if (!(request > 0.0f)) return { 0.0f, 0.0f };
    if (!(start > 0.0f)) return { request, 1.0f };      // started with exact routing: nothing to compare with
    if (request <= start) return { 0.0f, 0.5f + 0.5f * (request / start) };
    return { request - start, 1.0f };
}

/// A draft copied from the text: nothing says how likely it is, so it counts as sure, but never gets less than `flat`, the
/// request's plain bias - with a b0 below that a copy, often thrown away, would miss more experts than without this switch.
inline float copied(const Ends & r, float flat, float scale) {
    const float v = value(r, 1.0f, scale);
    return v > flat ? v : flat;
}

/// A layer's bias vector (> 0: an expert on the card, < 0: a penalty) as the two the row form selects with: the penalties
/// alone, and the model's own bias + 1 for the experts on the card.  The kernel adds ((on - model) * b + model) + rest, so
/// b = 0 is the model's own choice (with the penalties) bit for bit.
inline void split(const float * flat, const float * model, int n, float * rest, float * on) {
    for (int e = 0; e < n; ++e) {
        rest[e] = flat[e] < 0.0f ? flat[e] : 0.0f;
        on[e] = flat[e] > 0.0f ? model[e] + 1.0f : model[e];
    }
}

}  // namespace ds41_rowbias
