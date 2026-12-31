#pragma once
// STRATA_DSPARK_PEN: a request's penalties on the drafter's rows, inside its graph - each draft is drawn on the card from a row
// that depends on the draft before it, so the counts have to follow there.  The counts and what a draft changes come from
// ds41_penalty.hpp (Penalty::plan); its DraftRows is the same on the CPU (test_ds41_draft_pen compares both with the main model's).
#include "ds41_penalty.hpp"

#include "ggml.h"

namespace ds41_draft_pen {

constexpr int kChanges = ds41_penalty::kDraft - 1;

struct Inputs { ggml_tensor * cnt = nullptr, * add = nullptr, * leave = nullptr, * leaves = nullptr, * rates = nullptr; };

inline Inputs inputs(ggml_context * c, int64_t V) {
    Inputs in;
    in.cnt = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, V);   // (rows of one value: ggml_get_rows / ggml_set_rows pick tokens)
    in.add = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, V);
    in.leave = ggml_new_tensor_1d(c, GGML_TYPE_I32, kChanges);
    in.leaves = ggml_new_tensor_1d(c, GGML_TYPE_F32, kChanges);
    in.rates = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    return in;
}

// Inputs::rates
struct RatesRow { float v[4]; };
inline RatesRow rates_row(const ds41_penalty::Rates & r) { return { { 1.0f / r.rep - r.rep, r.rep - 1.0f, r.freq, r.pres } }; }

// The rows in order: row(li) for a draft, then took(its token) once everything that reads that row is in the graph (took writes
// the counts in place).
class Rows {
  public:
    Rows(ggml_context * c, const Inputs & in) : c_(c), in_(in), cnt_(in.cnt) {}

    // li [V, 1]: the token's logit times rep or 1 / rep, minus count * freq + pres, where the count is above 0
    ggml_tensor * row(ggml_tensor * li) {
        ggml_tensor * n = ggml_reshape_1d(c_, cnt_, li->ne[0]);
        if (gate_) n = ggml_mul(c_, n, gate_);
        ggml_tensor * m = ggml_step(c_, n);
        ggml_tensor * f = ggml_mul(c_, ggml_add(c_, ggml_mul(c_, ggml_step(c_, li), rate(0)), rate(1)), m);
        ggml_tensor * less = ggml_add(c_, ggml_mul(c_, n, rate(2)), ggml_mul(c_, m, rate(3)));
        return ggml_sub(c_, ggml_add(c_, li, ggml_mul(c_, li, f)), less);
    }
    // tok I32 [1], inside the vocabulary
    void took(ggml_tensor * tok) {
        ggml_tensor * a = ggml_get_rows(c_, in_.add, tok);                                     // [1, 1]
        ggml_tensor * go = ggml_reshape_1d(c_, ggml_step(c_, ggml_scale_bias(c_, a, 1.0f, 0.5f)), 1);   // 0 for -1
        gate_ = gate_ ? ggml_mul(c_, gate_, go) : go;
        cnt_ = ggml_set_rows(c_, cnt_, ggml_add(c_, ggml_get_rows(c_, cnt_, tok), ggml_relu(c_, a)), tok);
        ggml_tensor * t = ggml_view_1d(c_, in_.leave, 1, (size_t) j_ * 4);
        ggml_tensor * out = ggml_view_1d(c_, in_.leaves, 1, (size_t) j_ * 4);
        cnt_ = ggml_set_rows(c_, cnt_, ggml_relu(c_, ggml_sub(c_, ggml_get_rows(c_, cnt_, t), out)), t);
        ++j_;
    }

  private:
    ggml_tensor * rate(int i) { return ggml_view_1d(c_, in_.rates, 1, (size_t) i * 4); }
    ggml_context * c_;
    Inputs in_;
    ggml_tensor * cnt_, * gate_ = nullptr;
    int j_ = 0;
};

}  // namespace ds41_draft_pen
