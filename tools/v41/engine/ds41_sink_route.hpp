// tools/v41/engine/ds41_sink_route.hpp - STRATA_SINK_GUARD_PROMPT: the fused route of a pass whose first row is position 0.
//
// The guard (ds41_sink.hpp) takes 1214's BOS-sink experts out of the selection through a layer's bias, one vector for every
// row of a pass.  Position 0, the beginning-of-text token those experts exist for, sits in the same pass as the tokens after
// it, so in that one pass the op runs twice: on row 0 with the layer's own bias, on the rest with the guarded one.  The same
// kernel on the same values: each row's routing is what a pass of its own would give (test_ds41_sink_route, CPU).
#pragma once

#include "ggml.h"

#include <cstdint>
#include <vector>

namespace ds41_sink {

// logits [NE, n]; bias / rbias / rbias0 [NE]; bias_vl [NE] + img [n], or both null; wts / ids: [k, n] destinations.
// The two copies into ids (and with them the two route ops, which write wts themselves) go to outs
inline void route_from_zero(ggml_context * gc, ggml_tensor * logits, ggml_tensor * bias, ggml_tensor * bias_vl, ggml_tensor * img,
                            ggml_tensor * rbias, ggml_tensor * rbias0, ggml_tensor * wts, ggml_tensor * ids, bool norm, float scale,
                            float margin, std::vector<ggml_tensor *> & outs) {
    const int64_t n = logits->ne[1];
    const int k = (int) ids->ne[0];
    for (int part = 0; part < (n > 1 ? 2 : 1); ++part) {
        const int64_t r0 = part, m = part ? n - 1 : 1;
        auto rows = [&](ggml_tensor * t) { return ggml_view_2d(gc, t, t->ne[0], m, t->nb[1], (size_t) r0 * t->nb[1]); };
        ggml_tensor * rb = part ? rbias : rbias0;
        ggml_tensor * x = bias_vl
            ? ggml_dsv4_route_vl(gc, rows(logits), bias, bias_vl, ggml_view_1d(gc, img, m, (size_t) r0 * img->nb[0]), rb, rows(wts), k, norm, scale)
            : ggml_dsv4_route(gc, rows(logits), bias, rb, rows(wts), k, norm, scale);
        if (margin >= 0.0f) ggml_dsv4_route_set_margin(x, margin);
        outs.push_back(ggml_cpy(gc, x, rows(ids)));
    }
}

}   // namespace ds41_sink
