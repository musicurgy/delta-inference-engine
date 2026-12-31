// tools/v41/engine/ds41_last_layer.hpp - STRATA_LAST_LAYER_SKIP: which rows of a prompt batch need the last layer's experts.
//
// What leaves the last layer is read by the output head only, and a prompt read asks the head for one row: its last token's.
// The last layer's attention still runs for every row (it writes that layer's window ring, which the reply reads), and so
// does its router (the expert use counts go on).  The routed experts, and the step that adds them to the state, then run
// for the prompt's last row alone; a batch that is not the prompt's last needs them for no row at all.
// Header only, no ggml: test_ds41_last_layer.cpp.
#pragma once

#include <algorithm>
#include <cstdlib>

namespace strata::v41::last_layer {

/// The switch: above 0 = on; unset, empty or 0 = off.
template <class Get> bool parse(Get && get) {
    const char * e = get("STRATA_LAST_LAYER_SKIP");
    return e && *e && std::atoi(e) > 0;
}

/// The first column of the batch [0, B) whose experts layer l runs; d0: the layer's first column (0, or the enc-skip cut).
/// skip: the switch is on and nothing asks for the other rows (every row's logits, a captured tail, a dump).
/// B = none.  Any other layer, or skip off: d0.
inline int first_col(bool skip, int l, int n_layer, int d0, int B, bool last_batch) {
    if (!skip || l != n_layer - 1) return d0;
    return std::max(d0, last_batch ? B - 1 : B);
}

}   // namespace strata::v41::last_layer
