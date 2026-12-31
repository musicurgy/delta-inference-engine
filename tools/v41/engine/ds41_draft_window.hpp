// tools/v41/engine/ds41_draft_window.hpp - the drafter's window, kept with a snapshot (STRATA_DSPARK_KEEP_WINDOW).
//
// DSpark reads the last 128 states of the main model.  A chat that simply goes on keeps them; one that goes on from a snapshot
// (another chat ran in between, the end of the answer was dropped) or from a block's top point (STRATA_SHARED_PREFIX_TOP) had
// only the states of its new tokens, so with fewer than 128 of these the drafter began half blind.  The window after a prompt
// is therefore kept with the prompt's snapshot, and what lies below the place where a later prompt goes on is put back.
// Drafts are checked by the main model: a wrong state here could only cost speed, never change what is accepted.
// Header only, no ggml: test_ds41_draft_window.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::v41::draft_window {

constexpr int64_t kWin = 128;      // ds41_dspark.cpp: WIN; the state of position p lies in slot p % kWin

struct Kept {
    std::vector<float> rows;       // the three rings, as Ds41DSpark::Window
    std::vector<int> filled;       // slot -> its position (-1: empty)
    std::vector<int> toks;         // the tokens of the positions [end - toks.size(), end)
    int64_t end = 0;
    size_t bytes() const { return rows.size() * sizeof(float) + (filled.size() + toks.size()) * sizeof(int); }
};
using Ptr = std::shared_ptr<const Kept>;
inline size_t bytes(const Ptr & k) { return k ? k->bytes() : 0; }

/// The last kWin tokens before `end`.
inline std::vector<int> tail(const std::vector<int> & ids, int64_t end) {
    return std::vector<int>(ids.begin() + std::max<int64_t>(0, end - kWin), ids.begin() + end);
}

/// How many states a draft after position `last` sees.
inline int fill(const std::vector<int> & filled, int64_t last) {
    return (int) std::count_if(filled.begin(), filled.end(), [&](int q) { return q >= 0 && q <= last && q > last - kWin; });
}

/// The slots of `k` for a prompt `ids` that goes on at position `at`: a state stays when it lies below `at`, can still be seen
/// from there, and belongs to the token this prompt has at its place; the others become empty.  Returns how many stay.
inline int usable(const Kept & k, const std::vector<int> & ids, int64_t at, std::vector<int> & filled) {
    filled.assign(k.filled.size(), -1);
    const int64_t first = k.end - (int64_t) k.toks.size(), n = (int64_t) ids.size();
    int kept = 0;
    for (size_t s = 0; s < k.filled.size(); ++s) {
        const int64_t q = k.filled[s];
        if (q < 0 || q >= at || q <= at - 1 - kWin || q < first || q >= k.end || q >= n || k.toks[(size_t) (q - first)] != ids[(size_t) q]) continue;
        filled[s] = (int) q;
        ++kept;
    }
    return kept;
}

}   // namespace strata::v41::draft_window
