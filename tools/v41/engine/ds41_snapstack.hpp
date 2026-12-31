// STRATA_SERVE_SNAP_STACK's rules as plain functions, shared by the serve loop (ds41_generate.cpp) and
// test_ds41_snapstack.cpp.  No tensors here: positions only.
//
// An entry is an earlier snapshot of the LIVE conversation: its rings (window, ratio-2 state, window floor) and its last
// row's logits.  Its position-indexed rows [0, pos) are NOT copied - they are the live ones, so what a later request wrote
// over them decides where the entry may resume:
//  - whole: every request since resumed at or past pos.  All its rows are in place: a prompt that goes on past it resumes
//    at pos, and the entry's own prompt again (a regenerate) needs nothing fed - rows, rings and logits are the ones that
//    were there when the snapshot was taken, exactly as for the latest snapshot.
//  - rewound: a request resumed at pos - 1 and wrote ANOTHER token there (a chat template renders the last turn's "<think>"
//    as "</think>" once a new message follows).  The rows below pos - 1 are in place, row pos - 1 is not, and the logits
//    belong to a row that is gone.  Such an entry always resumes at pos - 1 and feeds that token again, whatever the prompt
//    is: the one-token-back resume (STRATA_SERVE_REWIND1).  Never at pos, never with the saved logits.
#pragma once

#include "ds41_ring.hpp"

#include <cstdint>

namespace ds41_stack {

constexpr int kMin = 256;   // shorter snapshots are not worth a resume

struct Mark {
    int pos = 0;
    bool rewound = false;
};

struct At {
    int64_t at = -1;       // resume here (< the prompt's length unless `same`); -1 = this entry cannot serve the prompt
    bool same = false;     // the entry's own prompt: nothing to feed, its logits are the prompt's
};

/// Where a prompt of `prompt` tokens that shares its first `lcp` with the live history resumes from this entry.  `top`:
/// the highest position the entry's window ring holds, `spare`: ds41_ring.hpp.
inline At resume(const Mark & m, int64_t lcp, int64_t prompt, int64_t top, int64_t spare) {
    const int64_t s = m.pos;
    if (s < kMin || lcp > prompt) return {};
    if (!m.rewound && s <= lcp) return { s, s == prompt };
    // one token back: the row at s - 1 is fed again (the entry's was overwritten, or the prompt has another token there)
    const int64_t r = s - 1;
    return r <= lcp && r < prompt && ds41_ring::rewind_ok(r, top, spare) ? At{ r, false } : At{};
}

/// After a request resumed at `reused` (it writes every row from there on): does the entry stay usable?
inline bool stays(const Mark & m, int64_t reused) { return (int64_t) m.pos - (m.rewound ? 1 : 0) <= reused; }

/// A read that resumed at `reused` was stopped: may the conversation be kept up to there, on the rings of the snapshot at
/// `snap_pos` (`top`: the highest position its window ring holds)?  This is the case where the resume point lies at the
/// snapshot's end or a little before it: one token back, a stacked or cached snapshot, or a second stop after such a one.
/// The rows below `reused` are in place (the read wrote only from there on), and the rings are good for a re-feed from
/// `reused`, and from one position before it when `reused` is odd (the ratio-2 group's partner).  `pooled`: the read
/// started from a shared system prompt block.  Its snapshot has no window floor of its own (the read set one), so
/// a restore would open the window to rows this prompt never computed: never kept; the block is resumed again instead.
inline bool keep_stopped(int64_t snap_pos, int64_t top, int64_t reused, int64_t spare, bool pooled) {
    return !pooled && reused > 0 && snap_pos >= reused && ds41_ring::rewind_ok(reused, top, spare);
}

/// A request that resumed at `reused` and was refused before it fed anything (no memory for the expert cache): may the live
/// history stay?  Yes when it went on from the live state (`live`: the rings and the floor are still that conversation's, the
/// history is already cut to `reused` - also with no latest snapshot, as after a stopped read that was kept), or from the
/// end of the latest snapshot (`snap_len`, -1 = none).  Every other resume may have changed the live state for its own
/// prompt: the window floor (a shared prefix, the snapshot's tail) and the window ring's rows (the tail again, below a
/// history that is still the longer one).
inline bool keep_refused(int64_t snap_len, int64_t reused, bool live) { return live || (snap_len > 0 && reused >= snap_len); }

}  // namespace ds41_stack
