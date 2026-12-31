// The queue of the drive read-ahead while writing (SpecStash): (slot, part) reads in order.  STRATA_D3_SPEC_YIELD: a part of the
// blob a layer is waiting for goes first, nothing starts while needed experts are being read, and reads of a layer that has run
// are dropped; so is a blob a layer needs of which no part was started (the layer reads it itself, with more readers).  Without it nothing is ever held, wanted or dropped: first in, first out.  The caller locks.
#pragma once

#include <cstddef>
#include <deque>
#include <utility>

namespace ds41_reads {

struct Queue {
    std::deque<std::pair<int, int>> q;   ///< (slot, part)
    int want = -1;                       ///< the slot a layer waits for
    bool hold = false;                   ///< needed experts are being read: start nothing

    bool ready() const { return !q.empty() && !hold; }

    /// The next read (the queue must not be empty).
    std::pair<int, int> pop() {
        size_t i = 0;
        if (want >= 0) {
            while (i < q.size() && q[i].first != want) ++i;
            if (i == q.size()) i = 0;
        }
        const std::pair<int, int> r = q[i];
        q.erase(q.begin() + (std::ptrdiff_t) i);
        return r;
    }

    /// A layer needs slot `si`'s blob, which was queued as `parts` reads.  All of them still here: takes them out, true.  False:
    /// a reader has begun, the queue stays as it is.  (pop() is under the same lock, so a part is either here or being read.)
    bool give_back(int si, int parts) {
        int here = 0;
        for (const auto& x : q) here += x.first == si;
        if (here == 0 || here != parts) return false;
        drop([&](int s) { return s == si; }, [](int) {});
        return true;
    }

    /// Drops the reads for which stale(slot) says so; dropped(slot) once per read.
    template <class S, class D>
    void drop(S&& stale, D&& dropped) {
        size_t n = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            if (stale(q[i].first)) dropped(q[i].first);
            else q[n++] = q[i];
        }
        q.resize(n);
    }
};

}  // namespace ds41_reads
