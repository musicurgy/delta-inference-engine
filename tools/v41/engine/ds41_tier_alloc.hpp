// The prompt batch's expert buffers on the card, when they do not fit: allocated all or none, and the same rows run again in
// narrower pieces.  Plain functions without CUDA, shared with test_ds41_tier_alloc.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41_tier_alloc {

struct Want {
    void** p;            // its old value is overwritten (the caller has freed it)
    size_t bytes;
    const char* what;
};

/// alloc(void** p, size_t bytes, const char* what) -> bool.  Every buffer of `w`, or none: on a failure the ones already
/// made are given back, all the pointers are null, and the name of the buffer that did not fit is returned (nullptr = all made).
template <class Alloc, class Free>
const char* all_or_none(const std::vector<Want>& w, Alloc alloc, Free free_) {
    for (const Want& x : w) *x.p = nullptr;
    for (size_t i = 0; i < w.size(); ++i) {
        if (alloc(w[i].p, w[i].bytes, w[i].what)) continue;
        const char* const what = w[i].what;
        *w[i].p = nullptr;
        while (i-- > 0) {
            free_(*w[i].p);
            *w[i].p = nullptr;
        }
        return what;
    }
    return nullptr;
}

/// Rows [s, s + n) through run(first row, rows).  When it fails and out_of_memory() says it was for want of memory (that call
/// frees what the attempt held), the rows run again as two halves, down to one row; `fit` (0 = no limit yet) keeps the widest
/// piece to try from then on.  A piece that ran is never run again.  False: any other failure, or one row does not fit.
template <class Run, class Oom, class Say>
bool in_pieces(int s, int n, int& fit, Run run, Oom out_of_memory, Say say) {
    if (fit > 0 && n > fit) {   // balanced pieces of at most `fit` rows
        const int np = (n + fit - 1) / fit, p = (n + np - 1) / np;
        for (int a = 0; a < n; a += p)
            if (!in_pieces(s + a, std::min(p, n - a), fit, run, out_of_memory, say)) return false;
        return true;
    }
    if (run(s, n)) return true;
    if (!out_of_memory() || n < 2) return false;
    const int h = (n + 1) / 2;
    fit = fit > 0 ? std::min(fit, h) : h;
    say(fit);
    return in_pieces(s, h, fit, run, out_of_memory, say) && in_pieces(s + h, n - h, fit, run, out_of_memory, say);
}

/// The most slots of n, n / 2, .. 1 that make(slots) finds room for; 0 = not even one.
template <class Make>
int widest(int n, Make make) {
    for (; n >= 1; n /= 2)
        if (make(n)) return n;
    return 0;
}

/// More slots than the `have` that are there: n, n / 2, .. as far as make(slots) finds room; `have` = none of them.
template <class Make>
int wider(int have, int n, Make make) {
    for (; n > have; n /= 2)
        if (make(n)) return n;
    return have;
}

/// `n` slots in RAM.  They grow by a new block beside the old one, so a refusal keeps what was there.
struct Slots {
    void* p = nullptr;
    int n = 0;
    template <class Alloc, class Free>
    bool grow(int want, size_t slot_bytes, Alloc alloc, Free free_) {
        if (n >= want) return true;
        void* const q = alloc((size_t) want * slot_bytes);
        if (!q) return false;
        if (p) free_(p);
        p = q;
        n = want;
        return true;
    }
};

/// One card's copy of the processor's prompt rows (STRATA_CHUNK_CPU): the rows and each one's place.  One of these PER CARD:
/// a kernel reads only its own card's memory.
struct CardRows {
    void *d = nullptr, *dj = nullptr;
    int64_t cap = 0;
    template <class Free>
    void release(Free free_) {
        if (d) free_(d);
        if (dj) free_(dj);
        d = dj = nullptr;
        cap = 0;
    }
    /// Room for rows [0, need); a grow makes `rows` of them and only when nothing is in use yet (`idle`).
    template <class Alloc, class Free>
    bool reserve(int64_t need, int64_t rows, size_t row_bytes, bool idle, Alloc alloc, Free free_) {
        if (need <= cap) return true;
        if (!idle) return false;
        release(free_);
        if (rows < need) rows = need;
        if (!alloc(&d, (size_t) rows * row_bytes)) { d = nullptr; return false; }
        if (!alloc(&dj, (size_t) rows * sizeof(int32_t))) { dj = nullptr; release(free_); return false; }
        cap = rows;
        return true;
    }
};

/// STRATA_TEST_TIER_OOM="skip,count[,ram]" (a test only): the first `skip` allocations on the card go through, the next
/// `count` fail; the first `ram` tries for the RAM buffer of the drive's experts fail.
struct TestFail {
    long skip = 0, count = 0, ram = 0;
    static TestFail parse(const char* v) {
        TestFail t;
        if (!v || !*v) return t;
        char* e = nullptr;
        t.skip = std::max(0L, std::strtol(v, &e, 10));
        t.count = e && *e == ',' ? std::max(0L, std::strtol(e + 1, &e, 10)) : 1;
        t.ram = e && *e == ',' ? std::max(0L, std::strtol(e + 1, nullptr, 10)) : 0;
        return t;
    }
    bool ram_now() { return ram > 0 && ram-- > 0; }
    bool now() {
        if (count <= 0) return false;
        if (skip > 0) { --skip; return false; }
        --count;
        return true;
    }
};

}  // namespace ds41_tier_alloc
