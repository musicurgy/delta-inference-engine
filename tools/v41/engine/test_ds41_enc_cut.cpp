// test_ds41_enc_cut - where the bounded replay of a prompt starts (ds41_enc_cut.hpp).  CPU only, header only.
//   test_ds41_enc_cut
// A small model of the prompt read (ds41_generate.cpp feed()): which positions run the layers past the last kv source, and
// from which one their windows start.  Checked: the switch off is the old rule, value for value; every read runs at least the
// prompt's last N tokens and with the switch at most S - 1 more; the columns are covered once, in order, by spans of at most
// a sub-batch; and a read resumed on a sub-batch boundary replays the same rows as a full read.
#include "ds41_enc_cut.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::v41;

static int n_ok = 0, n_bad = 0;
static void check(const char * name, bool ok) {
    if (ok) { ++n_ok; return; }
    ++n_bad;
    if (n_bad < 20) std::printf("FAIL %s\n", name);
}

struct Read { std::vector<char> high; int64_t floor = -1; bool spans_ok = true; };

// feed() from `from` to n in batches of at most cap columns (start: the floor the state came with)
static Read feed(int64_t n, int64_t from, int64_t cap, int64_t er, int64_t sb, int64_t step, int64_t start = -1) {
    Read r;
    r.high.assign((size_t) n, 0);
    r.floor = start;
    bool set = false;
    for (int64_t c0 = from; c0 < n; ) {
        const int64_t B = std::min(cap, n - c0);
        const int cut = enc_cut::cut(n - er - c0, B, sb, step);
        if (!set && cut < B) { set = true; if (c0 + cut > from) r.floor = c0 + cut; }
        int64_t at = cut;
        for (int64_t s = cut; s < B; s += sb) {
            const int64_t sn = std::min(sb, B - s);
            if (s != at || sn < 1 || sn > sb) r.spans_ok = false;
            for (int64_t p = s; p < s + sn; ++p) r.high[(size_t) (c0 + p)] = 1;
            at = s + sn;
        }
        if (at != B) r.spans_ok = false;
        c0 += B;
    }
    return r;
}

static int64_t rows(const Read & r) { return std::count(r.high.begin(), r.high.end(), (char) 1); }

int main() {
    const int64_t SB = 512, ER = 128;
    // the values
    check("unset is off", enc_cut::parse(nullptr, SB) == 0 && enc_cut::parse("", SB) == 0 && enc_cut::parse("0", SB) == 0 && enc_cut::parse("x", SB) == 0);
    check("64 is 64", enc_cut::parse("64", SB) == 64);
    check("100 is the divisor below it", enc_cut::parse("100", SB) == 64);
    check("too small or a whole sub-batch: off", enc_cut::parse("8", SB) == 0 && enc_cut::parse("512", SB) == 0 && enc_cut::parse("4096", SB) == 0 && enc_cut::parse("-64", SB) == 0);
    check("another sub-batch size", enc_cut::parse("64", 96) == 48);

    // the case from the log: 567 tokens
    check("567 tokens, off: every row", rows(feed(567, 0, 781, ER, SB, 0)) == 567 && feed(567, 0, 781, ER, SB, 0).floor == -1);
    check("567 tokens, 64: 183 rows", rows(feed(567, 0, 781, ER, SB, 64)) == 183 && feed(567, 0, 781, ER, SB, 64).floor == 384);

    std::mt19937 rng(7);
    auto pick = [&](int64_t a, int64_t b) { return a + (int64_t) (rng() % (uint64_t) (b - a + 1)); };
    for (int i = 0; i < 20000; ++i) {
        const int64_t n = pick(2, i % 2 ? 1200 : 9000), B = pick(2, 5000), skip = pick(-600, 6000);
        // off: the rule as it was written in feed()
        int old = skip <= 0 ? 0 : skip >= B ? (int) B : (int) skip;
        old = (int) (old / SB * SB);
        check("off is the old rule", enc_cut::cut(skip, B, SB, 0) == old);
        check("off: the scorer's floor", enc_cut::floor_of(n, ER, SB, 0) == (n > ER ? (n - ER) / SB * SB : 0));
        for (int64_t step : { 16, 32, 64, 128, 256 }) {
            const Read one = feed(n, 0, n, ER, SB, step), off = feed(n, 0, n, ER, SB, 0);
            check("spans cover the rows once", one.spans_ok && off.spans_ok);
            const int64_t h = rows(one);
            check("at least the last N", h >= std::min(n, ER));
            check("at most S - 1 more", h <= ER + step - 1);
            check("never more than off", h <= rows(off));
            check("the last rows, without a hole", std::all_of(one.high.end() - (std::ptrdiff_t) h, one.high.end(), [](char c) { return c == 1; }));
            check("the scorer's floor is the read's", (one.floor < 0 ? 0 : one.floor) == enc_cut::floor_of(n, ER, SB, step));
            // several batches: a batch before the replay runs none of its rows up there
            const Read many = feed(n, 0, pick(200, 3000), ER, SB, step);
            check("batches: at least the last N", rows(many) >= std::min(n, ER) && many.spans_ok);
            check("batches: no hole", std::all_of(many.high.end() - (std::ptrdiff_t) std::min(n, ER), many.high.end(), [](char c) { return c == 1; }));
            check("batches: at most S - 1 more", rows(many) <= ER + step - 1 || n < ER);
            // a resume (shared prefix, window tail): at the sub-batch boundary F <= the replay's start, or at an earlier one,
            // with the floor F.  The rows and the floor must be the full read's.
            const int64_t F = enc_cut::floor_of(n, ER, SB, 0);
            if (F > 0) {
                const int64_t at = pick(0, F / SB) * SB;
                const Read res = feed(n, at, n, ER, SB, step, F);
                check("a resumed read replays a full read's rows", res.high == one.high);
                check("... under the same floor", res.floor == one.floor);
            }
        }
    }
    std::printf("%d checks passed, %d failed\n", n_ok, n_bad);
    if (!n_bad) std::printf("all passed\n");
    return n_bad ? 1 : 0;
}
