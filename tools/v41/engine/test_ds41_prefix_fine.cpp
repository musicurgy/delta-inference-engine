// test_ds41_prefix_fine - the restore points of STRATA_SHARED_PREFIX_FINE (ds41_prefix_fine.hpp).  CPU only, header only.
//   test_ds41_prefix_fine
// Checked against a small model of the prompt read (ds41_generate.cpp feed(), ds41_enc_cut.hpp): a read that resumes at a
// point runs the layers past the last kv source for the same positions, with the same floor, as a full read of that prompt;
// every prompt that starts with the block finds a point; and the spans end at the armed positions and cover every column once.
#include "ds41_attn_heads.hpp"
#include "ds41_enc_cut.hpp"
#include "ds41_focus.hpp"
#include "ds41_prefix_fine.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

using namespace strata::v41;

static int n_ok = 0, n_bad = 0;
static void check(const char * name, bool ok, long long a = 0, long long b = 0) {
    if (ok) { ++n_ok; return; }
    if (++n_bad < 20) std::printf("FAIL %s (%lld, %lld)\n", name, a, b);
}

// feed() from `from` to n in batches of at most cap columns: the first position the layers past the cut run, and the floor
struct Read { int64_t high, floor; };
static Read feed(int64_t n, int64_t from, int64_t cap, int64_t er, int64_t sb, int64_t step, int64_t start) {
    Read r{ n, start };
    bool set = false;
    for (int64_t c0 = from; c0 < n; ) {
        const int64_t B = std::min(cap, n - c0);
        const int cut = enc_cut::cut(n - er - c0, B, sb, step);
        if (cut < B) {
            r.high = std::min(r.high, c0 + cut);
            if (!set) { set = true; if (c0 + cut > from) r.floor = c0 + cut; }
        }
        c0 += B;
    }
    return r;
}

// STRATA_ATTN_HEADS: the heads a block of every row [from, n) of the layers up to the last kv source, written into `rows`
static void heads_of(std::vector<int> & rows, int heads, int64_t from, int64_t n, int64_t end, int64_t sb, const std::vector<int64_t> & armed) {
    rows.resize((size_t) n);
    for (int64_t s = from; s < n; s += sb)
        for (int64_t c = s, e = std::min(n, s + sb); c < e; ) {
            const int64_t m = prefix_fine::span(c, e - c, armed.data(), (int) armed.size());
            std::fill(rows.begin() + c, rows.begin() + c + m, attn_heads::for_span(heads, m, c + m, end));
            c += m;
        }
}

// what a prompt of n tokens with a block of `end` leaves behind when it reads from `from`, as ds41_generate.cpp does.  rules =
// false: without saves() and kernel_end()
struct Left { std::vector<int> rows; bool near_ = false; int64_t top_floor = -1; };
static Left read_block(int heads, int64_t end, int64_t n, int64_t from, bool rules) {
    const int64_t ER = 128, SB = 512, STEP = 64, MIN = 1024, KEEP = attn_heads::kKeep;
    const auto q = prefix_fine::points(end, ER, STEP, MIN);
    const int64_t top = prefix_fine::top_point(end, MIN), tf = prefix_fine::top_floor(top, n, ER, STEP);
    Left l;
    l.near_ = q.near_ > from && q.near_ < n && (!rules || prefix_fine::saves(q.near_, n, heads, KEEP));
    if (prefix_fine::top_made(from, tf, STEP)) l.top_floor = tf;
    l.rows.assign((size_t) from, heads);
    heads_of(l.rows, heads, from, n, rules ? prefix_fine::kernel_end(n, l.top_floor > 0 ? prefix_fine::below(q, l.top_floor) : -1, KEEP) : n, SB,
             { q.far_ > from ? q.far_ : -1, l.near_ ? q.near_ : -1, l.top_floor > 0 ? top : -1 });
    return l;
}

static void with_heads(int heads) {
    std::mt19937 rng(27);
    auto r = [&](int64_t a, int64_t b) { return a + (int64_t) (rng() % (uint64_t) (b - a + 1)); };
    const int64_t ER = 128, STEP = 64, MIN = 1024, KEEP = attn_heads::kKeep;
    long long near_n = 0, top_n = 0, ctl_near = 0, ctl_top = 0;
    for (int i = 0; i < 20000; ++i) {
        const int64_t end = r(MIN, 9000), n = end + r(1, i % 2 ? 200 : 2000), n2 = end + r(1, i % 2 ? 200 : 2000);
        const auto q = prefix_fine::points(end, ER, STEP, MIN);
        const int64_t top = prefix_fine::top_point(end, MIN);
        const Left a = read_block(heads, end, n, 0, true), b = read_block(heads, end, n2, i % 3 ? 0 : q.far_, true);
        const auto wide = [&](const Left & l, int64_t p) { return std::all_of(l.rows.begin(), l.rows.begin() + p, [&](int h) { return h == heads; }); };
        check("the far point's rows: one kernel, whoever saved it", wide(a, q.far_), end, n);
        if (a.near_) { ++near_n; check("the near point's rows: one kernel, whoever saved it", wide(a, q.near_), end, n); }
        check("a prompt that could use the near point saves it", a.near_ == (prefix_fine::floor_at(q.near_, n, ER, STEP) >= 0), end, n);
        const Left c = read_block(heads, end, n, 0, false);
        ctl_near += c.near_ && !wide(c, q.near_);
        if (a.top_floor > 0 && a.top_floor == b.top_floor) {
            ++top_n;
            check("the top point's rows: the same from every prompt with its floor", std::equal(a.rows.begin(), a.rows.begin() + top, b.rows.begin()), n, n2);
            const Left d = read_block(heads, end, n2, i % 3 ? 0 : q.far_, false);
            ctl_top += !std::equal(c.rows.begin(), c.rows.begin() + top, d.rows.begin());
        }
        // a prompt that goes on from a point: its last 128 tokens on 8 heads, and only the rows shortly before them can differ from a full read
        std::vector<int> full;
        heads_of(full, heads, 0, n2, n2, 512, {});
        auto resumed = [&](const Left & l, int64_t at) {
            std::vector<int> rows(l.rows.begin(), l.rows.begin() + at);
            heads_of(rows, heads, at, n2, n2, 512, {});
            for (int64_t p = 0; p < n2; ++p) {
                if (p >= n2 - KEEP) check("the last 128 tokens keep 8 heads", rows[(size_t) p] == 0, p, n2);
                else if (rows[(size_t) p] != full[(size_t) p]) check("another kernel than a full read only in the 512 tokens before them", p > n2 - KEEP - 512, p, n2);
            }
        };
        if (prefix_fine::floor_at(q.far_, n2, ER, STEP) >= 0) resumed(a, q.far_);
        if (a.near_ && prefix_fine::floor_at(q.near_, n2, ER, STEP) >= 0) resumed(a, q.near_);
        if (a.top_floor > 0 && prefix_fine::top_floor(top, n2, ER, STEP) == a.top_floor) resumed(a, top);
    }
    std::printf("%d heads: %lld near points, %lld pairs of top points; without the two rules %lld and %lld would have other rows\n", heads, near_n, top_n, ctl_near, ctl_top);
    check("cases of both kinds", near_n > 1000 && top_n > 100, near_n, top_n);
    check("the control: without the rules rows differ", ctl_near > 0 && ctl_top > 0, ctl_near, ctl_top);
}

int main() {
    with_heads(16);
    with_heads(32);
    check("without wide blocks every prompt saves the near point", prefix_fine::saves(1000, 1001, 0, 128) && !prefix_fine::saves(1000, 1127, 32, 128) && prefix_fine::saves(1000, 1128, 32, 128));
    check("no top point: the prompt's own end", prefix_fine::kernel_end(5000, -1, 128) == 5000 && prefix_fine::kernel_end(5000, 4864, 128) == 4992);
    const int64_t ER = 128, SB = 512, STEP = 64, MIN = 1024;
    const auto p = prefix_fine::points(20001, ER, STEP, MIN);
    check("near: the last multiple of 64 in the block", p.near_ == 19968, p.near_);
    check("far: 128 tokens or more before its end", p.far_ == 19840, p.far_);
    check("a short block has none", prefix_fine::points(1023, ER, STEP, MIN).near_ == 0 && prefix_fine::points(1023, ER, STEP, MIN).far_ == 0);
    check("no step, no points", prefix_fine::points(20001, ER, 0, MIN).near_ == 0);
    check("20 new tokens: not the near point", prefix_fine::floor_at(p.near_, 20021, ER, STEP) < 0);
    check("20 new tokens: the far point", prefix_fine::floor_at(p.far_, 20021, ER, STEP) >= p.far_);
    check("a point off the grid is refused", prefix_fine::floor_at(19970, 30000, ER, STEP) < 0);

    std::mt19937 rng(7);
    auto r = [&](int64_t a, int64_t b) { return a + (int64_t) (rng() % (uint64_t) (b - a + 1)); };
    double near_again = 0, far_again = 0;
    int near_n = 0, far_n = 0;
    for (int i = 0; i < 200000; ++i) {
        const int64_t end = r(MIN, 60000), n = end + (i % 2 ? r(1, 200) : r(1, 4000));
        const auto q = prefix_fine::points(end, ER, STEP, MIN);
        check("on the grid, inside the block", q.near_ > 0 && q.near_ % STEP == 0 && q.near_ <= end && end - q.near_ < STEP &&
              q.far_ > 0 && q.far_ % STEP == 0 && end - q.far_ >= ER, end);
        const int64_t fn = prefix_fine::floor_at(q.near_, n, ER, STEP), ff = prefix_fine::floor_at(q.far_, n, ER, STEP);
        check("the far point serves every prompt with the block", ff >= q.far_, end, n);
        check("the near point serves exactly the prompts that go on for the replay", (fn >= 0) == (n - q.near_ >= ER), end, n);
        const int64_t at = fn >= 0 ? q.near_ : q.far_, fl = fn >= 0 ? fn : ff;
        if (n <= 25344) {   // one batch
            const Read full = feed(n, 0, 25344, ER, SB, STEP, -1), res = feed(n, at, 25344, ER, SB, STEP, fl);
            check("the layers past the cut run the same positions", full.high == res.high, full.high, res.high);
            check("with the same floor", full.floor == res.floor, full.floor, res.floor);
            check("at least the replay", n - res.high >= ER, n, res.high);
        }
        // the top point: a read that starts at `from` makes it, and a prompt with the same floor goes on there
        const int64_t top = prefix_fine::top_point(end, MIN), tf = prefix_fine::top_floor(top, n, ER, STEP);
        check("top: even, at the block's end", top % 2 == 0 && end - top < 2, end, top);
        check("top serves the prompts whose replay starts before it", (tf >= 0) == ((n - ER) / STEP * STEP < top), top, n);
        if (tf >= 0) {
            check("the far point's read makes the top point", prefix_fine::top_made(q.far_, tf, STEP), q.far_, tf);
            check("a full read makes it", prefix_fine::top_made(0, tf, STEP));
            check("a read from past the floor does not", !prefix_fine::top_made(tf + STEP, tf, STEP) && !prefix_fine::top_made(tf - 1, tf, STEP));
            const int64_t n2 = top + r(1, 200);   // another question
            const bool same = prefix_fine::top_floor(top, n2, ER, STEP) == tf;
            if (n <= 25344 && n2 <= 25344) {
                const Read a = feed(n, 0, 25344, ER, SB, STEP, -1), b = feed(n2, 0, 25344, ER, SB, STEP, -1), c = feed(n2, top, 25344, ER, SB, STEP, tf);
                check("same floor: the saved rows of the upper layers are the ones a full read has", same == (a.floor == b.floor), a.floor, b.floor);
                if (same) check("the resumed read runs the rest with that floor", c.high == top && c.floor == b.floor && a.high == b.high, c.high, c.floor);
            }
        }
        (fn >= 0 ? near_again : far_again) += (double) (end - at);
        ++(fn >= 0 ? near_n : far_n);
        // the spans of one layer's sub-batch
        const int64_t m0 = r(1, SB), col = std::max<int64_t>(0, q.near_ - r(0, 700));
        const int64_t armed[2] = { q.near_, i % 3 ? q.far_ : -1 };
        int64_t c = col;
        bool hit[2] = { false, false };
        while (c < col + m0) {
            const int64_t m = prefix_fine::span(c, col + m0 - c, armed, 2);
            check("a span is never empty or too long", m >= 1 && c + m <= col + m0, m);
            if (m < 1) break;
            c += m;
            for (int k = 0; k < 2; ++k) hit[k] = hit[k] || c == armed[k];
        }
        check("the spans cover the sub-batch", c == col + m0);
        for (int k = 0; k < 2; ++k) check("a span ends at an armed position", hit[k] == (armed[k] > col && armed[k] <= col + m0), armed[k], col);
    }
    // STRATA_FOCUS: a block's points at one strength are none at another, whichever kind (near, far, top)
    {
        struct Entry { std::vector<int> toks; int64_t top; ds41_focus::Strength focus; int made; };
        const std::vector<ds41_focus::Strength> strengths = { { 0.0f }, { 0.3f }, { 1.0f }, { 0.3f, 0.3f } };
        std::vector<int> ids(3000);
        for (size_t k = 0; k < ids.size(); ++k) ids[k] = (int) (k * 7 % 1000);
        std::vector<int> other = ids;
        other[100] = -5;
        const std::pair<int64_t, int64_t> points[] = { { 2816, -1 }, { 2688, -1 }, { 2900, 2816 } };
        std::vector<Entry> pool;
        for (size_t s = 0; s < strengths.size(); ++s) {   // each strength reads the block once and makes its own three points
            for (const auto & [p, top] : points) {
                bool have = false;
                for (const auto & e : pool) have = have || prefix_fine::same_point(e, top, p, ids, strengths[s]);
                check("a point of another strength does not count as made", !have, p, (int64_t) s);
                pool.push_back({ std::vector<int>(ids.begin(), ids.begin() + p), top, strengths[s], (int) s });
            }
            for (size_t q = 0; q < strengths.size(); ++q) {
                int n = 0;
                for (const auto & e : pool)
                    if (prefix_fine::starts(e, ids, strengths[q])) { ++n; check("a prompt goes on from its own strength", e.made == (int) q, e.made, (int64_t) q); }
                check("a strength finds its three points and no other", n == (q <= s ? 3 : 0), n, (int64_t) q);
            }
        }
        for (const auto & [p, top] : points) {
            int n = 0;
            for (const auto & e : pool) n += prefix_fine::same_point(e, top, p, ids, strengths[1]);
            check("one point of a kind and strength (its drafter window goes there)", n == 1, n, p);
        }
        for (const auto & e : pool) {
            check("another text", !prefix_fine::starts(e, other, e.focus) && !prefix_fine::same_point(e, e.top, (int64_t) e.toks.size(), other, e.focus));
            check("nothing left to read", !prefix_fine::starts(e, e.toks, e.focus) && prefix_fine::same_point(e, e.top, (int64_t) e.toks.size(), e.toks, e.focus));
            check("a shorter prompt", !prefix_fine::same_point(e, e.top, (int64_t) e.toks.size(), std::vector<int>(ids.begin(), ids.begin() + 500), e.focus));
        }
    }
    std::printf("read again: near %.0f tokens on average (%d prompts), far %.0f (%d)\n", near_again / near_n, near_n, far_again / far_n, far_n);
    std::printf("test_ds41_prefix_fine: %d ok, %d FAILED\n", n_ok, n_bad);
    return n_bad ? 1 : 0;
}
