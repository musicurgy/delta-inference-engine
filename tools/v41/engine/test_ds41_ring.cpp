// ds41_ring.hpp against a model of the rings: random conversations of prompts, verify passes with rejected drafts, live
// rewinds, snapshots, restores and tail resumes.  Every slot stores which (position, branch) wrote it; every fed query
// checks that each window row it reads is the current history's.  Pure CPU, no model.
#include "ds41_ring.hpp"

#include <cstdio>
#include <random>

namespace {
struct Row { int64_t pos = -1; long id = -1; };
constexpr int64_t kSwa = 16, kSpare = 16, kRaw = kSwa + kSpare, kTail = 80;   // small rings: many wraps

struct Rings {
    std::vector<Row> raw = std::vector<Row>((size_t) kRaw), tail = std::vector<Row>((size_t) kTail);
    std::vector<int64_t> tags = std::vector<int64_t>((size_t) kTail, -1);
};
struct Snap { std::vector<Row> raw; std::vector<long> hist; int64_t top = -1; };

long g_bad = 0, g_read = 0, g_id = 0;

// feeds n rows at p0; keep = how many stay in the history (the rest are rejected drafts)
void feed(Rings & r, std::vector<long> & hist, int64_t n, int64_t keep) {
    const int64_t p0 = (int64_t) hist.size();
    std::vector<long> ids;
    for (int64_t t = 0; t < n; ++t) ids.push_back(++g_id);
    for (int64_t t = 0; t < n; ++t)
        for (int64_t q = std::max<int64_t>(0, p0 + t - kSwa + 1); q < p0; ++q, ++g_read) {
            const Row & x = r.raw[(size_t) (q % kRaw)];
            if (x.pos != q || x.id != hist[(size_t) q]) ++g_bad;
        }
    for (int64_t t = 0; t < n; ++t) {
        const int64_t q = p0 + t;
        r.raw[(size_t) (q % kRaw)] = r.tail[(size_t) (q % kTail)] = Row{ q, ids[(size_t) t] };
        r.tags[(size_t) (q % kTail)] = q;
        if (t < keep) hist.push_back(ids[(size_t) t]);
    }
}
}

int main() {
    std::mt19937 rng(7);
    auto rnd = [&](int64_t a, int64_t b) { return std::uniform_int_distribution<int64_t>(a, b)(rng); };
    long live = 0, live_tail = 0, back = 0, tail_no = 0, old_rule = 0;
    for (int c = 0; c < 400; ++c) {
        Rings r;
        std::vector<long> hist;
        int64_t hi = -1;   // the serve loop's live_hi
        feed(r, hist, rnd(40, 200), 1 << 20);
        Snap s;
        for (int turn = 0; turn < 40; ++turn) {
            s = Snap{ r.raw, hist, hi >= 0 ? hi : (int64_t) hist.size() - 1 };   // snapshot(total, live_hi)
            for (int64_t i = rnd(0, 25); i > 0; --i) {                        // decode: verify passes
                const int64_t n = rnd(1, 15), k = rnd(1, n), p0 = (int64_t) hist.size();
                feed(r, hist, n, k);
                hi = std::max(hi, p0 + n - 1);
            }
            if (hi <= (int64_t) hist.size() - 1) hi = -1;
            const int64_t top = hi >= 0 ? hi : (int64_t) hist.size() - 1, snap = (int64_t) s.hist.size();
            int64_t rs = -1;
            if (rnd(0, 2) > 0 && (int64_t) hist.size() > snap) {               // a prompt that leaves the answer at rs
                rs = rnd(snap, (int64_t) hist.size()) & ~(int64_t) 1;
                if (rs < snap) rs = -1;
            }
            if (rs > 0 && ds41_ring::rewind_ok(rs, top, kSpare)) {
                ++live;
                hi = ds41_ring::top_after_resume(top, rs, kSpare);
            } else if (rs > 0 && ds41_ring::tail_holds(r.tags, rs, kSwa)) {
                ++live_tail;
                for (int64_t q = std::max<int64_t>(0, rs - kSwa + 1); q < rs; ++q) r.raw[(size_t) (q % kRaw)] = r.tail[(size_t) (q % kTail)];
                hi = ds41_ring::top_after_resume(top, rs, kSpare);
            } else {
                if (rs > 0) ++tail_no;
                // back to the snapshot, at its end or up to 16 before its ring's top (a partial cache / park resume)
                const int64_t lo = std::max<int64_t>(2, s.top - kSpare);
                rs = rnd(0, 1) ? snap : (rnd(std::min(lo + 1, snap), snap) & ~(int64_t) 1);
                if (!ds41_ring::rewind_ok(rs, s.top, kSpare)) rs = snap;
                if (rs + kSpare >= snap && !ds41_ring::rewind_ok(rs, s.top, kSpare)) ++old_rule;
                ++back;
                r.raw = s.raw;
                hist = s.hist;
                for (auto & t : r.tags) t = -1;   // load_conv / unpark: no tail row is trusted
                hi = ds41_ring::top_after_resume(s.top, rs, kSpare);
            }
            hist.resize((size_t) rs);
            feed(r, hist, rnd(0, 3) ? rnd(1, 6) : rnd(20, 120), 1 << 20);   // mostly tiny: that is where a stale top shows
            if (hi <= (int64_t) hist.size() - 1) hi = -1;
        }
    }
    std::printf("ring test: %ld window reads, %ld wrong; %ld live rewinds, %ld through the live tail, %ld from the snapshot, %ld tail refusals\n",
                g_read, g_bad, live, live_tail, back, tail_no);
    return g_bad == 0 && old_rule == 0 && live > 100 && live_tail > 100 && back > 100 && tail_no > 10 ? 0 : 1;
}
