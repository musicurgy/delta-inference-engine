// ds41_snapstack.hpp against a model of the caches: one conversation with thinking turns (the last token of a prompt is
// rendered differently by the next one), follow-ups, repeats and branches of EARLIER prompts.  Every row stores the hash of
// the token prefix that wrote it; every fed query checks all the rows it reads - the window ring, the ratio-1 rows, the
// ratio-2 rows and its open group's partner - against the prompt it belongs to, so a resume on a row of another branch is
// counted however far into the reply it is read.  Some reads are stopped part way, as the serve loop handles it (the
// conversation is kept or dropped), and asked again or left for another message.  Control: with the "rewound" mark ignored, wrong rows must show up.
// Pure CPU, no model.
#include "ds41_snapstack.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace {
constexpr int64_t kSwa = 16, kSpare = 16, kRaw = kSwa + kSpare;
constexpr int THINK = 1, END = 2;
using Toks = std::vector<int>;
struct Row { int64_t pos = -1; uint64_t id = 0; };
struct Rings { std::vector<Row> raw = std::vector<Row>((size_t) kRaw), st = std::vector<Row>(2); };
struct Snap { Rings r; int64_t top = -1; uint64_t logits = 0; };
struct Entry { ds41_stack::Mark m; Snap s; };

uint64_t mix(uint64_t h, int t) { h ^= (uint64_t) t + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); return h * 1099511628211ull; }

struct Sim {
    std::mt19937 rng;
    bool ignore_mark;
    bool stops = true, no_restore = false;   // no_restore: control, a kept conversation goes on with the stopped read's rings
    Rings live;
    std::vector<Row> one = std::vector<Row>(6000), two = std::vector<Row>(3000);   // position-indexed rows, ratio 1 and 2
    Toks hist;
    int64_t live_hi = -1, snap_len = -1, snap_pos = -1;   // snap_pos: `snap`'s position, also when it is not "the latest"
    Snap snap;
    std::vector<Entry> stack;
    long bad = 0, same = 0, back = 0, on = 0, reread = 0, rewinds = 0, bad_logits = 0;
    long kept = 0, kept_odd = 0, dropped = 0, resumed = 0;   // stopped reads; requests that went on from a kept one
    bool after_stop = false;
    Sim(unsigned seed, bool ig) : rng(seed), ignore_mark(ig) {}
    int64_t rnd(int64_t a, int64_t b) { return std::uniform_int_distribution<int64_t>(a, b)(rng); }

    // feeds t at positions p0..; `prefix` = the tokens below p0 the new rows must continue
    void feed(const Toks & prefix, const Toks & t) {
        const int64_t p0 = (int64_t) prefix.size(), n = (int64_t) t.size();
        std::vector<uint64_t> h((size_t) (p0 + n + 1), 1469598103934665603ull);
        for (int64_t i = 0; i < p0 + n; ++i) h[(size_t) i + 1] = mix(h[(size_t) i], i < p0 ? prefix[(size_t) i] : t[(size_t) (i - p0)]);
        auto ok = [&](const Row & r, int64_t q) { return r.pos == q && r.id == h[(size_t) q + 1]; };
        for (int64_t q = std::max<int64_t>(0, p0 - kSwa + 1); q < p0; ++q) if (!ok(live.raw[(size_t) (q % kRaw)], q)) ++bad;
        for (int64_t q = 0; q < p0; ++q) if (!ok(one[(size_t) q], q)) ++bad;
        for (int64_t g = 0; g < p0 / 2; ++g) if (!ok(two[(size_t) g], 2 * g + 1)) ++bad;
        for (int64_t p = p0; p < p0 + n; ++p) {
            const Row w{ p, h[(size_t) p + 1] };
            if (p & 1) {   // the group closes: its partner comes from the state ring
                const bool part = ok(live.st[(size_t) ((p - 1) % 2)], p - 1);
                if (!part) ++bad;
                two[(size_t) (p / 2)] = part ? w : Row{ p, 0 };
            }
            live.raw[(size_t) (p % kRaw)] = w;
            live.st[(size_t) (p % 2)] = w;
            one[(size_t) p] = w;
        }
    }
    static uint64_t of(const Toks & t) { uint64_t h = 1469598103934665603ull; for (int x : t) h = mix(h, x); return h; }

    void push(int64_t pos, bool rewound) {
        stack.erase(std::remove_if(stack.begin(), stack.end(), [&](const Entry & e) { return e.m.pos == pos; }), stack.end());
        stack.push_back({ { (int) pos, rewound }, snap });
        if (stack.size() > 4) stack.erase(stack.begin());
    }

    // one request as the serve loop runs it (live continuation, snapshot, one token back, the stack, a full read)
    // stop: the read is stopped part way (false = nothing to stop, the request ran)
    bool request(const Toks & ids, int64_t reply, bool stop = false) {
        size_t lcp = 0;
        while (lcp < hist.size() && lcp < ids.size() && hist[lcp] == ids[lcp]) ++lcp;
        const int64_t n = (int64_t) ids.size(), l = (int64_t) lcp;
        int64_t reused = 0;
        bool regen = false, live_path = false;
        uint64_t logits = 0;
        const int64_t top = live_hi >= 0 ? live_hi : (int64_t) hist.size() - 1;
        int si = -1;
        ds41_stack::At sa;
        for (size_t i = 0; i < stack.size(); ++i) {
            ds41_stack::Mark m = stack[i].m;
            if (ignore_mark) m.rewound = false;
            const auto x = ds41_stack::resume(m, l, n, stack[i].s.top, kSpare);
            if (x.at > sa.at || (x.at == sa.at && x.at == m.pos)) { sa = x; si = (int) i; }
        }
        const bool refeed = (l & 1) && live_hi >= l;
        if (!hist.empty() && l == (int64_t) hist.size() && l < n && (!refeed || ds41_ring::rewind_ok(l - 1, top, kSpare))) {
            reused = refeed ? l - 1 : l;
            live_path = true;
            if (refeed) live_hi = std::max(live_hi, (int64_t) hist.size() - 1);
        } else if (snap_len > 0 && l >= snap_len && snap_len <= n) {
            live = snap.r;
            reused = snap_len;
            regen = snap_len == n;
            logits = snap.logits;
        } else if (snap_len > 1 && l + 1 == snap_len && l < n && ds41_ring::rewind_ok(l, snap.top, kSpare)) {
            live = snap.r;
            reused = l;
            push(snap_len, true);
            snap_len = -1;
            ++rewinds;
        } else if (si >= 0) {
            snap = stack[(size_t) si].s;
            snap_pos = stack[(size_t) si].m.pos;
            live = snap.r;
            reused = sa.at;
            if (sa.same) {
                regen = true;
                logits = snap.logits;
                snap_len = reused;
                stack.erase(stack.begin() + si);
                ++same;
            } else {
                if (sa.at < stack[(size_t) si].m.pos) { stack[(size_t) si].m.rewound = true; ++back; } else ++on;
                snap_len = -1;
            }
        } else {
            snap_len = -1;
            ++reread;
        }
        if (!live_path) live_hi = reused > 0 ? ds41_ring::top_after_resume(snap.top, reused, kSpare) : -1;
        if (reused <= 0) stack.clear();
        stack.erase(std::remove_if(stack.begin(), stack.end(), [&](const Entry & e) {
            ds41_stack::Mark m = e.m;
            return ignore_mark ? (int64_t) m.pos > reused + 1 : !ds41_stack::stays(m, reused); }), stack.end());
        if (after_stop && live_path) ++resumed;
        after_stop = false;
        if (stop && n > reused) {
            feed(Toks(ids.begin(), ids.begin() + reused), Toks(ids.begin() + reused, ids.begin() + rnd(reused, n)));
            if (snap_len > 0 && reused >= snap_len) {
                live = snap.r;
                hist.resize((size_t) snap_len);
                live_hi = ds41_ring::top_after_resume(snap.top, snap_len, kSpare);
                after_stop = true;
            } else if (ds41_stack::keep_stopped(snap_pos, snap.top, reused, kSpare, false)) {
                if (!no_restore) live = snap.r;
                hist = Toks(ids.begin(), ids.begin() + reused);
                snap_len = -1;
                live_hi = ds41_ring::top_after_resume(snap.top, reused, kSpare);
                after_stop = true;
                ++kept;
                kept_odd += reused & 1;
            } else {
                hist.clear();
                snap_len = -1;
                ++dropped;
            }
            return true;
        }
        feed(Toks(ids.begin(), ids.begin() + reused), Toks(ids.begin() + reused, ids.end()));
        if (!regen) logits = of(ids);
        if (logits != of(ids)) ++bad_logits;
        hist = ids;
        if (!(reused > 0 && live_hi > n - 1)) live_hi = -1;
        if (n > reused) {
            if (snap_len > 0 && reused >= snap_len) push(snap_len, false);
            snap = Snap{ live, std::max(live_hi, n - 1), of(ids) };
            snap_len = snap_pos = n;
        }
        while ((int64_t) hist.size() < n + reply) {   // the reply: verify passes with rejected drafts
            const int64_t m = rnd(1, 6), k = rnd(1, m), p0 = (int64_t) hist.size();
            Toks t;
            for (int64_t i = 0; i < m; ++i) t.push_back((int) rnd(10, 5000));
            // a pass at an odd position after rejected drafts feeds its partner again (the decode loop's rule)
            if ((p0 & 1) && live_hi >= p0) {
                const int last = hist.back();
                hist.pop_back();
                t.insert(t.begin(), last);
                feed(hist, t);
                hist.push_back(last);
                hist.insert(hist.end(), t.begin() + 1, t.begin() + 1 + k);
            } else {
                feed(hist, t);
                hist.insert(hist.end(), t.begin(), t.begin() + k);
            }
            live_hi = std::max(live_hi, p0 + m - 1);
        }
        if (live_hi <= (int64_t) hist.size() - 1) live_hi = -1;
        return false;
    }

    void run() {
        std::vector<Toks> prompts;   // the prompts sent so far
        Toks p;
        for (int64_t i = rnd(260, 400); i > 0; --i) p.push_back((int) rnd(10, 5000));
        p.push_back(rnd(0, 1) ? THINK : END);
        for (int turn = 0; turn < 24; ++turn) {
            // stopped once or more, then asked again; or the message is edited (its last tokens differ)
            for (int k = 0; stops && k < 3 && rnd(0, 3) == 0 && request(p, 0, true); ++k)
                if (rnd(0, 2) == 0) p.insert(p.end() - 1, (int) rnd(10, 5000));
            request(p, rnd(0, 40));
            prompts.push_back(p);
            const int64_t what = rnd(0, 9);
            if (what < 5 || prompts.size() < 2) {              // a new message: "<think>" of the last prompt becomes "</think>"
                p = hist;
                if (p[prompts.back().size() - 1] == THINK) {
                    p.resize(prompts.back().size());
                    p.back() = END;
                    for (int64_t i = rnd(0, 30); i > 0; --i) p.push_back((int) rnd(10, 5000));   // (the thinking is dropped)
                }
                for (int64_t i = rnd(1, 30); i > 0; --i) p.push_back((int) rnd(10, 5000));
                p.push_back(rnd(0, 2) ? THINK : END);
            } else {                                            // back to an earlier prompt: the same one, or another way on
                p = prompts[(size_t) rnd(0, (int64_t) prompts.size() - 1)];
                if (what >= 8) {
                    p.back() = p.back() == THINK ? END : THINK;
                    for (int64_t i = rnd(0, 20); i > 0; --i) p.push_back((int) rnd(10, 5000));
                }
            }
            if (p.size() > 5000) break;
        }
    }
};
}

int main() {
    using ds41_stack::keep_stopped;
    const bool rules = keep_stopped(500, 499, 499, 16, false) && keep_stopped(500, 499, 500, 16, false)
                    && keep_stopped(500, 505, 499, 16, false) && !keep_stopped(500, 516, 499, 16, false)   // too many rows past it
                    && !keep_stopped(500, 499, 482, 16, false) && !keep_stopped(500, 499, 501, 16, false)  // too far back; past its end
                    && !keep_stopped(500, 499, 500, 16, true) && !keep_stopped(500, 499, 0, 16, false)     // a shared prefix; nothing resumed
                    && !keep_stopped(-1, -1, 10, 16, false)
                    // refused before it fed anything: on or past the latest snapshot; before it; no snapshot
                    && ds41_stack::keep_refused(500, 500, false) && !ds41_stack::keep_refused(500, 498, false)
                    && !ds41_stack::keep_refused(-1, 498, false) && !ds41_stack::keep_refused(-1, 0, false)
                    // the live state went on (after a kept stopped read there is no latest snapshot): it is untouched
                    && ds41_stack::keep_refused(-1, 499, true) && ds41_stack::keep_refused(500, 499, true);
    long bad = 0, bl = 0, same = 0, back = 0, on = 0, reread = 0, rew = 0, control = 0, kept = 0, odd = 0, dropped = 0, resumed = 0, control2 = 0;
    for (unsigned s = 0; s < 400; ++s) {
        Sim a(s, false), b(s, true), c(s, false);
        b.stops = false;
        c.no_restore = true;
        a.run();
        b.run();
        c.run();
        kept += a.kept; odd += a.kept_odd; dropped += a.dropped; resumed += a.resumed;
        control2 += c.bad + c.bad_logits;
        bad += a.bad; bl += a.bad_logits; same += a.same; back += a.back; on += a.on; reread += a.reread; rew += a.rewinds;
        control += b.bad + b.bad_logits;
    }
    std::printf("snapshot stack: %ld wrong rows, %ld wrong logits; %ld repeats from the stack, %ld one token back, %ld at the entry's end, "
                "%ld one-token rewinds, %ld full reads; control (mark ignored): %ld wrong\n", bad, bl, same, back, on, rew, reread, control);
    std::printf("stopped reads: %ld kept off the latest snapshot (%ld at an odd position), %ld dropped, %ld resumed live; "
                "rules %s; control (rings not put back): %ld wrong\n", kept, odd, dropped, resumed, rules ? "ok" : "WRONG", control2);
    return bad == 0 && bl == 0 && same > 50 && back > 50 && on > 10 && rew > 50 && control > 0 &&
           kept > 50 && odd > 20 && resumed > 50 && rules && control2 > 0 ? 0 : 1;
}
