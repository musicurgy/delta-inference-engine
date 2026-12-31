// tools/v41/engine/test_ds41_lookup_global.cpp - STRATA_LOOKUP_GLOBAL (ds41_lookup_global.hpp): CPU only, no model.
//   1. a reply seen in an earlier request is found from a new conversation's context, and copied;
//   2. the agreement rule and the floor (a longer copy than the local one only) hold;
//   3. random corpora: every copy is a real match inside one live document (its last g + 1 tokens equal the context's,
//      its drafts are the tokens that followed), never longer than cap or the match rule allows;
//   4. eviction under a small budget: the corpus stays under it and evicted documents are never copied from.
//   5. a copy ends with its first end token; the standing (hit rate, offer, cool-down) follows the local copies' rules;
//      a dropped corpus is empty and stays so.
//   6. a reply asked again, walked as the serve loop does it (greedy target, YIELD offers): the same text in far fewer
//      passes, also when the new reply differs in places from the one the corpus holds.
// Exit 0 and "LOOKUP GLOBAL OK".
#include "ds41_lookup_global.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::v41;

namespace {

int fails = 0;
void check(bool ok, const char * what) {
    if (!ok) { ++fails; std::fprintf(stderr, "FAIL: %s\n", what); }
}

// brute force: does some document hold ctx's last g + 1 tokens (ctx = hist + t) followed by out[0 .. L)?
bool real_copy(const std::vector<std::vector<int>> & docs, const std::vector<int> & hist, int t, int g, const int * out,
               int L) {
    const int n = (int) hist.size();
    auto sq = [&](int i) { return i == n ? t : hist[(size_t) i]; };
    for (const auto & d : docs) {
        for (size_t o = (size_t) g; o + (size_t) L < d.size(); ++o) {
            bool ok = true;
            for (int j = 0; j <= g && ok; ++j) ok = d[o - (size_t) j] == sq(n - j);
            for (int i = 0; i < L && ok; ++i) ok = d[o + 1 + (size_t) i] == out[i];
            if (ok) return true;
        }
    }
    return false;
}

}  // namespace

int main() {
    const int g = 3;
    {   // 1 + 2
        GlobalLookup gl;
        gl.configure(4u << 20, g);
        std::vector<int> a = { 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };
        gl.add(a.data(), a.size());
        std::vector<int> hist = { 90, 91, 10, 11, 12 };   // + t = 13: the n-gram 10 11 12 13
        int out[16] = { 0 };
        int L = gl.query(hist.data(), (int) hist.size(), 13, 8, false, -1, 1, out);
        // match m = 4 (10 11 12 13; 91 != 4): L = min(8, m - g + 1 = 2, ...) = 2
        check(L == 2 && out[0] == 14 && out[1] == 15, "a short match copies m - g + 1");
        std::vector<int> h2 = { 1, 2, 3, 4, 10, 11, 12 };   // the whole prefix matches: m = 8 -> L = min(cap 8, 6) = 6
        L = gl.query(h2.data(), (int) h2.size(), 13, 8, false, -1, 1, out);
        check(L == 6 && out[0] == 14 && out[5] == 19, "a long match copies more");
        L = gl.query(h2.data(), (int) h2.size(), 13, 8, true, 14, 1, out);
        check(L == 6, "agreement with the right first draft");
        L = gl.query(h2.data(), (int) h2.size(), 13, 8, true, 99, 1, out);
        check(L == 0, "agreement with a wrong first draft: no copy");
        L = gl.query(h2.data(), (int) h2.size(), 13, 8, false, -1, 6, out);
        check(L == 0, "floor: no copy unless longer than the local one");
        L = gl.query(h2.data(), (int) h2.size(), 77, 8, false, -1, 1, out);
        check(L == 0, "an unseen n-gram: no copy");
    }
    {   // 3: random corpora, small vocabulary (many matches and collisions)
        std::mt19937 rng(7);
        for (int trial = 0; trial < 200; ++trial) {
            GlobalLookup gl;
            gl.configure(2u << 20, g);
            const int V = 4 + trial % 6;
            std::uniform_int_distribution<int> tok(0, V - 1);
            std::vector<std::vector<int>> docs;
            for (int d = 0; d < 6; ++d) {
                std::vector<int> x((size_t) (20 + rng() % 200));
                for (auto & v : x) v = tok(rng);
                gl.add(x.data(), x.size());
                docs.push_back(x);
            }
            for (int qn = 0; qn < 50; ++qn) {
                std::vector<int> hist((size_t) (5 + rng() % 40));
                for (auto & v : hist) v = tok(rng);
                if (rng() % 2) {   // a context that ends inside a document
                    const auto & d = docs[rng() % docs.size()];
                    const size_t e = (size_t) g + rng() % (d.size() - (size_t) g - 1);
                    hist.insert(hist.end(), d.begin(), d.begin() + (long) e);
                }
                const int t = tok(rng);
                const int cap = 2 + (int) (rng() % 13);
                int out[16];
                const int L = gl.query(hist.data(), (int) hist.size(), t, cap, false, -1, 1, out);
                if (L > 0) {
                    check(L >= 2 && L <= cap, "copy length in [2, cap]");
                    check(real_copy(docs, hist, t, g, out, L), "every copy is a real match and its continuation");
                }
            }
        }
    }
    {   // 4: eviction (1 MiB: index 256 KiB, tokens 768 KiB = 196608 ints)
        GlobalLookup gl;
        gl.configure(1u << 20, g);
        std::vector<int> first(1000);
        for (int i = 0; i < 1000; ++i) first[(size_t) i] = 100000 + i;   // unique tokens
        gl.add(first.data(), first.size());
        std::vector<int> h = { 100000, 100001, 100002 };
        int out[16];
        check(gl.query(h.data(), 3, 100003, 8, false, -1, 1, out) >= 2, "the first document is found before eviction");
        std::mt19937 rng(3);
        for (int d = 0; d < 40; ++d) {
            std::vector<int> x(20000);
            for (auto & v : x) v = (int) (rng() % 50000);
            gl.add(x.data(), x.size());
        }
        check(gl.evicted() > 0, "documents were evicted");
        check(gl.mib() <= 1.0 + 1e-9, "the corpus stays under its budget");
        check(gl.query(h.data(), 3, 100003, 8, false, -1, 1, out) == 0, "an evicted document is never copied from");
    }
    {   // 5
        const int c[5] = { 7, 8, 9, 8, 7 };
        check(copy_until(c, 5, [](int x) { return x == 9; }) == 3, "a copy ends with its first end token, included");
        check(copy_until(c, 5, [](int x) { return x == 1; }) == 5, "no end token: the whole copy");
        check(copy_until(c, 0, [](int) { return true; }) == 0, "an empty copy stays empty");
        const int c2[5] = { 7, 8, 9, 1, 1 };
        check(copy_within(c, 3, c2, 5) && copy_within(c, 3, c, 3), "the same copy, or its start: nothing new");
        check(!copy_within(c, 4, c2, 5), "another token: another copy");
        check(!copy_within(c, 5, c, 3) && !copy_within(c, 2, c2, 0), "a longer copy, or none before: new");
        CopyStanding y;
        check(y.rate() == 0.5 && y.offer == 8 && y.ready(), "the prior: half, 8 tokens");
        y.taken(8, 8, true);
        check(y.offer == 16 && y.rate() > 0.8, "a full copy: 16 offered next, a better rate");
        y.taken(0, 16, true);
        const double low = y.rate();
        check(y.offer == 8 && low < 0.5 && y.ready(), "a miss: back to 8, a lower rate, no cool-down under YIELD");
        for (int i = 0; i < 200; ++i) y.passed_over();
        check(y.rate() > low && y.rate() > 0.49, "passed over: the rate drifts back to the prior");
        CopyStanding z;
        z.taken(1, 8, false);
        check(!z.ready() && z.ready(), "without YIELD a miss sits out one pass");
        z.taken(1, 8, false);
        check(!z.ready() && !z.ready() && z.ready(), "the next miss two");
        z.taken(8, 8, false);
        z.taken(1, 8, false);
        check(!z.ready() && z.ready(), "a good copy resets it");

        GlobalLookup gl;
        gl.configure(1u << 20, g);
        std::vector<int> a = { 1, 2, 3, 4, 5, 6, 7, 8 };
        gl.add(a.data(), a.size());
        std::vector<int> h = { 4, 5, 6 };
        int out[16];
        check(gl.query(h.data(), 3, 7, 8, false, -1, 1, out) == 0, "one token left in the document: not worth a pass");
        std::vector<int> h4 = { 1, 2, 3, 4 };
        check(gl.query(h4.data(), 4, 5, 8, true, -1, 1, out) == 0, "no first draft (-1): nothing agrees");
        check(gl.query(h4.data(), 4, 5, 8, false, -1, 1, out) == 3, "found before the drop");
        gl.drop();
        gl.add(a.data(), a.size());
        check(gl.docs() == 0 && gl.tokens() == 0 && gl.mib() == 0.0, "dropped: empty, takes nothing more");
        check(gl.query(h4.data(), 4, 5, 8, false, -1, 1, out) == 0, "dropped: nothing is copied");
    }
    {   // 6
        std::mt19937 rng(11);
        std::vector<int> prompt(300), reply(1200);
        for (auto & v : prompt) v = (int) (rng() % 5000);
        for (auto & v : reply) v = (int) (rng() % 5000);
        std::vector<int> doc = prompt;
        doc.insert(doc.end(), reply.begin(), reply.end());
        GlobalLookup gl;
        gl.configure(4u << 20, g);
        gl.add(doc.data(), doc.size());
        for (int edits = 0; edits <= 20; edits += 20) {
            std::vector<int> want = reply;   // what the target says this time
            for (int e = 0; e < edits; ++e) want[(size_t) (rng() % want.size())] = 9000 + e;
            std::vector<int> hist = prompt;
            size_t i = 0;
            long passes = 0;
            CopyStanding st;
            while (i < want.size()) {   // want[i] = t, the token already decided; the pass verifies drafts for i + 1 ..
                ++passes;
                int out[16];
                const int t = want[i];
                const int agree = i + 1 < want.size() ? want[i + 1] : -1;   // the drafter's first draft: here always right
                const int L = gl.query(hist.data(), (int) hist.size(), t, std::min(14, st.offer), true, agree, 1, out);
                size_t acc = 0;
                while (acc < (size_t) L && i + 1 + acc < want.size() && out[acc] == want[i + 1 + acc]) ++acc;
                if (L > 0) st.taken((int) acc, L, true);
                hist.push_back(t);
                for (size_t j = 0; j < acc; ++j) hist.push_back(out[j]);
                i += 1 + acc;
            }
            check(std::vector<int>(hist.begin() + (long) prompt.size(), hist.end()) == want, "the walked text is the target's");
            check(passes < (edits ? 400 : 120), "a repeated reply takes far fewer passes than tokens");
            std::printf("walk: %zu tokens, %d edits: %ld passes\n", want.size(), edits, passes);
        }
    }
    if (fails) { std::fprintf(stderr, "%d failures\n", fails); return 1; }
    std::printf("LOOKUP GLOBAL OK\n");
    return 0;
}
