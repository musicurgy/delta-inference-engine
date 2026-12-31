// test_ds41_draft_window - the drafter's window kept with a snapshot (ds41_draft_window.hpp).  CPU only, header only.
//   test_ds41_draft_window
// A small model of the ring (slot = position % 128, a state = a hash of every token up to its position): whatever a later prompt
// shares with the kept one, the states put back are the ones a full read of that prompt has at those places, and none is lost.
#include "ds41_draft_window.hpp"

#include <cstdio>
#include <random>

using namespace strata::v41;
namespace dw = draft_window;

static int n_ok = 0, n_bad = 0;
static void check(const char * name, bool ok, long long a = 0, long long b = 0) {
    if (ok) { ++n_ok; return; }
    if (++n_bad < 20) std::printf("FAIL %s (%lld, %lld)\n", name, a, b);
}

static std::vector<float> states(const std::vector<int> & ids) {   // what the main model would give each position
    std::vector<float> s;
    uint32_t h = 7;
    for (int t : ids) { h = (h ^ (uint32_t) t) * 16777619u; s.push_back((float) (h >> 9)); }
    return s;
}

struct Ring {
    std::vector<float> rows = std::vector<float>(128, 0.0f);
    std::vector<int> filled = std::vector<int>(128, -1);
    void feed(const std::vector<float> & st, int64_t a, int64_t b) {
        for (int64_t p = a; p < b; ++p) { rows[(size_t) (p % 128)] = st[(size_t) p]; filled[(size_t) (p % 128)] = (int) p; }
    }
};

int main() {
    std::mt19937 g(5);
    auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(g); };
    for (int round = 0; round < 20000; ++round) {
        const int n = pick(1, 700);
        std::vector<int> a((size_t) n);
        for (int & t : a) t = pick(0, 3);                  // few words: other texts often agree by chance
        const auto sa = states(a);
        Ring r;
        r.feed(sa, std::max(0, n - pick(1, 200)), n);      // the window after the prompt, full or not
        dw::Kept k{ r.rows, r.filled, dw::tail(a, n), n };
        const int same = pick(0, n), at = pick(0, same), more = pick(1, 200);      // the later prompt: `same` tokens shared, resumed at `at`
        std::vector<int> b(a.begin(), a.begin() + same);
        while ((int) b.size() < at + more) b.push_back(pick(0, 3));
        b.resize((size_t) (at + more));
        const auto sb = states(b);
        Ring q;
        const int kept = dw::usable(k, b, at, q.filled);
        q.rows = k.rows;
        int want = 0;
        for (int p = std::max(0, at - 128); p < at; ++p) want += r.filled[(size_t) (p % 128)] == p;
        check("every state below the place stays", kept == want, kept, want);
        for (int s = 0; s < 128; ++s)
            if (q.filled[(size_t) s] >= 0) check("the state of its own place", q.filled[(size_t) s] < at && q.filled[(size_t) s] % 128 == s &&
                                                 q.rows[(size_t) s] == sb[(size_t) q.filled[(size_t) s]], s, q.filled[(size_t) s]);
        q.feed(sb, std::max(at, at + more - 128), at + more);
        const int f = dw::fill(q.filled, at + more - 1);
        check("never fewer than without", f >= std::min(more, 128), f, more);
        if (at == n && dw::fill(r.filled, n - 1) == 128) check("a full window stays full", f == 128, f);
    }
    {   // a wrong text in the kept window's place: nothing of it is used
        std::vector<int> a(300, 1), b(300, 2), f;
        Ring r;
        r.feed(states(a), 172, 300);
        dw::Kept k{ r.rows, r.filled, dw::tail(a, 300), 300 };
        check("another text", dw::usable(k, b, 300, f) == 0 && dw::fill(f, 300) == 0);
        check("past its end", dw::usable(k, a, 172, f) == 0);
        check("a short prompt", dw::usable(k, std::vector<int>(5, 1), 5, f) == 0);
        check("nothing kept", dw::usable(dw::Kept{}, a, 300, f) == 0 && dw::bytes(nullptr) == 0);
    }
    // a block of P tokens, the first question d tokens long, the next one e tokens, both with the same floor (_TOP)
    for (int P = 1024; P < 1200; P += 2)
        for (int d = 1; d <= 190; ++d)
            for (int e = 1; e <= 190; ++e) {
                const int F = (P + d - 128) / 64 * 64;
                if (F >= P || (P + e - 128) / 64 * 64 != F) continue;
                const int f = std::min(128, e) + std::min(std::max(0, 128 - d), std::max(0, 128 - e));
                check("a top point fills more than half", f >= 65, d, e);
            }
    std::printf("test_ds41_draft_window: %s (%d checks, %d failed)\n", n_bad ? "FAIL" : "PASS", n_ok + n_bad, n_bad);
    return n_bad ? 1 : 0;
}
