// test_ds41_together - STRATA_READ_TOGETHER: the columns of a batch of several prompts (ds41_together.hpp).  CPU only, header only.
//   test_ds41_together
#include "ds41_enc_cut.hpp"
#include "ds41_together.hpp"

#include <cstdio>
#include <random>
#include <set>

using namespace strata::v41;

static int n_ok = 0, n_bad = 0;
static void check(const char * name, bool ok, long long a = 0, long long b = 0) {
    if (ok) { ++n_ok; return; }
    if (++n_bad < 20) std::printf("FAIL %s (%lld, %lld)\n", name, a, b);
}

int main() {
    check("off", together::parse(nullptr) == 0 && together::parse("") == 0 && together::parse("0") == 0 && together::parse("1") == 0 && together::parse("x") == 0);
    check("on", together::parse("2") == 2 && together::parse("4") == 4 && together::parse("9") == together::kMax);

    std::mt19937 rng(7);
    for (int round = 0; round < 4000; ++round) {
        const int M = 2 + (int) (rng() % 3);
        std::vector<together::Part> ps;
        int B = 0, cut = 0;
        for (int i = 0; i < M; ++i) {
            const int n = 1 + (int) (rng() % (round % 2 ? 300 : 2600));
            const int64_t from = 2 * (int64_t) (512 + rng() % 9000);
            const int c = enc_cut::cut(n - 128, n, 512, 64);   // as the engine: the replay is 128 tokens or more
            ps.push_back({ from, n, c });
            B += n;
            cut += c;
        }
        const auto segs = together::layout(ps);
        int col = 0;
        std::vector<int64_t> next(M);
        for (int i = 0; i < M; ++i) next[(size_t) i] = ps[(size_t) i].from;
        for (const auto & s : segs) {
            check("segments follow each other", s.col == col, s.col, col);
            check("a prompt's positions go on", s.pos == next[(size_t) s.who], s.pos, next[(size_t) s.who]);
            check("a segment lies on one side of the cut", s.col + s.n <= cut || s.col >= cut, s.col, cut);
            col += s.n;
            next[(size_t) s.who] += s.n;
        }
        check("every column once", col == B, col, B);
        for (int i = 0; i < M; ++i) {
            check("every token of the prompt", next[(size_t) i] == ps[(size_t) i].from + ps[(size_t) i].n);
            const int e = together::end_col(segs, i);
            const auto * s = together::at(segs, e - 1);
            check("its last token", s && s->who == i && s->pos + (e - 1 - s->col) == ps[(size_t) i].from + ps[(size_t) i].n - 1);
            const int seed = std::min(128, ps[(size_t) i].n);
            check("the drafter's rows are one piece", s && e - seed >= s->col && e - seed >= cut);
        }
        check("past the end", together::at(segs, B) == nullptr);
    }
    check("bad cut", together::layout({ { 100, 5, 5 }, { 100, 5, 0 } }).empty() && together::layout({ { 100, 0, 0 } }).empty());

    const std::vector<int> a{ 1, 2, 3, 4, 5, 6, 7, 8 }, b{ 1, 2, 3, 4, 5, 9, 9 }, c{ 1, 2, 3 };
    check("most added: a short question", together::most_added(60) == 2048);
    check("most added: three others as long, and a little longer", together::most_added(1000) == 4000);
    check("common: the smallest start", together::common({ &a, &b }, { 4, 4 }) == 4);
    check("common: where they differ, even", together::common({ &a, &b }, { 6, 6 }) == 4);
    check("common: a short one", together::common({ &a, &c }, { 6, 2 }) == 2);
    check("common: nothing", together::common({ &a, &b, &c }, { 0, 4, 2 }) == 0);

    using V = std::vector<std::vector<int>>;
    check("with", together::parse_with("1,2,3;4,5", 3) == V{ { 1, 2, 3 }, { 4, 5 } });
    check("with: at most", together::parse_with("1;2;3", 2) == V{ { 1 }, { 2 } });
    check("with: broken", together::parse_with("1,2;3,x;4", 3) == V{ { 1, 2 } } && together::parse_with(";1", 3).empty() &&
                          together::parse_with("1,", 3).empty() && together::parse_with("-1", 3).empty() && together::parse_with("", 3).empty());

    for (int round = 0; round < 200; ++round) {   // the counters against sets
        const std::vector<together::Part> ps{ { 1024, 40, 0 }, { 1024, 200, 64 }, { 1024, 25, 0 } };
        const auto segs = together::layout(ps);
        const int B = 265, k = 6, NE = 96, col0 = round % 2 ? 64 : 0;
        std::vector<int32_t> ids((size_t) (B * k));
        for (auto & x : ids) x = (int32_t) (rng() % NE);
        together::Asked q;
        q.add(segs, col0, B - col0, k, ids.data() + col0 * k, NE, [](int e) { return e % 3 == 0; });
        std::set<int> all, each[3];
        for (int col = col0; col < B; ++col)
            for (int j = 0; j < k; ++j) {
                all.insert(ids[(size_t) (col * k + j)]);
                each[together::at(segs, col)->who].insert(ids[(size_t) (col * k + j)]);
            }
        long long alone = 0, alone_copy = 0, copy = 0;
        for (const auto & s : each) { alone += (long long) s.size(); for (int e : s) alone_copy += e % 3 != 0; }
        for (int e : all) copy += e % 3 != 0;
        check("asked", q.joined == (long long) all.size() && q.alone == alone, q.joined, q.alone);
        check("copied", q.joined_copy == copy && q.alone_copy == alone_copy, q.joined_copy, q.alone_copy);
    }
    std::printf("test_ds41_together: %d checks, %d failed\n", n_ok + n_bad, n_bad);
    return n_bad ? 1 : 0;
}
