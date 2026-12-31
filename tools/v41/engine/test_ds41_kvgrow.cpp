// test_ds41_kvgrow - STRATA_KV_START's plan (ds41_kvgrow.hpp): which chunks of the KV's address range are backed, and that no
// reader is let past them.  No device.
#include "ds41_kvgrow.hpp"

#include <cstdio>
#include <set>

using namespace ds41_kvgrow;

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main() {
    const int64_t K = 1024, CTX = 1024 * K, START = 128 * K;
    const uint64_t MB2 = 2u << 20;
    CHECK(step(1, START, CTX) == START && step(START, START, CTX) == START && step(START + 1, START, CTX) == 2 * START);
    CHECK(step(700 * K, START, CTX) == CTX && step(5 * CTX, START, CTX) == CTX && step(1, 100 * K, CTX) == START);
    CHECK(step(1, START, 100 * K + 256) == 100 * K + 256 && step(150 * K, START, 200 * K) == 200 * K);   // a context that is no power of two

    for (const int64_t ctx : { CTX, (int64_t) (300 * K + 256) }) {
        std::vector<Table> ts = { { 1, 288, ctx + 1, 0 }, { 1, 68, ctx + 1, 0 }, { 2, 288, ctx / 2 + 1, 0 }, { 2, 68, ctx / 2 + 1, 0 }, { 1, 1024, ctx + 1, 0 } };
        const uint64_t all = place(ts, 256);
        for (size_t i = 0; i < ts.size(); ++i) CHECK(ts[i].at % 256 == 0 && ts[i].at + ts[i].bytes() <= (i + 1 < ts.size() ? ts[i + 1].at : all));
        std::set<int64_t> before;
        for (int64_t p = START;; p = step(p + 1, START, ctx)) {
            std::set<int64_t> on;
            int64_t last = -1;
            for (const auto & c : chunks(ts, p, MB2)) {
                CHECK(c.first > last && c.second > c.first);   // sorted, joined
                last = c.second;
                for (int64_t i = c.first; i < c.second; ++i) on.insert(i);
            }
            CHECK(last <= (int64_t) ((all + MB2 - 1) / MB2));
            for (const int64_t i : before) CHECK(on.count(i) == 1);   // growing never takes a chunk back
            before = on;
            auto backed = [&](const Table & t, uint64_t off, uint64_t n) {   // every byte of a copy
                for (uint64_t c = (t.at + off) / MB2; c <= (t.at + off + n - 1) / MB2; ++c) if (!on.count((int64_t) c)) return false;
                return true;
            };
            for (const Table & t : ts) {
                CHECK(rows(t, p) >= p / t.ratio);                                       // a pass that ends at p, rounded up or not
                CHECK(backed(t, 0, (uint64_t) rows(t, p) * t.row));
                CHECK(backed(t, (uint64_t) (t.rows - 1) * t.row, t.row));               // the spare row
                for (const int64_t r : { (int64_t) 1, p / t.ratio, p / t.ratio + 1, p / t.ratio + 2, t.rows - 1 }) {   // a copy of a longer state
                    const uint64_t n = fit(t, p, 0, (uint64_t) std::min(r, t.rows) * t.row);
                    CHECK(n > 0 && n % t.row == 0 && backed(t, 0, n));
                    if (r <= p / t.ratio) CHECK(n == (uint64_t) r * t.row);              // nothing that fits is cut
                }
                CHECK(fit(t, p, (uint64_t) (t.rows - 1) * t.row, t.row) == t.row);
                CHECK(fit(t, p, t.bytes(), t.row) == 0);
                if (p < ctx) CHECK(fit(t, p, (uint64_t) rows(t, p) * t.row, t.row) == 0);
                else CHECK(rows(t, p) == t.rows);
            }
            if (p == ctx) { CHECK(on.size() == (size_t) ((all + MB2 - 1) / MB2)); break; }
            if (ctx == CTX && p == START) CHECK(on.size() < (size_t) (all / MB2) / 5);   // an eighth, and the spare rows' chunks
        }
    }
    std::printf(bad ? "%d checks FAILED\n" : "test_ds41_kvgrow: ok\n", bad);
    return bad ? 1 : 0;
}
