// test_ds41_prompt_lru - STRATA_PROMPT_SEED_VRAM=2's replay and slot choice (ds41_prompt_lru.hpp).  CPU only, header only.
//   test_ds41_prompt_lru
#include "ds41_prompt_lru.hpp"

#include <cstdio>
#include <random>

using namespace strata::v41;

static int n_ok = 0, n_bad = 0;
static void check(const char * name, bool ok) {
    if (ok) { ++n_ok; return; }
    if (++n_bad < 20) std::printf("FAIL %s\n", name);
}

int main() {
    std::mt19937 rng(11);
    {   // keep_rows: the last kRows rows, whatever the pieces
        std::vector<int32_t> all, v;
        for (int i = 0; i < 500; ++i) {
            std::vector<int32_t> piece((size_t) (1 + rng() % 40) * 6);
            for (auto & x : piece) x = (int32_t) (rng() % 384);
            all.insert(all.end(), piece.begin(), piece.end());
            prompt_lru::keep_rows(v, piece.data(), (int64_t) piece.size(), 6);
            const size_t n = std::min<size_t>(all.size(), (size_t) prompt_lru::kRows * 6);
            check("keep_rows", v == std::vector<int32_t>(all.end() - (std::ptrdiff_t) n, all.end()));
        }
        std::vector<int32_t> big(200 * 6);
        for (size_t i = 0; i < big.size(); ++i) big[i] = (int32_t) i;
        prompt_lru::keep_rows(v, big.data(), (int64_t) big.size(), 6);
        check("keep_rows: one long call", v.size() == 128 * 6 && v.front() == 72 * 6 && v.back() == 200 * 6 - 1);
        prompt_lru::keep_rows(v, big.data(), 7, 6);
        check("keep_rows: not whole rows - ignored", v.size() == 128 * 6 && v.back() == 200 * 6 - 1);
    }
    {   // by hand: 6 experts, one class, two residents, one row of one expert a call
        const int32_t cls[6] = {};
        int64_t vlast[6] = { 5, 4, -1, -1, -1, -1 }, vmiss[6] = { -1, -1, -1, -1, -1, -1 };
        prompt_lru::Layer L { 6, { 1, 1, 0, 0, 0, 0 }, cls, vlast, vmiss, 10 };
        std::vector<int32_t> ids(8, 2);              // the first pass: expert 2 misses
        check("one pass", prompt_lru::replay(L, ids, 1, 4, 100) == 1);
        check("a first miss admits nothing, but is stamped", L.in[2] == 0 && vmiss[2] == 11 && L.lcalls == 11 && vlast[2] == 101);
        prompt_lru::replay(L, ids, 1, 4, 101);       // again: admitted, expert 1 (the oldest) out
        check("the second miss takes the oldest slot", L.in[2] == 1 && L.in[1] == 0 && L.in[0] == 1);
        std::vector<int32_t> late(8, 3), pad(5 * 8, 0);
        prompt_lru::replay(L, late, 1, 4, 102);
        prompt_lru::replay(L, pad, 1, 4, 103);
        prompt_lru::replay(L, late, 1, 4, 108);
        check("a second miss outside the window admits nothing", L.in[3] == 0);
    }
    for (int it = 0; it < 3000; ++it) {   // random layers against the rules
        const int64_t NX = 48, K = 3;
        const int nc = 1 + (int) (rng() % 3);
        std::vector<int32_t> cls((size_t) NX);
        std::vector<int64_t> vlast((size_t) NX), vmiss((size_t) NX, -1);
        std::vector<char> in((size_t) NX, 0), stays((size_t) NX, 0), arena((size_t) NX, 1);
        for (int64_t e = 0; e < NX; ++e) { cls[(size_t) e] = (int32_t) (rng() % (unsigned) nc); vlast[(size_t) e] = (int64_t) (rng() % 1000) - 50; }
        auto bytes = [&](int32_t e) { return (int64_t) 100 + 10 * cls[(size_t) e]; };
        std::vector<int32_t> evicted;
        std::vector<char> must;
        std::vector<prompt_lru::Slot> slots;
        for (int64_t e = 0; e < NX; ++e) {
            if (rng() % 3 == 0) {
                in[(size_t) e] = 1;
                if (rng() % 2) stays[(size_t) e] = 1;
                else {
                    evicted.push_back((int32_t) e);
                    must.push_back(rng() % 8 == 0);
                    if (must.back()) arena[(size_t) e] = 0;
                    slots.push_back({ (int32_t) (100 + e), bytes((int32_t) e) });
                }
            } else if (rng() % 10 == 0) arena[(size_t) e] = 0;
        }
        std::vector<int32_t> ids((size_t) (1 + rng() % 128) * (size_t) K);
        for (auto & x : ids) x = (int32_t) (rng() % 20 + (rng() % 4 == 0 ? 20 : 0));
        prompt_lru::Layer L { NX, in, cls.data(), vlast.data(), vmiss.data(), 7 };
        std::vector<int64_t> per0((size_t) nc, 0), per1((size_t) nc, 0);
        for (int64_t e = 0; e < NX; ++e) per0[(size_t) cls[(size_t) e]] += in[(size_t) e];
        const int64_t np = prompt_lru::replay(L, ids, K, 4, 2000);
        for (int64_t e = 0; e < NX; ++e) per1[(size_t) cls[(size_t) e]] += L.in[(size_t) e];
        check("passes", np == ((int64_t) ids.size() / K + prompt_lru::kPass - 1) / prompt_lru::kPass && L.lcalls == 7 + np);
        check("each size class keeps its number of residents", per0 == per1);
        std::vector<std::array<int32_t, 2>> out;
        const int64_t fresh = prompt_lru::fill(L, stays, evicted, must, slots, [&](int32_t e) { return arena[(size_t) e] != 0; }, bytes, out);
        std::vector<char> got((size_t) NX, 0), sl(200, 0);
        bool ok = true, dup = false;
        int64_t nf = 0;
        for (const auto & o : out) {
            dup = dup || got[(size_t) o[1]] || sl[(size_t) o[0]] || stays[(size_t) o[1]];
            got[(size_t) o[1]] = 1;
            sl[(size_t) o[0]] = 1;
            int64_t cap = -1;
            for (const auto & s : slots) if (s.slot == o[0]) cap = s.cap;
            ok = ok && cap >= bytes(o[1]);
            const bool was = std::find(evicted.begin(), evicted.end(), o[1]) != evicted.end();
            nf += !was;
            ok = ok && (was || arena[(size_t) o[1]]);   // never a drive read for a new expert
        }
        check("no expert and no slot twice, none that stayed", !dup);
        check("every expert fits its slot; new ones come from RAM", ok);
        check("the count of new experts", nf == fresh);
        check("every freed slot is refilled", nc > 1 || out.size() == slots.size());
        bool back = true;
        for (size_t i = 0; i < evicted.size(); ++i) back = back && (!must[i] || got[(size_t) evicted[i]]);
        check("an expert without a copy in RAM comes back", back);
        if (nc == 1) {   // the last-used of the replay's set hold the slots: nothing newer was left out
            int64_t oldest = INT64_MAX;
            for (const auto & o : out) if (L.in[(size_t) o[1]] && arena[(size_t) o[1]]) oldest = std::min(oldest, vlast[(size_t) o[1]]);
            bool best = true;
            for (int64_t e = 0; e < NX; ++e)
                if (L.in[(size_t) e] && arena[(size_t) e] && !stays[(size_t) e] && !got[(size_t) e] && vlast[(size_t) e] > oldest) best = false;
            check("the replay's most recent experts first", best);
        }
    }
    std::printf("%d checks passed, %d failed\n", n_ok, n_bad);
    if (!n_bad) std::printf("all passed\n");
    return n_bad ? 1 : 0;
}
