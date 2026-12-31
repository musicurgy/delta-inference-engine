// test_ds41_prompt_place - the blocks and the timing rules of ds41_prompt_place.hpp.  CPU only, header only.
//   test_ds41_prompt_place
#include "ds41_prompt_place.hpp"

#include <cstdio>
#include <vector>

using namespace strata::v41::prompt_place;

static int n_ok = 0, n_bad = 0;
static void check(const char * name, bool ok) {
    if (ok) { ++n_ok; return; }
    ++n_bad;
    std::printf("FAIL %s\n", name);
}

int main() {
    const size_t G = (size_t) 1 << 30;
    check("settle: unset, empty and 0 are off", !settle_on(nullptr) && !settle_on("") && !settle_on("0") && settle_on("1"));
    check("check: unset, empty, 0 and junk are off", !check_mode(nullptr) && !check_mode("") && !check_mode("0") && !check_mode("x"));
    check("check: 1, 2, capped", check_mode("1") == 1 && check_mode("2") == 2 && check_mode("9") == 2 && check_mode("-1") == 0);

    check("blocks: in order, the rest last", settle_blocks(15 * G, { G, 5 * G, 0, 2 * G }) == std::vector<size_t>({ G, 5 * G, 2 * G, 7 * G }));
    check("blocks: never above what is free", settle_blocks(4 * G, { G, 5 * G, 2 * G }) == std::vector<size_t>({ G, 3 * G }));
    check("blocks: exact fit has no rest", settle_blocks(3 * G, { G, 2 * G }) == std::vector<size_t>({ G, 2 * G }));
    check("blocks: nothing free", settle_blocks(0, { G }).empty());

    // 64 MiB: 0.17 ms at 400 GB/s, 2.7 ms at 25, 0.7 ms with a late start
    check("slow: card, late start, bus", !slow(kPiece, 0.17) && !slow(kPiece, 0.7) && slow(kPiece, 2.7) && !slow(kPiece, 0));
    {
        Timing t;
        int calls = 0;
        time_pieces(3 * kPiece + kPiece / 2 + 1, [&](size_t off, size_t) { ++calls; return off == kPiece ? 3.0 : 0.2; }, t);
        check("pieces: one slow piece, timed twice", calls == 5 && t.slow_bytes == kPiece && t.bytes == 3 * kPiece + kPiece / 2 + 1);
    }
    {
        Timing t;
        int calls = 0;
        time_pieces(2 * kPiece, [&](size_t, size_t) { return ++calls == 1 ? 9.0 : 0.2; }, t);
        check("pieces: a single delay is not slow memory", calls == 3 && t.slow_bytes == 0 && t.ms < 0.5);
    }
    {
        Timing t;
        size_t end = 0;
        time_pieces(kPiece + 5, [&](size_t off, size_t n) { end = off + n; return 0.2; }, t);
        check("pieces: a small tail is left out, nothing past the end", end == kPiece && t.bytes == kPiece);
        time_pieces(0, [&](size_t, size_t) { end = 0; return 9.0; }, t);
        check("pieces: an empty tensor runs nothing", end == kPiece);
    }
    Timing bad;
    bad.bytes = 4 * G;
    bad.slow_bytes = kPiece;
    check("again: mode 2 with slow bytes and room", again(2, bad, 4 * G, 5 * G));
    check("again: not in mode 1, not when fast, not without room", !again(1, bad, 4 * G, 9 * G) && !again(2, Timing{}, 4 * G, 9 * G) && !again(2, bad, 4 * G, 5 * G - 1));

    std::printf("test_ds41_prompt_place: %d ok, %d failed\n", n_ok, n_bad);
    return n_bad ? 1 : 0;
}
