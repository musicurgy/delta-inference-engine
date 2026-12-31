// test_ds41_hold - an answer paused by "STOP hold" and taken up again (ds41_hold.hpp).  CPU only, header only.
//   test_ds41_hold
// A toy model (the next token's distribution is a hash of the tokens before it) decoded by a loop with the shape of the
// serve loop: t is sent (or held back for its check), then a pass feeds it with drafts, accepts some and draws the next t.
// It is paused at random passes; the server has read only some of the sent tokens; another request uses the random
// generator in between.  Checked: the server's text is the one an unpaused run gives, for every pause.
#include "ds41_hold.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static int n_bad = 0;
#define CHECK(x) do { if (!(x)) { if (++n_bad < 20) std::printf("FAILED line %d: %s\n", __LINE__, #x); } } while (0)

namespace {

constexpr int kStopTok = 0;

struct Live {   // what the engine holds while it writes
    std::vector<int> hist;   // fed
    std::mt19937_64 rng;
    int t = -1, draft[3] = { 0, 0, 0 };
};

int next_token(const std::vector<int> & h, std::mt19937_64 & rng) {
    uint64_t x = 1469598103934665603ull;
    for (size_t i = h.size() > 6 ? h.size() - 6 : 0; i < h.size(); ++i) { x ^= (uint64_t) h[i] + 7; x *= 1099511628211ull; }
    const uint64_t r = rng();
    return (r % 97) == 0 ? kStopTok : 1 + (int) ((x + r % 5) % 50);
}
void redraft(Live & s) { for (int & d : s.draft) d = 1 + (int) (s.rng() % 50); }

struct Held {
    std::vector<int> full;
    size_t prompt = 0;
    Live s;
    bool t_out = false;
    const char * finish = nullptr;
};

// one request: from its prompt, or from a held state.  pause < 0: never.  True: paused (into out_h), else finished.
bool run(Live & s, bool resumed, bool t_out, const std::vector<int> & ids, const std::vector<int> & replay, int max_new, int pause,
         bool checks, std::vector<int> & sent, Held & out_h) {
    int gen = 0;
    if (!resumed) { s.hist = ids; s.t = next_token(s.hist, s.rng); redraft(s); }
    for (int x : replay) { sent.push_back(x); ++gen; }
    bool held = false;
    const char * finish = "length";
    auto emit = [&](int x) {
        sent.push_back(x);
        ++gen;
        if (x == kStopTok) { finish = "stop"; return false; }
        return gen < max_new;
    };
    for (int pass = 0;; ++pass) {
        if (t_out) t_out = false;
        else if (!checks || s.t == kStopTok || gen + 1 >= max_new) { if (!emit(s.t)) break; }
        else held = true;
        if (pass == pause) {
            out_h.full = ids;
            if (resumed) { CHECK(ids.size() + replay.size() <= s.hist.size() + 1); }
            out_h.full.insert(out_h.full.end(), sent.begin(), sent.end());
            out_h.prompt = ids.size();
            out_h.s = s;
            out_h.t_out = !held;
            out_h.finish = nullptr;
            CHECK(ds41_hold::consistent(out_h.full, s.hist, !held, s.t));
            return true;
        }
        if (held) { held = false; if (!emit(s.t)) break; }
        s.hist.push_back(s.t);
        bool more = true;
        int tn = next_token(s.hist, s.rng);
        for (int d : s.draft) {   // accepted: the draft is the token the model would write
            if (tn != d || !more) break;
            s.hist.push_back(d);
            more = emit(d);
            tn = next_token(s.hist, s.rng);
        }
        s.t = tn;
        redraft(s);
        if (!more) break;
    }
    out_h.full = ids;
    out_h.full.insert(out_h.full.end(), sent.begin(), sent.end());
    out_h.prompt = ids.size();
    out_h.finish = finish;
    return false;
}

}  // namespace

int main() {
    using namespace ds41_hold;
    std::vector<int> rest;
    const std::vector<int> full = { 5, 6, 7, 8, 9 };
    CHECK(match(full, 3, { 5, 6, 7 }, 10, false, rest) == nullptr && rest == (std::vector<int>{ 8, 9 }));
    CHECK(match(full, 3, full, 10, false, rest) == nullptr && rest.empty());
    CHECK(match(full, 3, { 5, 6 }, 10, false, rest) != nullptr);              // shorter than the paused request
    CHECK(match(full, 3, { 5, 6, 7, 1 }, 10, false, rest) != nullptr);        // another text
    CHECK(match(full, 3, { 5, 6, 7, 8, 9, 1 }, 10, false, rest) != nullptr);  // more than the engine wrote
    CHECK(match(full, 3, { 5, 6, 7 }, 2, false, rest) != nullptr);            // the limit is reached by what is sent again
    CHECK(match(full, 3, { 5, 6, 7 }, 2, true, rest) == nullptr && rest.size() == 2);   // ... which a finished answer may do
    CHECK(match(full, 3, { 5, 6, 7 }, 0, false, rest) == nullptr);            // 0 = no limit

    CHECK(consistent({ 1, 2, 3 }, { 1, 2 }, true, 3) && !consistent({ 1, 2, 3 }, { 1, 2 }, true, 4));
    CHECK(consistent({ 1, 2 }, { 1, 2 }, false, 9) && !consistent({ 1, 2 }, { 1 }, false, 2) && !consistent({ 1, 3 }, { 1, 2 }, false, 9));

    CHECK(victim({}) == -1);
    CHECK(victim({ { 3, false }, { 1, false }, { 2, false } }) == 1);
    CHECK(victim({ { 3, true }, { 1, false }, { 2, true } }) == 2);

    struct E { int id; long used; };
    std::vector<E> ended = { { 1, 10 }, { 2, 70 }, { 3, 71 }, { 4, 72 }, { 5, 73 }, { 6, 74 } };
    trim_ended(ended, 74);
    CHECK(ended.size() == kEnded && ended.front().id == 3 && ended.back().id == 6);   // the newest ones
    trim_ended(ended, 73 + kEndedLife);
    CHECK(ended.size() == 2 && ended.front().id == 5);                                 // too old: gone
    trim_ended(ended, 1000);
    CHECK(ended.empty());

    struct C { std::vector<int> toks; ds41_focus::Strength focus; };
    const std::vector<int> pr = { 1, 2, 3 };
    CHECK(prompt_missing(pr, 2, std::vector<C>{}, {}, -1, 0.0f, 0.0f));
    CHECK(prompt_missing(pr, 2, std::vector<C>{ { { 1, 2 } }, { { 1, 2, 3, 4 } } }, { 1, 2, 4, 5 }, 3, 0.0f, 0.0f));
    CHECK(!prompt_missing(pr, 2, std::vector<C>{ { { 1, 2, 3 } } }, {}, -1, 0.0f, 0.0f));          // still cached
    CHECK(!prompt_missing(pr, 2, std::vector<C>{}, { 1, 2, 3, 9 }, 3, 0.0f, 0.0f));                // the live snapshot
    CHECK(prompt_missing(pr, 2, std::vector<C>{}, { 1, 2, 3, 9 }, -1, 0.0f, 0.0f));                // live, but its snapshot is gone
    CHECK(!prompt_missing(pr, 4, std::vector<C>{}, {}, -1, 0.0f, 0.0f) && !prompt_missing({}, 0, std::vector<C>{}, {}, -1, 0.0f, 0.0f));
    // STRATA_FOCUS: only what was computed at its strength counts
    CHECK(prompt_missing(pr, 2, std::vector<C>{ { { 1, 2, 3 }, 0.5f } }, { 1, 2, 3, 9 }, 3, 1.0f, 0.0f));
    CHECK(!prompt_missing(pr, 2, std::vector<C>{ { { 1, 2, 3 }, 0.5f }, { { 1, 2, 3 }, 1.0f } }, {}, -1, 1.0f, 0.0f));
    CHECK(!prompt_missing(pr, 2, std::vector<C>{}, { 1, 2, 3, 9 }, 3, 1.0f, 1.0f));
    CHECK(prompt_missing(pr, 2, std::vector<C>{ { { 1, 2, 3 }, 1.0f } }, {}, -1, { 1.0f, 0.5f }, 0.0f));       // ... and at its second one

    Settings a, b;
    CHECK(a == b);
    b.temp = 0.6f;
    CHECK(!(a == b));

    std::mt19937 pick(7);
    int pauses = 0, resent = 0, finished = 0;
    for (int i = 0; i < 4000; ++i) {
        const bool checks = i & 1;
        const int limit = 1 + (int) (pick() % 60);
        std::vector<int> prompt;
        for (int k = 0; k < 3 + (int) (pick() % 9); ++k) prompt.push_back(1 + (int) (pick() % 50));
        Live ref;
        ref.rng.seed(i);
        std::vector<int> want;
        Held h;
        CHECK(!run(ref, false, false, prompt, {}, limit, -1, checks, want, h));
        const char * want_finish = h.finish;

        std::vector<int> known;      // what the server has of the answer
        Live s;
        s.rng.seed(i);
        bool resumed = false, t_out = false, done = false;
        std::vector<int> replay;
        for (int turn = 0; turn < 200 && !done; ++turn) {
            std::vector<int> ids = prompt, sent;
            ids.insert(ids.end(), known.begin(), known.end());
            Held now;
            const bool paused = run(s, resumed, t_out, ids, replay, limit - (int) known.size(), (int) (pick() % 5), checks, sent, now);
            // the server stopped reading somewhere: what came after its STOP is thrown away with the drained lines
            size_t got = sent.size();
            if (paused || pick() % 2) got = sent.empty() ? 0 : pick() % (sent.size() + 1);
            known.insert(known.end(), sent.begin(), sent.begin() + (std::ptrdiff_t) got);
            // it has the whole answer: a pause now is followed by DROP, never by a resume with 0 tokens left (0 = no limit)
            if (!paused && got == sent.size()) { CHECK(now.finish == want_finish); done = true; break; }
            CHECK((int) known.size() < limit);   // every other pause leaves something to ask for
            ++pauses;
            s = Live();                 // another request ran: nothing of the live state is left
            s.rng.seed(pick());
            ids = prompt;
            ids.insert(ids.end(), known.begin(), known.end());
            const char * why = match(now.full, now.prompt, ids, limit - (int) known.size(), now.finish != nullptr, replay);
            CHECK(why == nullptr);
            if (why) break;
            resent += (int) replay.size();
            if (now.finish) {           // it had ended before the STOP came: the rest is sent, nothing runs
                known.insert(known.end(), replay.begin(), replay.end());
                CHECK(now.finish == want_finish);
                ++finished;
                done = true;
                break;
            }
            s = now.s;
            resumed = true;
            t_out = now.t_out;
        }
        CHECK(done);
        CHECK(known == want);
    }
    CHECK(pauses > 1000 && resent > 1000 && finished > 100);
    std::printf(n_bad ? "test_ds41_hold: %d FAILED\n" : "test_ds41_hold: OK\n", n_bad);
    return n_bad ? 1 : 0;
}
