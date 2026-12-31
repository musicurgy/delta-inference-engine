#pragma once
// hold=<id>: an answer paused by "STOP hold" goes on later exactly where it was, after other requests ran (serve loop,
// ds41_generate.cpp).  The rules that need no model, header only (test_ds41_hold):
//   which request may take a held answer up again, which of its tokens are sent again, what leaves the cache first.
// The server sends the token ids it KNOWS (the prompt + every token it has taken from the pipe).  The engine may have
// written more before it saw the STOP: those are kept with the held answer and sent again, so none is lost or doubled.
#include <algorithm>
#include <cstddef>
#include <vector>

#include "ds41_focus.hpp"
#include "ds41_penalty.hpp"

namespace ds41_hold {

constexpr const char * kStop = "STOP hold";

// what shapes the draws: a resume with other values is a new request (the seed is not in here: the draws go on)
struct Settings {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 0;
    float bias = 0.0f, bias_file = 0.0f;
    bool named_bias = false, named_file = false;
    int protect = 0, pool = 0, bias_top = 0;
    ds41_penalty::Settings pen = {};
    ds41_focus::Strength focus;   // STRATA_FOCUS, STRATA_FOCUS2: the strengths the state was computed with
    bool operator==(const Settings & o) const {
        return temp == o.temp && top_p == o.top_p && min_p == o.min_p && top_k == o.top_k && bias == o.bias &&
               bias_file == o.bias_file && named_bias == o.named_bias && named_file == o.named_file && protect == o.protect &&
               pool == o.pool && bias_top == o.bias_top && pen.same(o.pen) && focus == o.focus;
    }
};

// full: the held answer's prompt + every token sent so far; prompt: the length of the request that was paused.  ids: the
// resuming request.  nullptr: it goes on, and `rest` holds the sent tokens that ids lacks; else why not.
inline const char * match(const std::vector<int> & full, size_t prompt, const std::vector<int> & ids, int max_new,
                          bool finished, std::vector<int> & rest) {
    rest.clear();
    if (ids.size() < prompt) return "the request is shorter than the paused one";
    if (ids.size() > full.size() || !std::equal(ids.begin(), ids.end(), full.begin())) return "other tokens";
    const size_t n = full.size() - ids.size();
    if (max_new > 0 && (finished ? n > (size_t) max_new : n >= (size_t) max_new)) return "its token limit is already reached";
    rest.assign(full.begin() + (std::ptrdiff_t) ids.size(), full.end());
    return nullptr;
}

// Every sent token is in the state (fed), except the newest one of a drafter's loop (t, when t_out): it is sent before
// the pass that feeds it.  A t that waits for its check (not sent) is in neither.
inline bool consistent(const std::vector<int> & full, const std::vector<int> & fed, bool t_out, int t) {
    if (full.size() != fed.size() + (t_out ? 1 : 0) || !std::equal(fed.begin(), fed.end(), full.begin())) return false;
    return !t_out || full.back() == t;
}

// The conversation cache over its limit: first an entry a held answer covers (it brings that prompt's end back itself),
// then the least recently used, whichever kind.  -1: nothing to drop.
struct Entry { long used = 0; bool covered = false; };
inline int victim(const std::vector<Entry> & v) {
    int best = -1;
    for (int i = 0; i < (int) v.size(); ++i) {
        if (best < 0) { best = i; continue; }
        const Entry & a = v[(size_t) i], & b = v[(size_t) best];
        if (a.covered != b.covered ? a.covered : a.used < b.used) best = i;
    }
    return best;
}

// Answers that had ended before the "STOP hold" came: only their tokens are kept, outside the cache's slots and GiB.  The
// newest kEnded of them, each for kEndedLife requests.  used = the number of the request it was kept at, oldest first.
constexpr size_t kEnded = 4;
constexpr long kEndedLife = 64;
template <class T> void trim_ended(std::vector<T> & v, long now) {
    v.erase(std::remove_if(v.begin(), v.end(), [&](const T & e) { return now - e.used > kEndedLife; }), v.end());
    if (v.size() > kEnded) v.erase(v.begin(), v.end() - (std::ptrdiff_t) kEnded);
}

// A held answer is given up (its resume did not match, or DROP): does its prompt's end have to go back among the saved
// conversations?  Not when it is short (they are not kept), already there, or the live conversation's own snapshot - each
// only when it was computed at the same strength (STRATA_FOCUS).
template <class Convs> bool prompt_missing(const std::vector<int> & prompt, int min_len, const Convs & convs,
                                           const std::vector<int> & live, int live_snap,
                                           const ds41_focus::Strength & focus, const ds41_focus::Strength & live_focus) {
    if (prompt.empty() || (int) prompt.size() < min_len) return false;
    if (live_focus == focus && live_snap == (int) prompt.size() && live.size() >= prompt.size() && std::equal(prompt.begin(), prompt.end(), live.begin())) return false;
    return std::none_of(convs.begin(), convs.end(), [&](const auto & c) { return c.focus == focus && c.toks == prompt; });
}

}  // namespace ds41_hold
