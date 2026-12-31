#pragma once
// GEN's rep_pen= freq_pen= pres_pen= pen_last_n= pen_answer= pen_tools= pen_reply=: repetition, frequency and presence penalties.
// CPU only, header only (test_ds41_penalty: exactness by simulation).
//
// What counts: the last tokens of the answer, 64 of them, never the prompt's.  First rep_pen as in llama.cpp, then freq_pen
// and pres_pen as in OpenAI's API, for each token there:
//     logit = logit > 0 ? logit / rep_pen : logit * rep_pen;      logit -= count * freq_pen + pres_pen
// pen_last_n=N: the last N tokens, and the thinking too, counted apart (</think> starts anew).  Not so without it: over a long
// thinking a count grows without end (0.1 for a comma seen 300 times is -30), and clients send such values by default.
// Left out where the text has a fixed form, whose brackets, quotes and tags have to repeat: from a tool call's DSML marker
// to the reply's end (a call is the last thing in a reply; </think> ends it too), and with pen_answer=0 (a JSON format) in
// the whole answer.  The penalties come before the grammar's mask, on the raw row.
// pen_tools=1, the request has tools: in the answer no token gets likelier (a negative freq_pen or pres_pen and a rep_pen
// below 1 do nothing), and the tokens a call can open with are left alone: every token that ends in a line break or in '<'
// (opens_call; a call opens with an empty line, '<' and the marker).  So the way into a call never gets less likely.
//
// Speculative drafting stays exact because the target at every position is the penalised one: row i of a verify pass (its
// logits are conditioned on the head token and drafts 0..i-1) gets the penalties with exactly those tokens counted, just
// before it is sampled from.  The same places as the grammar's (ds41_grammar.hpp): row(), then resolve() with what the pass
// gave.  Nothing is kept over a pause: the counts are a function of the reply's tokens and begin() makes them from those.
//
// STRATA_DSPARK_PEN=1 (off by default): the drafter's rows get the same penalties before a draft is drawn from them, so fewer
// drafts are refused.  plan() gives the counts at the block's first draft and what each further draft changes; the drafter's
// graph applies them (ds41_draft_pen.hpp), DraftRows is the same on the CPU.  The acceptance reads q from the penalised rows
// the drafts were drawn from, so the replies' distribution stays the main model's, whatever q is.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace ds41_penalty {

constexpr int kWindow = 65536;   // the longest window
constexpr int kDefault = 64;     // the answer's without pen_last_n

// a token (its bytes) that a call's opening can begin with or go through; the text before it may be in the same token
inline bool opens_call(const std::string & b) { return !b.empty() && (b.back() == '\n' || b.back() == '<'); }

// one logit of a token that is n times in the window: the only place the formula stands for the main model's rows
struct Rates { float rep = 1.0f, freq = 0.0f, pres = 0.0f; bool none() const { return rep == 1.0f && freq == 0.0f && pres == 0.0f; } };
inline float penalized(float l, int n, const Rates & r) {
    if (r.rep != 1.0f) l = l > 0.0f ? l / r.rep : l * r.rep;
    return l - ((float) n * r.freq + r.pres);
}

struct Settings {
    float rep = 1.0f, freq = 0.0f, pres = 0.0f;
    int last_n = 0;              // 0: not given (the answer only, its last kDefault tokens)
    bool answer = true;          // false: only in the thinking
    bool tools = false;          // the reply may hold tool calls
    int reply = 0;               // the prompt's last tokens that are the reply so far (an answer that goes on); not a setting
    bool on() const { return rep != 1.0f || freq != 0.0f || pres != 0.0f; }
    bool same(const Settings & o) const {
        return (!on() && !o.on()) || (rep == o.rep && freq == o.freq && pres == o.pres && last_n == o.last_n && answer == o.answer &&
                                    tools == o.tools);
    }
    // one GEN key; false: not one of these
    bool key(const std::string & k, const std::string & v) {
        const float f = (float) std::atof(v.c_str());
        const bool fin = std::isfinite(f);
        if (k == "rep_pen") rep = fin && f > 0.0f ? std::min(10.0f, std::max(0.1f, f)) : 1.0f;
        else if (k == "freq_pen") freq = fin ? std::min(2.0f, std::max(-2.0f, f)) : 0.0f;
        else if (k == "pres_pen") pres = fin ? std::min(2.0f, std::max(-2.0f, f)) : 0.0f;
        else if (k == "pen_last_n") last_n = std::min(kWindow, std::max(0, std::atoi(v.c_str())));
        else if (k == "pen_answer") answer = std::atoi(v.c_str()) != 0;
        else if (k == "pen_tools") tools = std::atoi(v.c_str()) != 0;
        else if (k == "pen_reply") reply = std::max(0, std::atoi(v.c_str()));
        else return false;
        return true;
    }
};

// how often each token is among the last w; add() can be taken back
class Window {
  public:
    void reset(int w, int nv) { w_ = (size_t) w; seq_.clear(); act_.clear(); n_.assign((size_t) nv, 0); at_.assign((size_t) nv, 0); }
    void add(int t) {
        seq_.push_back(t);
        up(t);
        if (seq_.size() > w_) down(seq_[seq_.size() - 1 - w_]);
    }
    void undo() {
        const int t = seq_.back();
        if (seq_.size() > w_) up(seq_[seq_.size() - 1 - w_]);
        seq_.pop_back();
        down(t);
    }
    const std::vector<int> & tokens() const { return act_; }   // each token once, in no order
    int count(int t) const { return n_[(size_t) t]; }
    // the token the j-th add() from here pushes out (j from 1, at most the window's length), -1: none
    int leaves(int j) const { const size_t n = seq_.size() + (size_t) j; return n > w_ ? seq_[n - 1 - w_] : -1; }

  private:
    void up(int t) { if (n_[(size_t) t]++ == 0) { at_[(size_t) t] = (int) act_.size(); act_.push_back(t); } }
    void down(int t) {
        if (--n_[(size_t) t] != 0) return;
        const int last = act_.back(), i = at_[(size_t) t];
        act_[(size_t) i] = last;
        at_[(size_t) last] = i;
        act_.pop_back();
    }
    size_t w_ = 1;
    std::vector<int> seq_, act_, n_, at_;
};

// the penalties of one drafted block (up to kDraft tokens): what its first row needs, and how a drafted token changes the next.
constexpr int kDraft = 5;
struct DraftPlan {
    const float * cnt = nullptr;     // [nv] how often each token counts at the first row; 0 for one that is left alone
    const float * add = nullptr;     // [nv] a drafted token: 1 counts, 0 is left alone, -1 ends the penalties for this block
    unsigned add_id = 0;             // another number whenever add's content is another
    int leave[kDraft - 1] = {};      // after draft j this token leaves the window ...
    float leaves[kDraft - 1] = {};   // ... 1, or 0: none does
    Rates r;
};

// the drafter's rows on the CPU, for the tests: row() for the row of draft 0, took(that draft), row() for draft 1 ...
class DraftRows {
  public:
    DraftRows(const DraftPlan & p, int nv) : p_(p), c_(p.cnt, p.cnt + nv) {}
    void row(float * l) const {
        for (size_t t = 0; on_ && t < c_.size(); ++t) if (c_[t] > 0.0f) l[t] = penalized(l[t], (int) c_[t], p_.r);
    }
    void took(int t) {
        if (p_.add[t] < 0.0f) on_ = false;
        c_[(size_t) t] += std::max(0.0f, p_.add[t]);
        float & o = c_[(size_t) p_.leave[j_]];
        o = std::max(0.0f, o - p_.leaves[j_]);
        ++j_;
    }

  private:
    DraftPlan p_;
    std::vector<float> c_;
    bool on_ = true;
    int j_ = 0;
};

class Penalty {
  public:
    bool on = false;   // this request has a penalty; false: nothing below is called

    // ids: the tokens in front of the next one drawn, the last `reply` of them written by this reply.  keep: with s.tools, 1 for
    // each token opens_call names; empty: not known, then the answer gets no penalties
    void begin(const Settings & s, const std::vector<int> & ids, size_t reply, int nv, int think_beg, int think_end, int marker,
               const std::vector<uint8_t> & keep = {}) {
        on = s.on();
        if (!on) return;
        s_ = s;
        keep_ = s.tools ? keep : std::vector<uint8_t>();
        if (s.tools && keep_.size() < (size_t) nv) s_.answer = false;
        nv_ = nv; think_end_ = think_end; marker_ = marker;
        const size_t p = ids.size() - std::min(reply, ids.size());
        long b = -1, e = -1, m = -1;
        for (size_t i = 0; i < p; ++i) {
            if (ids[i] == think_beg) b = (long) i;
            else if (ids[i] == think_end) e = (long) i;
            else if (ids[i] == marker) m = (long) i;
        }
        add_for_ = -1;
        st_ = State();
        st_.thinking = b > e;
        st_.call = m > std::max(b, e);   // a forced call: the prompt ends with its opening
        fresh(now_);
        log_.clear();
        pend_ = 0;
        for (size_t i = p; i < ids.size(); ++i) push(ids[i]);
    }

    // the row the next token is drawn from
    void now(float * row) const {
        if (!counts()) return;
        const Rates r = rates();
        for (int t : now_.tokens())
            if (!alone(t)) row[t] = penalized(row[t], now_.count(t), r);
    }
    // the drafts that follow the head token: t >= 0 is that token, not counted yet (it is not kept); -1: take() or resolve()
    // had it.  false: these drafts are drawn as without penalties - none are in force here, or the window is shorter than a
    // block.  A drafted </think> or call marker ends the penalties for the rest of the block (behind </think> the answer's
    // own few tokens would count: such drafts are only a little less often right).  out points into this object, until the
    // next plan() or begin()
    bool plan(int t, DraftPlan & out) {
        if (t >= 0) push(t);
        const bool ok = plan_here(out);
        if (t >= 0) pop();
        return ok;
    }
    // the token at the head of the next pass
    void take(int tok) { push(tok); }
    // the head token was replaced (the sink correction): the same place, another token
    void retake(int tok) { pop(); push(tok); }
    // row i of a verify pass, after the head token and drafts 0..i-1; i goes up from one call to the next
    void row(int i, const int * dr, float * r) {
        while (pend_ < i) push(dr[pend_++]);
        now(r);
    }
    // the pass accepted acc drafts (row(acc) was the last one) and drew tn
    void resolve(int acc, int tn) {
        for (; pend_ > acc; --pend_) pop();
        pend_ = 0;
        push(tn);
    }

  private:
    struct State { bool thinking = false, call = false; };
    struct Step { State before; uint8_t counted, turned; };
    int window() const { return s_.last_n > 0 ? s_.last_n : kDefault; }
    void fresh(Window & w) const { w.reset(window(), nv_); }
    bool open() const { return s_.tools && !st_.thinking; }   // a call may open here
    bool alone(int t) const { return open() && keep_[(size_t) t]; }
    Rates rates() const {
        Rates r { s_.rep, s_.freq, s_.pres };
        if (open()) { r.rep = std::max(1.0f, r.rep); r.freq = std::max(0.0f, r.freq); r.pres = std::max(0.0f, r.pres); }
        return r;
    }
    bool plan_here(DraftPlan & out) {
        out = DraftPlan();
        out.r = rates();
        if (!counts() || out.r.none() || window() < kDraft) return false;
        if (cnt_.size() != (size_t) nv_) { cnt_.assign((size_t) nv_, 0.0f); set_.clear(); }
        for (int t : set_) cnt_[(size_t) t] = 0.0f;
        set_.clear();
        for (int t : now_.tokens())
            if (!alone(t)) { cnt_[(size_t) t] = (float) now_.count(t); set_.push_back(t); }
        if (add_for_ != (int) st_.thinking) {   // (the same for the whole thinking, and for the whole answer)
            add_for_ = (int) st_.thinking;
            static unsigned last_id = 0;
            add_id_ = ++last_id;
            add_.assign((size_t) nv_, 1.0f);
            for (int t = 0; t < nv_; ++t) if (alone(t)) add_[(size_t) t] = 0.0f;
            for (int t : { marker_, st_.thinking ? think_end_ : -1 }) if (t >= 0 && t < nv_) add_[(size_t) t] = -1.0f;
        }
        out.cnt = cnt_.data();
        out.add = add_.data();
        out.add_id = add_id_;
        for (int j = 1; j < kDraft; ++j) {
            const int t = now_.leaves(j);
            out.leave[j - 1] = std::max(0, t);
            out.leaves[j - 1] = t >= 0 ? 1.0f : 0.0f;
        }
        return true;
    }
    bool counts() const { return !st_.call && (st_.thinking ? s_.last_n > 0 : s_.answer); }   // here
    void push(int t) {
        Step x { st_, 0, 0 };
        if (st_.thinking && t == think_end_) {
            x.turned = 1;                    // (once in a reply: there is no way back into the thinking)
            std::swap(now_, before_);        // kept for pop()
            fresh(now_);
            st_ = State();
        } else {
            if (t == marker_) st_.call = true;
            if (t >= 0 && t < nv_ && counts()) { x.counted = 1; now_.add(t); }
        }
        log_.push_back(x);
    }
    void pop() {
        const Step x = log_.back();
        log_.pop_back();
        if (x.turned) std::swap(now_, before_);
        if (x.counted) now_.undo();
        st_ = x.before;
    }
    Settings s_;
    int nv_ = 0, think_end_ = -1, marker_ = -1, pend_ = 0;   // pend_: this pass's drafts counted so far
    State st_;
    Window now_, before_;
    std::vector<uint8_t> keep_;
    std::vector<Step> log_;
    std::vector<float> cnt_, add_;   // plan()'s rows; set_: the tokens cnt_ holds; add_for_: thinking (1) or the answer (0), -1: neither
    std::vector<int> set_;
    int add_for_ = -1;
    unsigned add_id_ = 0;
};

}  // namespace ds41_penalty
