// test_ds41_penalty - CPU test of the repetition, frequency and presence penalties (ds41_penalty.hpp).  No GPU, no model.
//   test_ds41_penalty            exit 0 = PASS
//     rows       random replies in the serve loop's order (rows, resolve, retake, pauses): every row equals, bit for bit, the
//                one computed anew from the definition and the tokens so far
//     exactness  speculative drafting with penalties, alone and under a grammar, with pauses: the replies' distribution
//                against the exact one of the penalised (then masked) chain, chi-square; counting the head token late must FAIL
//     calls      with tools: whatever was said, the way into a call never gets less likely; a forced call is left alone
//     cost       of one row, long after the reply's start
#include "ds41_grammar.hpp"
#include "ds41_hold.hpp"
#include "ds41_lgate.hpp"
#include "ds41_penalty.hpp"

#include <chrono>
#include <cstdio>
#include <map>
#include <random>
#include <set>

using ds41_grammar::Reply;
using ds41_grammar::Vocab;
using ds41_penalty::Penalty;
using ds41_penalty::Settings;

namespace {

constexpr int BEG = 0, END = 1, EOS = 2, MARK = 3;
bool opener(int t) { return t % 5 == 4; }   // the toy tokens a call can open with
std::vector<uint8_t> openers(int nv) { std::vector<uint8_t> k((size_t) nv); for (int t = 0; t < nv; ++t) k[(size_t) t] = opener(t); return k; }

// the definition, from all the tokens: slow and plain
void by_hand(const Settings & s, const std::vector<int> & prompt, const std::vector<int> & reply, std::vector<float> & row) {
    bool thinking = false, call = false;
    for (int t : prompt) { if (t == BEG) { thinking = true; call = false; } else if (t == END) thinking = call = false; else call |= t == MARK; }
    std::vector<int> part;
    for (int t : reply) {
        if (thinking && t == END) { thinking = call = false; part.clear(); }
        else { call |= t == MARK; part.push_back(t); }
    }
    if (call || (thinking ? !s.last_n : !s.answer)) return;
    const bool open = s.tools && !thinking;
    for (int x = 0; x < (int) row.size(); ++x) {
        auto count = [&](size_t w) { int n = 0; for (size_t i = part.size() > w ? part.size() - w : 0; i < part.size(); ++i) n += part[i] == x; return n; };
        const int n = count(s.last_n ? (size_t) s.last_n : 64);
        if (!n || (open && opener(x))) continue;
        float & l = row[(size_t) x];
        const float rep = open && s.rep < 1 ? 1 : s.rep;
        l = l > 0 ? l / rep : l * rep;
        l -= (float) n * (open && s.freq < 0 ? 0 : s.freq) + (open && s.pres < 0 ? 0 : s.pres);
    }
}

bool rows() {
    std::mt19937_64 rng(5);
    std::normal_distribution<float> g(0, 5);
    long n = 0;
    for (int it = 0; it < 3000; ++it) {
        const int nv = 5 + (int) (rng() % 20);
        Settings s;
        if (rng() % 3) s.rep = 0.8f + 0.1f * (float) (rng() % 8);
        if (rng() % 3) s.freq = -0.5f + 0.25f * (float) (rng() % 9);
        if (rng() % 3) s.pres = -0.5f + 0.25f * (float) (rng() % 9);
        if (rng() % 2) s.last_n = 1 + (int) (rng() % 12);
        s.answer = rng() % 4 != 0;
        s.tools = rng() % 2 != 0;
        if (!s.on()) continue;
        auto any = [&] { const int t = (int) (rng() % (uint64_t) nv); return t <= MARK && rng() % 4 ? nv - 1 : t; };
        std::vector<int> prompt { any(), any(), (int) (rng() % 2) }, reply;
        if (rng() % 2) prompt.push_back(any());
        const bool open = [&] { long b = -1, e = -1; for (size_t i = 0; i < prompt.size(); ++i) { if (prompt[i] == BEG) b = (long) i; if (prompt[i] == END) e = (long) i; } return b > e; }();
        if (open != (std::find(prompt.rbegin(), prompt.rend(), BEG) < std::find(prompt.rbegin(), prompt.rend(), END))) return false;
        Penalty p;
        p.begin(s, prompt, 0, nv, BEG, END, MARK, openers(nv));
        auto same = [&](const std::vector<int> & extra, int i, const int * dr) {
            std::vector<float> a((size_t) nv);
            for (float & x : a) x = rng() % 9 ? g(rng) : -INFINITY;
            std::vector<float> b = a;
            std::vector<int> r = reply;
            r.insert(r.end(), extra.begin(), extra.end());
            by_hand(s, prompt, r, b);
            if (i < 0) p.now(a.data()); else p.row(i, dr, a.data());
            ++n;
            return a == b;
        };
        if (!same({}, -1, nullptr)) return false;
        int t = any();
        p.take(t);
        for (int pass = 0; pass < 40; ++pass) {
            if (rng() % 5 == 0) { t = any(); p.retake(t); }                        // the sink correction
            if (rng() % 7 == 0) {                                                  // a pause: begun from the tokens, then t
                std::vector<int> ids = prompt;
                ids.insert(ids.end(), reply.begin(), reply.end());
                p.begin(s, ids, reply.size(), nv, BEG, END, MARK, openers(nv));
                p.take(t);
            }
            int dr[5];
            const int k = (int) (rng() % 6), acc = (int) (rng() % (uint64_t) (k + 1));
            for (int & d : dr) d = any();
            reply.push_back(t);
            std::vector<int> before;
            for (int i = 0; i <= acc; ++i) {
                if (!same(before, i, dr)) return false;
                if (i < acc) before.push_back(dr[i]);
            }
            reply.insert(reply.end(), before.begin(), before.end());
            t = any();
            p.resolve(acc, t);
        }
    }
    std::printf("  %ld rows\n", n);
    return true;
}

// real spellings: an HTML answer with every penalty at its strongest, then the opening of a call
bool calls() {
    const std::vector<std::string> text { "<think>", "</think>", "<eos>", "|M|", "\n", "\n\n", "<", ">", ">\n\n", " <", "</", "div", "p", ".\n\n", " a", ";" };
    const int nv = (int) text.size();
    std::vector<uint8_t> keep;
    for (int i = 0; i < nv; ++i) keep.push_back(i > MARK && ds41_penalty::opens_call(text[(size_t) i]));
    std::mt19937_64 rng(11);
    std::normal_distribution<float> g(0, 5);
    auto prob = [&](const std::vector<float> & r, int t) { double z = 0; for (float x : r) z += std::exp((double) x - r[(size_t) t]); return 1 / z; };
    bool fell = false;   // without pen_tools it does get less likely
    for (int it = 0; it < 20000; ++it) {
        Settings s;
        s.rep = std::vector<float> { 0.1f, 0.9f, 1.0f, 1.1f, 10.0f }[rng() % 5];
        s.freq = -2.0f + (float) (rng() % 5);
        s.pres = -2.0f + (float) (rng() % 5);
        if (rng() % 2) s.last_n = 1 + (int) (rng() % 300);
        if (!s.on()) continue;
        std::vector<int> ids { END };
        for (int n = (int) (rng() % 200); n > 0; --n) ids.push_back(4 + (int) (rng() % (uint64_t) (nv - 4)));
        std::vector<float> raw((size_t) nv);
        for (float & x : raw) x = g(rng);
        for (int with = 0; with < 2; ++with) {
            s.tools = with != 0;
            Penalty p;
            p.begin(s, ids, ids.size() - 1, nv, BEG, END, MARK, keep);
            std::vector<float> r = raw;
            p.now(r.data());
            for (int t = MARK; t < nv; ++t)
                if ((t == MARK || keep[(size_t) t]) && prob(r, t) < prob(raw, t) * (1 - 1e-5)) { if (with) return false; fell = true; }
        }
    }
    if (!fell || !keep[4] || !keep[5] || !keep[6] || !keep[8] || !keep[13] || keep[7] || keep[10]) return false;
    // forced: the prompt ends with the opening, or did so in an earlier turn only; no list of the openers: no penalties
    Settings s;
    s.rep = 1.5f; s.tools = true;
    struct Case { std::vector<int> prompt; bool with, touched; };
    for (const Case & c : { Case { { END, 5, 6, MARK, 11 }, true, false }, Case { { MARK, BEG, END }, true, true }, Case { { MARK, BEG, END }, false, false } }) {
        Penalty p;
        p.begin(s, c.prompt, 0, nv, BEG, END, MARK, c.with ? keep : std::vector<uint8_t>());
        p.take(15);
        std::vector<float> r((size_t) nv, 3.0f);
        p.now(r.data());
        if ((r[15] != 3.0f) != c.touched) return false;
    }
    // without a window a long thinking is left alone, with one it is not
    s = Settings();
    s.freq = 0.1f;
    for (int n : { 0, 4000 }) {
        s.last_n = n;
        std::vector<int> ids(301, 15);
        ids[0] = BEG;
        Penalty p;
        p.begin(s, ids, 300, nv, BEG, END, MARK);
        std::vector<float> r((size_t) nv, 0.0f);
        p.now(r.data());
        if (std::abs(r[15] - (n ? -30.0f : 0.0f)) > 1e-3f) return false;
    }
    return true;
}

using Dist = std::vector<std::pair<int, double>>;
void sample_dist(const std::vector<float> & row, float top_p, Dist & out) {
    out.clear();
    const int nv = (int) row.size();
    std::vector<int> idx((size_t) nv);
    for (int i = 0; i < nv; ++i) idx[(size_t) i] = i;
    std::sort(idx.begin(), idx.end(), [&](int x, int y) { return row[(size_t) x] != row[(size_t) y] ? row[(size_t) x] > row[(size_t) y] : x < y; });
    int n = nv;
    while (n > 1 && row[(size_t) idx[(size_t) n - 1]] == -INFINITY) --n;
    std::vector<double> p((size_t) n);
    double z = 0, c = 0;
    for (int i = 0; i < n; ++i) z += p[(size_t) i] = std::exp((double) row[(size_t) idx[(size_t) i]] - row[(size_t) idx[0]]);
    if (top_p < 1.0f) for (int i = 0; i < n; ++i) { c += p[(size_t) i] / z; if (c >= top_p) { n = i + 1; break; } }
    z = 0;
    for (int i = 0; i < n; ++i) z += p[(size_t) i];
    for (int i = 0; i < n; ++i) out.push_back({ idx[(size_t) i], p[(size_t) i] / z });
}
int draw(const Dist & d, std::mt19937_64 & rng) {
    double r = std::uniform_real_distribution<double>(0, 1)(rng);
    for (const auto & c : d) if ((r -= c.second) <= 0) return c.first;
    return d.back().first;
}
bool spec_accept(const Dist & dist, int d, std::mt19937_64 & rng, int & out) {   // ds41_generate's
    double pd = 0;
    for (const auto & c : dist) if (c.first == d) pd = c.second;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (pd > 0 && u(rng) < pd) return true;
    double r = u(rng) * (1.0 - pd);
    int last = -1;
    for (const auto & c : dist) { if (c.first == d) continue; last = c.first; if ((r -= c.second) <= 0) { out = c.first; return false; } }
    out = last >= 0 ? last : d;
    return false;
}

enum Mode { SAMPLED, ARGMAX, COPIED, COINS, LATE };
const char * kMode[] = { "sampled drafts", "argmax drafts", "copied drafts", "sampled + LGATE coins", "control: the head token counted late" };

// {"a": 1 | 12 | true, "b": string of 1-2 characters (optional)}, as serve/json_grammar.py writes it
const char * kToy =
    "RzEgc3RycyAxIDEgMiBudW1zIDAgbGl0cyAxIDMgMzEgMzEzMiA3NDcyNzU2NSBvYmpzIDEgMiA2MSA2MSAxIDEgLTEgLTEgNjIgNjIgMCAyIC0xIC0xIC0x"
    "IC0xIC0xIGFycnMgMCBub2RlcyAzIDEgMSBPIDAgMSAwIDEgTCAwIDAgMCAxIFMgMCAwIHJhd3MgMCByb290IDAgMCAwIHRvb2xzIDAgZHNtbCAtIC0gLSAtIC0gLSAtIC0gMCBlbmQ=";

Vocab make_vocab(const std::vector<std::string> & text) {
    std::vector<std::string> b { "<think>", "</think>", "<eos>", "|M|" };
    std::vector<uint8_t> k { Vocab::CONTROL, Vocab::CONTROL, Vocab::CONTROL, Vocab::MARKER };
    for (const auto & t : text) { b.push_back(t); k.push_back(Vocab::TEXT); }
    const int n = (int) b.size();
    Vocab v;
    v.build(b, k, n);
    return v;
}

double exact_run(const Settings & s, const Vocab & v, bool grammar, bool thinking, Mode mode, float top_p, int N, uint64_t seed, double & limit) {
    const int nv = v.nv, D = 4, L = grammar && !thinking ? 9 : 6;
    std::mt19937_64 mk(77);
    std::normal_distribution<double> g(0, 1.3);
    std::vector<std::vector<float>> P((size_t) nv, std::vector<float>((size_t) nv)), CDF = P, Q = P;
    for (int a = 0; a < nv; ++a) {
        double z = 0, c = 0;
        for (int b = 0; b < nv; ++b) { P[(size_t) a][(size_t) b] = (float) g(mk); Q[(size_t) a][(size_t) b] = (float) (0.5 * P[(size_t) a][(size_t) b] + g(mk)); }
        if (thinking) P[(size_t) a][END] += 1.5f;
        P[(size_t) a][BEG] = -INFINITY;   // (a control token no reply holds)
        P[(size_t) a][(size_t) a] += 2.0f;   // likes to repeat itself
        for (int b = 0; b < nv; ++b) z += std::exp((double) Q[(size_t) a][(size_t) b]);
        for (int b = 0; b < nv; ++b) CDF[(size_t) a][(size_t) b] = (float) (c += std::exp((double) Q[(size_t) a][(size_t) b]) / z);
        CDF[(size_t) a][(size_t) nv - 1] = 1.0f;
    }
    Reply r;
    std::string err;
    const std::vector<int> prompt { thinking ? BEG : END };
    auto begin = [&] { return !grammar || r.begin(kToy, v, prompt, BEG, END, { EOS }, err); };
    if (!begin()) { std::printf("  %s\n", err.c_str()); return -1; }
    std::map<std::vector<int>, double> want;
    std::vector<int> seq;
    struct Walk {   // every reply of up to L tokens, its rows by the definition
        const Settings & s; const std::vector<int> & prompt; bool grammar; Reply & r; const std::vector<std::vector<float>> & P;
        float top_p; int nv, L; std::map<std::vector<int>, double> & want; std::vector<int> & seq;
        void go(int prev, double p) {
            if (p < 1e-6) { want[{ -1 }] += p; return; }
            if ((int) seq.size() == L || (!seq.empty() && seq.back() == EOS)) { want[seq] += p; return; }
            std::vector<float> row = P[(size_t) prev];
            by_hand(s, prompt, seq, row);
            if (grammar) r.mask_now(row.data(), nv);
            Dist d;
            sample_dist(row, top_p, d);
            for (const auto & c : d) {
                const Reply saved = r;
                if (grammar) r.take(c.first);
                seq.push_back(c.first);
                go(c.first, p * c.second);
                seq.pop_back();
                r = saved;
            }
        }
    } w { s, prompt, grammar, r, P, top_p, nv, L, want, seq };
    w.go(prompt.back(), 1.0);
    std::map<std::vector<int>, long> got;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    ds41_lgate::CondTable table;
    Penalty pen;
    Dist dist;
    for (int it = 0; it < N; ++it) {
        begin();
        pen.begin(s, prompt, 0, nv, BEG, END, MARK, openers(nv));
        std::vector<int> out;
        std::vector<float> row = P[(size_t) prompt.back()];
        pen.now(row.data());
        if (grammar) r.mask_now(row.data(), nv);
        sample_dist(row, top_p, dist);
        int t = draw(dist, rng);
        if (grammar) r.take(t);
        if (mode != LATE) pen.take(t);
        while ((int) out.size() < L) {
            if (mode != LATE && rng() % 4 == 0) {   // a pause here: the counts from the tokens (t is not in the state yet)
                std::vector<int> ids = prompt;
                ids.insert(ids.end(), out.begin(), out.end());
                pen.begin(s, ids, out.size(), nv, BEG, END, MARK, openers(nv));
                pen.take(t);
            }
            out.push_back(t);
            if (t == EOS) break;
            int dr[D], k = D, last = t;
            for (int i = 0; i < D; ++i) {
                const float * c = CDF[(size_t) last].data();
                if (mode == ARGMAX) dr[i] = (int) (std::max_element(Q[(size_t) last].begin(), Q[(size_t) last].end()) - Q[(size_t) last].begin());
                else if (mode == COPIED) dr[i] = (last * 7 + 5) % nv;
                else { const double u = U(rng); dr[i] = 0; while (dr[i] < nv - 1 && u >= c[dr[i]]) ++dr[i]; }
                last = dr[i];
            }
            auto before = [&](int i) { return i == 0 ? t : dr[i - 1]; };
            int gr_d = -1, gr_k = k;
            if (grammar) { gr_k = r.plan(dr, k); if (gr_k < k) { if (r.refused) gr_d = dr[gr_k]; k = gr_k; } }
            double ah[D + 1], uu[D + 1], rr[D + 1];
            bool cut = false;
            if (mode == COINS && k > 0) {
                for (int j = 0; j <= k; ++j) { ah[j] = 0.2 + 0.6 * ((before(j) * 13 % 10) / 10.0); uu[j] = U(rng); rr[j] = U(rng); }
                const int kc = ds41_lgate::coin_cut(ah, uu, k, 0.35, table);
                cut = kc < k;
                k = kc;
            }
            const bool coins = mode == COINS && (k > 0 || cut);
            auto target = [&](int i) {
                row = P[(size_t) before(i)];
                pen.row(i, dr, row.data());
                if (grammar) r.mask_row(i, row.data(), nv);
                sample_dist(row, top_p, dist);
            };
            auto takes = [&](int d, int i, int & tn) {
                const float * c = CDF[(size_t) before(i)].data();
                if (mode == ARGMAX || mode == COPIED) return spec_accept(dist, d, rng, tn);
                const double a = coins ? uu[i] : U(rng), b = coins ? rr[i] : U(rng);
                return ds41_lgate::accept_q_coins(dist, d, c, nv, a, b, tn);
            };
            int acc = 0, tn = -1;
            for (; acc < k; ++acc) { target(acc); if (!takes(dr[acc], acc, tn)) break; }
            if (gr_d >= 0 && (acc < k || k != gr_k)) gr_d = -1;
            if (acc == k) {
                target(k);
                if (gr_d >= 0) { if (takes(gr_d, k, tn)) tn = gr_d; }
                else if (cut) { if (takes(dr[k], k, tn)) tn = dr[k]; }
                else tn = draw(dist, rng);
            }
            if (tn < 0) return -1;
            if (grammar) r.resolve(acc, tn);
            if (mode == LATE) {   // wrong on purpose: this pass's head token is counted one pass late
                std::vector<int> ids = prompt;
                ids.insert(ids.end(), out.begin(), out.end());
                pen.begin(s, ids, out.size(), nv, BEG, END, MARK, openers(nv));
            } else pen.resolve(acc, tn);
            for (int i = 0; i < acc && (int) out.size() < L; ++i) { out.push_back(dr[i]); if (dr[i] == EOS) break; }
            if (out.back() == EOS) break;
            t = tn;
        }
        ++got[out];
    }
    double chi = 0, rest_e = 0, rest_g = N;
    int df = 0;
    for (const auto & x : want) {
        const double e = x.second * N;
        const auto f = got.find(x.first);
        const double o = f == got.end() ? 0 : (double) f->second;
        if (e >= 8 && x.first != std::vector<int> { -1 }) { chi += (o - e) * (o - e) / e; ++df; rest_g -= o; } else rest_e += e;
    }
    if (rest_e >= 8) { chi += (rest_g - rest_e) * (rest_g - rest_e) / rest_e; ++df; }
    --df;
    limit = df + 4.5 * std::sqrt(2.0 * df);
    return chi;
}

}  // namespace

int main() {
    int bad = 0;
    auto say = [&](bool ok, const std::string & what) { std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str()); std::fflush(stdout); bad += !ok; };
    say(rows(), "every row equals the definition, over drafts, replaced tokens and pauses");
    say(calls(), "tool calls: the opening never gets less likely, a forced call and a long thinking are left alone");
    {
        Settings a, b;
        a.key("rep_pen", "1.1"); a.key("pen_reply", "7");
        b.key("rep_pen", "1.1"); b.key("pen_reply", "9");
        bool ok = a.same(b) && a.on() && !a.key("temperature", "1");
        b.key("pres_pen", "nan"); ok &= a.same(b);
        b.key("pres_pen", "9"); ok &= !a.same(b) && b.pres == 2.0f;
        b.key("rep_pen", "0"); b.key("pres_pen", "0"); ok &= !b.on();
        b = a; b.key("pen_tools", "1"); ok &= !a.same(b);
        ds41_hold::Settings h, k;
        h.pen = a; ok &= !(h == k); k.pen = a; k.pen.reply = 3; ok &= h == k;
        Penalty off;
        off.begin(Settings(), { BEG }, 0, 10, BEG, END, MARK);
        say(ok && !off.on, "settings: kept in range, neutral ones are none, part of what a paused answer must match");
    }
    const Vocab plain = make_vocab({ "a", "b", "c" });
    const Vocab json = make_vocab({ "{\"a\":", "1", "2", "}", ",\"b\":\"", "x", "\"", "1}", "true", "x\"}", "12" });
    Settings all;
    all.rep = 1.3f; all.freq = 0.7f; all.pres = 0.5f;
    Settings win = all;
    win.last_n = 2;
    Settings think = all;
    think.answer = false;
    think.last_n = 5;
    Settings tools = all;
    tools.tools = true;
    struct Case { const char * name; const Settings & s; const Vocab & v; bool grammar, thinking; float top_p; };
    const Case cases[] = {
        { "free reply", all, plain, false, false, 1.0f }, { "with tools", tools, plain, false, false, 1.0f }, { "from the thinking, last 2 tokens, top_p 0.9", win, plain, false, true, 0.9f },
        { "penalties, then the grammar", all, json, true, false, 1.0f }, { "a format's thinking only, with the grammar", think, json, true, true, 0.9f } };
    for (const Case & c : cases)
        for (int m = SAMPLED; m <= LATE; ++m) {
            if (m == LATE && c.grammar) continue;
            double lim = 0;
            const double x = exact_run(c.s, c.v, c.grammar, c.thinking, (Mode) m, c.top_p, 100000, 99 + (uint64_t) m, lim);
            char t[200];
            std::snprintf(t, sizeof t, "exactness, %s: %s: chi2 %.0f, limit %.0f", c.name, kMode[m], x, lim);
            say(m == LATE ? x > lim : x >= 0 && x <= lim, t);
        }
    {
        const int nv = 129280;
        std::mt19937_64 rng(1);
        std::vector<int> ids { BEG };
        for (int i = 0; i < 40000; ++i) ids.push_back(10 + (int) (rng() % (1 + rng() % 8000)));
        std::vector<float> row((size_t) nv, 1.0f);
        Penalty p;
        all.last_n = 65536;
        const auto t0 = std::chrono::steady_clock::now();
        p.begin(all, ids, 40000, nv, BEG, END, MARK);
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) { p.now(row.data()); p.take(10 + i); }
        const auto t2 = std::chrono::steady_clock::now();
        using us = std::chrono::duration<double, std::micro>;
        std::printf("  40,000 tokens counted in %.0f us; then %.1f us a row\n", us(t1 - t0).count(), us(t2 - t1).count() / 1000);
        say(us(t2 - t1).count() / 1000 < 1000, "cost of a row");
    }
    std::printf(bad ? "FAIL: %d\n" : "PASS\n", bad);
    return bad ? 1 : 0;
}
