// test_ds41_grammar - CPU test of the enforced structured output (ds41_grammar.hpp).  No GPU, no model.
//
//   test_ds41_grammar            the built-in checks: exit 0 = PASS
//     masks      on a small made-up vocabulary: the mask of every state on many random walks equals trying each token
//     exactness  speculative drafting under a grammar, the serve loop's order (plan, mask, accept, resolve): the replies'
//                distribution against the masked target chain's exact one, chi-square; drafts sampled, argmax, copied, and
//                sampled with LGATE's coins must PASS; resolving the cut position with a fresh draw must FAIL (a control)
//     hostile    broken tables are refused, not followed
//   test_ds41_grammar --pipe     commands on stdin, for serve/test_json_grammar.py:
//     V <file>             a vocabulary: per token u8 kind, u32 length, bytes          -> ok <tokens>
//     G <base64>           a grammar                                                   -> ok | err <why>
//     D <hex>              does it take this document whole?                           -> 1 | 0 <bytes taken>
//     K <hex>              the same, cut into random tokens of the vocabulary          -> 1 | 0
//     R <seed> <tokens>    a random reply drawn through the masks                      -> done|cut <hex>
//     M <seed> <steps>     masks along a random reply against trying every token       -> ok <n> | bad <what>
//     T <seed> <replies>   time per mask                                               -> <mean us> <p99 us> <max us> <hits> <n>
//     C <seed> <tokens>    the dearest reply it can find, CPU time in us  -> <reading the table> <dearest mask> <dearest token>
//                          <all beyond 200 us each> <all> <masks> <most threads> <off 0/1>
#include "ds41_grammar.hpp"
#include "ds41_lgate.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace ds41_grammar;

namespace {

std::string b64(const std::string & s) {
    static const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < s.size(); i += 3) {
        uint32_t v = (uint32_t) (uint8_t) s[i] << 16;
        if (i + 1 < s.size()) v |= (uint32_t) (uint8_t) s[i + 1] << 8;
        if (i + 2 < s.size()) v |= (uint8_t) s[i + 2];
        o += a[v >> 18]; o += a[(v >> 12) & 63];
        o += i + 1 < s.size() ? a[(v >> 6) & 63] : '=';
        o += i + 2 < s.size() ? a[v & 63] : '=';
    }
    return o;
}
std::string hex(const std::string & s) {
    std::string o;
    char t[3];
    for (char c : s) { std::snprintf(t, sizeof t, "%02x", (uint8_t) c); o += t; }
    return o.empty() ? "-" : o;
}

constexpr int BEG = 0, END = 1, EOS = 2;   // the control tokens every test vocabulary starts with
Vocab make_vocab(const std::vector<std::string> & text, const std::string & marker = "") {
    std::vector<std::string> b { "<think>", "</think>", "<eos>" };
    std::vector<uint8_t> k { Vocab::CONTROL, Vocab::CONTROL, Vocab::CONTROL };
    if (!marker.empty()) { b.push_back(marker); k.push_back(Vocab::MARKER); }
    for (const auto & t : text) { b.push_back(t); k.push_back(Vocab::TEXT); }
    Vocab v;
    const int n = (int) b.size();
    v.build(b, k, n);
    return v;
}

// this thread's CPU time in us (other programs on the PC do not count)
double cpu_us() {
#ifdef _WIN32
    auto cycles = [] { ULONG64 c = 0; QueryThreadCycleTime(GetCurrentThread(), &c); return (double) c; };
    static const double rate = [&] {       // the cycle counter runs at the time stamp counter's rate
        const auto t = std::chrono::steady_clock::now();
        const uint64_t a = __rdtsc();
        while (std::chrono::steady_clock::now() - t < std::chrono::milliseconds(50)) {}
        return (double) (__rdtsc() - a) / std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    }();
    return cycles() / rate;
#else
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// every token tried one by one against the mask - by the matcher itself, not by the mask's own rule
std::string check_mask(Reply & r, const Vocab & v, const Reply::State & s) {
    const Bits b = r.bits(s);
    if (s.phase == 3 || r.matcher().spent > kReplySteps / 2) return "";
    int n = 0;
    Threads o;
    for (int i = v.nv - 1; i >= 0; --i) {
        const bool m = (b[(size_t) i >> 6] >> (i & 63)) & 1;
        bool t = i == EOS ? Matcher::done(s.t) || n == 0 : false;
        if (i != EOS) {
            const Matcher::Mark mk = r.matcher().mark();
            r.matcher().begin();
            t = r.matcher().token(s.t, i, o);
            if (r.matcher().full) { r.matcher().begin(); r.matcher().rewind(mk); ++n; continue; }   // (it ends the grammar either way)
            r.matcher().rewind(mk);
            n += t;
        }
        if (m != t) return "token " + std::to_string(i) + " " + hex(v.bytes[(size_t) i]) + (m ? " masked in, refused" : " masked out, taken");
    }
    return "";
}

// one random reply through the masks.  Late in the reply the tokens that close something are preferred
std::string walk(Reply & r, const Vocab & v, std::mt19937_64 & rng, int most, bool & done, bool check, std::string & bad, long & checked) {
    std::string out;
    done = false;
    std::vector<int> can;
    int one[256];
    std::fill(one, one + 256, -1);
    for (int i = 0; i < v.nv; ++i) if (v.kind[(size_t) i] == Vocab::TEXT && v.bytes[(size_t) i].size() == 1) one[(uint8_t) v.bytes[(size_t) i][0]] = i;
    for (int n = 0; n < most; ++n) {
        const Reply::State s = r.now();
        if (check && (n < 12 || rng() % 8 == 0)) { ++checked; if (!(bad = check_mask(r, v, s)).empty()) { bad += " after " + hex(out); return out; } }
        const Bits b = r.bits(s);
        can.clear();
        for (size_t w = 0; w < b.size(); ++w) if (b[w]) for (int j = 0; j < 64; ++j) if ((b[w] >> j) & 1) can.push_back((int) (w * 64) + j);
        if (can.empty()) { bad = "nothing is allowed after " + hex(out); return out; }
        int tok = can[rng() % can.size()];
        const bool late = n > most / 4;
        for (int t = 0; t < 6 && !late; ++t) {
            const std::string & x = v.bytes[(size_t) tok];
            if (tok == EOS || x.find_first_of("\"}]<") != std::string::npos) break;
            tok = can[rng() % can.size()];
        }
        if (late && rng() % 8) {       // towards the end: close what is open, by single bytes
            auto may = [&](char c) { const int i = one[(uint8_t) c]; return i >= 0 && ((b[(size_t) i >> 6] >> (i & 63)) & 1); };
            const char * order = may('x') || may('z') ? "\"<" : "}]0:\"\n<";
            for (const char * c = order; *c; ++c) if (may(*c)) { tok = one[(uint8_t) *c]; break; }
        }
        if (late && ((b[0] >> EOS) & 1)) tok = EOS;
        r.take(tok);
        if (tok == EOS) { done = true; return out; }
        out += v.bytes[(size_t) tok];
    }
    return out;
}

// ---- the tables of the built-in checks, as serve/json_grammar.py writes them
const char * kNoTools = "raws 0 root 0 0 0 tools 0 dsml - - - - - - - - 0 end";
// {"a": 1 | 12 | true, "b": string of 1-2 characters (optional)}
std::string toy() {
    return "G1 strs 1 1 2 nums 0 lits 1 3 31 3132 74727565 objs 1 2 61 61 1 1 -1 -1 62 62 0 2 -1 -1 -1 -1 -1 arrs 0 "
           "nodes 3 1 1 O 0 1 0 1 L 0 0 0 1 S 0 0 " + std::string(kNoTools);
}
// any JSON object; numbers 0-250 under "n"; an array of 1-3 objects under "l"
std::string wide() {
    return "G1 strs 1 0 -1 nums 3 1 2 0 250 3 -0x1.8p+0 0x1.4p+3 1 0 lits 2 3 74727565 66616c7365 6e756c6c 2 2272656422 2272c3a92220 "
           "objs 2 0 2 -1 -1 3 6e 6e 1 3 -1 -1 6c 6c 0 4 -1 -1 645c6e 640a 0 5 -1 -1 2 -1 -1 arrs 2 0 -1 0 2 1 3 0 1 "
           "nodes 6 1 1 O 1 1 1 1 O 0 1 0 5 S 0 0 N 0 0 L 0 0 O 0 1 A 0 1 0 1 N 1 0 1 1 A 1 2 0 2 N 2 0 L 1 0 " + std::string(kNoTools);
}

using Dist = std::vector<std::pair<int, double>>;
// ds41_generate's sample_dist (temperature 1) on a masked row, with top_p
void sample_dist(const float * row, int nv, float top_p, Dist & out) {
    out.clear();
    std::vector<int> idx((size_t) nv);
    for (int i = 0; i < nv; ++i) idx[(size_t) i] = i;
    std::sort(idx.begin(), idx.end(), [&](int x, int y) { return row[x] != row[y] ? row[x] > row[y] : x < y; });
    int n = nv;
    while (n > 1 && row[idx[(size_t) n - 1]] == -INFINITY) --n;
    std::vector<double> p((size_t) n);
    double z = 0, c = 0;
    for (int i = 0; i < n; ++i) z += p[(size_t) i] = std::exp((double) row[idx[(size_t) i]] - row[idx[0]]);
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
// ds41_generate's spec_accept and spec_accept_q
bool spec_accept(const Dist & dist, int d, std::mt19937_64 & rng, int & out) {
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
bool spec_accept_q(const Dist & dist, int d, const float * cdf, int64_t V, std::mt19937_64 & rng, int & out) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double a = u(rng), b = u(rng);
    return ds41_lgate::accept_q_coins(dist, d, cdf, V, a, b, out);
}

enum Mode { SAMPLED, ARGMAX, COPIED, COINS, NAIVE };
const char * mode_name(int m) { static const char * n[] = { "sampled drafts", "argmax drafts", "copied drafts", "sampled + LGATE coins", "control: a fresh draw at the cut" }; return n[m]; }

// chi-square of N replies against the exact masked chain; < 0: an error
double exact_run(const std::string & table, const Vocab & v, Mode mode, float top_p, int N, uint64_t seed, bool thinking, double & limit) {
    const int nv = v.nv, D = 4, L = thinking ? 6 : 9;   // (free thinking has far more replies)
    std::mt19937_64 mk(77);
    std::normal_distribution<double> g(0, 1.3);
    // the target's and the drafter's rows: by the token before
    std::vector<std::vector<float>> P((size_t) nv, std::vector<float>((size_t) nv)), CDF = P, Q = P;
    for (int a = 0; a < nv; ++a) {
        double z = 0;
        for (int b = 0; b < nv; ++b) { P[(size_t) a][(size_t) b] = (float) g(mk); Q[(size_t) a][(size_t) b] = (float) (0.5 * P[(size_t) a][(size_t) b] + g(mk)); }
        if (thinking) P[(size_t) a][END] += 2.0f;
        for (int b = 0; b < nv; ++b) z += std::exp((double) Q[(size_t) a][(size_t) b]);
        double c = 0;
        for (int b = 0; b < nv; ++b) CDF[(size_t) a][(size_t) b] = (float) (c += std::exp((double) Q[(size_t) a][(size_t) b]) / z);
        CDF[(size_t) a][(size_t) nv - 1] = 1.0f;
    }
    Reply r;
    std::string err;
    const std::vector<int> ids { thinking ? BEG : END };
    const std::string t64 = b64(table);
    // the exact distribution, by walking every reply of up to L tokens
    std::map<std::vector<int>, double> want;
    if (!r.begin(t64, v, ids, BEG, END, { EOS }, err)) { std::printf("  %s\n", err.c_str()); return -1; }
    std::vector<int> seq;
    struct Walk {
        Reply & r; const std::vector<std::vector<float>> & P; float top_p; int nv, L; std::map<std::vector<int>, double> & want; std::vector<int> & seq;
        void go(int prev, double p) {
            if (p < 1e-7) { want[{ -1 }] += p; return; }
            if ((int) seq.size() == L || (!seq.empty() && seq.back() == EOS)) { want[seq] += p; return; }
            std::vector<float> row = P[(size_t) prev];
            r.mask_now(row.data(), nv);
            Dist d;
            sample_dist(row.data(), nv, top_p, d);
            for (const auto & c : d) {
                Reply saved = r;
                r.take(c.first);
                seq.push_back(c.first);
                go(c.first, p * c.second);
                seq.pop_back();
                r = saved;
            }
        }
    } w { r, P, top_p, nv, L, want, seq };
    w.go(ids.back(), 1.0);
    std::map<std::vector<int>, long> got;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    ds41_lgate::CondTable table_;
    Dist dist;
    for (int it = 0; it < N; ++it) {
        r.begin(t64, v, ids, BEG, END, { EOS }, err);
        std::vector<int> out;
        std::vector<float> row = P[(size_t) ids.back()];
        r.mask_now(row.data(), nv);
        sample_dist(row.data(), nv, top_p, dist);
        int t = draw(dist, rng);
        r.take(t);
        while ((int) out.size() < L) {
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
            int gr_d = -1;
            const int gr_k = r.plan(dr, k);
            if (gr_k < k) { if (r.refused) gr_d = dr[gr_k]; k = gr_k; }
            double ah[D + 1], uu[D + 1], rr[D + 1];
            bool cut = false;
            if (mode == COINS && k > 0) {
                for (int j = 0; j <= k; ++j) { ah[j] = 0.2 + 0.6 * ((before(j) * 13 % 10) / 10.0); uu[j] = U(rng); rr[j] = U(rng); }
                const int kc = ds41_lgate::coin_cut(ah, uu, k, 0.35, table_);
                cut = kc < k;
                k = kc;
            }
            const bool coins = mode == COINS && (k > 0 || cut);
            std::vector<std::vector<float>> rows;
            for (int i = 0; i <= k; ++i) rows.push_back(P[(size_t) before(i)]);
            int acc = 0, tn = -1;
            for (; acc < k; ++acc) {
                r.mask_row(acc, rows[(size_t) acc].data(), nv);
                sample_dist(rows[(size_t) acc].data(), nv, top_p, dist);
                const float * c = CDF[(size_t) before(acc)].data();
                const bool ok = coins ? ds41_lgate::accept_q_coins(dist, dr[acc], c, nv, uu[acc], rr[acc], tn)
                              : mode == ARGMAX || mode == COPIED ? spec_accept(dist, dr[acc], rng, tn) : spec_accept_q(dist, dr[acc], c, nv, rng, tn);
                if (!ok) break;
            }
            if (acc == k) r.mask_row(k, rows[(size_t) k].data(), nv);
            if (gr_d >= 0 && (acc < k || k != gr_k)) gr_d = -1;
            if (acc == k) {
                sample_dist(rows[(size_t) k].data(), nv, top_p, dist);
                const float * c = CDF[(size_t) before(k)].data();
                if (gr_d >= 0 && mode != NAIVE) { if (mode == ARGMAX || mode == COPIED ? spec_accept(dist, gr_d, rng, tn) : spec_accept_q(dist, gr_d, c, nv, rng, tn)) tn = gr_d; }
                else if (cut) { if (ds41_lgate::accept_q_coins(dist, dr[k], c, nv, uu[k], rr[k], tn)) tn = dr[k]; }
                else tn = draw(dist, rng);
            }
            if (tn < 0) return -1;
            r.resolve(acc, tn);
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
        if (x.first == std::vector<int> { -1 }) { rest_e += e; continue; }   // the many unlikely ones, not told apart
        const auto f = got.find(x.first);
        const double o = f == got.end() ? 0 : (double) f->second;
        if (e >= 8) { chi += (o - e) * (o - e) / e; ++df; rest_g -= o; } else rest_e += e;
    }
    for (const auto & x : got) if (!want.count(x.first)) { std::string s; for (int t : x.first) s += v.bytes[(size_t) t]; if (want.find({ -1 }) == want.end()) { std::printf("  a reply the masked chain never writes: %s\n", s.c_str()); return -1; } }
    if (rest_e >= 8) { chi += (rest_g - rest_e) * (rest_g - rest_e) / rest_e; ++df; }
    --df;
    limit = df + 4.5 * std::sqrt(2.0 * df);   // about one in 10^5
    return chi;
}

// whole passes on random rows: every token drawn must be one the grammar takes at its place (or the grammar is off).  -> "" or why
std::string passes(Reply & r, const Vocab & v, std::mt19937_64 & rng, int most) {
    std::vector<float> flat((size_t) v.nv), row;
    Dist dist;
    for (float & x : flat) x = -(float) (rng() % 1000) / 100.f;
    auto any = [&](const Reply::State & s) {
        const Bits b = r.bits(s);
        std::vector<int> can;
        for (int i = 0; i < v.nv; ++i) if ((b[(size_t) i >> 6] >> (i & 63)) & 1) can.push_back(i);
        return can.empty() || rng() % 4 == 0 ? (int) (rng() % (uint64_t) v.nv) : can[rng() % can.size()];
    };
    row = flat;
    r.mask_now(row.data(), v.nv);
    sample_dist(row.data(), v.nv, 1.f, dist);
    int t = draw(dist, rng);
    r.take(t);
    for (int n = 0; n < most && r.now().phase == 1; ++n) {
        int dr[4], k = 4, gr_d = -1, acc = 0, tn = -1;
        for (int i = 0; i < 4; ++i) dr[i] = i ? (int) (rng() % (uint64_t) v.nv) : any(r.now());
        const int gr_k = r.plan(dr, k);
        if (gr_k < k) { if (r.refused) gr_d = dr[gr_k]; k = gr_k; }
        for (; acc < k; ++acc) {
            row = flat;
            r.mask_row(acc, row.data(), v.nv);
            sample_dist(row.data(), v.nv, 1.f, dist);
            if (!spec_accept(dist, dr[acc], rng, tn)) break;
        }
        if (acc == k) {
            row = flat;
            r.mask_row(k, row.data(), v.nv);
            sample_dist(row.data(), v.nv, 1.f, dist);
            if (gr_d >= 0) { if (spec_accept(dist, gr_d, rng, tn)) { tn = gr_d; if (!r.off) return "a refused draft was taken"; } }
            else tn = draw(dist, rng);
        }
        if (tn < 0) return "no token";
        if (row[(size_t) tn] == -INFINITY) return "a masked token was drawn";
        r.resolve(acc, tn);
        if (r.now().phase == 1 && r.now().t.empty()) return "a token without a next state";
    }
    return "";
}
// x = one of n arrays of x, each with a limit of its own: threads multiply with every bracket
std::string bomb(int n) {
    std::string t = "G1 strs 0 nums 0 lits 1 1 31 objs 1 1 61 61 1 1 -1 -1 -1 -1 -1 arrs " + std::to_string(n) + " ";
    for (int i = 0; i < n; ++i) t += "0 " + std::to_string(100 + i) + " 0 1 ";
    t += "nodes 2 1 1 O 0 1 0 " + std::to_string(n + 1) + " L 0 0 ";
    for (int i = 0; i < n; ++i) t += "A " + std::to_string(i) + " 1 ";
    return t + kNoTools;
}

int built_in() {
    int bad = 0;
    auto say = [&](bool ok, const std::string & what) { std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str()); bad += !ok; };
    // masks: a vocabulary of all bytes and random pieces of JSON-looking text
    {
        std::mt19937_64 rng(5);
        const std::string al = "\"\"\"{}[],:: \n\t\\nu0123de-.+abrédl<x/";
        std::vector<std::string> text;
        std::map<std::string, int> have;
        for (int b = 0; b < 256; ++b) { text.push_back(std::string(1, (char) b)); have[text.back()] = 1; }
        for (const char * s : { "{\"", "\":", "\": ", ", \"", "\",\"", "\"n\"", "true", "\\\"", "\\u00", "\xE2\x82", "\xAC", "\xF0\x9F\x98\x80", "\n    ", "250", "l\":[{" })
            if (!have[s]++) text.push_back(s);
        while (text.size() < 900) {
            std::string s;
            for (int n = 2 + (int) (rng() % 5); n > 0; --n) s += al[rng() % al.size()];
            if (!have[s]++) text.push_back(s);
        }
        const Vocab v = make_vocab(text);
        const std::vector<std::string> tables { toy(), wide() };
        for (const auto & t : tables) {
            Reply r;
            std::string err, why;
            long checked = 0;
            int done = 0;
            for (int i = 0; i < 300 && why.empty() && err.empty(); ++i) {
                bool d = false;
                if (r.begin(b64(t), v, { END }, BEG, END, { EOS }, err)) walk(r, v, rng, 120, d, true, why, checked);
                done += d;
            }
            say(err.empty() && why.empty() && done > 0, "masks: " + std::to_string(checked) + " states, " + std::to_string(done) + " replies finished " + err + why);
        }
    }
    // too many threads: the grammar goes, in time; a name at its limit, no way on: the end, by the same rule everywhere
    {
        const Vocab v = make_vocab({ "{\"a\":", "[", "[[", "]", ",", "1", "}", "[[[[[[[[" });
        std::string err, why;
        Reply r;
        bool ok = r.begin(b64(bomb(64)), v, { END }, BEG, END, { EOS }, err);
        r.take(3);
        const double t0 = cpu_us();
        std::vector<float> row((size_t) v.nv, 0.f);
        r.mask_now(row.data(), v.nv);
        ok &= !r.off && row[4] == 0.f && row[6] < 0.f;
        r.take(5);
        ok &= r.off && r.now().phase == 3;
        const double ms = (cpu_us() - t0) / 1000;
        say(ok && ms < 5, "64 arrays in one another: off, after " + std::to_string(ms) + " ms " + err);
        ok = r.begin(b64(bomb(4)), v, { END }, BEG, END, { EOS }, err);
        for (int t : { 3, 4, 4, 8, 6, 6, 9 }) { ok &= r.allowed(r.now(), t); r.take(t); }
        say(ok && !r.off && r.allowed(r.now(), EOS), "4 arrays in one another: held to the end " + err);
        ok = r.begin(b64(bomb(4)), v, { END }, BEG, END, { EOS }, err);
        r.matcher().most_kept = 3;
        for (int t : { 3, 4, 4, 8 }) r.take(t);
        ok &= r.off && r.now().phase == 3;
        r.matcher().most_kept = kMaxKept;
        ok &= r.begin(b64(bomb(4)), v, { END }, BEG, END, { EOS }, err) && !r.off && !r.matcher().over();
        say(ok, "more kept than the limit: off, and the next reply is held again " + err);

        const Vocab w = make_vocab({ "{\"", "\":0,\"", std::string(512, 'a'), "\xC3", "\xA9", "\"", "0" });
        for (int i = 0; i < 2; ++i) {
            ok = r.begin(b64(wide()), w, { END }, BEG, END, { EOS }, err);
            for (int t : { 3, 5 }) { ok &= r.allowed(r.now(), t); r.take(t); }
            ok &= !r.allowed(r.now(), 6) && r.allowed(r.now(), 8);
            if (i) { r.take(4); r.take(5); }     // the same name once more: nothing is left but the end
            std::vector<float> q((size_t) w.nv, 0.f);
            r.mask_now(q.data(), w.nv);
            ok &= (q[EOS] == 0.f) == (i == 1) && r.allowed(r.now(), EOS) == (i == 1) && r.stuck == i && (why = check_mask(r, w, r.now())).empty();
        }
        say(ok, "a name at its limit; nothing left: the end " + err + why);
    }
    // whole passes with drafts, right and wrong ones
    {
        std::mt19937_64 rng(21);
        const Vocab v = make_vocab({ "{\"a\":", "1", "2", "}", ",\"b\":\"", "x", "\"", "1}", "true", "x\"}", "12", "\xC3", "\xA9", "{", "[", "[[", "]", ",", ":", "\\", "n", "u00", "\"l\"", "\"n\"" });
        std::string err, why;
        long n = 0;
        for (const std::string & t : { toy(), wide(), bomb(3), bomb(40) })
            for (int i = 0; i < 4000 && why.empty() && err.empty(); ++i, ++n) {
                Reply r;
                if (r.begin(b64(t), v, { END }, BEG, END, { EOS }, err)) why = passes(r, v, rng, 40);
            }
        say(why.empty() && err.empty(), "passes with drafts: " + std::to_string(n) + " replies " + why + err);
    }
    // the thinking stays free; the end only after a whole document; a prefill is continued
    {
        const Vocab v = make_vocab({ "{\"a\":", "1", "2", "}", "x", "{", "\"a\"", ":", "Here: ", " " });
        const int A = 3, ONE = 4, TWO = 5, CL = 6, X = 7, HERE = 11;
        Reply r;
        std::string err;
        bool ok = r.begin(b64(toy()), v, { BEG }, BEG, END, { EOS }, err);
        std::vector<float> row((size_t) v.nv, 0.f);
        r.mask_now(row.data(), v.nv);
        for (float x : row) ok &= x == 0.f;
        r.take(X); r.take(END);
        const int d1[] = { A, ONE, TWO, CL, EOS, X };
        ok &= r.plan(d1, 6) == 5;
        const int d2[] = { A, ONE, TWO, EOS };
        ok &= r.plan(d2, 4) == 3;
        const int d3[] = { A, TWO };
        ok &= r.plan(d3, 2) == 1;
        r.mask_now(row.data(), v.nv);
        ok &= row[EOS] < 0 && row[X] < 0 && row[(size_t) A] == 0.f;
        say(ok, "thinking free, end only after a whole document " + err);
        ok = r.begin(b64(toy()), v, { BEG, X, END, A, ONE }, BEG, END, { EOS }, err) && r.allowed(r.now(), CL) && !r.allowed(r.now(), A) && r.note.empty();
        ok &= r.begin(b64(toy()), v, { END, HERE, A }, BEG, END, { EOS }, err) && r.allowed(r.now(), ONE) && !r.note.empty();
        ok &= r.begin(b64(toy()), v, { END, HERE }, BEG, END, { EOS }, err) && r.allowed(r.now(), A) && !r.note.empty();
        say(ok, "a prefill is continued");
    }
    // exactness
    {
        const Vocab v = make_vocab({ "{\"a\":", "1", "2", "}", ",\"b\":\"", "x", "\"", "1}", "true", "x\"}", "12", "é" });
        for (int m = SAMPLED; m <= NAIVE; ++m)
            for (int think = 0; think < (m == NAIVE ? 1 : 2); ++think) {
                const float tp = think ? 0.9f : 1.0f;
                double lim = 0;
                const double c = exact_run(toy(), v, (Mode) m, tp, 100000, 1234 + (uint64_t) m, think != 0, lim);
                char t[160];
                std::snprintf(t, sizeof t, "exactness: %s%s: chi2 %.0f, limit %.0f", mode_name(m), think ? ", from the thinking, top_p 0.9" : "", c, lim);
                say(m == NAIVE ? c > lim : c >= 0 && c <= lim, t);
            }
    }
    // hostile tables: cut short, a number changed, noise
    {
        std::mt19937_64 rng(9);
        const Vocab v = make_vocab({ "{", "}", "\"", ":", ",", "a", "1", "[", "]", " " });
        long taken = 0;
        for (int i = 0; i < 20000; ++i) {
            std::string t = i & 1 ? wide() : toy();
            const int how = (int) (rng() % 3);
            if (how == 0) t.resize(rng() % t.size());
            else for (int n = 1 + (int) (rng() % 3); n > 0; --n) t[rng() % t.size()] = "0123456789 -SNLOA"[rng() % 17];
            Reply r;
            std::string err;
            if (!r.begin(b64(t), v, { END }, BEG, END, { EOS }, err)) continue;
            ++taken;
            for (int n = 0; n < 40; ++n) {
                const Bits b = r.bits(r.now());
                std::vector<int> can;
                for (int x = 0; x < v.nv; ++x) if ((b[(size_t) x >> 6] >> (x & 63)) & 1) can.push_back(x);
                if (can.empty()) break;
                r.take(can[rng() % can.size()]);
            }
        }
        say(true, "hostile tables: 20000 read, " + std::to_string(taken) + " usable, none crashed");
    }
    std::printf(bad ? "FAIL: %d\n" : "PASS\n", bad);
    return bad ? 1 : 0;
}

int pipe() {
    Vocab v;
    Reply r;
    std::string line, table;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string c, a, err;
        ss >> c >> a;
        auto fresh = [&]() { return r.begin(table, v, { END }, BEG, END, { EOS }, err); };
        if (c == "V") {
            std::ifstream f(line.substr(2), std::ios::binary);
            std::vector<std::string> b;
            std::vector<uint8_t> k;
            char kd;
            uint32_t n;
            while (f.get(kd) && f.read((char *) &n, 4)) { std::string s(n, '\0'); f.read(&s[0], n); b.push_back(s); k.push_back((uint8_t) kd); }
            f.close();
            const int nv = (int) b.size();
            v.build(b, k, nv);
            std::printf("ok %d (trie %zu, quotes %zu, tags %zu nodes)\n", nv, v.all.n.size(), v.quote.n.size(), v.angle.n.size());
        } else if (c == "G") {
            table = a;
            if (fresh()) std::printf("ok\n"); else std::printf("err %s\n", err.c_str());
        } else if (c == "D") {
            std::string s;
            Program::unhex(a, s);
            fresh();
            Matcher & m = r.matcher();
            Threads t = m.start(), n;
            size_t i = 0;
            for (; i < s.size(); ++i) { m.begin(); m.byte(t, (uint8_t) s[i], n); if (m.full || n.empty()) break; t.swap(n); }
            if (m.full) std::printf("over %zu\n", i);
            else if (i == s.size() && Matcher::done(t)) std::printf("1\n"); else std::printf("0 %zu\n", i);
        } else if (c == "K") {         // greedy pieces of random length; the marker as itself
            std::string s;
            Program::unhex(a, s);
            fresh();
            std::mt19937_64 rng(s.size());
            static std::unordered_map<std::string, int> id;
            if (id.empty()) for (int i = 0; i < v.nv; ++i) if (v.kind[(size_t) i] != Vocab::CONTROL) id[v.bytes[(size_t) i]] = i;
            bool ok = true;
            for (size_t i = 0; i < s.size() && ok;) {
                size_t n = 1 + rng() % 12;
                const std::string mk = v.marker >= 0 ? v.bytes[(size_t) v.marker] : std::string("\x01");
                if (s.compare(i, mk.size(), mk) == 0) n = mk.size();
                else { const size_t at = s.find(mk, i); if (at != std::string::npos) n = std::min(n, at - i); }
                while (n > 1 && !id.count(s.substr(i, n))) --n;
                const auto it = id.find(s.substr(i, n));
                const Bits b = r.bits(r.now());
                ok = it != id.end() && ((b[(size_t) it->second >> 6] >> (it->second & 63)) & 1);
                if (ok) r.take(it->second);
                i += n;
            }
            std::printf("%d\n", ok && r.allowed(r.now(), EOS) ? 1 : 0);
        } else if (c == "R" || c == "M") {
            int most = 0;
            ss >> most;
            std::mt19937_64 rng(std::strtoull(a.c_str(), nullptr, 10));
            fresh();
            bool d = false;
            std::string bad;
            long checked = 0;
            const std::string o = walk(r, v, rng, most, d, c == "M", bad, checked);
            if (!bad.empty()) std::printf("bad %s\n", bad.c_str());
            else if (c == "M") std::printf("ok %ld\n", checked);
            else std::printf("%s %s\n", d ? "done" : "cut", hex(o).c_str());
        } else if (c == "T") {
            int most = 0;
            ss >> most;
            std::mt19937_64 rng(std::strtoull(a.c_str(), nullptr, 10));
            std::vector<double> us;
            std::vector<float> row((size_t) v.nv);
            long hits = 0;
            fresh();
            for (int i = 0; i < most; ++i) {
                fresh();
                for (int n = 0; n < 200 && r.now().phase == 1; ++n) {
                    std::fill(row.begin(), row.end(), 0.f);
                    const double before = r.mask_ns;
                    r.mask_now(row.data(), v.nv);
                    us.push_back((r.mask_ns - before) / 1000.0);
                    int tok = -1;      // mostly plain words, as a model writes
                    for (int t = 0; t < 4000; ++t) { const int x = (int) (rng() % (uint64_t) v.nv); if (row[(size_t) x] == 0.f) { tok = x; break; } }
                    if (tok < 0) for (int x = 0; x < v.nv; ++x) if (row[(size_t) x] == 0.f) { tok = x; break; }
                    if (tok < 0) break;
                    if (n % 12 == 11) for (int x = 0; x < v.nv; ++x) if (row[(size_t) x] == 0.f && v.bytes[(size_t) x] == "\"") tok = x;
                    r.take(tok);
                }
                hits += r.matcher().hits;
                r.matcher().hits = 0;
            }
            std::sort(us.begin(), us.end());
            double sum = 0;
            for (double x : us) sum += x;
            std::printf("%.1f %.1f %.1f %ld %zu\n", sum / us.size(), us[us.size() * 99 / 100], us.back(), hits, us.size());
        } else if (c == "C") {
            int most = 0;
            ss >> most;
            std::mt19937_64 rng(std::strtoull(a.c_str(), nullptr, 10));
            double t0 = cpu_us(), top_m = 0, top_t = 0, extra = 0, sum = 0;
            Reply f;
            f.begin(table, v, { END }, BEG, END, { EOS }, err);
            const double read = cpu_us() - t0;
            std::vector<float> row((size_t) v.nv);
            size_t threads = 0;
            int n = 0;
            double ns = 0, usual = 0;
            auto spend = [&](double & top, double us) { const long k = f.matcher().last; if (us > 60 && k) { if (k < 5000) usual = std::max(usual, us); ns = std::max(ns, us * 1000 / k); } top = std::max(top, us); sum += us; extra += std::max(0.0, us - 200); };
            for (; n < most && f.now().phase == 1; ++n) {
                std::fill(row.begin(), row.end(), 0.f);
                t0 = cpu_us();
                f.mask_now(row.data(), v.nv);
                spend(top_m, cpu_us() - t0);
                if (f.off) break;
                int best = -1;                 // of a few tokens the one that leaves the most threads
                size_t most_t = 0;
                const long keep = f.matcher().spent;
                const bool greedy = rng() % 8 != 0;
                for (int t = 0, got = 0; t < 6000 && got < (greedy ? 24 : 1); ++t) {
                    const int x = t < 3000 ? (int) (rng() % (uint64_t) std::min(v.nv, 260)) : (int) (rng() % (uint64_t) v.nv);
                    if (row[(size_t) x] != 0.f || x == EOS) continue;
                    ++got;
                    Threads o;
                    const Matcher::Mark mk = f.matcher().mark();
                    f.matcher().begin();
                    f.matcher().token(f.now().t, x, o);
                    if (f.matcher().over()) o.clear();        // (stay below the limit, where every step costs the most)
                    f.matcher().begin();
                    f.matcher().rewind(mk);
                    if (best < 0 || o.size() > most_t || (o.size() == most_t && rng() % 3 == 0)) { best = x; most_t = o.size(); }
                }
                f.matcher().spent = keep;
                if (best < 0) best = EOS;
                threads = std::max(threads, most_t);
                t0 = cpu_us();
                f.take(best);
                spend(top_t, cpu_us() - t0);
            }
            std::printf("%.0f %.0f %.0f %.0f %.0f %d %zu %d %.1f %ld\n", read, top_m, top_t, extra, sum, n, threads, f.off ? 1 : 0, ns, f.matcher().spent);
        } else std::printf("err unknown command\n");
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    return argc > 1 && std::strcmp(argv[1], "--pipe") == 0 ? pipe() : built_in();
}
