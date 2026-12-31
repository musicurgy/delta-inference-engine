// test_ds41_draft_pen - CPU test of STRATA_DSPARK_PEN: drafts drawn with the request's penalties (ds41_draft_pen.hpp and
// Penalty::plan).  No GPU, no model, no ggml library: the few ggml calls of ds41_draft_pen::Rows are made here, each worked out
// at once, so the graph code itself is what runs.
//   test_ds41_draft_pen          exit 0 = PASS
//     rows       random replies: a drafted block's rows equal, bit for bit, the main model's penalised rows after the same
//                tokens (from the same raw row); the graph's equal them up to rounding; plan() changes nothing
//     exactness  temperature 1: the replies' distribution against the exact one of the penalised chain, chi-square; reading q
//                from the rows without penalties must FAIL
//     greedy     temperature 0: word for word the text without drafts
//   and in both: more drafts are kept than without the switch
#include "ds41_draft_pen.hpp"
#include "ds41_lgate.hpp"

#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <random>

using ds41_penalty::DraftPlan;
using ds41_penalty::DraftRows;
using ds41_penalty::Penalty;
using ds41_penalty::Settings;

// ---- the ggml calls (float32 and int32, no padding)
namespace {
struct Node { ggml_tensor t; std::vector<float> f; std::vector<int32_t> i; };
std::deque<Node> g_nodes;
size_t g_used = 0;
void need(bool ok, const char * what) { if (!ok) { std::printf("FAIL  ggml rule broken: %s\n", what); std::exit(1); } }
ggml_tensor * node(ggml_type type, int64_t a, int64_t b, void * view = nullptr) {
    if (g_used == g_nodes.size()) g_nodes.emplace_back();
    Node & n = g_nodes[g_used++];
    std::memset(&n.t, 0, sizeof n.t);
    n.t.type = type;
    n.t.ne[0] = a; n.t.ne[1] = b; n.t.ne[2] = n.t.ne[3] = 1;
    if (view) n.t.data = view;
    else if (type == GGML_TYPE_F32) { n.f.assign((size_t) (a * b), 0.0f); n.t.data = n.f.data(); }
    else { n.i.assign((size_t) (a * b), 0); n.t.data = n.i.data(); }
    return &n.t;
}
int64_t count(const ggml_tensor * t) { return t->ne[0] * t->ne[1]; }
float * F(ggml_tensor * t) { need(t->type == GGML_TYPE_F32, "a float tensor"); return (float *) t->data; }
int32_t * I(ggml_tensor * t) { need(t->type == GGML_TYPE_I32, "an int tensor"); return (int32_t *) t->data; }
template <class Fn> ggml_tensor * two(ggml_tensor * a, ggml_tensor * b, Fn fn) {   // b is repeated to a's shape
    need(a->ne[0] % b->ne[0] == 0 && a->ne[1] % b->ne[1] == 0, "the second operand repeats to the first");
    ggml_tensor * r = node(GGML_TYPE_F32, a->ne[0], a->ne[1]);
    for (int64_t y = 0; y < a->ne[1]; ++y)
        for (int64_t x = 0; x < a->ne[0]; ++x) F(r)[y * a->ne[0] + x] = fn(F(a)[y * a->ne[0] + x], F(b)[(y % b->ne[1]) * b->ne[0] + x % b->ne[0]]);
    return r;
}
template <class Fn> ggml_tensor * one(ggml_tensor * a, Fn fn) {
    ggml_tensor * r = node(GGML_TYPE_F32, a->ne[0], a->ne[1]);
    for (int64_t x = 0; x < count(a); ++x) F(r)[x] = fn(F(a)[x]);
    return r;
}
}  // namespace

extern "C" {
ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type t, int64_t a) { return node(t, a, 1); }
ggml_tensor * ggml_new_tensor_2d(ggml_context *, ggml_type t, int64_t a, int64_t b) { return node(t, a, b); }
ggml_tensor * ggml_reshape_1d(ggml_context *, ggml_tensor * a, int64_t n) { need(count(a) == n, "reshape keeps the size"); return node(a->type, n, 1, a->data); }
ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor * a, int64_t n, size_t off) {
    need(off + (size_t) n * 4 <= (size_t) count(a) * 4, "a view stays inside");
    return node(a->type, n, 1, (char *) a->data + off);
}
ggml_tensor * ggml_add(ggml_context *, ggml_tensor * a, ggml_tensor * b) { return two(a, b, [](float x, float y) { return x + y; }); }
ggml_tensor * ggml_sub(ggml_context *, ggml_tensor * a, ggml_tensor * b) { return two(a, b, [](float x, float y) { return x - y; }); }
ggml_tensor * ggml_mul(ggml_context *, ggml_tensor * a, ggml_tensor * b) { return two(a, b, [](float x, float y) { return x * y; }); }
ggml_tensor * ggml_step(ggml_context *, ggml_tensor * a) { return one(a, [](float x) { return x > 0 ? 1.0f : 0.0f; }); }
ggml_tensor * ggml_relu(ggml_context *, ggml_tensor * a) { return one(a, [](float x) { return x > 0 ? x : 0.0f; }); }
ggml_tensor * ggml_scale_bias(ggml_context *, ggml_tensor * a, float s, float b) { return one(a, [=](float x) { return x * s + b; }); }
ggml_tensor * ggml_get_rows(ggml_context *, ggml_tensor * a, ggml_tensor * b) {
    need(b->ne[1] == 1, "get_rows: a list");
    ggml_tensor * r = node(GGML_TYPE_F32, a->ne[0], b->ne[0]);
    for (int64_t y = 0; y < b->ne[0]; ++y) {
        need(I(b)[y] >= 0 && I(b)[y] < a->ne[1], "get_rows: inside the table");
        std::copy_n(F(a) + I(b)[y] * a->ne[0], a->ne[0], F(r) + y * a->ne[0]);
    }
    return r;
}
ggml_tensor * ggml_set_rows(ggml_context *, ggml_tensor * a, ggml_tensor * b, ggml_tensor * c) {   // in place, as ggml's
    need(a->ne[0] == b->ne[0] && b->ne[1] == c->ne[0], "set_rows: the shapes");
    for (int64_t y = 0; y < c->ne[0]; ++y) {
        need(I(c)[y] >= 0 && I(c)[y] < a->ne[1], "set_rows: inside the table");
        std::copy_n(F(b) + y * a->ne[0], a->ne[0], F(a) + I(c)[y] * a->ne[0]);
    }
    return node(a->type, a->ne[0], a->ne[1], a->data);
}
}

namespace {

constexpr int BEG = 0, END = 1, EOS = 2, MARK = 3, D = ds41_penalty::kDraft;
bool opener(int t) { return t % 5 == 4; }   // the toy tokens a call can open with
std::vector<uint8_t> openers(int nv) { std::vector<uint8_t> k((size_t) nv); for (int t = 0; t < nv; ++t) k[(size_t) t] = opener(t); return k; }

// a drafted block through the graph's code, with the inputs Ds41DSpark::run gives it
struct Graph {
    ds41_draft_pen::Inputs in;
    ds41_draft_pen::Rows rows;
    int nv;
    static ds41_draft_pen::Inputs fill(const DraftPlan & p, int nv) {
        g_used = 0;
        ds41_draft_pen::Inputs in = ds41_draft_pen::inputs(nullptr, nv);
        std::copy_n(p.cnt, nv, F(in.cnt));
        std::copy_n(p.add, nv, F(in.add));
        std::copy_n(p.leave, ds41_draft_pen::kChanges, I(in.leave));
        std::copy_n(p.leaves, ds41_draft_pen::kChanges, F(in.leaves));
        const ds41_draft_pen::RatesRow r = ds41_draft_pen::rates_row(p.r);
        std::copy_n(r.v, 4, F(in.rates));
        return in;
    }
    Graph(const DraftPlan & p, int n) : in(fill(p, n)), rows(nullptr, in), nv(n) {}
    void row(std::vector<float> & l) {
        ggml_tensor * li = ggml_new_tensor_2d(nullptr, GGML_TYPE_F32, nv, 1);
        std::copy(l.begin(), l.end(), F(li));
        std::copy_n(F(rows.row(li)), nv, l.begin());
    }
    void took(int t) {
        ggml_tensor * k = ggml_new_tensor_1d(nullptr, GGML_TYPE_I32, 1);
        *I(k) = t;
        rows.took(k);
    }
};

bool rows() {
    std::mt19937_64 rng(5);
    std::normal_distribution<float> g(0, 5);
    long n = 0, ended = 0, left = 0, none = 0;
    std::map<unsigned, std::vector<float>> adds;   // an add_id names one content (the card keeps that row)
    for (int it = 0; it < 60000; ++it) {
        const int nv = 6 + (int) (rng() % 20);
        Settings s;
        if (rng() % 3) s.rep = 0.7f + 0.1f * (float) (rng() % 9);
        if (rng() % 3) s.freq = -0.5f + 0.25f * (float) (rng() % 9);
        if (rng() % 3) s.pres = -0.5f + 0.25f * (float) (rng() % 9);
        if (rng() % 3) s.last_n = 1 + (int) (rng() % 14);
        s.answer = rng() % 6 != 0;
        s.tools = rng() % 2 != 0;
        if (!s.on()) continue;
        auto any = [&] { const int t = (int) (rng() % (uint64_t) nv); return t <= MARK && rng() % 6 ? nv - 1 - t : t; };
        const bool thinks = rng() % 2 != 0;
        std::vector<int> ids { thinks ? BEG : END };
        const int reply = (int) (rng() % (rng() % 4 ? 20 : 90));
        for (int i = 0; i < reply; ++i) ids.push_back(any());
        Penalty p;
        p.begin(s, ids, (size_t) reply, nv, BEG, END, MARK, openers(nv));
        std::vector<float> raw((size_t) nv), a, b, c;
        auto fresh = [&] { for (float & x : raw) x = g(rng); };
        fresh();
        const int t = any();
        const bool early = rng() % 2 != 0;   // the prompt's drafts are drawn before the head token is in the state
        if (!early) p.take(t);
        a = b = raw;
        p.now(a.data());
        DraftPlan plan;
        const bool ok = p.plan(early ? t : -1, plan);
        p.now(b.data());
        if (a != b) return false;   // plan() changed the state
        if (early) p.take(t);
        if (!ok) {
            a = raw;
            p.now(a.data());
            if (a != raw && (s.last_n ? s.last_n : 64) >= D) return false;   // penalties in force, and no plan
            ++none;
            continue;
        }
        const auto at = adds.emplace(plan.add_id, std::vector<float>(plan.add, plan.add + nv));
        if (!at.second && at.first->second != std::vector<float>(plan.add, plan.add + nv)) return false;
        DraftRows dr(plan, nv);
        Graph gr(plan, nv);
        std::vector<int> d;
        bool thinking = thinks, off = false;
        for (size_t i = 1; i < ids.size(); ++i) thinking &= ids[i] != END;
        thinking &= t != END;
        for (int i = 0; i < D; ++i) {
            fresh();
            a = b = c = raw;
            p.row(i, d.data(), a.data());
            dr.row(b.data());
            gr.row(c);
            if (off ? b != raw : a != b) return false;
            for (int x = 0; x < nv; ++x) if (std::abs(b[(size_t) x] - c[(size_t) x]) > 1e-5f * (1 + std::abs(raw[(size_t) x]))) return false;
            ++n;
            if (i == D - 1) break;
            const int k = any();
            if (plan.leaves[i] > 0) ++left;
            if (thinking && k == END) { off = true; ++ended; }   // (the answer's own first tokens would count from here on)
            d.push_back(k);
            dr.took(k);
            gr.took(k);
        }
    }
    std::printf("  %ld rows, %ld tokens left the window inside a block, %ld blocks passed </think>, %ld without a plan\n", n, left, ended, none);
    return n > 100000 && left > 1000 && ended > 100 && none > 100;
}

using Dist = std::vector<std::pair<int, double>>;
void sample_dist(const std::vector<float> & row, Dist & out) {
    out.clear();
    const float m = *std::max_element(row.begin(), row.end());
    double z = 0;
    for (float x : row) z += std::exp((double) x - m);
    for (size_t t = 0; t < row.size(); ++t) if (row[t] != -INFINITY) out.push_back({ (int) t, std::exp((double) row[t] - m) / z });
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
int top(const std::vector<float> & r) { return (int) (std::max_element(r.begin(), r.end()) - r.begin()); }

enum Mode { SAMPLED, ARGMAX, OLD, WRONG_Q, GREEDY, GREEDY_OLD };
const char * kMode[] = { "sampled drafts", "argmax drafts", "sampled drafts, switch off", "control: q without the penalties" };

struct Toy {   // a main model and a drafter that is close to it, both looking one token back
    int nv;
    std::vector<std::vector<float>> P, Q, W;   // W (greedy): the same for both and new at every place, so that no text ends in a loop
    std::vector<float> at(const std::vector<std::vector<float>> & M, int prev, size_t place) const {
        std::vector<float> r = M[(size_t) prev];
        if (!W.empty()) for (size_t x = 0; x < r.size(); ++x) r[x] += W[place][x];
        return r;
    }
    Toy(int n, uint64_t seed, bool thinking, bool places = false) : nv(n), P((size_t) n, std::vector<float>((size_t) n)), Q(P) {
        std::mt19937_64 mk(seed);
        std::normal_distribution<double> g(0, 1.3);
        for (int a = 0; a < nv; ++a) {
            for (int b = 0; b < nv; ++b) P[(size_t) a][(size_t) b] = (float) g(mk);
            P[(size_t) a][(size_t) a] += 2.0f;      // likes to repeat itself
            if (!thinking) P[(size_t) a][EOS] -= 1.0f;
            for (int b = 0; b < nv; ++b) Q[(size_t) a][(size_t) b] = P[(size_t) a][(size_t) b] + 0.3f * (float) g(mk);
            P[(size_t) a][BEG] = -INFINITY;         // (a control token no reply holds)
        }
        if (places) W.assign(80, std::vector<float>((size_t) nv));
        for (auto & r : W) for (float & x : r) x = 1.2f * (float) g(mk);
    }
};

// one reply in the serve loop's order; kept / drafted: the drafts accepted, and those verified
std::vector<int> reply(const Toy & m, const Settings & s, const std::vector<int> & prompt, int L, Mode mode, std::mt19937_64 & rng, long & kept, long & drafted) {
    const int nv = m.nv;
    const bool greedy = mode >= GREEDY, pen_drafts = mode != OLD && mode != GREEDY_OLD;
    std::uniform_real_distribution<float> U(0, 1);
    std::uniform_real_distribution<double> UD(0, 1);
    Penalty pen;
    pen.begin(s, prompt, 0, nv, BEG, END, MARK, openers(nv));
    Dist dist;
    std::vector<float> row = m.at(m.P, prompt.back(), 0), cdf[D];
    std::vector<int> out;
    pen.now(row.data());
    sample_dist(row, dist);
    int t = greedy ? top(row) : draw(dist, rng), dr[D];
    auto draft = [&](int head, bool took) {
        DraftPlan plan;
        const bool ok = pen_drafts && pen.plan(took ? -1 : head, plan);
        std::vector<Graph> gr;
        if (ok) gr.emplace_back(plan, nv);
        for (int i = 0, last = head; i < D; ++i) {
            std::vector<float> q = m.at(m.Q, last, out.size() + 1 + (size_t) i), raw = q;
            if (ok) gr[0].row(q);
            if (greedy || mode == ARGMAX) last = top(q);
            else {
                const float u = U(rng);
                auto cum = [&](const std::vector<float> & l) {   // the graph's: softmax, cumsum
                    float z = 0, c = 0, mx = *std::max_element(l.begin(), l.end());
                    for (float x : l) z += std::exp(x - mx);
                    cdf[i].resize((size_t) nv);
                    for (int x = 0; x < nv; ++x) cdf[i][(size_t) x] = c += std::exp(l[(size_t) x] - mx) / z;
                };
                cum(q);
                int below = 0;
                for (float x : cdf[i]) below += u > x;
                last = std::min(below, nv - 1);
                if (mode == WRONG_Q) cum(raw);
            }
            dr[i] = last;
            if (ok && i + 1 < D) gr[0].took(last);
        }
    };
    draft(t, false);
    pen.take(t);
    while ((int) out.size() < L) {
        out.push_back(t);
        if (t == EOS) break;
        const int k = (int) (rng() % (D + 1));   // the verify width
        const size_t base = out.size();
        int acc = 0, tn = -1;
        auto target = [&](int i) { row = m.at(m.P, i ? dr[i - 1] : t, base + (size_t) i); pen.row(i, dr, row.data()); sample_dist(row, dist); };
        for (; acc < k; ++acc) {
            target(acc);
            if (greedy) { tn = top(row); if (tn != dr[acc]) break; }
            else if (mode == ARGMAX) { if (!spec_accept(dist, dr[acc], rng, tn)) break; }
            else { const double a = UD(rng), b = UD(rng); if (!ds41_lgate::accept_q_coins(dist, dr[acc], cdf[acc].data(), nv, a, b, tn)) break; }
        }
        if (acc == k) { target(k); tn = greedy ? top(row) : draw(dist, rng); }
        kept += acc; drafted += k;
        pen.resolve(acc, tn);
        for (int i = 0; i < acc && (int) out.size() < L; ++i) { out.push_back(dr[i]); if (dr[i] == EOS) break; }
        if (out.back() == EOS) break;
        t = tn;
        draft(t, true);
    }
    return out;
}

double exact_run(const Settings & s, bool thinking, Mode mode, int N, double & limit, double & rate) {
    const Toy m(7, 77, thinking);
    const int L = 7;
    const std::vector<int> prompt { thinking ? BEG : END };
    std::map<std::vector<int>, double> want;
    std::vector<int> seq;
    struct Walk {   // every reply of up to L tokens; its rows by Penalty alone (test_ds41_penalty holds that to the definition)
        const Toy & m; const Settings & s; const std::vector<int> & prompt; int L; std::map<std::vector<int>, double> & want; std::vector<int> & seq;
        void go(int prev, double p) {
            if (p < 1e-5) { want[{ -1 }] += p; return; }
            if ((int) seq.size() == L || (!seq.empty() && seq.back() == EOS)) { want[seq] += p; return; }
            std::vector<int> ids = prompt;
            ids.insert(ids.end(), seq.begin(), seq.end());
            Penalty pen;
            pen.begin(s, ids, seq.size(), m.nv, BEG, END, MARK, openers(m.nv));
            std::vector<float> row = m.P[(size_t) prev];
            pen.now(row.data());
            Dist d;
            sample_dist(row, d);
            for (const auto & c : d) { seq.push_back(c.first); go(c.first, p * c.second); seq.pop_back(); }
        }
    } w { m, s, prompt, L, want, seq };
    w.go(prompt.back(), 1.0);
    std::map<std::vector<int>, long> got;
    std::mt19937_64 rng(1234 + (uint64_t) mode);
    long kept = 0, drafted = 0;
    for (int it = 0; it < N; ++it) ++got[reply(m, s, prompt, L, mode, rng, kept, drafted)];
    rate = (double) kept / (double) drafted;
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
    say(rows(), "a drafted block's rows are the main model's: counts, window, tokens left alone, </think> and calls");
    Settings all;
    all.rep = 1.5f; all.freq = 0.7f; all.pres = 0.5f;
    Settings rep, think = all, tools = all;
    rep.rep = 1.6f;
    think.last_n = 5;
    tools.tools = true;
    struct Case { const char * name; const Settings & s; bool thinking; };
    const Case cases[] = { { "repetition only", rep, false }, { "all three", all, false }, { "thinking and answer, last 5 tokens", think, true }, { "with tools", tools, false } };
    for (const Case & c : cases) {
        double rate[4];
        for (int m = SAMPLED; m <= WRONG_Q; ++m) {
            double lim = 0;
            const double x = exact_run(c.s, c.thinking, (Mode) m, 200000, lim, rate[m]);
            char t[200];
            std::snprintf(t, sizeof t, "temperature 1, %s: %s: chi2 %.0f, limit %.0f, %.1f%% of the drafts kept", c.name, kMode[m], x, lim, 100 * rate[m]);
            say(m == WRONG_Q ? x > lim : x <= lim, t);
        }
        say(rate[SAMPLED] > rate[OLD], std::string("temperature 1, ") + c.name + ": more drafts are kept than with the switch off");
    }
    for (const Case & c : cases) {
        std::mt19937_64 rng(3);
        long kept[3] = {}, drafted[3] = {}, wrong = 0;
        for (int it = 0; it < 4000; ++it) {
            const Toy m(12 + it % 20, (uint64_t) it, c.thinking, true);
            const std::vector<int> prompt { c.thinking ? BEG : END };
            std::vector<int> plain;   // one token at a time
            Penalty pen;
            pen.begin(c.s, prompt, 0, m.nv, BEG, END, MARK, openers(m.nv));
            for (int last = prompt.back(); plain.size() < 60 && last != EOS;) {
                std::vector<float> row = m.at(m.P, last, plain.size());
                pen.now(row.data());
                plain.push_back(last = top(row));
                pen.take(last);
            }
            for (int old = 0; old < 2; ++old) wrong += reply(m, c.s, prompt, 60, old ? GREEDY_OLD : GREEDY, rng, kept[old], drafted[old]) != plain;
            Toy twin = m;
            twin.Q = m.P;
            for (auto & r : twin.Q) r[BEG] = -50.0f;   // (a drafter's logits are finite)
            wrong += reply(twin, c.s, prompt, 60, GREEDY, rng, kept[2], drafted[2]) != plain;
        }
        const double a = 100.0 * (double) kept[0] / (double) drafted[0], b = 100.0 * (double) kept[1] / (double) drafted[1];
        char t[200];
        std::snprintf(t, sizeof t, "temperature 0, %s: %ld of 12000 texts differ from plain writing; %.1f%% of the drafts kept, %.1f%% with the switch off", c.name, wrong, a, b);
        say(!wrong && a > b, t);
        if (!c.thinking) say(kept[2] == drafted[2], std::string("temperature 0, ") + c.name + ": a drafter equal to the main model is never refused");
    }
    std::printf(bad ? "FAIL: %d\n" : "PASS\n", bad);
    return bad ? 1 : 0;
}
