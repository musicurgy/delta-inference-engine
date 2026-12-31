// STRATA_ACCEPT_LENIENT's rule (ds41_lenient.hpp) on the CPU, no model.
#include "ds41_lenient.hpp"
#include "ds41_lgate.hpp"

#include <cstdio>
#include <random>
#include <utility>

using namespace ds41_lenient;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main() {
    CHECK(parse(nullptr) == 0.0 && parse("") == 0.0 && parse("0") == 0.0 && parse("-1") == 0.0 && parse("1.1") == 0.0);
    CHECK(parse("nan") == 0.0 && parse("0.5x") == 0.0 && parse("x") == 0.0 && parse("0.5") == 0.5 && parse("1") == 1.0);
    CHECK(parse(nullptr, 0.3) == 0.3 && parse("0", 0.3) == 0.0);
    Values v = pick({ 0.3, 0.5 }, -1, -1);
    CHECK(v.think == 0.3 && v.answer == 0.5 && v.of(true) == 0.5 && v.of(false) == 0.3);
    v = pick({ 0.3, 0.5 }, 0.0, -1);
    CHECK(v.think == 0.0 && v.answer == 0.0);
    v = pick({ 0.3, 0.5 }, -1, 0.0);
    CHECK(v.think == 0.3 && v.answer == 0.0);
    v = pick({ 0.0, 0.0 }, 0.5, 0.3);
    CHECK(v.think == 0.5 && v.answer == 0.3);

    const std::vector<std::pair<int, double>> d = { { 7, 0.5 }, { 3, 0.25 }, { 9, 0.2 }, { 4, 0.05 }, { 5, 0.0 } };
    CHECK(keep(d, 7, 1.0) && keep(d, 3, 0.5) && !keep(d, 9, 0.5) && keep(d, 9, 0.3) && !keep(d, 4, 0.3));
    CHECK(!keep(d, 5, 0.001) && !keep(d, 8, 0.001));        // forbidden (no chance, or not in the row at all)
    CHECK(!keep(d, 7, 0.0) && !keep(d, 7, -1.0));           // off
    CHECK(chance(d, 9) == 0.2 && chance(d, 8) == 0.0);

    const int B = 100, E = 101;
    CHECK(in_answer({}, B, E) && in_answer({ 1, 2 }, B, E) && !in_answer({ 1, B, 2 }, B, E) && in_answer({ B, 2, E, 3 }, B, E));
    CHECK(!in_answer({ B, E, 3, B }, B, E));

    // one position, the serve loop's order: the exact test with its two coins, then the rule.  What comes out against the sum:
    // min(p, q) + the refused share of the drafts the rule keeps + the residual draw of the others.  Token C is a control
    // token: never kept by the rule, and when the refusal draws it, it stands - so it comes exactly as often as the row says
    const int V = 6, C = 3;
    const double p[V] = { 0.40, 0.25, 0.15, 0.12, 0.08, 0.0 };
    const double q[V] = { 0.10, 0.35, 0.25, 0.05, 0.10, 0.15 };
    float cdf[V];
    double c = 0.0;
    std::vector<std::pair<int, double>> row;
    for (int i = 0; i < V; ++i) { cdf[i] = (float) (c += q[i]); if (p[i] > 0) row.push_back({ i, p[i] }); }
    for (const double X : { 0.0, 0.3, 0.5, 1.0 }) {
        auto rule = [&](int t) { return t != C && keep(row, t, X); };
        std::mt19937_64 rng(5), same(5);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        const int N = 400000;
        std::vector<double> got((size_t) V, 0.0);
        double by_rule = 0.0;
        bool as_exact = true;
        for (int n = 0; n < N; ++n) {
            const double ud = U(rng), u = U(rng), r = U(rng);
            const double ud2 = U(same), u2 = U(same), r2 = U(same);
            auto draw = [&](double x) { int t = 0; while (t < V - 1 && !((double) cdf[t] > x)) ++t; return t; };
            const int t = draw(ud);
            int out = -1, ex = -1;
            if (ds41_lgate::accept_q_coins(row, t, cdf, V, u, r, out)) out = t;
            else if (rule(t) && out != C) { out = t; ++by_rule; }
            const int t2 = draw(ud2);
            if (ds41_lgate::accept_q_coins(row, t2, cdf, V, u2, r2, ex)) ex = t2;
            as_exact = as_exact && out == ex;
            got[(size_t) out] += 1.0;
        }
        double Z = 0.0, R = 0.0, K = 0.0;
        for (int i = 0; i < V; ++i) {
            const double over = std::max(0.0, q[i] - p[i]);
            Z += std::max(0.0, p[i] - q[i]);
            (rule(i) ? K : R) += over;
        }
        const double cs = std::max(0.0, p[C] - q[C]) / Z;           // the control token's share of the residual draw
        for (int i = 0; i < V; ++i) {
            double want = std::min(p[i], q[i]) + R * std::max(0.0, p[i] - q[i]) / Z;
            if (rule(i)) want += std::max(0.0, q[i] - p[i]) * (1.0 - cs);
            if (i == C) want = p[C];
            CHECK(std::fabs(got[(size_t) i] / N - want) < 0.005);
            if (X == 0.0) CHECK(std::fabs(want - p[i]) < 1e-9);     // off: exactly the main model's row
        }
        CHECK(std::fabs(by_rule / N - K * (1.0 - cs)) < 0.005);
        CHECK(got[5] == 0.0);                                       // the forbidden token never comes
        CHECK(as_exact == (X == 0.0 || X == 1.0));                  // 1.0: here the drafter never overrates the top word
    }
    if (!bad) std::printf("test_ds41_lenient: OK\n");
    return bad ? 1 : 0;
}
