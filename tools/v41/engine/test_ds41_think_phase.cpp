// test_ds41_think_phase - the rules of STRATA_THINK_FIRST (ds41_think_phase.hpp).  CPU only.
#include "ds41_think_phase.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace ds41_think;

static int bad = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

static Rule rule(const std::map<std::string, std::string> & m) {
    return Rule::read([&](const char * k) { auto it = m.find(k); return it == m.end() ? (const char *) nullptr : it->second.c_str(); });
}

int main() {
    const int B = 101, E = 102;
    // nothing set: off
    CHECK(!rule({}).on());
    CHECK(!rule({ { "STRATA_THINK_FIRST", "0" }, { "STRATA_THINK_FIRST_BIAS", "0.1" } }).on());
    CHECK(!rule({ { "STRATA_THINK_FIRST", "-5" } }).on());
    const Rule r = rule({ { "STRATA_THINK_FIRST", "3" } });
    {   // an open thinking: tokens 1..3 gentle, the 4th on not, the answer never
        State s;
        s.start(std::vector<int>{ 1, 2, B }, B, E);
        CHECK(!s.answer && s.n == 0);
        for (int i = 1; i <= 5; ++i) { CHECK(s.first(r) == (i <= 3)); s.token(7, E); }
        CHECK(s.n == 5);
        s.token(E, E);
        CHECK(s.answer && !s.first(r));
        s.token(B, E);
        CHECK(s.answer);
    }
    {   // a short thinking ends inside the gentle part
        State s;
        s.start(std::vector<int>{ B }, B, E);
        s.token(7, E);
        CHECK(s.first(r));
        s.token(E, E);
        CHECK(!s.first(r));
    }
    {   // prompts: closed thinking, none at all, an earlier closed turn before an open one, a continued thinking
        State s;
        s.start(std::vector<int>{ 1, B, E }, B, E); CHECK(s.answer);
        s.start(std::vector<int>{ 1, 2 }, B, E);    CHECK(s.answer);
        s.start(std::vector<int>{}, B, E);          CHECK(s.answer);
        s.start(std::vector<int>{ B, 5, E, 1, B }, B, E); CHECK(!s.answer && s.n == 0 && s.first(r));
        s.start(std::vector<int>{ B, 5, 6 }, B, E);       CHECK(!s.answer && s.n == 2 && s.first(r));
        s.start(std::vector<int>{ B, 5, 6, 7 }, B, E);    CHECK(!s.answer && s.n == 3 && !s.first(r));
    }
    {   // the bias: the default, never above the request's, an exact request stays exact
        CHECK((first_bias(r, { 0.20f, 0.30f }) == Bias{ 0.10f, 0.30f }));
        CHECK((first_bias(r, { 0.05f, 0.30f }) == Bias{ 0.05f, 0.30f }));
        CHECK((first_bias(r, { 0.0f, 0.0f }) == Bias{ 0.0f, 0.0f }));
        const Rule x = rule({ { "STRATA_THINK_FIRST", "9" }, { "STRATA_THINK_FIRST_BIAS", "0" }, { "STRATA_THINK_FIRST_BIAS_FILE", "0" } });
        CHECK((first_bias(x, { 0.20f, 0.30f }) == Bias{ 0.0f, 0.0f }));
        const Rule y = rule({ { "STRATA_THINK_FIRST", "9" }, { "STRATA_THINK_FIRST_BIAS", "-2" }, { "STRATA_THINK_FIRST_BIAS_FILE", "0.6" } });
        CHECK((first_bias(y, { 0.20f, 0.30f }) == Bias{ 0.0f, 0.30f }));
    }
    {   // the answer's bias by what the request named: the server at 0.10 / 0.30, its answers at 0.10 / 0
        const Bias cfg{ 0.10f, 0.30f }, own{ 0.10f, 0.0f };
        CHECK((answer_bias(cfg, false, false, own) == own));
        CHECK((answer_bias({ 0.10f, 0.30f }, true, false, own) == own));                      // the default, named: the same
        CHECK((answer_bias({ 0.20f, 0.30f }, true, false, own) == Bias{ 0.20f, 0.0f }));
        CHECK((answer_bias({ 0.10f, 0.05f }, false, true, own) == Bias{ 0.10f, 0.05f }));
        CHECK((answer_bias({ 0.50f, 0.30f }, true, true, own) == Bias{ 0.50f, 0.30f }));      // -fast
        CHECK((answer_bias({ 0.0f, 0.0f }, true, true, own) == Bias{ 0.0f, 0.0f }));          // 0 and -exact: the server sends both
        CHECK((answer_bias({ 0.0f, 0.0f }, true, true, { 0.10f, 0.10f }) == Bias{ 0.0f, 0.0f }));
    }
    std::printf("%s\n", bad ? "test_ds41_think_phase: FAILED" : "test_ds41_think_phase: all checks passed");
    return bad ? 1 : 0;
}
