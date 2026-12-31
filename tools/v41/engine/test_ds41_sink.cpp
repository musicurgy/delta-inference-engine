// test_ds41_sink - the rules of STRATA_SINK_REPAIR (ds41_sink.hpp).  CPU only.
#include "ds41_sink.hpp"

#include <cstdio>
#include <limits>
#include <map>

using namespace ds41_sink;

static int bad = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

static Repair rep(const std::map<std::string, std::string> & m) {
    return Repair::read([&](const char * k) { auto it = m.find(k); return it == m.end() ? (const char *) nullptr : it->second.c_str(); });
}

int main() {
    // the switch
    CHECK(!rep({}).on());
    CHECK(!rep({ { "STRATA_SINK_REPAIR", "0" } }).on());
    CHECK(!rep({ { "STRATA_SINK_REPAIR", "x" } }).on());
    CHECK(!rep({ { "STRATA_SINK_REPAIR_FLAT", "0.5" } }).on());
    CHECK(rep({ { "STRATA_SINK_REPAIR", "8000" } }).limit == 8000 && rep({ { "STRATA_SINK_REPAIR", "8000" } }).flat == 0.25);
    CHECK(rep({ { "STRATA_SINK_REPAIR", "8000" }, { "STRATA_SINK_REPAIR_FLAT", "7" } }).flat == 0.25);

    // the prompt's guard: only together with the reply's
    auto pg = [](const char * g, const char * p) { return prompt_set([&](const char * k) { return std::string(k) == "STRATA_SINK_GUARD" ? g : p; }); };
    CHECK(!pg(nullptr, nullptr) && !pg("1", nullptr) && !pg(nullptr, "1") && !pg("0", "1") && !pg("1", "0") && pg("1", "1"));

    // the guard inside the thinking: on unless it is switched off
    auto tg = [](const char * v) { return think_set([&](const char * k) { return std::string(k) == "STRATA_SINK_GUARD_THINK" ? v : (const char *) nullptr; }); };
    CHECK(tg(nullptr) && tg("") && tg("1") && !tg("0"));

    // the table
    Experts x;
    CHECK(parse("15:355;29:18/243", 40, 384, x) && x == Experts({ { 15, 355 }, { 29, 18 }, { 29, 243 } }));
    CHECK(parse("29:243/18/18;15:355;", 40, 384, x) && x.size() == 3 && x[0].first == 15);
    for (const char * s : { "", "15", "15:", ":3", "15:384", "40:1", "15:3 ;16:1", "15:3/", "a:1", "15:3,16:1", "-1:3", "15:9999999999" })
        CHECK(!parse(s, 40, 384, x) && x.empty());
    const Experts b = bos_sinks_1214();
    CHECK(b.size() == 22 && std::is_sorted(b.begin(), b.end()));
    int layers = 0;
    for (size_t i = 0; i < b.size(); ++i) layers += i == 0 || b[i].first != b[i - 1].first;
    CHECK(layers == 19);
    // the same list in Unsloth's own spelling
    CHECK(parse("15:355;16:3;18:147;20:180;21:320;22:121;23:268;24:339;25:244;26:170;27:223;28:7;29:18/243;30:50;31:370;"
                "33:332;34:344;35:282/316/364;37:290", 40, 384, x) && x == b);

    // the bias overlay: only this layer's experts, the rest as it was; an empty row = zeros
    std::vector<float> rb(384, 0.1f);
    std::vector<float> w = without(rb, b, 29, 384);
    int changed = 0;
    for (int e = 0; e < 384; ++e) changed += w[(size_t) e] != rb[(size_t) e];
    CHECK(changed == 2 && w[18] == -1e4f && w[243] == -1e4f);
    CHECK(without(rb, b, 17, 384) == rb);
    w = without({}, b, 15, 384);
    CHECK(w.size() == 384 && w[355] == -1e4f && w[0] == 0.0f);

    // the decision
    const Repair r = rep({ { "STRATA_SINK_REPAIR", "8000" } });
    std::vector<float> flat(1000, 0.0f), sure(1000, 0.0f), mid(1000, -30.0f);
    flat[7] = 4.0f;    // ~5%
    sure[7] = 20.0f;   // ~100%
    mid[7] = mid[8] = 0.0f;   // 50 / 50: an ordinary choice between two words
    CHECK(std::fabs(top_prob(flat.data(), 1000) - std::exp(4.0) / (std::exp(4.0) + 999)) < 1e-9);
    CHECK(std::fabs(top_prob(mid.data(), 1000) - 0.5) < 1e-6);
    CHECK(r.lost(39700, 85000, flat.data(), 1000));
    CHECK(r.lost(11060, 0, flat.data(), 1000));
    CHECK(!r.lost(28050, 85000, sure.data(), 1000));   // "First 15 min": a high value, a good row
    CHECK(!r.lost(28050, 85000, mid.data(), 1000));
    CHECK(!r.lost(400, 85000, flat.data(), 1000));     // a flat row is normal after an ordinary token
    CHECK(!r.lost(-1, 85000, flat.data(), 1000));      // not captured
    CHECK(r.lost(95000, 85000, sure.data(), 1000));    // over the old limit: always run again
    CHECK(!r.lost(95000, 0, sure.data(), 1000));
    CHECK(!rep({}).lost(95000, 85000, flat.data(), 1000));
    // NaN / inf logits do not count
    std::vector<float> n(4, std::numeric_limits<float>::quiet_NaN());
    CHECK(top_prob(n.data(), 4) == 0.0);
    n[2] = 1.0f; n[3] = std::numeric_limits<float>::infinity();
    int best = -1;
    CHECK(top_prob(n.data(), 4, &best) == 1.0 && best == 2);

    // whether this run can repair at all: the switches and the list, nothing of a request
    CHECK(rep({ { "STRATA_SINK_REPAIR", "8000" } }).usable(bos_sinks_1214(), false));
    CHECK(!rep({ { "STRATA_SINK_REPAIR", "8000" } }).usable(bos_sinks_1214(), true));
    CHECK(!rep({ { "STRATA_SINK_REPAIR", "8000" } }).usable({}, false) && !rep({}).usable(bos_sinks_1214(), false));

    std::printf(bad ? "%d FAILED\n" : "test_ds41_sink: ok\n", bad);
    return bad ? 1 : 0;
}
