// test_ds41_switch_needs - every opt-in switch of ours acts beside ALL the defaults Start DeepSeek.bat sets (ds41_switch_needs.hpp).
//   test_ds41_switch_needs [launcher.bat]        CPU only, header only
#include "ds41_switch_needs.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <string>

using namespace strata::v41;
using Env = std::map<std::string, std::string>;

static int n_ok = 0, n_bad = 0;
static void check(const std::string & name, bool ok, const char * why = nullptr) {
    if (ok) { ++n_ok; return; }
    ++n_bad;
    std::printf("FAIL %s%s%s\n", name.c_str(), why ? ": " : "", why ? why : "");
}

/// The launcher's values: the first value a line gives a name ("if not defined X set X=v" counts too), as serve/test_launcher_knobs.py.
static Env launcher(const char * path) {
    Env out;
    std::ifstream f(path, std::ios::binary);
    const std::regex re("^\\s*(?:if not defined \\w+ )?set \"?((?:STRATA|DS41)_\\w+)=([^\"]*)\"?\\s*$");
    for (std::string l; std::getline(f, l); ) {
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
        std::smatch m;
        if (std::regex_match(l, m, re)) out.emplace(m[1].str(), m[2].str());
    }
    return out;
}

static const char * why(const std::string & name, const Env & env) {
    return switch_needs::off(name, [&](const char * k) { const auto it = env.find(k); return it == env.end() ? (const char *) nullptr : it->second.c_str(); });
}

int main(int argc, char ** argv) {
    std::string here = __FILE__;                   // <repo>/tools/v41/engine/this file
    const size_t cut = here.find_last_of("/\\");
    here = (cut == std::string::npos ? std::string(".") : here.substr(0, cut)) + "/../../../Start DeepSeek.bat";
    const char * path = argc > 1 ? argv[1] : here.c_str();
    Env env = launcher(path);
    check("the launcher was read (its defaults are there)", env.size() > 60 && env["STRATA_ATTN_HEADS"] == "32" && env["STRATA_ENC_CUT_STEP"] == "64" &&
          env["STRATA_SHARED_PREFIX"] == "1" && env["STRATA_CHUNK_CPU"] == "3", path);
    if (n_bad) return 1;
    env["STRATA_SERVE_DSPARK"] = "drafter.gguf";   // the launcher fills it in from the checkpoint's files

    for (const char * name : switch_needs::kNames) {
        Env e = env;
        e[name] = "1";
        if (!std::strcmp(name, "STRATA_SHARED_PREFIX_TOP")) e["STRATA_SHARED_PREFIX_FINE"] = "1";   // documented: it needs that one
        const char * w = why(name, e);
        check(std::string(name) + " acts beside the launcher's defaults", !w, w);
    }
    Env all = env;                                 // all at once
    for (const char * name : switch_needs::kNames) all[name] = "1";
    int said = 0;
    switch_needs::report([&](const char * k) { const auto it = all.find(k); return it == all.end() ? (const char *) nullptr : it->second.c_str(); },
                         [&](const char * name, const char * w) { ++said; std::printf("  %s: %s\n", name, w); });
    check("all together: nothing to report", said == 0);

    // the control: without what it needs each one says so, and names the right switch
    struct Case { const char * name, * missing, * value; };
    const Case cases[] = {
        { "STRATA_SHARED_PREFIX_FINE", "STRATA_SHARED_PREFIX", "0" },     { "STRATA_SHARED_PREFIX_FINE", "STRATA_ENC_BOUND", "0" },
        { "STRATA_SHARED_PREFIX_FINE", "STRATA_ENC_CUT_STEP", "0" },      { "STRATA_SHARED_PREFIX_TOP", "STRATA_SHARED_PREFIX_FINE", "0" },
        { "STRATA_SHARED_PREFIX_TOP", "STRATA_ENC_CUT_STEP", "0" },       { "STRATA_COMMON_START", "STRATA_SHARED_PREFIX", "0" },
        { "STRATA_DSPARK_KEEP_WINDOW", "STRATA_SERVE_DSPARK", "" },       { "STRATA_CHUNK_CPU_SHARE", "STRATA_CHUNK_CPU", "0" },
        { "STRATA_KEEP_COUNT", "STRATA_SERVE_KEEP_CACHE", "0" },
    };
    for (const Case & c : cases) {
        Env e = all;
        e[c.missing] = c.value;
        const char * w = why(c.name, e);
        check(std::string(c.name) + " names " + c.missing, w && std::strstr(w, c.missing), w ? w : "no reason given");
    }
    for (const char * heads : { "0", "8", "16", "32" }) {
        Env e = all;
        e["STRATA_ATTN_HEADS"] = heads;
        check(std::string("the finer points with STRATA_ATTN_HEADS=") + heads, !why("STRATA_SHARED_PREFIX_FINE", e));
    }
    check("too short a replay for the wide blocks is named", prefix_fine::off(true, true, 64, 64, 32, 64, 128) && !prefix_fine::off(true, true, 64, 64, 0, 64, 128));
    std::printf("test_ds41_switch_needs: %d ok, %d FAILED (%zu launcher values)\n", n_ok, n_bad, env.size());
    return n_bad ? 1 : 0;
}
