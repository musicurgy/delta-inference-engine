// tools/v41/engine/ds41_switch_needs.hpp - which opt-in switches need which others, in one place.
//
// 12-27: STRATA_SHARED_PREFIX_FINE was off beside the launcher's STRATA_ATTN_HEADS=32, and its log line named three other
// switches.  Here a switch that is set but cannot act gets its true reason: the engine prints it at the start (report), and
// test_ds41_switch_needs.cpp asks the same questions with every default Start DeepSeek.bat sets.
// A new opt-in switch that depends on another setting belongs in off() and in kNames.
// Not seen here: what depends on a request or on the PC (a batch too wide for the kept cache, a drafter that does not load).
// Header only, no ggml.
#pragma once

#include "ds41_attn_heads.hpp"
#include "ds41_enc_cut.hpp"
#include "ds41_prefix_fine.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::v41::switch_needs {

inline constexpr const char * kNames[] = {
    "STRATA_SHARED_PREFIX_FINE", "STRATA_SHARED_PREFIX_TOP", "STRATA_COMMON_START", "STRATA_DSPARK_KEEP_WINDOW",
    "STRATA_CHUNK_CPU_SHARE", "STRATA_KEEP_COUNT", "STRATA_ENGRAM_READAHEAD",
};
constexpr int64_t kWindow = 128;     // the model's sliding window: STRATA_ENC_BOUND is raised to it
constexpr int64_t kSubBatch = 512;   // the launcher's sub-batch

/// Why the switch `name` does nothing in the environment get(name) -> const char * (nullptr: unset), or nullptr: it acts.
/// Asked for a switch that is set.
template <class Get> const char * off(const std::string & name, Get && get) {
    auto text = [&](const char * k) { const char * e = get(k); return std::string(e ? e : ""); };
    auto num = [&](const char * k) { return std::atoll(text(k).c_str()); };
    const std::string sp = text("STRATA_SHARED_PREFIX");
    const bool shared = sp.empty() ? !text("STRATA_PROMPT_DISK").empty() : sp[0] == '1';
    if (name == "STRATA_SHARED_PREFIX_FINE" || name == "STRATA_SHARED_PREFIX_TOP") {
        if (name == "STRATA_SHARED_PREFIX_TOP" && text("STRATA_SHARED_PREFIX_FINE").substr(0, 1) != "1") return "STRATA_SHARED_PREFIX_FINE is off";
        const int64_t bound = num("STRATA_ENC_BOUND");
        return prefix_fine::off(shared, true, bound, enc_cut::parse(text("STRATA_ENC_CUT_STEP").c_str(), kSubBatch),
                                attn_heads::parse(text("STRATA_ATTN_HEADS").c_str()), bound > 0 ? std::max(bound, kWindow) : 0, attn_heads::kKeep);
    }
    if (name == "STRATA_COMMON_START") return shared ? nullptr : "STRATA_SHARED_PREFIX is off";
    if (name == "STRATA_DSPARK_KEEP_WINDOW") return text("STRATA_SERVE_DSPARK").empty() ? "there is no drafter (STRATA_SERVE_DSPARK)" : nullptr;
    if (name == "STRATA_CHUNK_CPU_SHARE") return num("STRATA_CHUNK_CPU") > 0 ? nullptr : "STRATA_CHUNK_CPU is off";
    if (name == "STRATA_KEEP_COUNT") return text("STRATA_SERVE_KEEP_CACHE").substr(0, 1) == "1" ? nullptr : "STRATA_SERVE_KEEP_CACHE is off";
    return nullptr;   // STRATA_ENGRAM_READAHEAD needs nothing else
}

/// say(name, reason) for every switch of ours that is set (not empty, not 0) and does nothing.
template <class Get, class Say> void report(Get && get, Say && say) {
    for (const char * name : kNames) {
        const char * e = get(name);
        if (!e || !*e || *e == '0') continue;
        if (const char * why = off(name, get)) say(name, why);
    }
}

}   // namespace strata::v41::switch_needs
