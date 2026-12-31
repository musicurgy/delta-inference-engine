// tools/v41/engine/ds41_attn_heads.hpp - STRATA_ATTN_HEADS: which prompt spans take the wider attention blocks.
//
// DeepSeek-V4.1's attention has 64 query heads on one K/V head.  ggml-cuda's 512-dim flash-attention kernel takes 8 heads a
// block, so it reads every query's key set 8 times.  STRATA_ATTN_HEADS=16 or 32 (default 8: off) reads it 4 or 2 times.  The
// sums are the same but run in another order, so the output differs by rounding (LOSSY).  The rules here keep that away
// from everything but the bulk of a prompt:
//   - only a layer-major prompt span of at least kMinRows columns - never a decode, verify, drafter or --prefill-chunk pass;
//   - never a span that reaches into the last kKeep tokens of the prompt.  With STRATA_ENC_BOUND=128 (the launcher's
//     setting) that is every span a resumed request replays, and the whole of the layers past the last kv source, so the
//     rows the answer starts from come from the same kernel as before.
// The choice depends only on the span and on where the prompt ends, so a resume that re-runs the spans a full read runs
// gets the same kernels.  One case needs help: a shorter prompt's last spans (8 heads) can lie before the resume point of a
// longer prompt that shares them, where a full read of the longer one takes the wider blocks: resume_point() steps back
// below them.
// Measuring: --ppl (without --ppl-step) and the server read prompts as layer-major spans; --score feeds its prompts token by
// token, so the switch does nothing there and a --score run says nothing about it.
// Header only, no ggml: test_ds41_attn_heads.cpp checks the rules against a model of the reads.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::v41::attn_heads {

constexpr int64_t kMinRows = 64;    ///< narrower spans keep 8 heads
constexpr int64_t kKeep    = 128;   ///< the prompt's last tokens keep 8 heads

/// STRATA_ATTN_HEADS' value: 16 or 32; 0 = off (unset, empty, 0, 8, or a value that is not one of them: `bad`)
inline int parse(const char * e, bool * bad = nullptr) {
    if (bad) *bad = false;
    if (!e || !*e || !std::strcmp(e, "0") || !std::strcmp(e, "8")) return 0;
    if (!std::strcmp(e, "16")) return 16;
    if (!std::strcmp(e, "32")) return 32;
    if (bad) *bad = true;
    return 0;
}

inline int from_env() {
    static const int heads = [] {
        const char * e = std::getenv("STRATA_ATTN_HEADS");
        bool bad = false;
        const int h = parse(e, &bad);
        if (bad) std::fprintf(stderr, "ds41: STRATA_ATTN_HEADS=%s ignored (8, 16 or 32)\n", e);
        if (h) std::fprintf(stderr, "ds41: STRATA_ATTN_HEADS=%d - prompt attention takes %d heads a block in spans of %lld+ rows, except a "
                                    "prompt's last %lld tokens (rounding differs from 8)\n", h, h, (long long) kMinRows, (long long) kKeep);
        return h;
    }();
    return heads;
}

/// The heads a block for a span of n rows whose last row is at position span_end - 1, in a prompt that ends before position
/// prompt_end (< 0: not known); 0 = ggml's own choice (8).
inline int for_span(int heads, int64_t n, int64_t span_end, int64_t prompt_end) {
    return heads > 8 && n >= kMinRows && prompt_end >= 0 && span_end <= prompt_end - kKeep ? heads : 0;
}

/// A resume at rs (on a sub-batch boundary, sb columns) inside a read of `kept` tokens: moved down by whole sub-batches until
/// no row below it belongs to the kept read's last kKeep tokens.  <= 0: nothing left to resume from.
inline int64_t resume_point(int heads, int64_t rs, int64_t kept, int64_t sb) {
    if (heads <= 8 || sb < 1) return rs;
    while (rs > 0 && rs > kept - kKeep) rs -= sb;
    return rs;
}

}   // namespace strata::v41::attn_heads
