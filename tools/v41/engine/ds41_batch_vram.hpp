// The VRAM a layer-major prompt batch needs, as plain functions: the serve loop sizes the batch's width from the free
// VRAM with fit(), and what a kept expert cache gives up for the batch is checked against the SAME rule, so a turn that
// can run in one batch does.  The constants' measurements are at the width's call site (ds41_generate.cpp).
// Shared with test_ds41_batch_vram.cpp; no tensors here.
#pragma once

#include <algorithm>
#include <cstdint>

namespace ds41_batch_vram {

constexpr double kGiB = 1073741824.0, kMiB = 1048576.0;
constexpr double kLineGib = 4.3;   // the fixed part of the line

struct Rule {
    double mib_line = 0.95;     // MiB a column, the line
    double gib_line = kLineGib; // its fixed part (a kept cache may count it: kept_rule)
    double mib_graph = 0.78;    // MiB a column besides the pass graph
    double gib_graph = 2.5;     // the fixed part besides the pass graph
    bool graph = true;          // the pass-graph term counts (STRATA_PB_GRAPH)
    double graph_bytes = 0;     // this context's pass graph
    double margin = 0;          // bytes kept free
};

inline int columns(double room, double mib) { return (int) std::max<int64_t>(2, (int64_t) (room / (mib * kMiB))); }

/// The columns `free` bytes hold by the line, and by the pass-graph term (the line's when that is off).
inline int fit_line(const Rule & r, double free) { return columns(free - r.margin - r.gib_line * kGiB, r.mib_line); }
inline int fit_graph(const Rule & r, double free) {
    return r.graph ? columns(free - r.margin - r.gib_graph * kGiB - r.graph_bytes, r.mib_graph) : fit_line(r, free);
}
inline int fit(const Rule & r, double free) { return std::min(fit_line(r, free), fit_graph(r, free)); }

/// The free bytes at which fit() gives at least b columns (1 MiB over the exact figure: fit() rounds down).
inline double need(const Rule & r, int b) {
    double n = r.gib_line * kGiB + r.mib_line * kMiB * (double) b;
    if (r.graph) n = std::max(n, r.gib_graph * kGiB + r.graph_bytes + r.mib_graph * kMiB * (double) b);
    return n + r.margin + kMiB;
}

/// STRATA_KEEP_COUNT: the rule of a batch beside the kept cache from what this build allocates - the two stage halves, the MMQ scratch, the
/// pass graph (never taken under 0.6 GiB) and 0.1 GiB, then 0.85 MiB a row (traced: 0.77, on 383 to 6,076 rows) - with at least 1 GiB
/// left free at the batch's lowest point.  The traces ran with STRATA_CHUNK_CPU: its rows on the card (0.094 MiB a row) are in the
/// 0.77, not missing from it.  `today` stays where it asks for less: this never takes more of the cache away.
constexpr double kKeptFree = 1.0 * kGiB;
inline Rule kept_rule(const Rule & today, int b, double stage_bytes, double mmq_bytes, double graph_bytes) {
    Rule r = today;
    r.gib_line = (stage_bytes + mmq_bytes + std::max(0.6 * kGiB, graph_bytes)) / kGiB + 0.1;
    r.mib_line = 0.85;
    r.graph = false;   // (it is in the line)
    r.margin = std::max(today.margin, kKeptFree);
    return need(r, b) < need(today, b) ? r : today;
}

/// How a feed of n rows is cut into batches of at most `cap` columns (feed() in ds41_generate.cpp, without its retries).
struct Cut {
    int sub = 512;              // the sub-batch size
    bool wide = false;          // STRATA_WIDE_PROMPT columns: a batch that is not the last ends on a sub-batch boundary ...
    int64_t replay = 0;         // ... and before the rows the replay window runs through every layer (0 = no enc-skip)
    bool seed = false;          // the drafter's window is read off the last batch: it is never a single row
};
inline int batches(const Cut & c, int n, int cap) {
    int k = 0;
    cap = std::max(2, cap);
    for (int at = 0; at < n; ++k) {
        const int left = n - at;
        int b = std::min(cap, left);
        if (c.wide && b < left) {
            b = std::max(c.sub, b / c.sub * c.sub);
            if (c.replay > 0 && left - b < c.replay && cap >= c.replay + c.sub) {
                const int b2 = (int) ((left - c.replay) / c.sub * c.sub);
                if (b2 >= c.sub) b = b2;
            }
        }
        if (c.seed && left - b == 1 && b > 2) --b;
        at += b;
    }
    return k;
}

/// STRATA_SERVE_DSPARK_KEEP: may the drafter stay on the card for an n-row batch?  `with` / `without` = the columns that fit
/// with it loaded and with its memory freed, pb = the largest batch allowed, spare = columns kept unused beside the batch.
///   mode 1: yes when the whole turn fits one batch beside it - the batch is then the same one either way
///   mode 2: also when freeing it would not save a batch (the cuts can then lie elsewhere)
inline bool keep_drafter(const Cut & c, int mode, int n, int pb, int with, int without, int spare) {
    const int w = with - std::max(0, spare);
    if (mode <= 0 || pb <= 1 || w < c.sub) return false;
    if (w >= n && pb >= n) return true;
    return mode >= 2 && batches(c, n, std::min(pb, w)) <= batches(c, n, std::min(pb, std::max(c.sub, without)));
}

}  // namespace ds41_batch_vram
