// STRATA_SPLIT_LIVE: how many of a layer's missing experts are copied to the card and how many the processor works out
// (ds41_moe.cpp gpu_run_n_ex; test_ds41_split.cpp).  Plain arithmetic on measured speeds: no clock, no device, no I/O,
// so the same numbers always give the same answer.
#pragma once

#include <algorithm>
#include <cmath>

namespace ds41_split {

/// A measured cost, ms = fix + per_mb * MB: a decayed least-squares line, held to fix >= 0 and a positive slope.
/// The first kSeed samples are held back and go in together, none above 4 times their median: a stall among them would
/// otherwise be what every later sample is compared with.  Until then the line is 0.
constexpr int kSeed = 8;
struct Line {
    double s0 = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    double hmb[kSeed] = {}, hms[kSeed] = {};
    long n = 0;
    void add(double mb, double ms, double keep = 0.99) {
        if (!(mb > 0) || !(ms > 0) || !std::isfinite(mb) || !std::isfinite(ms)) return;
        if (n < kSeed) {
            hmb[n] = mb; hms[n] = ms;
            if (++n < kSeed) return;
            double r[kSeed];
            for (int i = 0; i < kSeed; ++i) r[i] = hms[i] / hmb[i];
            std::sort(r, r + kSeed);
            for (int i = 0; i < kSeed; ++i) put(hmb[i], std::min(hms[i], 4.0 * r[kSeed / 2 - 1] * hmb[i]), keep);
            return;
        }
        put(mb, std::min(ms, 4.0 * std::max(1e-6, at(mb))), keep);   // one stalled call must not move the line far
        ++n;
    }
    void put(double mb, double ms, double keep) {
        s0 = keep * s0 + 1; sx = keep * sx + mb; sy = keep * sy + ms; sxx = keep * sxx + mb * mb; sxy = keep * sxy + mb * ms;
    }
    double per_mb() const {
        if (!(sx > 0)) return 0;
        const double den = s0 * sxx - sx * sx, ratio = sy / sx;
        if (den <= 1e-6 * s0 * sxx) return ratio;                      // every call the same size: no line, the plain ratio
        const double b = (s0 * sxy - sx * sy) / den;
        return b > 0 && (sy - b * sx) >= 0 ? b : b > 0 ? sxy / sxx : ratio;   // a negative start: the line through zero
    }
    double fix() const { return s0 > 0 ? std::max(0.0, (sy - per_mb() * sx) / s0) : 0.0; }
    double at(double mb) const { return mb > 0 ? fix() + per_mb() * mb : 0.0; }
};

constexpr int  kRows = 8;           ///< the processor's line is kept per row count (its work grows with the rows)
constexpr long kMinBus = 32, kMinPool = 24;
constexpr long kDry = 200;          ///< so many choices in a row that left the processor nothing: its line is measured again

struct Speeds {
    Line bus;                       ///< a guessed expert's copy, alone on the bus (the card's clock)
    Line pool[kRows];               ///< the processor's part of a call with 1..8 rows
    double lead_ms = 0;             ///< from the choice to the processor's start (the card's launches go first)
    long lead_n = 0;
    long dry[kRows] = {};           ///< choices since the processor last had a part, per row count
    /// After each choice: with one to three experts missing all may be copied, and then nothing would ever correct a
    /// processor line that is too high.  After kDry of them the line is dropped: the fixed share, until it is measured.
    void chosen(int rows, bool pool_works) {
        if (rows < 1 || rows > kRows) return;
        long & d = dry[rows - 1];
        d = pool_works ? 0 : d + 1;
        if (d >= kDry) { pool[rows - 1] = Line(); d = 0; }
    }
    void add_lead(double ms) {
        if (!(ms >= 0) || !std::isfinite(ms)) return;
        ms = lead_n >= 8 ? std::min(ms, 4.0 * std::max(0.01, lead_ms)) : ms;
        lead_ms += (ms - lead_ms) / (double) std::min(64L, lead_n + 1);
        ++lead_n;
    }
    bool ready(int rows) const {
        return rows >= 1 && rows <= kRows && bus.n >= kMinBus && pool[rows - 1].n >= kMinPool && lead_n >= kMinPool;
    }
};

/// When the copies sent so far should be off the bus (a host clock in ms, given by the caller).  Only predictions move
/// the two times forward, so a bus line that is too high would push them ahead for ever; idle() takes them back.
struct Backlog {
    double guessed = 0, needed = 0;
    bool busy(double now) const { return std::max(guessed, needed) > now; }
    void idle(double now) { guessed = std::min(guessed, now); needed = std::min(needed, now); }   // the card says nothing is under way
    double rest(double now, bool guess_open) const { return std::max({ 0.0, needed - now, guess_open ? guessed - now : 0.0 }); }
    void add_guessed(double now, double ms) { guessed = std::max({ now, guessed, needed }) + ms; }
    void add_needed(double now, double rest_ms, double ms) { needed = now + rest_ms + ms; }
};
/// Whether the next guessed copy can be timed (nothing else on the bus).  streams_idle() asks the card; it is asked
/// while the bus line is young (the needed copies of those calls are not in the backlog) and when a copy should still
/// be under way.  In a steady run the backlog has run out and the card is not asked.
template <class Idle>
bool may_time(const Speeds & s, Backlog & b, double now, Idle streams_idle) {
    if (s.bus.n >= kMinBus && !b.busy(now)) return true;
    if (!streams_idle()) return false;
    b.idle(now);
    return true;
}

struct Call {
    int rows = 0;
    int eligible = 0;               ///< missing experts that either side can take
    double mb = 0;                  ///< the mean size of one of them
    double cpu_mb = 0;              ///< missing experts only the processor can take
    double bus_mb = 0;              ///< copies this call makes in any case (experts read from the drive)
    double bus_rest_ms = 0;         ///< copies already on the bus: the guessed one, and earlier ones not finished
    double pool_rest_ms = 0;        ///< STRATA_LATE: what the processor still has to do for the layer before
};

struct Choice {
    int copy = -1;                  ///< experts to copy; -1 = not measured yet, take the fixed share
    double card_ms = 0, pool_ms = 0;   ///< the finish predicted for each side
};

/// The number of copies for which the later of the two sides finishes first, held to 25-75% of the experts from four on
/// (the bounds are rounded outwards: with one to three missing, all or none may be copied).  Within 0.02 ms the larger number wins: a copied expert may stay on
/// the card for later passes.
inline Choice choose(const Speeds & s, const Call & c) {
    Choice best;
    if (c.eligible <= 0) { best.copy = 0; return best; }
    if (!s.ready(c.rows) || !(c.mb > 0)) return best;
    const int lo = c.eligible / 4, hi = (3 * c.eligible + 3) / 4;
    const Line & pool = s.pool[c.rows - 1];
    double at = 0;
    for (int k = lo; k <= hi; ++k) {
        const double b = c.bus_mb + k * c.mb, p = c.cpu_mb + (c.eligible - k) * c.mb;
        const double g = std::max(0.0, c.bus_rest_ms) + s.bus.at(b), h = p > 0 ? std::max(s.lead_ms, c.pool_rest_ms) + pool.at(p) : 0.0;
        const double t = std::max(g, h);
        if (best.copy < 0 || t <= at + 0.02) {
            at = best.copy < 0 ? t : std::min(at, t);
            best.copy = k; best.card_ms = g; best.pool_ms = h;
        }
    }
    return best;
}

}  // namespace ds41_split
