// STRATA_KV_START=<positions>: the compressed KV and the indexer keys take card memory only for that much context at first and
// grow with the conversation (ds41_dense.cpp kv_grow; test_ds41_kvgrow.cpp).  Plain numbers: no device, no I/O.
//
// The tensors keep the size of the whole context and never move: they lie in one range of card addresses, of which only
// some chunks (2 MiB) are backed.  So growing copies nothing, and every built or captured graph stays valid.  A row that is
// not backed must never be touched - the card would fault and the engine end - hence `rows`, which every reader asks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ds41_kvgrow {

struct Table {
    int64_t ratio = 1;       // positions a row
    uint64_t row = 0;        // bytes a row
    int64_t rows = 0;        // rows in all; the last one is the spare row (open groups write it), always backed
    uint64_t at = 0;         // its place in the range
    uint64_t bytes() const { return row * (uint64_t) rows; }
};

/// The steps are powers of two from `start` up to the context: a pass reads its rows up to the next power of two.
inline int64_t step(int64_t need, int64_t start, int64_t ctx) {
    int64_t p = 1;
    while (p < start) p *= 2;
    while (p < need && p < ctx) p *= 2;
    return std::min(p, ctx);
}

/// Rows of a table that are backed for `positions` (one more than they fill: a copy of n positions takes n / ratio + 1).
inline int64_t rows(const Table & t, int64_t positions) { return std::min(t.rows, positions / std::max<int64_t>(1, t.ratio) + 1); }

/// Places the tables one after the other; returns the range's size.
inline uint64_t place(std::vector<Table> & ts, uint64_t align) {
    uint64_t at = 0;
    for (Table & t : ts) { t.at = at; at += (t.bytes() + align - 1) / align * align; }
    return at;
}

/// The chunks [first, last) that must be backed for `positions`, sorted and joined.
inline std::vector<std::pair<int64_t, int64_t>> chunks(const std::vector<Table> & ts, int64_t positions, uint64_t chunk) {
    std::vector<std::pair<int64_t, int64_t>> v, out;
    auto add = [&](uint64_t a, uint64_t b) { if (b > a) v.push_back({ (int64_t) (a / chunk), (int64_t) ((b + chunk - 1) / chunk) }); };
    for (const Table & t : ts) {
        add(t.at, t.at + (uint64_t) rows(t, positions) * t.row);
        if (t.rows > 0) add(t.at + (uint64_t) (t.rows - 1) * t.row, t.at + t.bytes());
    }
    std::sort(v.begin(), v.end());
    for (const auto & c : v) {
        if (!out.empty() && c.first <= out.back().second) out.back().second = std::max(out.back().second, c.second);
        else out.push_back(c);
    }
    return out;
}

/// How much of the n bytes at `off` of a table may be copied: up to the backed rows, or the spare row.
inline uint64_t fit(const Table & t, int64_t positions, uint64_t off, uint64_t n) {
    if (t.rows > 0 && off >= (uint64_t) (t.rows - 1) * t.row) return off < t.bytes() ? std::min(n, t.bytes() - off) : 0;
    const uint64_t end = (uint64_t) rows(t, positions) * t.row;
    return off < end ? std::min(n, end - off) : 0;
}

}  // namespace ds41_kvgrow
