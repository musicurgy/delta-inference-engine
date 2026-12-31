#pragma once
// --focus-capture CASES --focus-out FILE [--focus-layers 20,22,24,26,28,30] (off by default: no tensor, no graph node): reads
// finished answers as prompts and writes, for token ranges of each, what a steering file is made from (ds41_focus.hpp): the mean,
// over a range's tokens, of what the attention adds to the state (before a steering vector) and of the state leaving the
// layer (the mean of its streams).  Nothing is generated.  Every row runs every layer: the options that leave rows out are off.
// CPU only, header only (test_ds41_focus).
//
// CASES: text, one answer a line, tabs between the fields: a name, the token ids (commas), then one or more ranges "from-to" (to
// is not in the range).  A range ends before the last token: that one is only there to be read.
// FILE (little endian): "FCP1", int32 n_embd, int32 n, n x int32 layer; then per answer: int32 length of the name, the name,
// int32 ranges, and per range: int32 from, int32 to, per layer n_embd float32 (attention output), n_embd float32 (state).
// Written an answer at a time: after a stop the finished ones are whole.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace ds41_focus {

struct CaptureCase {
    std::string name;
    std::vector<int> ids;
    std::vector<std::pair<int, int>> ranges;
};

// comma-separated numbers 0 .. below - 1; false for anything else
inline bool capture_numbers(const std::string & s, int64_t below, std::vector<int> & out) {
    out.clear();
    const char * p = s.c_str();
    while (*p >= '0' && *p <= '9') {
        char * end = nullptr;
        const long long x = std::strtoll(p, &end, 10);
        if (x >= below) return false;
        out.push_back((int) x);
        if (!*end) return true;
        if (*end != ',') return false;
        p = end + 1;
    }
    return false;
}

inline bool capture_case(std::string line, CaptureCase & out, std::string & err) {
    out = CaptureCase();
    while (!line.empty() && line.back() == '\r') line.pop_back();
    std::vector<std::string> f(1);
    for (char c : line) { if (c == '\t') f.emplace_back(); else f.back() += c; }
    if (f.size() < 3 || f[0].empty()) { err = "a name, token ids and a range are needed"; return false; }
    out.name = f[0];
    if (!capture_numbers(f[1], INT32_MAX, out.ids)) { err = out.name + ": its token ids are not numbers"; return false; }
    for (size_t i = 2; i < f.size(); ++i) {
        const size_t dash = f[i].find('-');
        std::vector<int> a, b;
        if (dash == std::string::npos || !capture_numbers(f[i].substr(0, dash), INT32_MAX, a) ||
            !capture_numbers(f[i].substr(dash + 1), INT32_MAX, b) || a.size() != 1 || b.size() != 1) {
            err = out.name + ": '" + f[i] + "' is not a range";
            return false;
        }
        if (a[0] >= b[0] || (size_t) b[0] >= out.ids.size()) {
            err = out.name + ": the range " + f[i] + " is empty or does not end before the last token";
            return false;
        }
        out.ranges.push_back({ a[0], b[0] });
    }
    return true;
}

inline bool capture_cases(const std::string & path, std::vector<CaptureCase> & out, std::string & err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line == "\r") continue;
        out.emplace_back();
        if (!capture_case(line, out.back(), err)) return false;
    }
    if (out.empty()) { err = path + " holds no answer"; return false; }
    return true;
}

class Capture {
public:
    std::vector<int> layers;

    void open(std::ostream & f, int64_t n_embd, const std::vector<int> & ls) {
        D_ = (size_t) n_embd;
        layers = ls;
        f.write("FCP1", 4);
        i32(f, (int32_t) n_embd);
        i32(f, (int32_t) ls.size());
        for (int l : ls) i32(f, l);
        f.flush();
    }
    void begin(const CaptureCase & c) {
        c_ = c;
        for (int k = 0; k < 2; ++k) {
            sum_[k].assign(c.ranges.size() * layers.size() * D_, 0.0);
            got_[k].assign(c.ranges.size() * layers.size(), 0);
        }
    }
    // does layer l need rows of the positions [pos, pos + n)?
    bool wants(int l, int64_t pos, int n) const {
        if (std::find(layers.begin(), layers.end(), l) == layers.end()) return false;
        for (const auto & r : c_.ranges) if (pos < r.second && pos + n > r.first) return true;
        return false;
    }
    // n rows from position pos on: the attention output [n][n_embd], the state [n][streams][n_embd]
    void attn(int l, int64_t pos, int n, const float * x) { add(0, l, pos, n, 1, x); }
    void state(int l, int64_t pos, int n, int streams, const float * x) { add(1, l, pos, n, streams, x); }

    // false when a row is missing or came twice: nothing is written then
    bool end(std::ostream & f, std::string & err) {
        for (int k = 0; k < 2; ++k)
            for (size_t i = 0; i < got_[k].size(); ++i) {
                const auto & r = c_.ranges[i / layers.size()];
                if (got_[k][i] == r.second - r.first) continue;
                err = c_.name + ": layer " + std::to_string(layers[i % layers.size()]) + (k ? " state: " : " attention: ") +
                      std::to_string(got_[k][i]) + " of the " + std::to_string(r.second - r.first) + " tokens from " + std::to_string(r.first) + " on";
                return false;
            }
        i32(f, (int32_t) c_.name.size());
        f.write(c_.name.data(), (std::streamsize) c_.name.size());
        i32(f, (int32_t) c_.ranges.size());
        std::vector<float> m(D_);
        for (size_t r = 0; r < c_.ranges.size(); ++r) {
            i32(f, c_.ranges[r].first);
            i32(f, c_.ranges[r].second);
            for (size_t l = 0; l < layers.size(); ++l)
                for (int k = 0; k < 2; ++k) {
                    const double * s = sum_[k].data() + (r * layers.size() + l) * D_;
                    for (size_t d = 0; d < D_; ++d) m[d] = (float) (s[d] / (c_.ranges[r].second - c_.ranges[r].first));
                    f.write((const char *) m.data(), (std::streamsize) (D_ * 4));
                }
        }
        f.flush();
        if (!f) { err = "the file could not be written"; return false; }
        return true;
    }

private:
    static void i32(std::ostream & f, int32_t x) { f.write((const char *) &x, 4); }
    void add(int k, int l, int64_t pos, int n, int streams, const float * x) {
        const size_t li = (size_t) (std::find(layers.begin(), layers.end(), l) - layers.begin());
        if (li == layers.size()) return;
        for (size_t r = 0; r < c_.ranges.size(); ++r) {
            const int64_t a = std::max<int64_t>(pos, c_.ranges[r].first), b = std::min<int64_t>(pos + n, c_.ranges[r].second);
            double * s = sum_[k].data() + (r * layers.size() + li) * D_;
            for (int64_t t = a; t < b; ++t)
                for (int h = 0; h < streams; ++h) {
                    const float * v = x + ((size_t) (t - pos) * (size_t) streams + (size_t) h) * D_;
                    for (size_t d = 0; d < D_; ++d) s[d] += (double) v[d] / streams;
                }
            if (b > a) got_[k][r * layers.size() + li] += b - a;
        }
    }
    size_t D_ = 0;
    CaptureCase c_;
    std::vector<double> sum_[2];    // attention output, state: [range][layer][n_embd]
    std::vector<int64_t> got_[2];   // rows added: [range][layer]
};

}  // namespace ds41_focus
