#pragma once
// STRATA_FOCUS=<file> (default unset = off: no tensor, no graph node): a steering file that shortens the thinking.  For some
// layers it holds one vector, which is added to every token's attention output there (Ds41Dense::set_focus): the model's
// mean state over the last thinking tokens before </think> minus its mean state over the rest of the thinking, times a
// strength.  The method is Concept Country's (weight-space programming, Apache 2.0); adding the vector while the model runs,
// and the file format, follow Xolotl's Focus (MIT), so its files load here.  None comes with this engine.  IT CHANGES THE ANSWERS.
//   STRATA_FOCUS_STRENGTH=x   times this (0 to 2, default 1; 0 = loaded, but only for requests that ask); a request's own: GEN key focus=
//   STRATA_FOCUS2=<file>      a second file, same format, whose vectors are SUBTRACTED: the direction of "checking again after the
//                             answer is known".  Works alone or beside the first.  STRATA_FOCUS2_STRENGTH, GEN key focus2= as above
//   STRATA_FOCUS_CKPT=<id>    the model's checkpoint (1017, 1214), when its name does not say so (the launcher sets it)
// A file that does not fit is refused, and the model runs without it.  CPU only, header only (test_ds41_focus).
//
// File (little endian): "STR1", int32 n_embd, int32 n_layers, then per layer int32 on and, when on, n_embd float32.  It does
// not say which checkpoint it was made for: that is read from the file's name.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace ds41_focus {

constexpr float kMax = 2.0f;

// the strengths a state was computed with: a x (first file) is added, b x (second file) is subtracted.  Both must match for a reuse
struct Strength {
    float a = 0.0f, b = 0.0f;
    bool abl1214 = false; // independent cache namespace, never a steering strength
    Strength() = default;
    Strength(float a_, float b_ = 0.0f) : a(a_), b(b_) {}
};
inline bool operator==(const Strength & x, const Strength & y) { return x.a == y.a && x.b == y.b && x.abl1214 == y.abl1214; }
inline bool operator!=(const Strength & x, const Strength & y) { return !(x == y); }

// what one layer adds at strength s; plus / minus: the two files' vectors there, empty = none.  Without a second vector exactly a x plus
inline void mix(const std::vector<float> & plus, const std::vector<float> & minus, const Strength & s, std::vector<float> & out) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = plus.empty() ? 0.0f : s.a * plus[i];
    if (!minus.empty()) for (size_t i = 0; i < out.size(); ++i) out[i] -= s.b * minus[i];
}

struct File {
    std::vector<std::vector<float>> v;   // per layer; empty = nothing is added there
    int layers = 0;                      // how many have a vector
};

// "1214" / "1017" when the text names exactly one of them (as a whole number), else ""
inline std::string checkpoint_in(const std::string & s) {
    std::string found;
    for (const char * id : { "1017", "1214" }) {
        for (size_t at = s.find(id); at != std::string::npos; at = s.find(id, at + 1)) {
            auto digit = [&](size_t i) { return i < s.size() && s[i] >= '0' && s[i] <= '9'; };
            if ((at > 0 && digit(at - 1)) || digit(at + 4)) continue;
            if (!found.empty() && found != id) return "";
            found = id;
        }
    }
    return found;
}

// Optional 1214 ABL2 file. Little-endian, four orthonormal columns in row-major
// order followed by 81 identical scales. Reject other layouts before model allocation.
inline bool load_projection(const std::string & path, const std::string & model, std::vector<float> & q, float & scale) {
    if (checkpoint_in(std::filesystem::path(model).filename().string()) != "1214" ||
        checkpoint_in(std::filesystem::path(path).filename().string()) != "1214") return false;
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    int32_t shape[3];
    if (!in.read(magic, 4) || std::memcmp(magic, "ABL2", 4) ||
        !in.read(reinterpret_cast<char *>(shape), sizeof(shape)) ||
        shape[0] != 5120 || shape[1] != 4 || shape[2] != 40) return false;
    std::vector<float> rows(5120 * 4);
    float scales[81];
    if (!in.read(reinterpret_cast<char *>(rows.data()), rows.size() * sizeof(float)) ||
        !in.read(reinterpret_cast<char *>(scales), sizeof(scales)) || in.peek() != EOF) return false;
    for (float x : scales) if (!std::isfinite(x) || x != scales[0] || x <= 0 || x > 2) return false;
    for (int i = 0; i < 4; ++i) for (int j = 0; j <= i; ++j) {
        double dot = 0;
        for (int k = 0; k < 5120; ++k) dot += double(rows[4*k+i]) * rows[4*k+j];
        if (!std::isfinite(dot) || std::abs(dot - (i == j ? 1.0 : 0.0)) > 1e-5) return false;
    }
    q.resize(rows.size());
    for (int k = 0; k < 5120; ++k) for (int i = 0; i < 4; ++i) q[i*5120+k] = rows[4*k+i];
    scale = scales[0];
    return true;
}

// the model's checkpoint: what the launcher says, else the name inside the file, else the file's name
inline std::string model_checkpoint(const char * env, const std::string & inner, const std::string & path) {
    if (env && *env) return env;
    const std::string a = checkpoint_in(inner);
    return !a.empty() ? a : checkpoint_in(std::filesystem::path(path).filename().string());
}

// a strength in 0 .. kMax; false for anything else (text, nan, out of range)
inline bool strength(const char * e, float & out) {
    if (!e || !*e) return true;   // unset: as it was
    char * end = nullptr;
    const float x = std::strtof(e, &end);
    if (end == e || *end || !std::isfinite(x) || x < 0.0f || x > kMax) return false;
    out = x;
    return true;
}

inline bool load(const std::string & path, int64_t n_embd, int64_t n_layers, const std::string & model_ck, File & out, std::string & err) {
    out = File();
    std::error_code ec;
    const std::filesystem::path p(path);
    const uint64_t size = (uint64_t) std::filesystem::file_size(p, ec);
    if (ec) { err = "the file cannot be read"; return false; }
    // checked before a byte is allocated: a full file is the largest there is
    const uint64_t most = 12 + (uint64_t) n_layers * (4 + (uint64_t) n_embd * 4);
    if (size < 12 || size > most) { err = "its size does not fit this model (" + std::to_string(size) + " bytes)"; return false; }
    std::vector<char> b((size_t) size);
    std::ifstream f(p, std::ios::binary);
    if (!f.read(b.data(), (std::streamsize) b.size())) { err = "the file cannot be read"; return false; }
    size_t at = 0;
    auto i32 = [&] { int32_t x; std::memcpy(&x, b.data() + at, 4); at += 4; return x; };
    if (std::memcmp(b.data(), "STR1", 4) != 0) { err = "it is not a steering file (STR1)"; return false; }
    at = 4;
    const int32_t ne = i32(), nl = i32();
    if (ne != n_embd || nl != n_layers) {
        err = "it is for a model of " + std::to_string(nl) + " layers of " + std::to_string(ne) + " values, this one has " +
              std::to_string(n_layers) + " of " + std::to_string(n_embd);
        return false;
    }
    const std::string ck = checkpoint_in(p.filename().string());
    if (ck.empty()) { err = "its name does not say which checkpoint it is for (put 1214 or 1017 into it)"; return false; }
    if (model_ck.empty()) { err = "this model's checkpoint is not known (STRATA_FOCUS_CKPT names it)"; return false; }
    if (ck != model_ck) { err = "it was made for checkpoint " + ck + ", the model is " + model_ck; return false; }
    File r;
    r.v.resize((size_t) nl);
    for (int32_t l = 0; l < nl; ++l) {
        if (b.size() - at < 4) { err = "it ends inside layer " + std::to_string(l); return false; }
        const int32_t on = i32();
        if (on != 0 && on != 1) { err = "layer " + std::to_string(l) + " is damaged"; return false; }
        if (!on) continue;
        if (b.size() - at < (size_t) ne * 4) { err = "it ends inside layer " + std::to_string(l); return false; }
        auto & v = r.v[(size_t) l];
        v.resize((size_t) ne);
        std::memcpy(v.data(), b.data() + at, (size_t) ne * 4);
        at += (size_t) ne * 4;
        for (float x : v) if (!std::isfinite(x)) { err = "layer " + std::to_string(l) + " holds values that are not numbers"; return false; }
        ++r.layers;
    }
    if (at != b.size()) { err = "there is more in it than its layers"; return false; }
    if (r.layers == 0) { err = "no layer in it has a vector"; return false; }
    out = std::move(r);
    return true;
}

}  // namespace ds41_focus
