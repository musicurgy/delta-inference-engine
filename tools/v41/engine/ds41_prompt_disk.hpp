// tools/v41/engine/ds41_prompt_disk.hpp - STRATA_PROMPT_DISK=<folder> (serve; default off: none of this runs): the restore
// points of the shared-prefix pool (STRATA_SHARED_PREFIX: the state near the end of a prompt's system + tools block) also
// go to files, so the first request after an engine restart that starts with a saved block loads it instead of reading it.
//
// PRIVACY: a file holds the prompt's token ids (= its text) and the model's state for it, unencrypted.  Nothing is written
// unless the user names a folder.  With enc-skip the window rings of the layers past the last kv source are the live ones
// (take_prefix_capture): masked on a resume, but they can hold rows of the conversation before, so the file does too.
// Remove the data by deleting the folder's *.spd and *.part files (at any time, the engine may run),
// or start once with STRATA_PROMPT_DISK_GIB=0, which deletes them and writes none.
//
// A file is <n>-<key>.spd: n = the prefix's tokens, key = hash(identity, the n token ids).  The identity (identity()
// below) covers the format version, the model files, the engine build, the command line, the switches in the environment,
// the Engram files, ctx / batch sizes and the state tensors' layout.  Any change is another key, so the file is not found
// and the prompt is read as usual.  A load also checks the header, every token id, that each row fits its tensor, and a
// checksum over the whole payload; a file that fails is deleted and the prompt is read.  Writes go to a .part file, are
// flushed to the disk, and are renamed when complete.  They run on their own thread and never fail a request.
//
// This header knows nothing of the engine (the state is a list of rows), so test_ds41_prompt_disk.cpp covers it alone.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ds41pd {

namespace fs = std::filesystem;

static constexpr uint32_t kVersion = 1;   // of the file format AND of what the rows mean: raise it when either changes
static constexpr char kMagic[8] = { 'S', 'T', 'R', 'A', 'T', 'A', 'P', 'D' };

// 64-bit streaming hash (8-byte words, multiply-rotate): checksums and keys.  Not cryptographic: it finds damage and
// changed settings, it does not stop someone who can write to the folder.
struct Hasher {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    uint8_t pend[8] = {};
    size_t np = 0;
    uint64_t total = 0;
    void word(uint64_t w) {
        w *= 0x87C37B91114253D5ull; w = (w << 31) | (w >> 33); w *= 0x4CF5AD432745937Full;
        h ^= w; h = (h << 27) | (h >> 37); h = h * 5 + 0x52DCE729ull;
    }
    void add(const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        total += n;
        while (n && np) { pend[np++] = *b++; --n; if (np == 8) { uint64_t w; std::memcpy(&w, pend, 8); word(w); np = 0; } }
        while (n >= 8) { uint64_t w; std::memcpy(&w, b, 8); word(w); b += 8; n -= 8; }
        while (n) { pend[np++] = *b++; --n; }
    }
    void add_u64(uint64_t v) { add(&v, 8); }
    void add_str(const std::string & s) { add_u64(s.size()); add(s.data(), s.size()); }
    uint64_t done() const {
        Hasher c = *this;
        uint64_t w = 0;
        if (c.np) { std::memcpy(&w, c.pend, c.np); c.word(w ^ 0xA5); }
        uint64_t x = c.h ^ c.total;
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ull; x ^= x >> 33;
        return x;
    }
};

// ---- the state, as rows named by (layer, role) - Ds41Dense maps those to its tensors
struct RowView { uint32_t layer, role; uint64_t off; const uint8_t * data; uint64_t size; };   // to write
struct Row { uint32_t layer = 0, role = 0; uint64_t off = 0; std::vector<uint8_t> b; };         // as read
struct State { int64_t floor = -1; int prompt_batch = 0; std::vector<Row> rows; };

#pragma pack(push, 1)
struct Header {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t ident;
    uint64_t key;
    int64_t n_tokens;
    int64_t floor;
    int32_t prompt_batch;   // the read's prompt batch width when it was saved (information: logged on load)
    uint32_t n_rows;
    uint64_t payload_bytes;
    uint64_t payload_sum;   // Hasher over everything after the header
    uint64_t header_sum;    // Hasher over the fields above
};
struct RowHeader { uint32_t layer, role; uint64_t off, size; };
#pragma pack(pop)

inline uint64_t header_sum(const Header & h) {
    Hasher x;
    x.add(&h, offsetof(Header, header_sum));
    return x.done();
}

inline std::FILE * fopen_path(const fs::path & p, bool write) {
#ifdef _WIN32
    return _wfopen(p.c_str(), write ? L"wb" : L"rb");
#else
    if (!write) return std::fopen(p.c_str(), "rb");
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);   // the user's prompts: for this user only
    return fd < 0 ? nullptr : ::fdopen(fd, "wb");
#endif
}

struct FileClose { void operator()(std::FILE * f) const { if (f) std::fclose(f); } };
using File = std::unique_ptr<std::FILE, FileClose>;

// f(entry) for each file of a folder; errors (a folder that is gone, a file deleted meanwhile) end it quietly
template <class F> inline void each_file(const fs::path & dir, F && f) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (it->is_regular_file(e2) && !e2) f(*it);
    }
}

// <n>-<16 hex digits>.spd, exactly: nothing else in the folder is ever counted, read or deleted
inline bool spd_name(const std::string & n, int64_t * len) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || dash > 12 || n.size() != dash + 21 || n.compare(n.size() - 4, 4, ".spd") != 0) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < dash + 17; ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    if (len) *len = std::atoll(n.substr(0, dash).c_str());
    return true;
}
// <a name as above>.<pid>.part: a write that has not finished
inline bool part_name(const std::string & n) {
    const size_t at = n.find(".spd.");
    return at != std::string::npos && spd_name(n.substr(0, at + 4), nullptr) && n.size() > 5 && n.compare(n.size() - 5, 5, ".part") == 0;
}
inline std::string name_of(const fs::path & p) {   // (path::string() throws on a name the code page cannot hold)
    try { return p.filename().string(); } catch (const std::exception &) { return std::string(); }
}

// a folder as the user typed it: without blanks and quotes around it ("set X=D:\a " keeps the blank)
inline std::string clean_dir(const char * e) {
    std::string s = e ? e : "";
    const char * junk = " \t\r\n\"";
    const size_t a = s.find_first_not_of(junk);
    return a == std::string::npos ? std::string() : s.substr(a, s.find_last_not_of(junk) - a + 1);
}

// a size in GiB; anything that is not a number >= 0 is the default (a typo must not read as 0, which deletes the files)
inline double parse_gib(const char * e, double def) {
    const std::string s = clean_dir(e);
    if (s.empty()) return def;
    char * end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    return end && *end == 0 && v >= 0 && v < 1e6 ? v : def;
}

// ---- what a saved state depends on besides its tokens
struct IdentIn {
    std::string model;                 // -m; its sibling shards are found beside it
    fs::path exe;                      // this program
    std::string build;                 // its compile time
    std::vector<std::string> args;     // the command line without the program's name
    std::vector<std::string> env;      // "NAME=value", all of them; identity() picks
    std::vector<std::string> engram;   // --engram's entries (a .gguf file, or folders of shards)
    uint64_t layout = 0;               // Ds41Dense::layout_digest()
    int64_t ctx = 0, sub_batch = 0, prompt_batch = 0;
};

// Whether an environment variable is part of the identity.  Every engine switch is, known here or not (a needless miss
// costs one read, a wrong hit a wrong answer), except the ones listed: sizes and folders of the host-memory caches, where
// experts are kept (it changes from request to request in a running engine too), logs, priorities, and keys / settings of
// the server alone.
inline bool ident_var(const std::string & s) {
    auto pre = [&](const char * p) { return s.rfind(p, 0) == 0; };
    if (!(pre("STRATA_") || pre("DS41_") || pre("GGML_") || pre("CUDA_"))) return false;
    for (const char * p : { "STRATA_PROMPT_DISK", "STRATA_SHARED_PREFIX", "STRATA_SERVE_CACHE_", "STRATA_SERVE_PARK", "STRATA_ARENA_PIN_GIB=",
                            "STRATA_TEXT_LOG=", "DS41_PRIORITY=", "DS41_CACHE_SLOTS=", "STRATA_SERVE_SEED=", "STRATA_API_KEY",
                            "STRATA_ALLOW", "STRATA_DEBUG=", "STRATA_REQUEST_LINES=", "STRATA_HTTP_" })
        if (pre(p)) return false;
    return true;
}

// a file by path, size and time; `sample`: and by 17 pieces of 4 KiB spread over it (the model's shards: two checkpoints
// of one quantization have the same sizes)
inline bool add_file(Hasher & h, const fs::path & p, bool sample = false) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) { h.add_u64(0); return false; }
    const uint64_t sz = (uint64_t) fs::file_size(p, ec);
    const std::u8string name = p.lexically_normal().generic_u8string();
    h.add_str(std::string(name.begin(), name.end()));
    h.add_u64(sz);
    h.add_u64((uint64_t) fs::last_write_time(p, ec).time_since_epoch().count());
    if (!sample) return true;
    File f(fopen_path(p, false));
    if (!f) { h.add_u64(1); return true; }
    char b[4096];
    for (uint64_t i = 0; i <= 16; ++i) {
        const uint64_t at = sz > sizeof(b) ? (sz - sizeof(b)) / 16 * i : 0;
#ifdef _WIN32
        if (_fseeki64(f.get(), (long long) at, SEEK_SET) != 0) break;
#else
        if (fseeko(f.get(), (off_t) at, SEEK_SET) != 0) break;
#endif
        h.add(b, std::fread(b, 1, sizeof(b), f.get()));
    }
    return true;
}

// `parts` (for the log): one hash per component, so two logs show WHAT changed.  No values: a switch may hold a path.
inline uint64_t identity(const IdentIn & in, std::string & parts) {
    Hasher hm, he, ha, hv, hg;
    {   // the model: the file named and its shards (NAME-0000k-of-0000n.gguf)
        const fs::path mp(in.model);
        std::vector<fs::path> files{ mp };
        const std::string fn = name_of(mp);
        const size_t at = fn.find("-00001-of-");
        if (at != std::string::npos)
            each_file(mp.has_parent_path() ? mp.parent_path() : fs::path("."), [&](const fs::directory_entry & e) {
                const std::string n = name_of(e.path());
                if (n != fn && n.size() == fn.size() && n.compare(0, at, fn, 0, at) == 0 && n.compare(at + 6, std::string::npos, fn, at + 6, std::string::npos) == 0)
                    files.push_back(e.path());
            });
        std::sort(files.begin() + 1, files.end());
        for (const auto & p : files) add_file(hm, p, true);
    }
    add_file(he, in.exe);
    he.add_str(in.build);
    for (const auto & a : in.args) {   // a file it names (a mask, a rank table): by size and time too
        ha.add_str(a);
        if (!a.empty() && a.size() < 1024) add_file(ha, fs::path(a));
    }
    std::vector<std::string> vars;
    for (const auto & v : in.env) if (ident_var(v)) vars.push_back(v);
    std::sort(vars.begin(), vars.end());
    for (const auto & v : vars) {
        hv.add_str(v);
        const size_t eq = v.find('=');
        if (eq != std::string::npos && eq + 1 < v.size() && v.size() - eq < 1024) add_file(hv, fs::path(v.substr(eq + 1)));
    }
    for (const auto & d : in.engram) {
        const fs::path p(d);
        if (add_file(hg, p)) continue;
        std::vector<fs::path> files;
        each_file(p, [&](const fs::directory_entry & e) {
            const auto x = e.path().extension();
            if (x == ".safetensors" || x == ".json") files.push_back(e.path());
        });
        std::sort(files.begin(), files.end());
        for (const auto & f : files) add_file(hg, f);
    }
    const uint64_t c[] = { kVersion, hm.done(), he.done(), ha.done(), hv.done(), hg.done(), in.layout, (uint64_t) in.ctx,
                           (uint64_t) in.sub_batch, (uint64_t) in.prompt_batch };
    Hasher h;
    h.add(c, sizeof(c));
    char b[400];
    std::snprintf(b, sizeof(b), "model %016llx, engine %016llx, arguments %016llx, switches %016llx (%zu), engram %016llx, layout %016llx, "
                  "ctx %lld, sub-batch %lld, prompt batch %lld", (unsigned long long) c[1], (unsigned long long) c[2],
                  (unsigned long long) c[3], (unsigned long long) c[4], vars.size(), (unsigned long long) c[5],
                  (unsigned long long) c[6], (long long) in.ctx, (long long) in.sub_batch, (long long) in.prompt_batch);
    parts = b;
    return h.done();
}

class Store {
public:
    // tests: the free space a write must leave, and a write that fails after this many bytes (a full disk)
    uint64_t reserve_bytes = 1ull << 30;
    uint64_t fail_after = UINT64_MAX;

    ~Store() { flush(); }
    bool on() const { return on_; }
    std::string dir() const { try { return dir_.string(); } catch (const std::exception &) { return "(folder)"; } }

    // false = off: the folder cannot be made (logged), or gib = 0 (the files are deleted, none is written)
    bool open(const std::string & dir, double gib, int64_t min_tokens, uint64_t ident) {
        try {
            std::error_code ec;
            dir_ = fs::absolute(fs::path(dir), ec);
            if (ec) dir_ = fs::path(dir);
            if (gib <= 0) {
                size_t gone = 0, left = 0;
                each_file(dir_, [&](const fs::directory_entry & e) {
                    const std::string n = name_of(e.path());
                    if (!spd_name(n, nullptr) && !part_name(n)) return;
                    std::error_code e2;
                    if (fs::remove(e.path(), e2) && !e2) ++gone; else ++left;
                });
                std::fprintf(stderr, "prompt disk: STRATA_PROMPT_DISK_GIB=0: %zu saved files deleted from %s, none is written%s\n", gone,
                             this->dir().c_str(), left ? " (SOME COULD NOT BE DELETED)" : "");
                return false;
            }
            const bool made = fs::create_directories(dir_, ec);
#ifndef _WIN32
            if (made) fs::permissions(dir_, fs::perms::owner_all, ec);
#else
            (void) made;
#endif
            if (!fs::is_directory(dir_, ec)) {
                std::fprintf(stderr, "prompt disk: %s is not a folder and cannot be made - off\n", dir.c_str());
                return false;
            }
            cap_ = (uint64_t) (gib * 1073741824.0);
            min_ = min_tokens;
            ident_ = ident;
            // .part files of a write that never finished (the engine was ended): an hour old = no one writes it
            const auto now = fs::file_time_type::clock::now();
            each_file(dir_, [&](const fs::directory_entry & e) {
                std::error_code e2;
                if (part_name(name_of(e.path())) && now - fs::last_write_time(e.path(), e2) > std::chrono::hours(1) && !e2) fs::remove(e.path(), e2);
            });
            trim(cap_);   // a smaller cap than last time
            on_ = true;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "prompt disk: off (%s)\n", e.what());
        }
        return on_;
    }

    size_t files() { std::lock_guard<std::mutex> g(mu_); return lens_.size(); }
    uint64_t bytes() { std::lock_guard<std::mutex> g(mu_); return used_; }
    // the token counts that have a file (of any identity: the key decides), longest first
    std::vector<int64_t> lengths() {
        std::lock_guard<std::mutex> g(mu_);
        const std::set<int64_t> s(lens_.begin(), lens_.end());
        return std::vector<int64_t>(s.rbegin(), s.rend());
    }
    uint64_t key(const int * ids, int64_t n) const {
        Hasher x;
        x.add_u64(ident_);
        x.add_u64((uint64_t) n);
        x.add(ids, (size_t) n * sizeof(int));
        return x.done();
    }
    fs::path path(int64_t n, uint64_t k) const {
        char b[64];
        std::snprintf(b, sizeof(b), "%lld-%016llx.spd", (long long) n, (unsigned long long) k);
        return dir_ / b;
    }

    // The state of the prefix ids[0, n), when a file holds it.  tensor_bytes(layer, role): that tensor's size, 0 = no such
    // tensor.  max_bytes: a bigger state is not loaded (the pool in RAM could not keep it).  false: `why` says why, empty
    // when there is simply no file.  A damaged file is deleted.
    bool load(const int * ids, int64_t n, uint64_t max_bytes, const std::function<uint64_t(uint32_t, uint32_t)> & tensor_bytes,
              State & out, std::string & why) {
        why.clear();
        if (!on_ || n <= 0) return false;
        const uint64_t k = key(ids, n);
        if (skip_.count(k)) return false;
        const fs::path p = path(n, k);
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return false;
        bool damaged = true;
        try {
            why = read(p, k, ids, n, max_bytes, tensor_bytes, out, damaged);
        } catch (const std::exception & e) {   // out of memory: the file may be fine
            why = e.what();
            damaged = false;
        }
        if (why.empty()) {
            fs::last_write_time(p, fs::file_time_type::clock::now(), ec);   // used now
            return true;
        }
        out = State();
        skip_.insert(k);   // said once; not tried again by this engine, unless it writes the file anew
        if (damaged) {
            fs::remove(p, ec);
            why += ec ? "; the file could not be deleted" : "; file deleted";
            rescan();
        }
        return false;
    }

    // Write the state of ids[0, n) on the writer thread.  `keep` owns what the rows point at.
    void save(std::vector<int> ids, std::vector<RowView> rows, int64_t floor, int prompt_batch, std::shared_ptr<const void> keep) {
        if (!on_ || (int64_t) ids.size() < min_ || rows.empty()) return;
        try {
            skip_.erase(key(ids.data(), (int64_t) ids.size()));
            std::lock_guard<std::mutex> g(mu_);
            if (jobs_.size() >= 4) {   // a disk that does not keep up: no more RAM held for it
                std::fprintf(stderr, "prompt disk: the %zu-token prefix not written (the disk is behind)\n", ids.size());
                return;
            }
            jobs_.push_back({ std::move(ids), std::move(rows), floor, prompt_batch, std::move(keep) });
            if (running_) return;
            if (w_.joinable()) w_.join();   // it has left its loop
            running_ = true;
            try {
                w_ = std::thread([this] { work(); });
            } catch (const std::exception &) { running_ = false; jobs_.clear(); throw; }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "prompt disk: not written (%s)\n", e.what());
        }
    }

    void flush() { if (w_.joinable()) w_.join(); }   // every queued write is done (the serve thread only)
    // the engine ends: the write that is running is finished, the queued ones are dropped (the serve thread only)
    void finish_running() {
        size_t gone = 0;
        {
            std::lock_guard<std::mutex> g(mu_);
            gone = jobs_.size();
            jobs_.clear();
        }
        if (gone) std::fprintf(stderr, "prompt disk: %zu queued prefixes not written (the engine ends)\n", gone);
        flush();
    }

private:
    struct Job { std::vector<int> ids; std::vector<RowView> rows; int64_t floor; int prompt_batch; std::shared_ptr<const void> keep; };

    std::string read(const fs::path & p, uint64_t k, const int * ids, int64_t n, uint64_t max_bytes,
                     const std::function<uint64_t(uint32_t, uint32_t)> & tensor_bytes, State & out, bool & damaged) {
        std::error_code ec;
        File f(fopen_path(p, false));
        if (!f) { damaged = false; return "cannot open it"; }
        const uint64_t sz = (uint64_t) fs::file_size(p, ec);
        Header h;
        if (ec || sz < sizeof(h) || std::fread(&h, sizeof(h), 1, f.get()) != 1) return "truncated";
        if (std::memcmp(h.magic, kMagic, 8) != 0 || h.header_bytes != sizeof(Header) || h.header_sum != header_sum(h)) return "damaged header";
        if (h.version != kVersion || h.ident != ident_ || h.key != k || h.n_tokens != n) return "written by another setup";
        if (h.payload_bytes != sz - sizeof(Header)) return "truncated";
        uint64_t left = h.payload_bytes;
        const uint64_t tok_bytes = (uint64_t) n * sizeof(int);
        if (left < tok_bytes || h.n_rows > (left - tok_bytes) / sizeof(RowHeader)) return "damaged header";
        if (left - tok_bytes > max_bytes) { damaged = false; return "bigger than STRATA_SHARED_PREFIX_GIB"; }
        Hasher x;
        auto get = [&](void * d, uint64_t m) {
            if (m > left || (m && std::fread(d, 1, (size_t) m, f.get()) != m)) return false;
            left -= m;
            x.add(d, (size_t) m);
            return true;
        };
        std::vector<int> t((size_t) n);
        if (!get(t.data(), tok_bytes)) return "truncated";
        if (std::memcmp(t.data(), ids, (size_t) tok_bytes) != 0) return "other token ids";
        out.floor = h.floor;
        out.prompt_batch = h.prompt_batch;
        out.rows.reserve(h.n_rows);
        for (uint32_t i = 0; i < h.n_rows; ++i) {
            RowHeader r;
            if (!get(&r, sizeof(r))) return "truncated";
            const uint64_t nb = tensor_bytes(r.layer, r.role);
            if (nb == 0 || r.off > nb || r.size > nb - r.off || r.size > left) return "a row outside its tensor";
            Row row;
            row.layer = r.layer; row.role = r.role; row.off = r.off;
            row.b.resize((size_t) r.size);
            if (!get(row.b.data(), r.size)) return "truncated";
            out.rows.push_back(std::move(row));
        }
        if (left != 0) return "trailing bytes";
        if (x.done() != h.payload_sum) return "checksum mismatch";
        return std::string();
    }

    void work() {
        for (;;) {
            Job j;
            {
                std::lock_guard<std::mutex> g(mu_);
                if (jobs_.empty()) { running_ = false; return; }
                j = std::move(jobs_.front());
                jobs_.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t sz = 0;
            std::string why;
            try { why = write(j, sz); } catch (const std::exception & e) { why = e.what(); }
            rescan();
            if (!why.empty()) std::fprintf(stderr, "prompt disk: the %zu-token prefix not written (%s)\n", j.ids.size(), why.c_str());
            else if (sz)
                std::fprintf(stderr, "prompt disk: wrote the %zu-token prefix (%.1f MiB in %.0f ms; %zu files, %.2f GiB)\n", j.ids.size(),
                             (double) sz / 1048576.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                             files(), (double) bytes() / 1073741824.0);
        }
    }

    // empty = done (sz 0: the file was there already)
    std::string write(const Job & j, uint64_t & sz) {
        const int64_t n = (int64_t) j.ids.size();
        Header h{};
        std::memcpy(h.magic, kMagic, 8);
        h.version = kVersion;
        h.header_bytes = sizeof(Header);
        h.ident = ident_;
        h.key = key(j.ids.data(), n);
        h.n_tokens = n;
        h.floor = j.floor;
        h.prompt_batch = j.prompt_batch;
        h.n_rows = (uint32_t) j.rows.size();
        h.payload_bytes = (uint64_t) n * sizeof(int);
        for (const auto & r : j.rows) h.payload_bytes += sizeof(RowHeader) + r.size;
        const uint64_t need = sizeof(Header) + h.payload_bytes;
        const fs::path fin = path(n, h.key);
        std::error_code ec;
        {   // there already (this prompt was too short to resume from it, or another engine wrote it)
            Header o;
            const uint64_t have = (uint64_t) fs::file_size(fin, ec);
            File f(ec ? nullptr : fopen_path(fin, false));
            if (f && have == need && std::fread(&o, sizeof(o), 1, f.get()) == 1 && o.header_sum == header_sum(o) &&
                o.key == h.key && o.ident == ident_ && o.payload_bytes == h.payload_bytes) {
                f.reset();
                fs::last_write_time(fin, fs::file_time_type::clock::now(), ec);
                return std::string();
            }
        }
        if (need > cap_) return "bigger than STRATA_PROMPT_DISK_GIB";
        const auto sp = fs::space(dir_, ec);
        if (ec) return "the folder is gone";
        if (sp.available < need || sp.available - need < reserve_bytes) return "the disk is almost full";
        trim(cap_ - need);
        fs::path part = fin;
#ifdef _WIN32
        part += "." + std::to_string(_getpid()) + ".part";
#else
        part += "." + std::to_string(getpid()) + ".part";
#endif
        File f(fopen_path(part, true));
        if (!f) return "cannot create a file in the folder";
        Hasher x;
        uint64_t done = 0;
        auto put = [&](const void * p, uint64_t m) {
            done += m;
            if (done > fail_after) return false;
            x.add(p, (size_t) m);
            return m == 0 || std::fwrite(p, 1, (size_t) m, f.get()) == m;
        };
        bool ok = std::fwrite(&h, sizeof(h), 1, f.get()) == 1 && put(j.ids.data(), (uint64_t) n * sizeof(int));
        for (size_t i = 0; ok && i < j.rows.size(); ++i) {
            const auto & r = j.rows[i];
            const RowHeader rh{ r.layer, r.role, r.off, r.size };
            ok = put(&rh, sizeof(rh)) && put(r.data, r.size);
        }
        if (ok) {   // the sums are known now: the header again
            h.payload_sum = x.done();
            h.header_sum = header_sum(h);
            ok = std::fseek(f.get(), 0, SEEK_SET) == 0 && std::fwrite(&h, sizeof(h), 1, f.get()) == 1 && std::fflush(f.get()) == 0;
#ifdef _WIN32
            ok = ok && _commit(_fileno(f.get())) == 0;
#else
            ok = ok && fsync(fileno(f.get())) == 0;
#endif
        }
        ok = std::fclose(f.release()) == 0 && ok;
        if (ok) { fs::rename(part, fin, ec); ok = !ec; }
        if (!ok) { fs::remove(part, ec); return "write failed: is the disk full?"; }
        sz = need;
        return std::string();
    }

    void rescan() {
        std::vector<int64_t> l;
        uint64_t used = 0;
        each_file(dir_, [&](const fs::directory_entry & e) {
            int64_t n = 0;
            if (!spd_name(name_of(e.path()), &n)) return;
            std::error_code ec;
            const uint64_t s = (uint64_t) fs::file_size(e.path(), ec);
            if (ec) return;
            l.push_back(n);
            used += s;
        });
        std::lock_guard<std::mutex> g(mu_);
        lens_ = std::move(l);
        used_ = used;
    }
    // the folder's files down to `limit` bytes, least recently used (file time) out first
    void trim(uint64_t limit) {
        struct F { fs::path p; fs::file_time_type t; uint64_t sz; };
        std::vector<F> v;
        uint64_t used = 0;
        each_file(dir_, [&](const fs::directory_entry & e) {
            if (!spd_name(name_of(e.path()), nullptr)) return;
            std::error_code e1, e2;
            F f{ e.path(), fs::last_write_time(e.path(), e1), (uint64_t) fs::file_size(e.path(), e2) };
            if (e1 || e2) return;
            used += f.sz;
            v.push_back(std::move(f));
        });
        std::sort(v.begin(), v.end(), [](const F & a, const F & b) { return a.t < b.t; });
        for (const auto & f : v) {
            if (used <= limit) break;
            std::error_code ec;
            if (!fs::remove(f.p, ec) || ec) continue;
            used -= f.sz;
            std::fprintf(stderr, "prompt disk: removed %s (least recently used; limit %.1f GiB)\n", name_of(f.p).c_str(), (double) cap_ / 1073741824.0);
        }
        rescan();
    }

    bool on_ = false;
    fs::path dir_;
    uint64_t cap_ = 0, ident_ = 0, used_ = 0;
    int64_t min_ = 1024;
    std::set<uint64_t> skip_;   // keys whose file failed to load (the serve thread's)
    std::mutex mu_;             // lens_, used_, jobs_, running_
    std::vector<int64_t> lens_;
    std::deque<Job> jobs_;
    bool running_ = false;
    std::thread w_;
};

}  // namespace ds41pd
