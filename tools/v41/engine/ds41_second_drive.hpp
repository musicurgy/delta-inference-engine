// ds41_second_drive.hpp - STRATA_SECOND_DRIVE=<folder>: plain copies of the model's files on another drive, read together
// with the first ones (header only; test_ds41_second_drive runs it on the CPU without a model).
//
// The folder holds files of the same names; it may hold only some of them (the files without experts are not needed, and
// a file left out is read from the first drive as before).  A copy is used only when its size is the same and 64 pages
// spread over it are the same bytes.  Offsets are the first file's, so every reader keeps its layout: only the handle of
// a read changes.  The same bytes: exact.  A read of a copy that fails ends its use and is done again on the first drive.
#pragma once

#include "ds41_sys.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ds41_second {

// item i of a row goes to the second drive: `share` per mille of them, spread evenly (none at 0, all at 1000)
inline bool takes(uint64_t i, int share) {
    i %= 1000;
    return (i + 1) * (uint64_t) share / 1000 != i * (uint64_t) share / 1000;
}

// a read's place in that row by its offset: neighbours of 256 KiB alternate, and so do neighbours of 2 MiB
inline uint64_t place(uint64_t off) { return (off >> 18) + (off >> 21); }

// STRATA_SECOND_DRIVE_SHARE: 0 to 1, default 0.5 (two drives of about the same speed)
inline int share_of(const char * s) {
    if (!s || !*s) return 500;
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || !(v >= 0.0 && v <= 1.0)) return 500;
    return (int) std::lround(v * 1000.0);
}

class Copies {
public:
    Copies() = default;
    Copies(const Copies &) = delete;
    Copies & operator=(const Copies &) = delete;
    ~Copies() { for (int f : fd_) if (f >= 0) ds41_sys::close(f); }

    /// `files`: the first drive's files; `first`: their unbuffered handles.  Returns how many copies are used; `why` names
    /// each copy that is there but not used.
    int open(const std::string & dir, const std::vector<std::string> & files, const std::vector<int> & first, int share, std::string & why) {
        fd_.assign(files.size(), -1);
        size_.assign(files.size(), 0);
        share_ = share;
        int n = 0;
        for (size_t s = 0; s < files.size(); ++s) {
            const size_t cut = files[s].find_last_of("/\\");
            const std::string name = cut == std::string::npos ? files[s] : files[s].substr(cut + 1);
            const int f = ds41_sys::open((dir + "/" + name).c_str(), O_RDONLY | O_DIRECT);
            if (f < 0) continue;   // no copy of this one
            const char * bad = differs(first[s], f);
            if (bad) {
                why += (why.empty() ? "" : "; ") + name + ": " + bad;
                ds41_sys::close(f);
                continue;
            }
            ds41_sys::Stat st;
            if (ds41_sys::fstat(f, &st) != 0) { ds41_sys::close(f); continue; }
            size_[s] = (uint64_t) st.st_size;
            fd_[s] = f;
            ++n;
        }
        any_ = n > 0;
        return n;
    }

    bool on() const { return any_ && !dead_.load(std::memory_order_relaxed); }
    int share() const { return share_; }
    /// the handle for a read of file `s` that ends at byte `end` and is item `i` of its row, -1 = the first drive's.  (A read
    /// of the file's last, partly filled page stays there: it comes back short, which must not look like a failure.)
    int pick(size_t s, uint64_t i, uint64_t end) const {
        return on() && s < fd_.size() && fd_[s] >= 0 && ((end + 4095) & ~4095ull) <= size_[s] && takes(i, share_) ? fd_[s] : -1;
    }
    /// a read of a copy failed: the first drive alone from now on
    void failed() const {
        if (!dead_.exchange(true))
            std::fprintf(stderr, "second drive: a read failed - its copies are not used any more, the first drive reads on alone\n");
    }

private:
    static const char * differs(int a, int b) {
        ds41_sys::Stat x, y;
        if (ds41_sys::fstat(a, &x) != 0 || ds41_sys::fstat(b, &y) != 0) return "its size cannot be read";
        if (x.st_size != y.st_size) return "another size";
        if (x.st_dev == y.st_dev && x.st_ino == y.st_ino) return "the same file, not a copy";
        constexpr uint64_t P = 4096, N = 64;
        std::unique_ptr<uint8_t, void (*)(void *)> m((uint8_t *) ds41_sys::aligned_alloc(P, 2 * P), ds41_sys::aligned_free);
        if (!m) return "no memory to check it";
        const uint64_t pages = ((uint64_t) x.st_size + P - 1) / P;
        for (uint64_t k = 0; k < std::min(N, pages); ++k) {
            const uint64_t at = (pages <= N ? k : k * (pages - 1) / (N - 1)) * P, n = std::min(P, (uint64_t) x.st_size - at);
            if (ds41_sys::pread(a, m.get(), P, (int64_t) at) < (ssize_t) n || ds41_sys::pread(b, m.get() + P, P, (int64_t) at) < (ssize_t) n)
                return "it cannot be read";
            if (std::memcmp(m.get(), m.get() + P, (size_t) n) != 0) return "other contents";
        }
        return nullptr;
    }
    std::vector<int> fd_;
    std::vector<uint64_t> size_;
    int share_ = 500;
    bool any_ = false;
    mutable std::atomic<bool> dead_{false};
};

}  // namespace ds41_second
