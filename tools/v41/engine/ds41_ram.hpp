// tools/v41/engine/ds41_ram.hpp - what the engine takes of the PC's RAM: a one-line ledger, and giving mapped file
// pages back.  Every function here is reached only behind a switch (all off by default):
//   STRATA_RAM_LEDGER=1       one line at start and after each request (a stopped one too): free RAM, commit, this process, the arena, the
//                             prompt path's host buffers
//   STRATA_RAM_WARN_GIB=N     one line when a request ends with less than N GiB of RAM free (again only after the free
//                             RAM was back above it)
//   STRATA_DSPARK_TRIM=1      trim_mapped() on the drafter file's view once its weights are on the card
// Windows notes.  Free RAM is the system's "available" figure: free + standby pages.  A mapped file's pages count as used
// while they sit in this process's working set and as available once they are on the standby list.  Private bytes are a
// commit charge, not RAM: under WDDM the card's memory is charged to them too (about 20 GiB on a 24 GB card), and
// AWE / large pages are missing from the working set.  So neither figure alone says what a start costs; the fall in
// free RAM does.
#pragma once

#include "ds41_sys.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#  include <psapi.h>
#else
#  include <sys/mman.h>
#endif

namespace ds41_ram {

struct Now {
    double avail = 0;        ///< GiB of RAM other programs can still get
    double commit_free = 0;  ///< GiB of commit left (RAM + page file); 0 = unknown
    double priv = 0;         ///< this process's private bytes, GiB (Windows; 0 elsewhere)
    double wset = 0;         ///< its working set, GiB (Windows; 0 elsewhere)
};

inline Now now() {
    constexpr double G = 1073741824.0;
    Now r;
    r.avail = (double) ds41_sys::mem_available_bytes() / G;
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) r.commit_free = (double) m.ullAvailPageFile / G;
    PROCESS_MEMORY_COUNTERS_EX c{};
    c.cb = sizeof c;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*) &c, sizeof c)) {
        r.priv = (double) c.PrivateUsage / G;
        r.wset = (double) c.WorkingSetSize / G;
    }
#endif
    return r;
}

/// Takes the pages of a read-only file view out of this process's working set; the view stays valid and reading it
/// again brings the pages back (from RAM while Windows still holds them).  Windows: VirtualUnlock on a range that was
/// never locked fails with ERROR_NOT_LOCKED and does exactly that (documented).  In 256 MiB steps, so one odd range
/// does not decide for the rest.
inline void trim_mapped(const uint8_t* p, uint64_t bytes) {
    if (!p || bytes == 0) return;
#ifdef _WIN32
    constexpr uint64_t step = 256ull << 20;
    for (uint64_t off = 0; off < bytes; off += step)
        (void) VirtualUnlock((void*) (p + off), (SIZE_T) (bytes - off < step ? bytes - off : step));
#else
    (void) madvise((void*) p, (size_t) bytes, MADV_DONTNEED);   // a private read-only file mapping: the page cache keeps it
#endif
}

inline bool ledger_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_RAM_LEDGER"); return e && e[0] == '1'; }();
    return on;
}

inline double warn_gib() {
    static const double g = [] { const char* e = std::getenv("STRATA_RAM_WARN_GIB"); return e ? std::atof(e) : 0.0; }();
    return g > 0 ? g : 0.0;
}

/// The two lines above.  `parts` = the known pieces ("arena 146.4, ..."), asked for only when the ledger is on.
template <class Parts>
void report(const char* when, Parts&& parts) {
    if (!ledger_on() && warn_gib() <= 0) return;
    const Now n = now();
    if (ledger_on())
        std::fprintf(stderr, "ram ledger: %s: free %.1f GiB (commit left %.1f), engine private %.1f (the card's memory is charged to "
                             "it too), working set %.1f; %s\n", when, n.avail, n.commit_free, n.priv, n.wset, std::string(parts()).c_str());
    static bool low = false;
    if (warn_gib() > 0 && n.avail > 0 && (n.avail < warn_gib()) != low) {
        low = !low;
        if (low)
            std::fprintf(stderr, "serve: WARNING - only %.1f GiB of RAM are free for other programs (STRATA_RAM_WARN_GIB=%g): close "
                                 "some, or start with a smaller DS41_ARENA_GIB\n", n.avail, warn_gib());
    }
}

}  // namespace ds41_ram
