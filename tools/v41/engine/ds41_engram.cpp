// tools/v41/engine/ds41_engram.cpp - see ds41_engram.hpp.
#include "ds41_engram.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <random>
#ifndef _WIN32
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/sysmacros.h>
#endif
#include <cstdlib>
#include <cstring>
#include "ds41_sys.hpp"
#include "ds41_unmap.hpp"   // ds41_p3_unmap: the engine keeps no shard mapped
#include <filesystem>
#include <fstream>
#include <sstream>

namespace strata::v41 {

namespace {

std::string slurp(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool exists(const std::string & p) { std::error_code ec; return std::filesystem::exists(p, ec); }

// "key": "value" in a JSON text (the HF index's weight_map; names are unique)
std::string json_str(const std::string & js, const std::string & key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return {};
    p = js.find('"', js.find(':', p + pat.size()) + 1);
    const size_t q = js.find('"', p + 1);
    return p == std::string::npos || q == std::string::npos ? std::string() : js.substr(p + 1, q - p - 1);
}

// a safetensors tensor's absolute byte offset (8 + header length + data_offsets[0]) and its byte size
bool st_tensor(const std::string & path, const std::string & name, uint64_t & off, uint64_t & bytes, std::string & dtype) {
    const int fd = ds41_sys::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hl = 0;
    bool ok = ds41_sys::pread(fd, &hl, 8, 0) == 8 && hl < (1ull << 30);
    std::string h;
    if (ok) {
        h.resize(hl);
        ok = ds41_sys::pread(fd, h.data(), hl, 8) == (ssize_t) hl;
    }
    ds41_sys::close(fd);
    if (!ok) return false;
    const size_t p = h.find("\"" + name + "\"");
    if (p == std::string::npos) return false;
    const size_t e = h.find('}', p);
    const std::string ent = h.substr(p, e - p);
    dtype = json_str(ent, "dtype");
    const size_t d = ent.find("\"data_offsets\"");
    if (d == std::string::npos) return false;
    const size_t b = ent.find('[', d);
    char * end = nullptr;
    const uint64_t a0 = std::strtoull(ent.c_str() + b + 1, &end, 10);
    const uint64_t a1 = std::strtoull(std::strchr(end, ',') + 1, nullptr, 10);
    off = 8 + hl + a0;
    bytes = a1 - a0;
    return true;
}

// FP8 E4M3 (fn: no inf, S.1111.111 = NaN) -> float
float fp8_e4m3(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 0) v = std::ldexp((float) m, -9);                 // subnormal: m/8 * 2^-6
    else if (e == 15 && m == 7) v = NAN;
    else v = std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

// IQ4_NL (ggml block_iq4_nl: fp16 d + 16 bytes of 4-bit indices into kvalues_iq4nl; 32 weights a block) - upstream b2ad0ca
constexpr int kIq4nl = 20;
constexpr int64_t kIq4nlBlock = 18;
// "MXFP8" (type 43, Unsloth's UD-Q3_K_XL+ per_layer_token_embd): [E8M0 scale, 32 x E4M3] per 32 values - DeepSeek's FP8
// rows regrouped, byte for byte (checked on three rows of UD-Q4_K_XL); dequantized exactly as the FP8 path
constexpr int kMxfp8 = 43;
constexpr int64_t kMxfp8Block = 33;
// Q5_K (ggml block_q5_K: fp16 d, fp16 dmin, 12 bytes of 6-bit scales / mins, 32 bytes of high bits, 128 of low nibbles;
// 256 values a block) - Unsloth's UD-IQ2_XXS / UD-Q2_K_XL per_layer_token_embd (upstream PR #84, NektoDron)
constexpr int kQ5K = 13;
constexpr int64_t kQ5KBlock = 176;
// Q6_K (ggml block_q6_K: 128 bytes of low nibbles, 64 of high bit pairs, 16 int8 scales, fp16 d; 256 values a block) and
// Q8_0 (block_q8_0: fp16 d, 32 int8; 32 values a block) - Unsloth's UD-IQ3_XXS / UD-IQ3_S (Q6_K) and 1214's UD-Q3_K_XL /
// UD-Q4_K_XL (Q8_0) per_layer_token_embd.  Read only with STRATA_ENGRAM_Q6Q8=1 (engram_q6q8).
constexpr int kQ6K = 14;
constexpr int64_t kQ6KBlock = 210;
constexpr int kQ80 = 8;
constexpr int64_t kQ80Block = 34;
const int8_t kIq4nlValues[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { float f = std::ldexp((float) m, -24); return s ? -f : f; }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

// ---- raw block-device reads for a fragmented table file ----------------------------------------------------------
// ntfs3 serves random reads into a heavily fragmented file badly (measured: a 101 GB table in 62,112 extents, written
// onto a 99%-full NVMe, 9K random 4 KiB reads/s vs 304K/s for a 1,226-extent file on the same partition).  When a
// table file has many extents (STRATA_ENGRAM_RAWDEV: auto = >= 1024 extents, 1 = always, 0 = never) its extent map is
// taken once with FIEMAP and rows are pread straight from the partition's block device (read-only; needs read access
// to the device, e.g. the `disk` group).  256 random spans are compared against the filesystem read at open - any
// mismatch turns it off.
struct Ds41Engram::RawMap {
    int dev = -1;
    std::vector<uint64_t> log, phys, len;
    ~RawMap() { if (dev >= 0) ds41_sys::close(dev); }
    ssize_t read(void * buf, size_t n, uint64_t off) const {
        size_t done = 0;
        while (done < n) {
            const uint64_t o = off + done;
            auto it = std::upper_bound(log.begin(), log.end(), o);
            if (it == log.begin()) return -1;
            const size_t i = (size_t) (it - log.begin()) - 1;
            if (o >= log[i] + len[i]) return -1;
            const size_t k = (size_t) std::min<uint64_t>(n - done, log[i] + len[i] - o);
            const ssize_t r = ds41_sys::pread(dev, (uint8_t *) buf + done, k, (int64_t) (phys[i] + (o - log[i])));
            if (r <= 0) return -1;
            done += (size_t) r;
        }
        return (ssize_t) done;
    }
};

static std::shared_ptr<Ds41Engram::RawMap> raw_map(const std::string & path, int fd) {
#ifdef _WIN32
    // FIEMAP + reading the partition's block device is Linux-only; Windows reads the table through NTFS, whose
    // random reads into a fragmented file are not the ntfs3 problem this works around.
    (void) path;
    (void) fd;
    return nullptr;
#else
    const char * env = std::getenv("STRATA_ENGRAM_RAWDEV");
    if (env && env[0] == '0') return nullptr;
    auto m = std::make_shared<Ds41Engram::RawMap>();
    const size_t NX = 512;
    std::vector<uint8_t> mem(sizeof(fiemap) + NX * sizeof(fiemap_extent));
    uint64_t cur = 0;
    for (;;) {
        std::fill(mem.begin(), mem.end(), 0);
        fiemap * fm = (fiemap *) mem.data();
        fm->fm_start = cur;
        fm->fm_length = ~0ull - cur;
        fm->fm_extent_count = NX;
        if (::ioctl(fd, FS_IOC_FIEMAP, fm) != 0 || fm->fm_mapped_extents == 0) break;
        bool last = false;
        for (uint32_t i = 0; i < fm->fm_mapped_extents; ++i) {
            const fiemap_extent & e = fm->fm_extents[i];
            if (e.fe_flags & (FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_ENCODED | FIEMAP_EXTENT_DATA_INLINE |
                              FIEMAP_EXTENT_NOT_ALIGNED | FIEMAP_EXTENT_DELALLOC | FIEMAP_EXTENT_DATA_ENCRYPTED |
                              FIEMAP_EXTENT_UNWRITTEN))
                return nullptr;
            m->log.push_back(e.fe_logical); m->phys.push_back(e.fe_physical); m->len.push_back(e.fe_length);
            cur = e.fe_logical + e.fe_length;
            if (e.fe_flags & FIEMAP_EXTENT_LAST) last = true;
        }
        if (last) break;
    }
    const bool force = env && env[0] == '1';
    if (m->log.empty() || (!force && m->log.size() < 1024)) return nullptr;
    ds41_sys::Stat st;
    if (ds41_sys::fstat(fd, &st) != 0) return nullptr;
    char sys[96];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u/uevent", major(st.st_dev), minor(st.st_dev));
    std::ifstream ue(sys);
    std::string line, devname;
    while (std::getline(ue, line)) if (line.rfind("DEVNAME=", 0) == 0) devname = line.substr(8);
    if (devname.empty()) return nullptr;
    m->dev = ds41_sys::open(("/dev/" + devname).c_str(), O_RDONLY | O_CLOEXEC);
    if (m->dev < 0) { std::fprintf(stderr, "engram: %s: %zu extents, /dev/%s not readable - filesystem reads\n",
                                   path.c_str(), m->log.size(), devname.c_str()); return nullptr; }
    std::mt19937_64 rng(7);
    uint8_t a[4096], b[4096];
    const uint64_t size = (uint64_t) st.st_size;
    for (int k = 0; k < 256; ++k) {
        const uint64_t o = (rng() % (size > 4096 ? size - 4096 : 1)) & ~(uint64_t) 255;
        if (ds41_sys::pread(fd, a, sizeof a, (int64_t) o) != (ssize_t) sizeof a || m->read(b, sizeof b, o) != (ssize_t) sizeof b ||
            std::memcmp(a, b, sizeof a) != 0) {
            std::fprintf(stderr, "engram: %s: raw device check FAILED at %llu - filesystem reads\n", path.c_str(),
                         (unsigned long long) o);
            return nullptr;
        }
    }
    std::fprintf(stderr, "engram: %s: %zu extents -> raw reads via /dev/%s (256 spans verified)\n", path.c_str(),
                 m->log.size(), devname.c_str());
    return m;
#endif
}

// STRATA_ENGRAM_DIRECT=1: a row read through an unbuffered handle (O_DIRECT: FILE_FLAG_NO_BUFFERING on Windows) - the
// 4 KiB-aligned span around the bytes into an aligned per-thread buffer, then the bytes copied out.  It skips the
// cache manager's buffered path for these ~20K small random reads per few hundred tokens; the row cache and the hot
// set still catch repeats.  The same bytes either way.
static bool engram_direct() {
    static const bool on = std::getenv("STRATA_ENGRAM_DIRECT") &&
                           (std::getenv("STRATA_ENGRAM_DIRECT")[0] == '1' || std::getenv("STRATA_ENGRAM_DIRECT")[0] == '2');
    return on;
}
// Tables inside a GGUF stay on buffered reads under STRATA_ENGRAM_DIRECT=1 (=2 forces unbuffered ones there too): the file
// is a model shard, which the engine keeps mapped, and on Windows an unbuffered read of a file with a cached / mapped
// section measured ~10x slower - Unsloth's Q5_K shard 15 ms per 3-token batch vs 0.8-1.3 ms buffered (DeepSeek's FP8
// safetensors, never mapped: 1.6 ms unbuffered), which cost UD-IQ2_XXS 15% of its decode speed.  The same bytes either way.
static bool engram_direct_gguf() {
    static const bool on = std::getenv("STRATA_ENGRAM_DIRECT") && std::getenv("STRATA_ENGRAM_DIRECT")[0] == '2';
    return on;
}

bool Ds41Engram::early_env() {
    const char * e = std::getenv("STRATA_ENGRAM_EARLY");
    return e && e[0] == '1';
}

void Ds41Engram::direct_took(int64_t us) {
    const int64_t sum = direct_us_.fetch_add(us) + us;
    if (direct_n_.fetch_add(1) + 1 < 1024) return;
    direct_n_.store(0);        // (a few reads of other threads may fall between the two: it is only an average)
    direct_us_.store(0);
    if (sum / 1024 <= kDirectSlowUs * nthreads_) return;
    std::lock_guard<std::mutex> lk(direct_mu_);
    if (direct_off_.load() || !open_buffered()) return;
    direct_off_.store(true);   // (after the handles: a reader that sees it uses them)
    std::fprintf(stderr, "engram: unbuffered reads take %.1f ms each - buffered until the next prompt (STRATA_ENGRAM_EARLY)\n", (double) sum / 1024e3);
}

void Ds41Engram::direct_again() {
    if (!early_) return;
    direct_n_.store(0);
    direct_us_.store(0);
    if (!direct_off_.load()) return;
    close_buffered();
    direct_off_.store(false);
}

// The buffered handles of the tables that have unbuffered ones: closed when open() is done, open while direct_off_.
bool Ds41Engram::open_buffered() {
    for (Table & t : tables_)
        for (int k = 0; k < 2; ++k) {
            int & fd = k ? t.fd_s : t.fd_w;
            const std::string & p = k ? t.path_s : t.path_w;
            if (fd >= 0 || p.empty()) continue;
            fd = ds41_sys::open(p.c_str(), O_RDONLY);
            if (fd < 0) return false;
            ds41_sys::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
    return true;
}

void Ds41Engram::close_buffered() {
    std::vector<std::string> files;
    for (Table & t : tables_)
        for (int k = 0; k < 2; ++k) {
            int & fd = k ? t.fd_s : t.fd_w;
            if (fd < 0 || t.dfd_w < 0 || (k && t.dfd_s < 0)) continue;
            ds41_sys::close(fd);
            fd = -1;
            files.push_back(k ? t.path_s : t.path_w);
        }
    ds41_unbuffered_touch(files);   // (what Windows kept of a file goes when it is opened unbuffered and no other handle is left)
}

// fn(i) for every i in [0, n), on the caller and up to 7 more threads.  Not the reader pool: its queue may be full of an
// earlier batch's reads, and this must not wait for them.
template <class F>
static void on_threads(int64_t n, const F & fn) {
    std::atomic<int64_t> next { 0 };
    auto run = [&] { for (int64_t i; (i = next.fetch_add(1)) < n;) fn(i); };
    const int64_t nt = std::min<int64_t>(std::min<int64_t>(n, 8), std::max<int64_t>(1, (int64_t) std::thread::hardware_concurrency() / 2));
    std::vector<std::thread> th;
    for (int64_t i = 1; i < nt; ++i) {
        try { th.emplace_back(run); } catch (const std::system_error &) { break; }   // (no thread to be had: fewer)
    }
    run();
    for (auto & t : th) t.join();
}

// STRATA_ENGRAM_Q6Q8=1: also read Q6_K and Q8_0 tables (off: refused by name, as before).  The launcher reads the same
// switch (gguf_head.engram_types).
static bool engram_q6q8() {
    const char * env = std::getenv("STRATA_ENGRAM_Q6Q8");
    return env && env[0] == '1' && env[1] == 0;
}

static ssize_t direct_read(int dfd, void * buf, size_t n, uint64_t off) {
    constexpr uint64_t kAl = 4096;
    struct ABuf {   // grows by whole pages; freed with the thread
        uint8_t * p = nullptr;
        size_t cap = 0;
        ~ABuf() { if (p) ds41_sys::aligned_free(p); }
    };
    thread_local ABuf ab;
    const uint64_t a0 = off & ~(kAl - 1), a1 = (off + n + kAl - 1) & ~(kAl - 1);
    const size_t span = (size_t) (a1 - a0);
    if (span > ab.cap) {
        if (ab.p) ds41_sys::aligned_free(ab.p);
        ab.cap = std::max<size_t>(span, 64 * 1024);
        ab.p = (uint8_t *) ds41_sys::aligned_alloc(kAl, ab.cap);
        if (!ab.p) { ab.cap = 0; return -1; }
    }
    const ssize_t r = ds41_sys::pread(dfd, ab.p, span, (int64_t) a0);
    if (r < (ssize_t) (off - a0)) return -1;
    const size_t got = std::min<size_t>(n, (size_t) r - (size_t) (off - a0));   // a short read at the end of the file
    std::memcpy(buf, ab.p + (off - a0), got);
    return (ssize_t) got;
}

static inline ssize_t tread(int fd, const std::shared_ptr<Ds41Engram::RawMap> & m, void * buf, size_t n, uint64_t off,
                            int dfd = -1) {
    if (dfd >= 0) return direct_read(dfd, buf, n, off);
    return m ? m->read(buf, n, off) : ds41_sys::pread(fd, buf, n, (int64_t) off);
}

Ds41Engram::~Ds41Engram() {
    if (hot_hits_ + cache_hits_ + cache_miss_ > 0)   // where the rows came from, and what waiting for the disk cost
        std::fprintf(stderr, "engram: %llu rows from the hot set, %llu from the row cache, %llu read (%llu read groups, "
                             "%.1f MB); waited %.0f ms over %llu waits\n",
                     (unsigned long long) hot_hits_, (unsigned long long) cache_hits_, (unsigned long long) cache_miss_,
                     (unsigned long long) reads_, (double) bytes_ / 1e6, wait_ms_, (unsigned long long) waits_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto & t : workers_) t.join();
    for (auto & t : tables_) {
        if (t.fd_w >= 0) ds41_sys::close(t.fd_w);
        if (t.fd_s >= 0) ds41_sys::close(t.fd_s);
        if (t.dfd_w >= 0) ds41_sys::close(t.dfd_w);
        if (t.dfd_s >= 0) ds41_sys::close(t.dfd_s);
    }
}

void Ds41Engram::setup_hash(const Ds41Geometry & g) {
    g_ = &g;
    cols_ = (g.engram_ngram - 1) * g.engram_heads;
    dim_ = g.engram_dim;
    const int64_t nel = (int64_t) g.engram_layers.size();
    offsets_.assign((size_t) (nel * cols_), 0);
    for (int64_t e = 0; e < nel; ++e) {
        uint64_t acc = 0;
        for (int64_t c = 0; c < cols_; ++c) {
            offsets_[(size_t) (e * cols_ + c)] = (int64_t) acc;
            acc += g.engram_primes[(size_t) (e * cols_ + c)];
        }
    }
}

uint64_t Ds41Engram::geometry_fingerprint() const {
    uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a over everything the hash and the row layout depend on
    auto mix = [&](const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    };
    const Ds41Geometry & g = *g_;
    const int64_t hdr[4] = { g.engram_heads, g.engram_dim, g.engram_ngram, g.engram_pad };
    mix(hdr, sizeof hdr);
    mix(g.engram_layers.data(), g.engram_layers.size() * sizeof(g.engram_layers[0]));
    mix(g.engram_rows.data(), g.engram_rows.size() * sizeof(g.engram_rows[0]));
    mix(g.engram_primes.data(), g.engram_primes.size() * sizeof(g.engram_primes[0]));
    mix(g.engram_mult.data(), g.engram_mult.size() * sizeof(g.engram_mult[0]));
    mix(g.engram_token_map.data(), g.engram_token_map.size() * sizeof(g.engram_token_map[0]));
    return h;
}

bool Ds41Engram::read_raw(int e, uint32_t row, uint8_t * dst) const {
    if (e < 0 || e >= (int) tables_.size()) return false;
    const Table & T = tables_[(size_t) e];
    if ((int64_t) row >= T.rows) return false;
    const uint64_t wb = (uint64_t) wrow_, srsz = (uint64_t) srow_;
    return tread(T.fd_w, T.rm_w, dst, (size_t) wb, T.off_w + (uint64_t) row * T.wst, T.dfd_w) == (ssize_t) wb &&
           (srsz == 0 || tread(T.fd_s, T.rm_s, dst + wb, (size_t) srsz, T.off_s + (uint64_t) row * T.sst, T.dfd_s) == (ssize_t) srsz);
}

void Ds41Engram::deq_row(const uint8_t * w, const uint8_t * s, float * o) const {
    if (qtype_ == kMxfp8) {
        for (int64_t b = 0; b < dim_ / 32; ++b) {
            const uint8_t * blk = w + b * kMxfp8Block;
            const float sc = std::ldexp(1.0f, (int) blk[0] - 127);
            for (int64_t x = 0; x < 32; ++x) o[b * 32 + x] = fp8_e4m3(blk[1 + x]) * sc;
        }
        return;
    }
    if (qtype_ == kQ5K) {
        // ggml's dequantize_row_q5_K (MIT), value for value: d * sc * q - dmin * m per 32-value group, no ggml dependency
        for (int64_t b = 0; b < dim_ / 256; ++b) {
            const uint8_t * blk = w + b * kQ5KBlock;
            uint16_t dh, mh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = fp16_to_f32(dh), dmin = fp16_to_f32(mh);
            const uint8_t * scales = blk + 4, * high = blk + 16, * low = blk + 48;
            for (int group = 0; group < 8; ++group) {   // get_scale_min_k4
                const uint8_t sc = group < 4 ? scales[group] & 63 : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
                const uint8_t mn = group < 4 ? scales[group + 4] & 63 : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
                const float ds = d * sc, ms = dmin * mn;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t ql = low[(group / 2) * 32 + j];
                    const int q = ((group & 1) ? ql >> 4 : ql & 15) + ((high[j] >> group) & 1) * 16;
                    o[b * 256 + group * 32 + j] = ds * (float) q - ms;
                }
            }
        }
        return;
    }
    if (qtype_ == kQ6K) {
        // ggml's dequantize_row_q6_K (MIT), value for value: (d * scale) * (6-bit q - 32), a scale per 16 values
        for (int64_t b = 0; b < dim_ / 256; ++b) {
            const uint8_t * blk = w + b * kQ6KBlock;
            const int8_t * scales = (const int8_t *) blk + 192;
            uint16_t dh;
            std::memcpy(&dh, blk + 208, 2);
            const float d = fp16_to_f32(dh);
            for (int half = 0; half < 2; ++half) {
                const uint8_t * low = blk + half * 64, * high = blk + 128 + half * 32;
                for (int part = 0; part < 4; ++part)        // 32 values each: low nibbles of low[0..31], of low[32..63], ...
                    for (int j = 0; j < 32; ++j) {          // ... then the high nibbles of the same bytes
                        const uint8_t l = low[(part & 1) * 32 + j];
                        const int q = ((part & 2 ? l >> 4 : l & 15) | (((high[j] >> (2 * part)) & 3) << 4)) - 32;
                        const float ds = d * (float) scales[half * 8 + part * 2 + j / 16];
                        o[b * 256 + half * 128 + part * 32 + j] = ds * (float) q;
                    }
            }
        }
        return;
    }
    if (qtype_ == kQ80) {
        // ggml's dequantize_row_q8_0 (MIT): d * q
        for (int64_t b = 0; b < dim_ / 32; ++b) {
            const uint8_t * blk = w + b * kQ80Block;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_to_f32(dh);
            for (int j = 0; j < 32; ++j) o[b * 32 + j] = (float) (int8_t) blk[2 + j] * d;
        }
        return;
    }
    if (qtype_ == kIq4nl) {
        for (int64_t b = 0; b < dim_ / 32; ++b) {
            const uint8_t * blk = w + b * kIq4nlBlock;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_to_f32(dh);
            float * ob = o + b * 32;
            for (int j = 0; j < 16; ++j) {
                ob[j] = d * (float) kIq4nlValues[blk[2 + j] & 0xf];
                ob[j + 16] = d * (float) kIq4nlValues[blk[2 + j] >> 4];
            }
        }
        return;
    }
    for (int64_t q = 0; q < dim_ / 32; ++q) {
        const float sc = std::ldexp(1.0f, (int) s[q] - 127);
        for (int64_t x = 0; x < 32; ++x) o[q * 32 + x] = fp8_e4m3(w[q * 32 + x]) * sc;
    }
}

// Hot-set pack (written by ds41_engram_hot pack):
//   "XENGHOT1" | u32 version (1) | u32 slots | u32 dim | u32 scale bytes (dim/32) | u64 geometry fingerprint | u64 count
//   | u64 keys[count] (sorted ascending, slot << 32 | row) | raw rows[count][dim + dim/32] in key order.
// open() refuses a pack whose geometry fingerprint differs, and spot-checks 64 rows against the tables, so a pack built
// from another checkpoint's Engram (e.g. V4.1 vs 1017 - same geometry, different weights) is caught and skipped.
bool Ds41Engram::load_hot(const std::string & path, std::string & err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (qtype_ >= 0) { err = "a hot set holds FP8 rows in their 256 + 8 layout, these tables are another format"; return false; }
    const int fd = ds41_sys::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open"; return false; }
    struct Hdr { char magic[8]; uint32_t version, slots, dim, srsz; uint64_t fp, count; } h {};
    const int64_t srsz = dim_ / 32, rsz = dim_ + srsz;
    bool ok = ds41_sys::pread(fd, &h, sizeof h, 0) == (ssize_t) sizeof h;
    if (ok && (std::memcmp(h.magic, "XENGHOT1", 8) != 0 || h.version != 1)) { err = "not a hot-set pack"; ok = false; }
    if (ok && (h.slots != tables_.size() || h.dim != (uint32_t) dim_ || h.srsz != (uint32_t) srsz)) { err = "shape mismatch"; ok = false; }
    if (ok && h.fp != geometry_fingerprint()) { err = "geometry fingerprint mismatch (built for another model)"; ok = false; }
    ds41_sys::Stat st;
    if (ok && (ds41_sys::fstat(fd, &st) != 0 || (uint64_t) st.st_size != sizeof h + h.count * (8 + (uint64_t) rsz))) { err = "truncated"; ok = false; }
    if (ok) {
        ds41_sys::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        hot_keys_.resize((size_t) h.count);
        hot_pool_.resize((size_t) h.count * (size_t) rsz);
        auto rd = [&](void * dst, uint64_t n, uint64_t off) {
            for (uint64_t done = 0; done < n;) {
                const ssize_t r = ds41_sys::pread(fd, (uint8_t *) dst + done, (size_t) std::min<uint64_t>(n - done, 1ull << 28), (int64_t) (off + done));
                if (r <= 0) return false;
                done += (uint64_t) r;
            }
            return true;
        };
        ok = rd(hot_keys_.data(), h.count * 8, sizeof h) && rd(hot_pool_.data(), hot_pool_.size(), sizeof h + h.count * 8);
        if (!ok) err = "read failed";
    }
    ds41_sys::close(fd);
    for (size_t i = 1; ok && i < hot_keys_.size(); ++i)
        if (hot_keys_[i] <= hot_keys_[i - 1]) { err = "keys not sorted"; ok = false; }
    for (size_t i = 0; ok && i < hot_keys_.size(); ++i) {
        const uint64_t e = hot_keys_[i] >> 32;
        if (e >= tables_.size() || (int64_t) (uint32_t) hot_keys_[i] >= tables_[(size_t) e].rows) { err = "row out of range"; ok = false; }
    }
    // the rows must be THIS checkpoint's: compare 64 spread entries with the tables
    std::vector<uint8_t> buf((size_t) rsz);
    for (int k = 0; ok && k < 64 && !hot_keys_.empty(); ++k) {
        const size_t i = hot_keys_.size() * (size_t) k / 64;
        if (!read_raw((int) (hot_keys_[i] >> 32), (uint32_t) hot_keys_[i], buf.data()) ||
            std::memcmp(buf.data(), &hot_pool_[i * (size_t) rsz], (size_t) rsz) != 0) { err = "rows differ from the tables (built from another checkpoint?)"; ok = false; }
    }
    if (!ok) { hot_keys_.clear(); hot_keys_.shrink_to_fit(); hot_pool_.clear(); hot_pool_.shrink_to_fit(); return false; }
    hot_begin_.assign(tables_.size() + 1, 0);
    for (size_t e = 0; e <= tables_.size(); ++e)
        hot_begin_[e] = (size_t) (std::lower_bound(hot_keys_.begin(), hot_keys_.end(), (uint64_t) e << 32) - hot_keys_.begin());
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "engram: hot set %zu rows (%.2f GiB) from %s in %.1f s (64 rows verified)\n", hot_keys_.size(),
                 (double) hot_pool_.size() / (1024.0 * 1024 * 1024), path.c_str(), dt);
    return true;
}

// The tables from a GGUF given as an --engram entry (a split GGUF: any of its files - every shard is searched):
//   blk.{L}.engram_embd.weight, I8 [dim + dim/32, rows]: DeepSeek's FP8 rows, the 256 weight bytes then the 8 scale
//     bytes (nazeshinjite's ds4 GGUF carries them inline: byte for byte the official shards') - one pread
//     a row group;
//   blk.{L}.engram_embd.weight, IQ4_NL [dim, rows]: ISTA-DASLab's Engram GGUF (upstream b2ad0ca), 144-byte rows;
//   per_layer_token_embd.weight, IQ4_NL / MXFP8 / Q5_K [dim, rows(L1) + rows(L14)]: llama.cpp mainline's (Unsloth's) -
//     both tables in one tensor, layer after layer (ds41_read_geometry checked that its head offsets run on that way).
//     Unsloth's UD-IQ2_XXS and UD-Q2_K_XL store it as Q5_K in their last shard (upstream PR #84).  Q6_K / Q8_0 with
//     STRATA_ENGRAM_Q6Q8=1.
bool Ds41Engram::open_gguf(const std::string & path, std::string & err) {
    const int64_t nel = (int64_t) g_->engram_layers.size();
    const uint64_t frow = (uint64_t) dim_ + (uint64_t) dim_ / 32, qrow = (uint64_t) (dim_ / 32 * kIq4nlBlock);
    const uint64_t mrow = (uint64_t) (dim_ / 32 * kMxfp8Block), krow = (uint64_t) (dim_ / 256 * kQ5KBlock);
    const uint64_t q6row = (uint64_t) (dim_ / 256 * kQ6KBlock), q8row = (uint64_t) (dim_ / 32 * kQ80Block);
    auto row_of = [&](int ty) { return ty == kMxfp8 ? mrow : ty == kQ5K ? krow : ty == kQ6K ? q6row : ty == kQ80 ? q8row : qrow; };
    std::vector<std::pair<std::string, uint64_t>> loc;   // per Engram slot: (the shard file, the table's offset)
    int qt = -1;
    try {
        GgufModel m = GgufModel::open(path);   // the headers; the mappings are dropped at the end of the block
        size_t si = 0;
        if (const TensorInfo * t = m.find("per_layer_token_embd.weight", &si)) {
            uint64_t total = 0;
            for (int64_t r : g_->engram_rows) total += (uint64_t) r;
            const bool q68 = ((int) t->type == kQ6K && dim_ % 256 == 0) || ((int) t->type == kQ80 && dim_ % 32 == 0);
            const bool q5k_ok = t->type == (uint32_t) kQ5K && dim_ % 256 == 0;   // whole Q5_K blocks a row
            const bool q68_ok = q68 && engram_q6q8();
            if ((t->type != (uint32_t) kIq4nl && t->type != (uint32_t) kMxfp8 && !q5k_ok && !q68_ok) || t->shape.size() != 2 ||
                t->shape[0] != (uint64_t) dim_ || t->shape[1] != total) {
                err = "engram: per_layer_token_embd.weight in " + path + " is not IQ4_NL / MXFP8 / Q5_K [" + std::to_string(dim_) + ", " +
                      std::to_string(total) + "]";
                if (q68 && !q68_ok) err += std::string(" but ") + ((int) t->type == kQ6K ? "Q6_K" : "Q8_0") +
                                           " (read with STRATA_ENGRAM_Q6Q8=1; not measured yet)";
                return false;
            }
            // type 43 is also mainline ggml's F8_E4M3 (one byte a value, no block scale): told apart by the room it has
            if (t->type == (uint32_t) kMxfp8 && ds41_type43_layout(m, *t, si) == Ds41Fp8Layout::F8E4M3) {
                err = "engram: per_layer_token_embd.weight in " + path + " is type 43 with one byte a value (ggml's F8_E4M3, "
                      "llama.cpp v0.9.0+), not the 33-byte MXFP8 blocks this reader takes";
                return false;
            }
            qt = (int) t->type;
            uint64_t at = m.shard(si).data_start() + t->offset;
            for (int64_t e = 0; e < nel; ++e) {
                loc.emplace_back(m.shard(si).path(), at);
                at += (uint64_t) g_->engram_rows[(size_t) e] * row_of(qt);
            }
            if (at > m.shard(si).file_size()) { err = "engram: " + m.shard(si).path() + " is truncated"; return false; }
        } else {
            for (int64_t e = 0; e < nel; ++e) {
                const std::string name = "blk." + std::to_string(g_->engram_layers[(size_t) e]) + ".engram_embd.weight";
                const TensorInfo * ti = m.find(name, &si);
                if (!ti) { err = "engram: " + path + " has no " + name + " (a copy without its Engram tables?)"; return false; }
                const uint64_t rows = (uint64_t) g_->engram_rows[(size_t) e];
                int ty = -2;
                if (ti->type == 24 /* I8 */ && ti->shape.size() == 2 && ti->shape[0] == frow && ti->shape[1] == rows) ty = -1;
                else if (ti->type == (uint32_t) kIq4nl && ti->shape.size() == 2 && ti->shape[0] == (uint64_t) dim_ && ti->shape[1] == rows) ty = kIq4nl;
                if (ty == -2) {
                    err = "engram: " + name + " in " + path + " is neither I8 [" + std::to_string(frow) + ", rows] (FP8 + scales) nor IQ4_NL [" +
                          std::to_string(dim_) + ", rows]";
                    return false;
                }
                if (e > 0 && ty != qt) { err = "engram: the Engram tables in " + path + " differ in type"; return false; }
                qt = ty;
                const uint64_t off = m.shard(si).data_start() + ti->offset;
                if (off + rows * (ty < 0 ? frow : qrow) > m.shard(si).file_size()) { err = "engram: " + path + " is truncated"; return false; }
                loc.emplace_back(m.shard(si).path(), off);
            }
        }
    } catch (const std::exception & ex) {
        err = "engram: cannot read " + path + ": " + ex.what();
        return false;
    }
    qtype_ = qt;
    wrow_ = qt >= 0 ? (int64_t) row_of(qt) : dim_;
    srow_ = qt >= 0 ? 0 : dim_ / 32;
    for (size_t e = 0; e < loc.size(); ++e) {
        Table t;
        t.packed = qt < 0;   // FP8: the scale bytes right after the weight bytes; IQ4_NL: no scale span
        t.off_w = loc[e].second;
        t.off_s = t.packed ? loc[e].second + (uint64_t) wrow_ : 0;
        t.wst = (uint64_t) (wrow_ + srow_);
        t.sst = t.packed ? t.wst : 0;
        t.rows = g_->engram_rows[e];
        const std::string & fp = loc[e].first;
        for (int k = 0; k < (t.packed ? 2 : 1); ++k) {
            const int fd = ds41_sys::open(fp.c_str(), O_RDONLY);
            if (fd < 0) { err = "engram: cannot open " + fp; return false; }
            ds41_sys::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            (k ? t.fd_s : t.fd_w) = fd;
            (k ? t.path_s : t.path_w) = fp;
            (k ? t.rm_s : t.rm_w) = raw_map(fp, fd);
            if (engram_direct_gguf() || (early_ && ds41_p3_unmap()))   // a GGUF's tables: buffered unless =2 (see
                // engram_direct_gguf), or STRATA_ENGRAM_EARLY and no shard stays mapped
                (k ? t.dfd_s : t.dfd_w) = ds41_sys::open(fp.c_str(), O_RDONLY | O_DIRECT);
        }
        tables_.push_back(t);
    }
    if (qt >= 0)
        std::fprintf(stderr, "engram: %zu %s tables from %s (%lld bytes a row%s)\n", tables_.size(),
                     qt == kMxfp8 ? "MXFP8" : qt == kQ5K ? "Q5_K" : qt == kQ6K ? "Q6_K" : qt == kQ80 ? "Q8_0" : "IQ4_NL",
                     loc[0].first.c_str(), (long long) wrow_, qt == kQ6K || qt == kQ80 ? "; STRATA_ENGRAM_Q6Q8=1" : "");
    return true;
}

bool Ds41Engram::open(const Ds41Geometry & g, const std::vector<std::string> & dirs, int threads, std::string & err) {
    setup_hash(g);
    early_ = early_env();
    const int64_t nel = (int64_t) g.engram_layers.size();
    qtype_ = -1;   // DeepSeek's FP8 rows unless open_gguf finds IQ4_NL tables
    wrow_ = dim_;
    srow_ = dim_ / 32;
    std::string gguf;   // a .gguf entry: the tables are inline in that file
    for (const auto & d : dirs) {
        std::string ext = d.size() > 5 ? d.substr(d.size() - 5) : std::string();
        for (char & c : ext) c = (char) std::tolower((unsigned char) c);
        if (ext == ".gguf") { gguf = d; break; }
    }
    std::string index;
    for (const auto & d : dirs) {
        if (!gguf.empty()) break;
        index = slurp(d + "/model.safetensors.index.json");
        if (!index.empty()) break;
    }
    if (!gguf.empty() && !open_gguf(gguf, err)) return false;
    if (gguf.empty() && index.empty()) { err = "engram: no model.safetensors.index.json in the given dirs"; return false; }
    for (int64_t e = 0; gguf.empty() && e < nel; ++e) {
        const std::string base = "layers." + std::to_string(g.engram_layers[(size_t) e]) + ".engram.embed.";
        Table t;
        t.wst = (uint64_t) dim_;
        t.sst = (uint64_t) dim_ / 32;
        for (int k = 0; k < 2; ++k) {
            const std::string name = base + (k ? "scale" : "weight");
            const std::string file = json_str(index, name);
            if (file.empty()) { err = "engram: " + name + " not in the index"; return false; }
            std::string path;
            for (const auto & d : dirs) if (exists(d + "/" + file)) { path = d + "/" + file; break; }
            if (path.empty()) { err = "engram: " + file + " not found in the given dirs"; return false; }
            uint64_t off = 0, bytes = 0;
            std::string dt;
            if (!st_tensor(path, name, off, bytes, dt)) { err = "engram: cannot read " + name + " from " + path; return false; }
            const int64_t rows = g.engram_rows[(size_t) e];
            if (bytes != (uint64_t) rows * (k ? (uint64_t) dim_ / 32 : (uint64_t) dim_) ||
                dt != (k ? "F8_E8M0" : "F8_E4M3")) {
                err = "engram: " + name + " has an unexpected dtype/size";
                return false;
            }
            const int fd = ds41_sys::open(path.c_str(), O_RDONLY);
            if (fd < 0) { err = "engram: cannot open " + path; return false; }
            ds41_sys::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            (k ? t.fd_s : t.fd_w) = fd;
            (k ? t.off_s : t.off_w) = off;
            (k ? t.path_s : t.path_w) = path;
            (k ? t.rm_s : t.rm_w) = raw_map(path, fd);
            if (engram_direct())   // STRATA_ENGRAM_DIRECT: a second, unbuffered handle for the row reads (-1: buffered)
                (k ? t.dfd_s : t.dfd_w) = ds41_sys::open(path.c_str(), O_RDONLY | O_DIRECT);
            t.rows = rows;
        }
        tables_.push_back(t);
    }
    for (int i = 0; i < std::max(1, threads); ++i)       // the pool is the disk's queue depth
        workers_.emplace_back([this] { pump(); });
    nthreads_ = (int64_t) workers_.size();
    {
        const char * env = std::getenv("STRATA_ENGRAM_CACHE_ROWS");
        cache_cap_ = env ? (size_t) std::atoll(env) : (size_t) 2000000;
        cache_pool_.assign(cache_cap_ * (size_t) (wrow_ + srow_), 0);
        cache_idx_.reserve(cache_cap_);
        cache_used_ = 0;
    }
    {
        const char * env = std::getenv("STRATA_ENGRAM_HOT");
        const std::string hp = !hot_path_.empty() ? hot_path_ : env ? std::string(env) : std::string();
        std::string herr;
        if (!hp.empty() && hp != "0" && !load_hot(hp, herr))
            std::fprintf(stderr, "engram: hot set %s SKIPPED: %s\n", hp.c_str(), herr.c_str());
    }
    if (early_) close_buffered();
    return true;
}

void Ds41Engram::set_token(int64_t pos, int tid) {
    if (pos >= (int64_t) hist_.size()) hist_.resize((size_t) pos + 1024, 0);
    hist_[(size_t) pos] = g_->engram_token_map[(size_t) tid];
}

// An image-span position (NgramHashState.DEAD): not a real compressed id, and it blocks the look-back (below).
static constexpr int64_t kEngramDead = -1;

void Ds41Engram::set_dead(int64_t pos) {
    if (pos >= (int64_t) hist_.size()) hist_.resize((size_t) pos + 1024, 0);
    hist_[(size_t) pos] = kEngramDead;
}

void Ds41Engram::hash(int64_t pos, int e, int64_t * out) const {
    const int64_t N = g_->engram_ngram, H = g_->engram_heads;
    int64_t tok[8];
    // Look-back stops at the start of the sequence and at any DEAD token: once blocked, this and every earlier token
    // of the n-gram is the pad id (model.py engram.py forward: blocked is cumulative over the shifts).
    bool blocked = false;
    for (int64_t k = 0; k < N; ++k) {
        int64_t v = g_->engram_pad;
        if (pos - k < 0) blocked = true;
        else {
            const int64_t h = hist_[(size_t) (pos - k)];
            if (h == kEngramDead) blocked = true;
            else if (!blocked) v = h;
        }
        tok[k] = v;
    }
    const int64_t * mult = &g_->engram_mult[(size_t) (e * N)];
    int64_t rolling = tok[0] * mult[0];
    for (int64_t i = 1; i < N; ++i) {
        rolling ^= tok[i] * mult[i];
        for (int64_t h = 0; h < H; ++h) {
            const int64_t c = (i - 1) * H + h;
            const int64_t p = (int64_t) g_->engram_primes[(size_t) (e * cols_ + c)];
            out[c] = rolling % p + offsets_[(size_t) (e * cols_ + c)];
        }
    }
}

bool Ds41Engram::rows_reference(int64_t pos0, int n, std::vector<std::vector<float>> & out, std::string & err) {
    if (!open_buffered()) { err = "engram: cannot open the tables"; return false; }
    const int64_t nel = (int64_t) tables_.size();
    out.resize((size_t) nel);
    std::vector<int64_t> ids((size_t) (nel * n * cols_));
    for (int64_t e = 0; e < nel; ++e) {
        out[(size_t) e].assign((size_t) (n * cols_ * dim_), 0.0f);
        for (int t = 0; t < n; ++t) hash(pos0 + t, (int) e, &ids[(size_t) ((e * n + t) * cols_)]);
    }
    const int64_t total = nel * n * cols_;
    std::atomic<int> bad { 0 };
    std::atomic<uint64_t> bytes { 0 };
    const std::function<void(int64_t, int64_t)> fn = [&](int64_t a, int64_t b) {
        uint8_t w[512], s[16];
        const int64_t wb = wrow_, sb = srow_;
        for (int64_t j = a; j < b; ++j) {
            const int64_t e = j / (n * cols_);
            const Table & T = tables_[(size_t) e];
            const int64_t r = ids[(size_t) j];
            if (r < 0 || r >= T.rows || wb > (int64_t) sizeof w || sb > (int64_t) sizeof s ||
                ds41_sys::pread(T.fd_w, w, (size_t) wb, (int64_t) (T.off_w + (uint64_t) r * T.wst)) != (ssize_t) wb ||
                (sb && ds41_sys::pread(T.fd_s, s, (size_t) sb, (int64_t) (T.off_s + (uint64_t) r * T.sst)) != (ssize_t) sb)) {
                bad.fetch_add(1);
                continue;
            }
            bytes.fetch_add((uint64_t) (wb + sb));
            deq_row(w, s, &out[(size_t) e][(size_t) ((j % (n * cols_)) * dim_)]);
        }
    };
    parallel(total, fn);
    bytes_ += bytes.load();
    if (bad.load()) { err = "engram: " + std::to_string(bad.load()) + " row reads failed"; return false; }
    return true;
}

// One sorted, page-coalesced read: the unique rows uniq[u0 .. u0+count) all have their weight bytes inside one 4 KiB page
// (so [off_w, off_w+len_w) is the exact byte span, one pread), and their scale bytes span [off_s, off_s+len_s) (a second).
// The group dequantizes each row straight into its output slots - no intermediate buffer, no second pass.
struct Ds41Engram::ReadGroup {
    int64_t e = 0;                    // layer slot (indexes `out` and the per-table counters)
    int64_t s = 0;                    // segment (indexes uniq / packed / run_begin): e * nb + block; = e when nb = 1
    uint64_t off_w = 0, off_s = 0;    // weight / scale byte spans
    uint32_t len_w = 0, len_s = 0;
    uint32_t u0 = 0, count = 0;       // rows uniq[u0 .. u0+count)
};

struct Ds41Engram::Batch {
    int64_t n = 0;
    std::vector<std::vector<float>> * out = nullptr;  // [layer][n * cols * dim], the caller's storage
    std::vector<ReadGroup> groups;
    // segments: [layer] when nb = 1; [layer * nb + block] for a blocked batch (start's blk > 0)
    int64_t blk = 0, nb = 1;                          // tokens a block (0: one segment a table), blocks a table
    std::vector<std::vector<uint32_t>> uniq;          // [segment] sorted unique row ids
    std::vector<std::vector<uint64_t>> packed;         // [segment] sorted (row_id << 32 | slot): no-comparator sort
    std::vector<std::vector<uint32_t>> run_begin;     // [segment] unique row -> first sorted position (size u+1)
    // In-RAM rows (hot set / row cache) found by start(): dequantized by the pool together with the reads (was serial on
    // the caller: a fully cached 4096-token prompt chunk took ~0.45 s single-threaded, 2026-10-19).
    struct Hit { int32_t e; uint32_t k; const uint8_t * w; int32_t s; };
    std::vector<Hit> hits;
    // the task's work items in order: >= 0 a read group, < 0 the hit chunk hch[-x - 1] (hits [first, second))
    std::vector<int64_t> items;
    std::vector<std::pair<size_t, size_t>> hch;
    std::atomic<bool> cancelled { false };            // cancel(): the reads not yet started are skipped
    std::unique_ptr<std::atomic<int64_t>[]> left_seg; // [segment] work left (nb > 1 only)
    std::shared_ptr<Task> read_task;
    std::atomic<int> bad { 0 };
    std::atomic<uint64_t> bytes { 0 };
    // per-table work left (read groups + in-RAM rows): wait_table(e) returns once table e's rows are all in `out`,
    // while the other table's reads go on (STRATA_ENGRAM_SPLIT: layer 14's rows read under layers 1-13)
    std::atomic<int64_t> left[4] {};
    std::mutex left_mu;
    std::condition_variable left_cv;
    void one_done(int e, int64_t s) {
        const bool seg0 = left_seg && left_seg[s].fetch_sub(1) == 1;
        if (left[e].fetch_sub(1) == 1 || seg0) { std::lock_guard<std::mutex> lk(left_mu); left_cv.notify_all(); }
    }
};

void Ds41Engram::drop_cache() {
    // Evict in 4 GiB windows: one giant fadvise(0,0,DONTNEED) over a 94 GB file leaves the page cache in a state that
    // makes the next reads pathologically slow (measured 40K reads/s vs 158K/s after windowed eviction), so windows it is.
    for (const Table & t : tables_) {
        if (t.packed || qtype_ >= 0) {   // a GGUF: the table's own byte range only (the rest of the file is the model)
            const uint64_t win = 4ull << 30, end = t.off_w + (uint64_t) t.rows * t.wst;
            for (uint64_t o = t.off_w; o < end; o += win)
                ds41_sys::posix_fadvise(t.fd_w, (int64_t) o, (int64_t) std::min(win, end - o), POSIX_FADV_DONTNEED);
            continue;
        }
        const int fd = t.fd_w >= 0 ? t.fd_w : t.fd_s;
        ds41_sys::Stat st;
        if (fd < 0 || ds41_sys::fstat(fd, &st) != 0) continue;
        const uint64_t win = 4ull << 30;
        for (uint64_t o = 0; o < (uint64_t) st.st_size; o += win)
            ds41_sys::posix_fadvise(fd, (int64_t) o, (int64_t) win, POSIX_FADV_DONTNEED);
        ds41_sys::Stat s2;
        if (t.fd_s >= 0 && ds41_sys::fstat(t.fd_s, &s2) == 0 && s2.st_ino != st.st_ino)   // scale in another shard
            for (uint64_t o = 0; o < (uint64_t) s2.st_size; o += win)
                ds41_sys::posix_fadvise(t.fd_s, (int64_t) o, (int64_t) win, POSIX_FADV_DONTNEED);
    }
}

std::shared_ptr<Ds41Engram::Batch> Ds41Engram::start(int64_t pos0, int n, std::vector<std::vector<float>> & out, std::string & err,
                                                     int blk, const std::vector<int64_t> * at) {
    auto pos_of = [&](int64_t t) { return at ? (*at)[(size_t) t] : pos0 + t; };
    const int64_t nel = (int64_t) tables_.size();
    if (nel == 0) { err = "engram: no tables"; return nullptr; }
    if (n <= 0) { err = "engram: empty batch"; return nullptr; }
    auto b = std::make_shared<Batch>();
    b->n = n;
    b->out = &out;
    const int64_t cols = cols_, dim = dim_, wb = wrow_, srsz = srow_, m = n * cols;   // dim: floats a row; wb + srsz: raw bytes
    // blocked (STRATA_ENGRAM_READAHEAD): segment (e, block) covers tokens [block * blk, min(n, (block + 1) * blk)); each is
    // deduped / sorted / coalesced on its own, so its rows complete together.  nb = 1: segment e = the whole table.
    const int64_t nb = blk > 0 && blk < n ? (n + blk - 1) / blk : 1, nseg = nel * nb;
    b->blk = nb > 1 ? blk : 0;
    b->nb = nb;
    if (nb > 1) {
        b->left_seg.reset(new std::atomic<int64_t>[(size_t) nseg]);
        for (int64_t s = 0; s < nseg; ++s) b->left_seg[s].store(0);
    }

    std::vector<int64_t> ids((size_t) (nel * m));
    if (!early_ || nb == 1)
        for (int64_t e = 0; e < nel; ++e)
            for (int64_t t = 0; t < n; ++t) hash(pos_of(t), (int) e, &ids[(size_t) ((e * n + t) * cols)]);

    out.resize((size_t) nel);
    b->uniq.resize((size_t) nseg); b->packed.resize((size_t) nseg); b->run_begin.resize((size_t) nseg);
    // one segment: its ids sorted, the unique rows and each one's slots
    auto sort_seg = [&](int64_t e, int64_t bi) {
        const int64_t s = e * nb + bi;
        const Table & T = tables_[(size_t) e];
        const int64_t i0 = nb > 1 ? bi * blk * cols : 0, i1 = nb > 1 ? std::min<int64_t>(n, (bi + 1) * blk) * cols : m;
        const int64_t ms = i1 - i0;   // the segment's slots: [i0, i1) of the table's m
        // pack (row_id << 32 | slot) so the sort is a plain integer sort - no comparator, no indirection
        auto & pk = b->packed[(size_t) s];
        pk.resize((size_t) ms);
        const int64_t * id = &ids[(size_t) (e * m)];
        for (int64_t i = i0; i < i1; ++i) pk[(size_t) (i - i0)] = ((uint64_t) (uint32_t) id[i] << 32) | (uint32_t) i;
        std::sort(pk.begin(), pk.end());
        // walk the sorted order once: unique rows (ascending -> ascending file offsets) and each unique row's slots
        auto & uq = b->uniq[(size_t) s];
        auto & rb = b->run_begin[(size_t) s];
        for (int64_t p = 0; p < ms; ++p) {
            const uint32_t r = (uint32_t) (pk[(size_t) p] >> 32);
            if ((uint64_t) r >= (uint64_t) T.rows) b->bad.fetch_add(1);
            if (rb.empty() || uq.back() != r) { uq.push_back(r); rb.push_back((uint32_t) p); }
        }
        rb.push_back((uint32_t) ms);
    };
    // STRATA_ENGRAM_EARLY: a blocked batch's hashes, sorts and cache lookups on a few threads, segment by segment; the walk
    // below then only queues.  cached: [segment][unique row] the row's bytes in the row cache, or null.  (The two tables' rows
    // are cleared at the same time.)
    std::vector<std::vector<const uint8_t *>> cached;
    if (early_ && nb > 1) {
        cached.resize((size_t) nseg);
        on_threads(nel + nseg, [&](int64_t i) {
            if (i < nel) { out[(size_t) i].assign((size_t) (m * dim), 0.0f); return; }
            const int64_t s = i - nel, e = s / nb, bi = s % nb;
            for (int64_t t = bi * blk; t < std::min<int64_t>(n, (bi + 1) * blk); ++t) hash(pos_of(t), (int) e, &ids[(size_t) ((e * n + t) * cols)]);
            sort_seg(e, bi);
            const auto & uq = b->uniq[(size_t) s];
            auto & ca = cached[(size_t) s];
            ca.assign(uq.size(), nullptr);
            if (!cache_cap_) return;
            std::shared_lock<std::shared_mutex> lk(cache_mu_);
            for (size_t k = 0; k < uq.size(); ++k) {
                auto it = cache_idx_.find(((uint64_t) e << 32) | uq[k]);
                if (it != cache_idx_.end()) ca[k] = &cache_pool_[(size_t) it->second * (size_t) (wb + srsz)];
            }
        });
    }
    std::vector<size_t> g_begin((size_t) nseg + 1, 0), h_begin((size_t) nseg + 1, 0);   // per segment: its groups / hits
    for (int64_t e = 0; e < nel; ++e)
      for (int64_t bi = 0; bi < nb; ++bi) {
        const int64_t s = e * nb + bi;
        g_begin[(size_t) s] = b->groups.size();
        h_begin[(size_t) s] = b->hits.size();
        const Table & T = tables_[(size_t) e];
        if (cached.empty()) {
            if (bi == 0) out[(size_t) e].assign((size_t) (m * dim), 0.0f);   // reuses the caller's capacity - no per-pass allocation
            sort_seg(e, bi);
        }
        const auto & uq = b->uniq[(size_t) s];
        const size_t u = uq.size();
        const uint64_t bw = T.off_w, bs = T.off_s;
        // In-RAM rows (hot set first, then the row cache) are dequantized into their slots now and never read; the
        // read groups below span the remaining rows only.
        std::vector<char> hit(u, 0);
        auto emit = [&](size_t k, const uint8_t * w) {   // queued; the pool dequantizes it (rows are never rewritten)
            b->hits.push_back(Batch::Hit{ (int32_t) e, (uint32_t) k, w, (int32_t) s });
            hit[k] = 1;
        };
        if (!hot_keys_.empty()) {   // uq is ascending, so the search window only moves forward
            const uint64_t * hk = hot_keys_.data();
            size_t h = hot_begin_[(size_t) e];
            const size_t hend = hot_begin_[(size_t) e + 1];
            for (size_t k = 0; k < u && h < hend; ++k) {
                if ((uint64_t) uq[k] >= (uint64_t) T.rows) continue;
                const uint64_t key = ((uint64_t) e << 32) | uq[k];
                h = (size_t) (std::lower_bound(hk + h, hk + hend, key) - hk);
                if (h < hend && hk[h] == key) { ++hot_hits_; emit(k, &hot_pool_[h * (size_t) (wb + srsz)]); }
            }
        }
        if (cache_cap_ && !cached.empty()) {   // looked up above
            for (size_t k = 0; k < u; ++k) {
                if (hit[k] || (uint64_t) uq[k] >= (uint64_t) T.rows) continue;
                const uint8_t * w = cached[(size_t) s][k];
                if (!w) { ++cache_miss_; continue; }
                ++cache_hits_;
                emit(k, w);
            }
        } else if (cache_cap_) {
            std::shared_lock<std::shared_mutex> lk(cache_mu_);   // a previous batch's reads may still be filling the cache
            for (size_t k = 0; k < u; ++k) {
                if (hit[k] || (uint64_t) uq[k] >= (uint64_t) T.rows) continue;
                auto it = cache_idx_.find(((uint64_t) e << 32) | uq[k]);
                if (it == cache_idx_.end()) { ++cache_miss_; continue; }
                ++cache_hits_;
                emit(k, &cache_pool_[(size_t) it->second * (size_t) (wb + srsz)]);
            }
        }
        size_t i = 0;
        while (i < u) {
            if ((uint64_t) uq[i] >= (uint64_t) T.rows || hit[i]) { ++i; continue; }   // out of range (bad set) / cached
            const uint64_t pw = bw + (uint64_t) uq[i] * T.wst;
            const uint64_t page = pw & ~(uint64_t) 4095;
            size_t j = i + 1;
            while (j < u && (uint64_t) uq[j] < (uint64_t) T.rows && !hit[j] &&
                   ((bw + (uint64_t) uq[j] * T.wst) & ~(uint64_t) 4095) == page) ++j;
            // packed (FP8 GGUF) rows: one span holds the weights and the scales; IQ4_NL: no scales (len_s = 0: no second read)
            const uint64_t w0 = bw + (uint64_t) uq[i] * T.wst;
            const uint64_t w1 = bw + (uint64_t) uq[j - 1] * T.wst + (uint64_t) (T.packed ? wb + srsz : wb);
            const uint64_t s0 = bs + (uint64_t) uq[i] * T.sst;
            const uint64_t s1 = T.packed || srsz == 0 ? s0 : bs + (uint64_t) uq[j - 1] * T.sst + (uint64_t) srsz;
            b->groups.push_back(ReadGroup{ e, s, w0, s0, (uint32_t) (w1 - w0), (uint32_t) (s1 - s0), (uint32_t) i, (uint32_t) (j - i) });
            i = j;
        }
      }
    g_begin[(size_t) nseg] = b->groups.size();
    h_begin[(size_t) nseg] = b->hits.size();
    if (!b->groups.empty() || !b->hits.empty()) {
        auto t = std::make_shared<Task>();
        const int64_t ng = (int64_t) b->groups.size();
        constexpr int64_t HIT_CHUNK = 64;            // hits per work item
        // work items: one segment: every read group, then the hits in chunks (as before blocks existed); blocked: segment
        // by segment (table 0's blocks in token order, then table 1's), each one's groups then its hit chunks
        auto add_hits = [&](size_t h0, size_t h1) {
            for (size_t h = h0; h < h1; h += HIT_CHUNK) {
                b->hch.emplace_back(h, std::min(h1, h + (size_t) HIT_CHUNK));
                b->items.push_back(-(int64_t) b->hch.size());
            }
        };
        if (nb == 1) {
            for (int64_t g = 0; g < ng; ++g) b->items.push_back(g);
            add_hits(0, b->hits.size());
        } else {
            for (int64_t s = 0; s < nseg; ++s) {
                for (size_t g = g_begin[(size_t) s]; g < g_begin[(size_t) s + 1]; ++g) b->items.push_back((int64_t) g);
                add_hits(h_begin[(size_t) s], h_begin[(size_t) s + 1]);
            }
        }
        t->n = (int64_t) b->items.size();
        Batch * bp = b.get();
        for (const ReadGroup & G : b->groups) { b->left[G.e].fetch_add(1); if (nb > 1) b->left_seg[G.s].fetch_add(1); }
        for (const Batch::Hit & H : b->hits) { b->left[H.e].fetch_add(1); if (nb > 1) b->left_seg[H.s].fetch_add(1); }
        t->fn = [this, bp, dim, wb, srsz](int64_t a, int64_t c) {
            uint8_t bw[4096 + 512], bs[1024];
            auto & outv = *bp->out;
            // STRATA_ENGRAM_EARLY: the rows read here go into the row cache together at the end, under one lock
            std::vector<uint64_t> fk;
            std::vector<uint8_t> fw;
            const size_t rowb = (size_t) (wb + srsz);
            auto keep_rows = [&] {
                if (fk.empty()) return;
                std::lock_guard<std::shared_mutex> lk(cache_mu_);
                for (size_t i = 0; i < fk.size() && cache_used_ < cache_cap_; ++i)
                    if (cache_idx_.emplace(fk[i], (uint32_t) cache_used_).second)
                        std::memcpy(&cache_pool_[cache_used_++ * rowb], &fw[i * rowb], rowb);
                fk.clear();
                fw.clear();
            };
            for (int64_t it = a; it < c; ++it) {
                const int64_t g = bp->items[(size_t) it];
                if (g < 0) {                         // a chunk of in-RAM rows: dequantize into the first slot, copy to the rest
                    const size_t h0 = bp->hch[(size_t) (-g - 1)].first, h1 = bp->hch[(size_t) (-g - 1)].second;
                    const bool skip = bp->cancelled.load(std::memory_order_relaxed);
                    for (size_t h = h0; h < h1; ++h) {
                        const Batch::Hit & H = bp->hits[h];
                        if (skip) { bp->one_done(H.e, H.s); continue; }
                        const auto & pk = bp->packed[(size_t) H.s];
                        const auto & rb = bp->run_begin[(size_t) H.s];
                        float * oe = outv[(size_t) H.e].data();
                        float * o0 = oe + (size_t) (uint32_t) pk[rb[H.k]] * (size_t) dim;
                        deq_row(H.w, H.w + wb, o0);
                        for (uint32_t p = rb[H.k] + 1; p < rb[H.k + 1]; ++p)
                            std::memcpy(oe + (size_t) (uint32_t) pk[p] * (size_t) dim, o0, (size_t) dim * sizeof(float));
                        bp->one_done(H.e, H.s);
                    }
                    continue;
                }
                const ReadGroup & G = bp->groups[(size_t) g];
                if (bp->cancelled.load(std::memory_order_relaxed)) { bp->one_done((int) G.e, G.s); continue; }
                const Table & T = tables_[(size_t) G.e];
                const bool timed = early_ && T.dfd_w >= 0 && !direct_off_.load();
                const int dw = early_ && !timed ? -1 : T.dfd_w, ds = early_ && !timed ? -1 : T.dfd_s;
                const auto tr = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                const bool got = G.len_w <= sizeof bw && G.len_s <= sizeof bs &&
                                 tread(dw >= 0 ? -1 : T.fd_w, T.rm_w, bw, G.len_w, G.off_w, dw) == (ssize_t) G.len_w &&
                                 (!G.len_s || tread(ds >= 0 ? -1 : T.fd_s, T.rm_s, bs, G.len_s, G.off_s, ds) == (ssize_t) G.len_s);
                if (timed) direct_took(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tr).count());
                if (!got) { bp->bad.fetch_add(1); bp->one_done((int) G.e, G.s); continue; }
                bp->bytes.fetch_add((uint64_t) G.len_w + G.len_s);
                const auto & uq = bp->uniq[(size_t) G.s];
                const auto & pk = bp->packed[(size_t) G.s];
                const auto & rb = bp->run_begin[(size_t) G.s];
                float * oe = outv[(size_t) G.e].data();
                const uint32_t r0 = uq[G.u0];      // the group's first (lowest-offset) row: the buffer's origin
                for (uint32_t k = 0; k < G.count; ++k) {
                    const uint32_t uu = G.u0 + k;
                    const uint32_t row = uq[uu];
                    const uint8_t * w = bw + (uint64_t) (row - r0) * T.wst;
                    const uint8_t * s = T.packed ? w + wb : srsz ? bs + (uint64_t) (row - r0) * T.sst : nullptr;
                    if (early_ && cache_cap_ && cache_used_ < cache_cap_) {
                        fk.push_back(((uint64_t) G.e << 32) | row);
                        fw.insert(fw.end(), w, w + wb);
                        if (srsz) fw.insert(fw.end(), s, s + srsz);
                    } else if (cache_cap_ && cache_used_ < cache_cap_) {   // keep the raw row (fill-until-full)
                        std::lock_guard<std::shared_mutex> lk(cache_mu_);
                        if (cache_used_ < cache_cap_ && cache_idx_.emplace(((uint64_t) G.e << 32) | row, (uint32_t) cache_used_).second) {
                            uint8_t * d = &cache_pool_[cache_used_ * (size_t) (wb + srsz)];
                            std::memcpy(d, w, (size_t) wb);
                            if (srsz) std::memcpy(d + wb, s, (size_t) srsz);
                            ++cache_used_;
                        }
                    }
                    const uint32_t p0 = rb[uu];
                    float * o0 = oe + (size_t) (uint32_t) pk[p0] * (size_t) dim;   // dequantize straight into the first slot
                    deq_row(w, s, o0);
                    for (uint32_t p = p0 + 1; p < rb[uu + 1]; ++p)               // ... and share it with the row's other slots
                        std::memcpy(oe + (size_t) (uint32_t) pk[p] * (size_t) dim, o0, (size_t) dim * sizeof(float));
                }
                bp->one_done((int) G.e, G.s);
            }
            keep_rows();
        };
        b->read_task = t;
        if (nthreads_ <= 0 || t->n < 4) {            // tiny batch: run on the caller, no queue round-trip.  (Was n <= 2 *
                                                     // nthreads: a decode token's ~48 preads then ran serially, ~11 ms cold.)
            t->parts = 1;
            t->pending.store(1);
            t->fn(0, t->n);
            t->done();
        } else {
            fire(t, std::min<int64_t>(t->n, 8 * nthreads_));
        }
    }
    return b;
}

bool Ds41Engram::wait(const std::shared_ptr<Batch> & b, std::string & err) {
    if (!b) { err = "engram: null batch"; return false; }
    if (b->read_task) {   // the time the caller (the dense half's Engram layer) stands waiting for the disk
        const auto t0 = std::chrono::steady_clock::now();
        b->read_task->wait();
        wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++waits_;
    }
    reads_ += (uint64_t) b->groups.size();
    bytes_ += b->bytes.load();
    if (b->bad.load()) { err = "engram: " + std::to_string(b->bad.load()) + " row reads failed"; return false; }
    return true;
}

bool Ds41Engram::wait_table(const std::shared_ptr<Batch> & b, int e, std::string & err) {
    if (!b) { err = "engram: null batch"; return false; }
    if (e < 0 || e >= 4) { err = "engram: bad table"; return false; }
    if (b->read_task && b->left[e].load() > 0) {   // only this table's rows; the other table's reads go on
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(b->left_mu);
        b->left_cv.wait(lk, [&] { return b->left[e].load() <= 0; });
        wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++waits_;
    }
    if (b->bad.load()) { err = "engram: " + std::to_string(b->bad.load()) + " row reads failed"; return false; }
    return true;
}

bool Ds41Engram::wait_cols(const std::shared_ptr<Batch> & b, int e, int64_t t0, int64_t t1, std::string & err) {
    if (!b) { err = "engram: null batch"; return false; }
    if (b->nb <= 1 || !b->left_seg) return wait_table(b, e, err);
    if (e < 0 || e >= 4) { err = "engram: bad table"; return false; }
    t0 = std::max<int64_t>(0, t0);
    t1 = std::min<int64_t>(b->n, t1);
    if (b->read_task && t0 < t1) {
        const int64_t s0 = (int64_t) e * b->nb + t0 / b->blk, s1 = (int64_t) e * b->nb + (t1 - 1) / b->blk;
        auto ready = [&] { for (int64_t s = s0; s <= s1; ++s) if (b->left_seg[s].load() > 0) return false; return true; };
        if (!ready()) {
            const auto c0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lk(b->left_mu);
            b->left_cv.wait(lk, ready);
            wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
            ++waits_;
        }
    }
    if (b->bad.load()) { err = "engram: " + std::to_string(b->bad.load()) + " row reads failed"; return false; }
    return true;
}

void Ds41Engram::cancel(const std::shared_ptr<Batch> & b) {
    if (b) b->cancelled.store(true);
}

bool Ds41Engram::rows(int64_t pos0, int n, std::vector<std::vector<float>> & out, std::string & err) {
    auto b = start(pos0, n, out, err);
    if (!b) return false;
    return wait(b, err);
}

void Ds41Engram::pump() {
    for (;;) {
        std::function<void()> j;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            j = std::move(queue_.front());
            queue_.pop_front();
        }
        j();
    }
}

void Ds41Engram::task_run(const std::shared_ptr<Task> & t) {
    for (;;) {
        const int64_t k = t->next.fetch_add(1);
        if (k >= t->parts) break;
        const int64_t a = t->n * k / t->parts, b = t->n * (k + 1) / t->parts;
        if (a < b) t->fn(a, b);
    }
    t->done();
}

void Ds41Engram::fire(const std::shared_ptr<Task> & t, int64_t parts) {
    t->parts = std::max<int64_t>(1, std::min(parts, std::max<int64_t>(1, t->n)));
    t->next.store(0);
    const int64_t njobs = std::min<int64_t>(t->parts, std::max<int64_t>(1, nthreads_));
    t->pending.store((int) njobs);
    for (int64_t i = 0; i < njobs; ++i) {
        std::shared_ptr<Task> tt = t;
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back([this, tt] { task_run(tt); });
        cv_.notify_one();
    }
}

void Ds41Engram::run_sync(const std::shared_ptr<Task> & t, int64_t parts) {
    if (t->n <= 0) return;
    if (nthreads_ <= 0 || t->n < 4) {           // tiny batches (decode): stay on the caller, no queue latency
        t->parts = 1;
        t->next.store(0);
        t->pending.store(1);
        t->fn(0, t->n);
        t->done();
        return;
    }
    fire(t, parts);
    t->wait();
}

void Ds41Engram::parallel(int64_t n, const std::function<void(int64_t, int64_t)> & fn) {
    if (n <= 0) return;
    if (workers_.empty() || n < 4) { fn(0, n); return; }
    auto t = std::make_shared<Task>();
    t->n = n;
    t->fn = fn;
    run_sync(t, 4 * (nthreads_ + 1));
}

}  // namespace strata::v41
