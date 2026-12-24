// tools/ds4/ds4_moe.cpp - the DeepSeek-V4 routed-expert tier (slice ds4-moe).
//
// The body of `Ds41MoeTier`, extracted from `tools/ds4/moe_replay.cpp`'s `Engine` (the measured harness, FINDINGS
// s10-s12) so the real engine can use it once per layer.  Read the header for the contract, the invariant and the
// SwiGLU-clamp note; this file is the implementation and keeps the replay's per-layer shape, minus the replay's
// synthetic dense gap and its recorded-route table.
//
// TWO TU FLAVOURS OF ONE SOURCE.  Compiled without `DS4_MOE_CUDA` it contains no CUDA call at all and references
// no symbol of `strata_kernels` / `strata_engine`, so a binary that links it (this slice's gate) cannot
// initialise the driver - accidental or otherwise.  Compiled with `DS4_MOE_CUDA` it is the full three-tier
// implementation.  `tools/ds4/cmake/ds4_moe.cmake` builds both.
#include "ds41_moe.hpp"
#include "ds41_transcode.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/q8_1_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <filesystem>
#include <set>
#include <fstream>
#include <iterator>
#include <map>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <array>
#include <functional>
#include <thread>
#include <utility>
#if defined(_WIN32)
#include <malloc.h>   // _aligned_malloc (run_chunk's pageable bounce fallback)
#endif

#include "ds41_sys.hpp"
#include "ds41_env.hpp"
#include "ds41_fatal.hpp"
#include "ds41_posix.hpp"

#include "strata/artifact/ds4_geometry.hpp"
#include "ds41_geometry.hpp"
#include "ds41_unmap.hpp"

#if defined(DS4_MOE_CUDA)
#include "strata/core/expert_cache.hpp"
#include "strata/core/pinned.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "ds41_remote.hpp"

#include <cuda_runtime.h>
#if defined(_MSC_VER)
#include <immintrin.h>   // _mm_pause (ds41_cuda_event_spin)
#endif
#include <cuda_profiler_api.h>
#if defined(DS4_MOE_MMQ)
#include "strata/prefill/moe_mmq.hpp"
#endif
#if defined(DS4_MOE_PFUSED)
#include "ds41_pfused.hpp"   // Strata's fused prompt-expert kernels (opt-in STRATA_PROMPT_FUSED=1)
#endif
#endif

namespace cpu = strata::kernels::cpu;

namespace strata::v41 {

namespace {

/// --gpus (the expert layer split): a tier on another card makes that card current for the call and gives the caller
/// its device back after.  device < 0 (one card) does nothing at all.
struct DevGuard {
    int prev = -1;
    explicit DevGuard(int dev) {
#if defined(DS4_MOE_CUDA)
        int cur = 0;
        if (dev >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != dev && cudaSetDevice(dev) == cudaSuccess) prev = cur;
#else
        (void) dev;
#endif
    }
    ~DevGuard() {
#if defined(DS4_MOE_CUDA)
        if (prev >= 0) cudaSetDevice(prev);
#endif
    }
    DevGuard(const DevGuard&) = delete;
    DevGuard& operator=(const DevGuard&) = delete;
};

constexpr int kMaxParts = 8;   ///< the grouped kernel's group/entry cap; top-k 6 needs no more
constexpr int kMaxTok = Ds41MoeTier::kMaxMulti;   ///< tokens one run_multi call takes (a verify pass: 5-6 at depth 4)
/// A pool job carries at most cpu::MAXT tokens (the CPU kernels' register tiles); an expert that more of a call's
/// tokens route to becomes up to this many jobs, each its own slice of the tokens (every row is computed on its own,
/// so the outputs are the same as one job's).
constexpr int kJobSplit = (kMaxTok + strata::kernels::cpu::MAXT - 1) / strata::kernels::cpu::MAXT;
constexpr int kMaxEnt = kMaxTok * 8;   ///< (expert, token) entries and distinct experts of one run_multi call
/// File-tier misses one gpu_run_n_ex call runs on the card (FILEG) - kMaxParts per cpu::MAXT tokens, as when a 16-row
/// pass was two calls - and the blobs h_fstage holds (gpu_run uses the first kMaxParts)
constexpr int kMaxFg = kMaxParts * kJobSplit;
constexpr size_t kMetaBytes = 65536;   ///< one call's grouped-launch metadata (gpu_run: <= 12 launches x ~200 B; gpu_run_n_ex: <= ~20 x ~1 KB)
constexpr int kMetaSites = 3;   ///< gpu_run's grouped-launch sites: the VRAM hits, the PCIe share, the file misses
constexpr int kMetaClsMax = 9;  ///< DS4 is per_expert = 9 format classes, each getting a fixed metadata slot (slice B)
constexpr int kBatch = 512;    ///< a `ds4routes.bin` ubatch, in tokens (what route_probe tokenises)

[[maybe_unused]] double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// DS41_DBG_X (debug prints in the tier calls), read once: the tier calls run ~3x a layer a pass, and each CRT getenv
/// takes the environment lock and scans ~80 launcher vars.  Nothing sets it after start-up.
[[maybe_unused]] bool ds41_dbg_x() {
    static const bool on = std::getenv("DS41_DBG_X") != nullptr;
    return on;
}

// The read paths' silent fallbacks, counted process-wide (ds41_read_fallbacks; the prompt and
// decode summaries print them when non-zero).  Before, a refused O_DIRECT read or a short pread showed up only as
// lower tok/s.  Relaxed atomics, touched only on a fallback.
std::atomic<int64_t> g_fb_direct{0};     ///< an O_DIRECT span refused or short -> the buffered read / the mapping
std::atomic<int64_t> g_fb_mmap{0};       ///< a buffered pread short or failed -> the mapping
std::atomic<int64_t> g_fb_pageable{0};   ///< a staging buffer pinned mid-request refused -> pageable memory

[[maybe_unused]] int64_t mem_available_gib() {
    const uint64_t b = ds41_sys::mem_available_bytes();   // Linux: /proc/meminfo MemAvailable; Windows: ullAvailPhys
    return b == 0 ? -1 : (int64_t) (b >> 30);
}

/// One metadata integer.  The `deepseek4.*` geometry keys are one-element arrays in the converter's output, but a
/// scalar is accepted too rather than assumed away.
bool meta_i64(const GgufFile& f, const std::string& key, int64_t& out) {
    const MetaValue* v = f.get(key);
    if (!v) return false;
    if (v->type == MetaType::ARRAY) {
        if (v->items.empty()) return false;
        out = (int64_t) v->items[0].num();
        return true;
    }
    if (!v->is_num()) return false;
    out = (int64_t) v->num();
    return true;
}

#if defined(DS4_MOE_CUDA)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ds4_moe: %s: %s\n", what, cudaGetErrorString(e));
        ds41_fatal_exit();
    }
}

// A device-wide sync before slots / buffers are given back: a failure there was dropped, and the release went on over a
// faulted context until the next request's check.  Say where, then end the engine if the GPU is in a fault (as
// ds41_end_if_gpu_fault does between requests: exit 3, no abort dump); any other error is reported only.
void sync_or_end(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "ds4_moe: %s: cudaDeviceSynchronize: %s\n", what, cudaGetErrorString(e));
    ds41_end_if_gpu_fault();
}

// run_chunk's bounce halves when the pinned budget is full: 4 KiB-aligned (the wave reader's O_DIRECT reads land there)
uint8_t* bounce_alloc_pageable(size_t n) {
#if defined(_WIN32)
    return (uint8_t*) _aligned_malloc(n, 4096);
#else
    void* p = nullptr;
    return posix_memalign(&p, 4096, n) == 0 ? (uint8_t*) p : nullptr;
#endif
}

void bounce_free_pageable(uint8_t* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

/// The five metadata arrays of ONE grouped launch sit in a region of the pinned h_meta block at `b`:
/// [ptr n x u64][st n+1 x i32][ng 1 x i32][dst n x i32][tok n x i32], each part 16-byte aligned.
struct MetaOff { size_t ptr, st, ng, dst, tok, end; };
inline MetaOff meta_off(size_t b, int n) {
    auto al = [](size_t x) { return (x + 15) & ~(size_t) 15; };
    MetaOff m;
    m.ptr = b;
    m.st = al(m.ptr + 8 * (size_t) n);
    m.ng = al(m.st + 4 * (size_t) (n + 1));
    m.dst = al(m.ng + 4);
    m.tok = al(m.dst + 4 * (size_t) n);
    m.end = al(m.tok + 4 * (size_t) n);
    return m;
}

/// The host arena: every expert the budget allows, in the order it was ranked, pinned when asked.  Whatever the
/// budget cannot hold is the FILE TIER and is read from the blob source on demand - the same fallback the replay
/// has, kept because "the code only ever runs with the whole model in RAM" is not a property to rely on.
struct Arena {
    void* base = nullptr;
    uint64_t bytes = 0;
    bool pinned = false;
    bool built = false;
    std::string backing;
    std::unique_ptr<strata::core::PinnedArena> owner;
    std::vector<int32_t> slot_of;   ///< (layer, expert) -> arena index, or -1
    std::vector<uint64_t> off;      ///< arena index -> byte offset (blobs differ in size per layer; used + 1 entries)
    int64_t used = 0, blob = 0, file_tier = 0;
    int64_t n_layers = 0, n_experts = 0;
    bool from_ranked = false;       ///< built from a routing profile (not just index order)
    double seconds = 0.0;           ///< how long the fill took (the startup report wants this number)

    const uint8_t* ptr(int64_t layer, int64_t expert) const {
        if (!base || layer < 0 || layer >= n_layers || expert < 0 || expert >= n_experts) return nullptr;
        const int32_t s = slot_of[(size_t) (layer * n_experts + expert)];
        return s < 0 ? nullptr : (const uint8_t*) base + (size_t) off[(size_t) s];
    }
    /// Whether a DMA may read this expert straight from the arena: it is in the arena AND (STRATA_PCIE_PINNED_ONLY=1)
    /// inside the CUDA-registered prefix.  Windows registers only part of a big arena (STRATA_ARENA_PIN_GIB); a copy
    /// out of the merely locked tail is a pageable cudaMemcpyAsync - staged by the driver at ~8 GB/s and blocking the
    /// decode thread - so such a miss is computed by the CPU pool instead (exact: same expert, same weights).
    bool dma_ok(int64_t layer, int64_t expert, bool multi = false) const {
        const uint8_t* p = ptr(layer, expert);
        if (!p) return false;
        static const bool pinned_only = [] { const char* v = std::getenv("STRATA_PCIE_PINNED_ONLY"); return v && v[0] == '1'; }();
        // STRATA_MULTI_PAGEABLE=1: multi-token passes (verify / short-turn passes) may still DMA a pageable blob - there
        // the pool computes every routed token of a miss (~2 ms per expert), so a ~1 ms blocking pageable copy wins
        static const bool multi_pageable = [] { const char* v = std::getenv("STRATA_MULTI_PAGEABLE"); return v && v[0] == '1'; }();
        if (!pinned_only || !owner || (multi && multi_pageable)) return true;
        return (uint64_t) (p - (const uint8_t*) base) + (uint64_t) blob <= owner->registered_bytes;
    }
    void close() {
        owner.reset();
        base = nullptr;
        bytes = 0;
        built = false;
        from_ranked = false;
        slot_of.clear();
        off.clear();
        used = file_tier = 0;
    }
};

/// A persistent pool for a call's file-tier reads: D3 spawned (and joined) up to 8 std::threads per call - nsys at
/// x0.5 + arena-adapt: pthread_create 1.84 ms/token on the decode thread.  start() hands out task indices 0..n-1 to
/// the workers; wait() returns when every task is done.  One batch at a time: every start() is followed by a wait()
/// before the next start().
struct ReadPool {
    // STRATA_D3_READERS: worker count (default 32).  NVMe queue depth = readers x (each pread's 128 KiB commands):
    // s11 (2026-10-14, PM9A1 Gen4 x4): 8 x 8 parts -> 32 x 32 cut file-tier ms per blob ~17% (code 1925 -> 1606 ms
    // for the same 647 blobs), decode +4-5%; 64 was slower in the O_DIRECT microbench
    static int n_threads() {
        static const int n = std::getenv("STRATA_D3_READERS") ? std::max(1, std::min(64, std::atoi(std::getenv("STRATA_D3_READERS")))) : 32;
        return n;
    }
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    std::function<void(size_t)> fn;
    size_t tasks = 0;
    std::atomic<size_t> nx{0};
    int busy = 0;
    uint64_t gen = 0;
    bool stop = false;
    explicit ReadPool(int n = n_threads()) {
        for (int i = 0; i < n; ++i)
            th.emplace_back([this]() {
                uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || gen != seen; });
                        if (stop) return;
                        seen = gen;
                        ++busy;
                    }
                    for (size_t r; (r = nx.fetch_add(1)) < tasks;) fn(r);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--busy == 0) cv_done.notify_all();
                    }
                }
            });
    }
    void start(size_t n, std::function<void(size_t)> f) {
        std::lock_guard<std::mutex> lk(mu);
        fn = std::move(f);
        tasks = n;
        nx = 0;
        ++gen;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return busy == 0 && nx.load() >= tasks; });
    }
    ~ReadPool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
};

/// Decode speculative file-tier reads (Ds41MoeTier::spec_read): the experts the dense half predicts for a layer a few
/// layers ahead that live only on NVMe are read (O_DIRECT, read_part split) into pinned slots by a persistent reader
/// pool while the layers in between compute; gpu_run's file-miss path takes a matching slot instead of reading (waiting
/// for it if the read is still running).  The SSD is otherwise idle in decode, so a wrong guess costs only bandwidth.
/// A slot is tagged with the gpu_run call (`seq`) that will run its layer; it is reusable once that call has passed
/// (its DMA is behind that call's layer sync) and its read is done.
struct SpecStash {
    static constexpr int kSlots = 24, kParts = 4, kThreads = 4;   // 8 readers preempted the decode thread
    struct Slot { int64_t layer = -1, seq = -1; int32_t e = -1; int left = 0; };
    Ds41BlobSource* src = nullptr;
    int64_t stride = 0;
    uint8_t* buf = nullptr;   // kSlots * stride, pinned
    Slot slot[kSlots];
    int next = 0;
    std::mutex mu;
    std::condition_variable cv_job, cv_done;
    std::deque<std::pair<int, int>> q;   // (slot, part)
    std::vector<std::thread> th;
    bool stop = false;

    bool open(Ds41BlobSource* s, int64_t b) {
        src = s;
        stride = b;
        if (cudaMallocHost((void**) &buf, (size_t) kSlots * (size_t) stride) != cudaSuccess) {
            (void) cudaGetLastError();
            buf = nullptr;
            return false;
        }
        for (int i = 0; i < kThreads; ++i)
            th.emplace_back([this]() {
                for (;;) {
                    int si, part;
                    int64_t layer;
                    int32_t e;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_job.wait(lk, [&] { return stop || !q.empty(); });
                        if (stop && q.empty()) return;
                        si = q.front().first;
                        part = q.front().second;
                        q.pop_front();
                        layer = slot[si].layer;
                        e = slot[si].e;
                    }
                    src->read_part(layer, e, part, kParts, buf + (size_t) si * (size_t) stride);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--slot[si].left == 0) cv_done.notify_all();
                    }
                }
            });
        return true;
    }
    /// Queue a read of (layer, e) for gpu_run call `seq`; false when no slot is free (or it is already stashed).
    bool issue(int64_t layer, int32_t e, int64_t seq, int64_t now_seq) {
        std::lock_guard<std::mutex> lk(mu);
        for (const Slot& x : slot)
            if (x.layer == layer && x.e == e && x.seq == seq) return false;
        for (int t = 0; t < kSlots; ++t) {
            const int si = (next + t) % kSlots;
            Slot& x = slot[si];
            if (x.left != 0 || x.seq > now_seq) continue;   // reading, or waiting for its layer
            x.layer = layer;
            x.e = e;
            x.seq = seq;
            x.left = kParts;
            for (int p = 0; p < kParts; ++p) {
                q.emplace_back(si, p);
                cv_job.notify_one();   // one reader per part (notify_all woke every reader for each part)
            }
            next = (si + 1) % kSlots;
            return true;
        }
        return false;
    }
    /// The stashed bytes of (layer, e) for call `seq` (waits for a running read), or null.
    const uint8_t* take(int64_t layer, int32_t e, int64_t seq) {
        std::unique_lock<std::mutex> lk(mu);
        for (int si = 0; si < kSlots; ++si) {
            Slot& x = slot[si];
            if (x.layer != layer || x.e != e || x.seq != seq) continue;
            cv_done.wait(lk, [&] { return x.left == 0; });
            return buf + (size_t) si * (size_t) stride;
        }
        return nullptr;
    }
    ~SpecStash() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            q.clear();
        }
        cv_job.notify_all();
        for (auto& t : th) t.join();
        if (buf) cudaFreeHost(buf);
    }
};

/// STRATA_DS41_REMOTE=<name> (opt-in; upstream b4c113c): the experts a helper PROCESS holds on a second GPU
/// (ds41_helper, ds41_remote.hpp) - a process of its own, so this one keeps one card's WDDM pin budget.  gpu_run_n_ex
/// posts the layer's entries for them right after its classify and collects the rows before its sum.
struct RemoteHelper {
    Ds41RemoteMap map;
    Ds41RemoteShm* s = nullptr;
    int64_t n = 0;                 ///< the last request number posted
    int64_t calls = 0, entries = 0;
    double wait_ms = 0;            ///< host time spent waiting for the helper after this card's own work
    double wait_max = 0;           ///< the longest of those waits (both since the last STRATA_DS41_REMOTE_PROF print)
};

/// All the device state, so the CPU-only flavour has none of it to leak.
struct Gpu {
    Arena arena;
    std::unique_ptr<RemoteHelper> helper;   ///< STRATA_DS41_REMOTE (null = off)
    std::unique_ptr<SpecStash> spec;   ///< spec_read's stash (opened on first use)
    std::unique_ptr<ReadPool> rpool;   ///< D3's file-tier readers (persistent; created on first use)
    /// STRATA_FG_PART_DMA: per (read blob, part) 1 once the part is home, then per read blob the parts home so far
    std::unique_ptr<std::atomic<int>[]> fg_pd;
    size_t fg_pd_n = 0;
    /// STRATA_WAVE_MERGE: the merged prompt reader's aligned bounces (one per reader thread, wm_bytes each, kept)
    std::vector<uint8_t*> wm_buf;
    size_t wm_bytes = 0;
    std::unique_ptr<ReadPool> stpool;  ///< STRATA_PAGEABLE_STAGE: copies pageable arena blobs into h_fstage (persistent)
    std::unique_ptr<strata::core::ExpertCache> cache;
    strata::kernels::NativeExpertLayout gl;
    std::vector<strata::kernels::NativeExpertLayout> gll;   ///< per model layer (all == gl for a uniform geometry)
    cudaStream_t s = nullptr;
    void *d_meta = nullptr;            ///< run(): grouped-launch metadata (device side of h_meta)
    uint8_t* h_meta = nullptr;         ///< pinned staging for it
    uint8_t* h_fstage = nullptr;       ///< run(): file-tier misses read here (pinned), then DMA'd (kMaxFg blobs)
    bool h_fstage_pg = false;          ///< h_fstage is pageable (the pinned allocation was refused: fstage_ensure)
    void *d_x = nullptr, *d_xq = nullptr, *d_parts = nullptr, *d_grp_ptr = nullptr, *d_grp_start = nullptr,
         *d_ngroups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr, *d_scratch = nullptr, *d_stage = nullptr;
    cudaEvent_t ev[4] = {};
    void* d_pf = nullptr;         ///< kMaxPf staging slots, one expert blob each
    cudaStream_t s_pf = nullptr;  ///< the prefetch stream (never the main one: the DMAs run under the dense work)
    cudaEvent_t ev_pf = nullptr;
    void* d_pf_next = nullptr;    ///< STRATA_D3_PF_EARLY: the NEXT layer's staging (prefetch_next), swapped with d_pf
    cudaEvent_t ev_pf_next = nullptr;   ///< when that layer begins (take_early); allocated on first use
    cudaEvent_t ev_sum = nullptr;   ///< STRATA_SUM_NOSYNC: the routed sum is in out_dev (the caller's stream waits on it)
    cudaStream_t s_dc = nullptr;  ///< STRATA_DMA_OVERLAP: the demand-copy stream.  A layer's PCIe/file blob DMAs run
                                  ///< here, so they overlap that layer's resident-expert kernels on `s` instead of
                                  ///< queueing behind them; `s` waits on ev_dc before the miss kernels are launched.
    cudaEvent_t ev_dc = nullptr;
    /// STRATA_D3_DMA_STREAM=1: gpu_run_n_ex's own copy stream for its PCIe site (the arena-miss / FILEG H2D into the
    /// d_stage slots or an LRU victim slot, the LRU demote D2H and the stage->victim D2D), so those copies overlap the
    /// call's resident-expert kernels and each wave's kernel instead of queueing behind them on `s`.  The slots are
    /// split into two banks of `d3_bank` slots; waves alternate banks.  Events: dn_ev[0] = the cross-call barrier (`s`
    /// -> s_dn, once per call), dn_ev[1] = "this wave's copies are home" (s_dn -> `s`, before each wave's launch),
    /// dn_ev[2 + b] = "the kernels that read bank b are done" (`s` -> s_dn, before the bank is written again).
    /// Off (s_dn null) = the single-stream path, unchanged.  Not s_dc: that is gpu_run's opt-in overlap.
    cudaStream_t s_dn = nullptr;
    cudaEvent_t dn_ev[4] = {};
    int n_stage = 0;    ///< blobs d_stage holds: max(kMaxParts, STRATA_D3_STAGE_SLOTS); gpu_run uses the first kMaxParts
    int d3_bank = 0;    ///< s_dn on: slots per bank, min(kMaxParts, STRATA_D3_STAGE_SLOTS / 2)
    /// STRATA_D3_DMA_EARLY: one "copies home" event per PCIe-site launch of a planned call (s_dn -> `s`), created on
    /// first use (2 * kMaxParts + 2: a planned call has at most 2 * d3_bank staging copies, so as many launches).
    std::vector<cudaEvent_t> early_ev;
    /// STRATA_DMA_TRACE: timing-event pairs {a on the waiting stream before the wait, b on the copy stream where the
    /// waited-for event was recorded}; stall = max(0, b - a).  Harvested at the next call (all complete by then).
    std::vector<cudaEvent_t> tr_ev;   ///< 2 * kTrPairs timing events, created on first use
    int tr_n = 0;                     ///< pairs pending harvest
    uint8_t tr_kind[64] = {};         ///< per pending pair: 0 = prefetch wait, 1 = demand-DMA wait
    /// STRATA_DMA_TRACE router round trip: two slots of {A = router done (dense stream), B = the tier call's first
    /// submission}; the caller takes slot rt_slot's A (dma_trace_router_event), the next call records its B.
    cudaEvent_t rt_ev[4] = {};
    int rt_slot = -1;
    bool rt_req = false;              ///< A handed out, no call has recorded its B yet
    bool rt_pend[2] = {false, false}; ///< B recorded, pair not harvested
    uint8_t* h_dummy = nullptr;  ///< pinned zero blob: a guess outside the arena still costs its DMA
    float* h_x = nullptr;         ///< pinned host copy of x (the H2D source and the CPU tier's input)
    void* h_parts = nullptr;      ///< pinned D2H landing pad for the expert outputs
    void* d_hsum = nullptr;       ///< sum_on_card: the token sums on the card (kMaxTok rows)...
    float* h_hsum = nullptr;      ///< ...and their pinned landing pad
    /// STRATA_TIER_GRAPH (slice B): each of gpu_run's kMetaSites sites gets ONE fixed metadata block - kMetaClsMax
    /// slots, one per format class, sized for kMaxParts entries - and every (site, class) launch is captured once
    /// into a CUDA graph of its own.  native_expert_grouped reads the group/entry counts from DEVICE memory and its
    /// grid is pinned by cap_groups/cap_entries with grid_groups=0, so the nodes' parameters are constant and only
    /// the block's CONTENTS change per token: per site ONE cudaMemcpyAsync + one cudaGraphLaunch per class the
    /// routing actually produced, in place of that class's three kernel launches and their cudaGetLastError.
    /// One exec per class (not one per site) is deliberate: the class set varies per layer, and a graph is a fixed
    /// set of kernels - a single 9-class graph would dispatch nine classes' gate/up+SwiGLU+down every layer where
    /// the routing needs ~2.7, which measured 3-4 ms/token of pure dispatch (see the report).
    cudaGraphExec_t tier_g[kMetaSites * kMetaClsMax] = {};
    bool tier_graph_ready = false;   ///< the captures succeeded: the fixed layout is in use
    bool tier_graph_off = false;     ///< capture refused (or does not apply): the direct per-class launches stay
    int tier_graph_cls = 0;          ///< classes = gp.gll.size() at capture (DS4 per_expert: 9)
    size_t tier_site_span = 0;       ///< bytes of one site's fixed metadata block
    size_t tier_w_off = 0;           ///< the out_dev sum weights, after the sites (never inside a captured block)

    /// run_chunk (prompt chunks, MiMo prefill): allocated on first use, for up to `c_tok` tokens.  The streamed
    /// experts go through two device halves of `c_half` bytes (copy stream `s_cp` fills one while `s` computes
    /// the other); file-tier blobs are read into the matching pinned bounce half first.
    int64_t c_tok = 0, c_half = 0;
    int64_t c_bhalf = 0;          ///< bytes of one pinned bounce half (file-tier reads); c_half may be larger (prestage)
    /// The cudaMallocHost'd landing pads (c_hparts, c_bounce) cost 3.4 s of cudaMallocHost per prompt (nsys) and are
    /// kept across prompts: `c_pin_tok` is the token capacity they hold, and release_chunk leaves them alone.  The
    /// DEVICE buffers (c_tok = their token capacity, c_half = the device halves) still go back, so the deferred VRAM
    /// seed has the memory.  `c_ready` marks the scaffolding (streams, events, device halves, bounce) as set up.
    int64_t c_pin_tok = 0;
    bool c_ready = false;
    /// Ds41MoeConfig::chunk_prestage: layer `c_pre_layer`'s arena experts `c_pre_e` (ascending ids, not VRAM-resident)
    /// are DMA'd / being DMA'd into c_stage[c_pre_half] at stride `c_pre_sl`, event c_copied[c_pre_half]
    int c_pre_layer = -1, c_pre_half = -1;
    int64_t c_pre_sl = 0;
    std::vector<int32_t> c_pre_e;
    /// Layer prestage (any geometry, per-expert formats too): while the caller runs layer `p_layer`'s dense half, its
    /// arena experts (not VRAM-resident) are DMA'd on s_cp into one device region `p_buf` (each at its own offset, its
    /// class's blob size); run_chunk launches them from there and streams only the rest.  STRATA_PRESTAGE_GIB (default
    /// 3, 0 = off) caps the region; freed by release_chunk (the deferred VRAM seed wants the memory).
    void* p_buf = nullptr;
    size_t p_cap = 0;
    int p_layer = -1;
    /// The layer an eager prestage WOULD have filled, when a narrow call skipped it (STRATA_PRESTAGE_MIN): exactly that
    /// layer - no other - gets the lazy fill, so the set of region-served layers (and so every kernel) is production's.
    /// Cleared wherever p_layer is reset by a release.
    int p_lazy_layer = -1;
    bool p_off = false, p_used_rec = false;
    std::vector<unsigned long long> p_ptr;
    cudaEvent_t p_copied = nullptr, p_used = nullptr;
    void *c_w = nullptr, *c_out = nullptr;   ///< run_chunk: the top-k weights and the summed rows on the card
    void *c_x = nullptr, *c_xq = nullptr, *c_parts = nullptr, *c_scratch = nullptr, *c_ptr = nullptr,
         *c_start = nullptr, *c_ng = nullptr, *c_dst = nullptr, *c_tokv = nullptr, *c_stage[2] = {};
    /// run_chunk_xdev (STRATA_WIDE_PROMPT): c_x / c_out stay null and c_xq / c_scratch are allocated only by a
    /// call's first MMVQ launch (for that call's n tokens).  c_xq_ok: c_xq holds this call's activations.
    bool c_xq_ok = false;
    /// The token capacity c_xq / c_scratch hold (0 = none): a classic call needs c_tok, a wide one its own n.
    int64_t c_mmvq_tok = 0;
    /// A wide call's MMVQ buffers did not fit (set by gpu_run_chunk, read by chunk_xdev_split), and the widest call
    /// that has fit since (0 = no such failure): later wide calls are cut to it.  Reset by release_chunk.
    bool c_mmvq_oom = false;
    int c_mmvq_fit = 0;
    uint8_t* c_bounce[2] = {};
    bool c_bounce_pg[2] = {};     ///< that bounce half is pageable (aligned host memory): the pinned budget was full
    float* c_hparts = nullptr;
    bool c_hparts_pg = false;     ///< c_hparts is pageable (the pinned allocation was refused: B1)
    cudaStream_t s_cp = nullptr;
    cudaEvent_t c_copied[2] = {}, c_used[2] = {};
    /// run_chunk's MMQ products (Ds41MoeConfig::chunk_mmq): up to `m_rows` sorted entries per launch.  `m_ok[l]`:
    /// layer l's types are covered (-1 = not checked yet).
    int64_t m_rows = 0;
    void *m_gu = nullptr, *m_h = nullptr, *m_xg = nullptr, *m_xu = nullptr, *m_xd = nullptr, *m_bnd = nullptr,
         *m_iota = nullptr;
    std::vector<int8_t> m_ok;
    /// STRATA_PROMPT_FUSED=1: `m_fz[c]` = class c runs its MMQ runs on the fused kernels (ds41_pfused; -1 = not
    /// decided yet).  They reuse the MMQ buffers: the int8 activations in m_h, H in m_gu, the tile list in m_xg.
    std::vector<int8_t> m_fz;
    /// run_chunk's MMQ on PTQ1_0: the run's ternary matrices transcoded to Q2_0 here (ds41_transcode, lossless)
    void* m_tc = nullptr;
    size_t m_tc_cap = 0;
#if defined(DS4_MOE_MMQ)
    /// Created once and never destroyed: a binary that also links ggml-cuda (mimo_generate's dense backend) resolves
    /// ~ggml_backend_cuda_context to ggml-cuda's real one, which segfaults on the context strata_mmq built.
    strata::prefill::mmq::Context* m_ctx = nullptr;
#endif
    void free_mmq() {
        for (void* p : {m_gu, m_h, m_xg, m_xu, m_xd, m_bnd, m_iota, m_tc})
            if (p) cudaFree(p);
        m_gu = m_h = m_xg = m_xu = m_xd = m_bnd = m_iota = m_tc = nullptr;
        m_rows = 0;
        m_tc_cap = 0;
    }

    void close() {
        for (auto& e : ev)
            if (e) cudaEventDestroy(e);
        for (cudaGraphExec_t g : tier_g)
            if (g) cudaGraphExecDestroy(g);
        void* bufs[] = {d_x, d_xq, d_parts, d_grp_ptr, d_grp_start, d_ngroups, d_ent_dst, d_ent_tok, d_scratch,
                        d_stage, d_pf, d_pf_next, d_meta, d_hsum};
        if (h_meta) cudaFreeHost(h_meta);
        if (h_fstage) {
            if (h_fstage_pg) bounce_free_pageable(h_fstage);
            else cudaFreeHost(h_fstage);
        }
        for (uint8_t* p : wm_buf) ds41_sys::aligned_free(p);
        for (void* p : bufs)
            if (p) cudaFree(p);
        if (ev_pf) cudaEventDestroy(ev_pf);
        if (ev_pf_next) cudaEventDestroy(ev_pf_next);
        if (s_pf) cudaStreamDestroy(s_pf);
        if (ev_dc) cudaEventDestroy(ev_dc);
        if (s_dc) cudaStreamDestroy(s_dc);
        for (cudaEvent_t& e : dn_ev)
            if (e) cudaEventDestroy(e);
        if (s_dn) cudaStreamDestroy(s_dn);
        for (cudaEvent_t e : early_ev)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : rt_ev)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : tr_ev)
            if (e) cudaEventDestroy(e);
        if (s) cudaStreamDestroy(s);
        if (h_dummy) cudaFreeHost(h_dummy);
        if (h_x) cudaFreeHost(h_x);
        if (h_parts) cudaFreeHost(h_parts);
        if (h_hsum) cudaFreeHost(h_hsum);
        for (void* p : {c_x, c_xq, c_parts, c_scratch, c_ptr, c_start, c_ng, c_dst, c_tokv, c_stage[0], c_stage[1], c_w, c_out})
            if (p) cudaFree(p);
        for (int i = 0; i < 2; ++i)
            if (c_bounce[i]) {
                if (c_bounce_pg[i]) bounce_free_pageable(c_bounce[i]);
                else cudaFreeHost(c_bounce[i]);
            }
        if (c_hparts) {
            if (c_hparts_pg) bounce_free_pageable((uint8_t*) c_hparts);
            else cudaFreeHost(c_hparts);
        }
        for (int i = 0; i < 2; ++i) {
            if (c_copied[i]) cudaEventDestroy(c_copied[i]);
            if (c_used[i]) cudaEventDestroy(c_used[i]);
        }
        if (s_cp) cudaStreamDestroy(s_cp);
        free_mmq();
        spec.reset();
        cache.reset();
        arena.close();
        *this = Gpu();
    }
};

#else

/// No CUDA in this flavour; the type exists only so `Ds41MoeImpl` compiles unchanged.
struct Gpu {
    void close() {}
};

#endif  // DS4_MOE_CUDA

/// Every (layer, expert) by descending routing frequency over the TRAIN half of a `ds4routes.bin` (alternating
/// 512-token blocks - the split `tools/ds4/route_skew.py` scores with).  The file's layout, verified on the real
/// one (3,170,304 records = 12,288 tokens x 43 x 6): for each 512-token ubatch, layer 0's whole batch (512 tokens
/// x 6 experts, token-major), then layer 1's, ...
std::vector<std::pair<int32_t, int32_t>> rank_routes(const std::string& path, int64_t n_layers, int64_t top_k,
                                                     std::string& err, int64_t batch = kBatch) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open " + path;
        return {};
    }
    const int64_t bytes = (int64_t) in.tellg();
    in.seekg(0);
    std::vector<uint16_t> all((size_t) (bytes / 2));
    in.read((char*) all.data(), bytes);
    if (!in) {
        err = "short read on " + path;
        return {};
    }
    const int64_t records = (int64_t) all.size() / 2;
    const int64_t per_token = n_layers * top_k;
    if (records == 0 || records % per_token != 0) {
        err = "not a whole number of tokens (records " + std::to_string(records) + ", per token " +
              std::to_string(per_token) + ")";
        return {};
    }
    // `n_layers` here = layers IN THE FILE (the routed ones); `batch` = its ubatch in tokens.  A final short ubatch
    // (a file's tail) is laid out the same way with fewer tokens; it only shifts which half its tokens count in.
    const int64_t per_batch = batch * per_token;    // records in one ubatch
    std::map<std::pair<int32_t, int32_t>, int64_t> cnt;
    for (int64_t i = 0; i + 1 < (int64_t) all.size(); i += 2) {
        const int64_t rec = i / 2;
        const int64_t token = (rec / per_batch) * batch + (rec % (batch * top_k)) / top_k;
        if ((token / kBatch) % 2 != 0) continue;    // the held-out half (alternate 512-token blocks, as route_skew)
        cnt[{all[(size_t) i], all[(size_t) i + 1]}]++;
    }
    std::vector<std::pair<int32_t, int32_t>> ranked;
    ranked.reserve(cnt.size());
    for (auto& le : cnt) ranked.push_back(le.first);
    std::sort(ranked.begin(), ranked.end(), [&](const auto& x, const auto& y) {
        const int64_t cx = cnt[x], cy = cnt[y];
        return cx != cy ? cx > cy : x < y;
    });
    return ranked;
}

}  // namespace

// ================================ Ds41MoeImpl ================================

struct Rebal;        ///< STRATA_ARENA_REBAL: the conversation-adaptive arena (defined with rebalance_*; null in a CPU build)
#if defined(DS4_MOE_CUDA)
struct ChunkStage;   ///< chunk_prefetch's two pinned slabs (defined below, after `acquire`)
struct RaStage;      ///< STRATA_BM_PREFILL_READAHEAD's two pinned slabs (defined after ChunkStage)
#endif

// STRATA_DEFER=N (1 or 2; lossy, off by default): Expert Deferral (KTransformers, SOSP '25: "the residual stream
// tolerates a one-layer delay").  In a single-token decode call (run_to_dev), up to N of the layer's CPU-pool misses -
// the lowest gate weights, arena-held, Q2_0-native - leave this layer's pool batch and sum and run on a separate
// background pool (STRATA_DEFER_THREADS workers, default 4, unpinned: the OS can put them on the idle E-cores) while the
// host finishes the layer and runs the next layer's attention.  The NEXT layer's call adds their weighted rows to its
// own routed sum.  So layer l + 1's attention and router do not see them, and they enter the hyper-connection streams
// through layer l + 1's post mix: an approximation, judged by held-out PPL like every lossy knob.  Never in the last
// layer (nothing would add them).
struct DeferWork {
    static constexpr int kMaxJ = 16;   ///< deferred experts in one batch
    static constexpr int kMaxE = 32;   ///< deferred (expert, token) entries in one multi-row batch
    std::unique_ptr<cpu::ExpertPool> pool;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    bool stop = false, queued = false, ready = false;
    bool pending = false;             ///< main thread only: a batch was dispatched and not yet added
    bool multi = false;               ///< the batch in flight came from a multi-row pass (gpu_run_n_ex)
    int64_t layer = -1, H = 0;
    int n = 0;                        ///< jobs (one per deferred expert)
    int nt = 0, ne = 0;               ///< multi: the pass's rows, the deferred entries
    const cpu::NativeFmt* fmt[kMaxJ] = {};
    const uint8_t* blob[kMaxJ] = {};
    float w[kMaxJ] = {};              ///< single: each job's gate weight
    int ej[kMaxE] = {}, et[kMaxE] = {};   ///< multi: entry -> its job, its token
    float ew[kMaxE] = {};             ///< multi: entry -> its gate weight
    std::vector<float> x, out;        ///< activations (kMaxTok rows); outputs (one row per job / per entry)
    std::vector<uint8_t> nact;        ///< native-format activations, one per job / per entry
    std::vector<cpu::ActQ> actq;      ///< Q8_K activations, one per token
    int64_t n_def = 0, n_stale = 0;
    double wait_ms = 0;
    DeferWork(int64_t h, int workers)
        : H(h), x((size_t) kMaxTok * (size_t) h), out((size_t) kMaxE * (size_t) h),
          nact((size_t) kMaxE * cpu::kNativeActBytes, 0), actq((size_t) kMaxTok) {
        pool.reset(new cpu::ExpertPool(workers, false));
        th = std::thread([this] { loop(); });
    }
    ~DeferWork() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
        if (n_def) std::fprintf(stderr, "defer: %lld experts deferred a layer, %lld dropped (stale), %.0f ms waited\n",
                                (long long) n_def, (long long) n_stale, wait_ms);
    }
    void loop() {
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || queued; });
            if (stop) return;
            queued = false;
            lk.unlock();
            // the activation in each job's format: Q8_K once per token for the Q2_0-native classes, the native format per
            // job / entry otherwise (the same calls the tier's own pool batches make)
            cpu::ExpertJobMulti jobs[kMaxJ];
            if (!multi) {
                bool q2 = false;
                for (int i = 0; i < n; ++i) q2 = q2 || cpu::q2_native_kernels(fmt[i]->gu_type);
                if (q2) cpu::act_quant_any(x.data(), (int) H, actq[0]);
                for (int i = 0; i < n; ++i) {
                    cpu::ExpertJobMulti& j = jobs[i];
                    uint8_t* na = nact.data() + (size_t) i * cpu::kNativeActBytes;
                    if (!cpu::q2_native_kernels(fmt[i]->gu_type)) cpu::native_quant_act(*fmt[i], x.data(), na);
                    j.blob = blob[i];
                    j.fmt = fmt[i];
                    j.nt = 1;
                    j.act[0] = &actq[0];
                    j.nact[0] = na;
                    j.out[0] = out.data() + (size_t) i * (size_t) H;
                }
            } else {
                bool qd[kMaxTok] = {};
                for (int i = 0; i < n; ++i) {
                    jobs[i].blob = blob[i];
                    jobs[i].fmt = fmt[i];
                    jobs[i].nt = 0;
                }
                for (int e = 0; e < ne; ++e) {
                    cpu::ExpertJobMulti& j = jobs[ej[e]];
                    const int t = et[e];
                    const float* xt = x.data() + (size_t) t * (size_t) H;
                    uint8_t* na = nact.data() + (size_t) e * cpu::kNativeActBytes;
                    if (cpu::q2_native_kernels(fmt[ej[e]]->gu_type)) {
                        if (!qd[t]) { cpu::act_quant_any(xt, (int) H, actq[(size_t) t]); qd[t] = true; }
                    } else {
                        cpu::native_quant_act(*fmt[ej[e]], xt, na);
                    }
                    j.act[j.nt] = &actq[(size_t) t];
                    j.nact[j.nt] = na;
                    j.out[j.nt] = out.data() + (size_t) e * (size_t) H;
                    ++j.nt;
                }
            }
            pool->run_split_multi_native(*fmt[0], jobs, n);
            lk.lock();
            ready = true;
            cv_done.notify_all();
        }
    }
    void wait_ready() {   // the main thread: the batch in flight is done
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return ready; });
    }
};

// STRATA_D3_L3WARM=K (default 0 = off): a verify pass's CPU pool reads its experts' weights from RAM at ~30 GB/s - the
// critical path of the pass - while during the layer's attention (~0.5-1 ms before it) the RAM and the CPU are idle.
// warm_multi() hands the K best-ranked predicted experts that are neither VRAM-resident nor prefetched to the card to a
// few background threads (STRATA_D3_L3WARM_THREADS, default 4, unpinned), which read one byte per cache line of their
// arena blobs into the shared L3 (24 MB here, ~2 blobs).  The tier stops them just before its pool runs.  Only what is
// cached changes: exact.
struct L3Warm {
    static constexpr int kMaxItems = 8;
    static constexpr size_t kChunk = 256 * 1024;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    uint64_t gen = 0;
    bool quit = false;
    int busy = 0;
    const uint8_t* ptr[kMaxItems] = {};
    size_t len[kMaxItems] = {};
    int n = 0;
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> sink{0};
    int64_t n_items = 0, n_bytes = 0;
    explicit L3Warm(int threads) {
        for (int i = 0; i < threads; ++i) th.emplace_back([this] { loop(); });
    }
    ~L3Warm() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            stop = true;
        }
        cv.notify_all();
        for (auto& t : th) t.join();
        if (n_items) std::fprintf(stderr, "l3warm: %lld experts, %.1f GB warmed\n", (long long) n_items, (double) n_bytes / 1e9);
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            const uint8_t* p[kMaxItems];
            size_t l[kMaxItems], first[kMaxItems + 1];
            int m;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
                ++busy;
                m = n;
                first[0] = 0;
                for (int i = 0; i < m; ++i) {   // this generation's items and their first chunk index
                    p[i] = ptr[i];
                    l[i] = len[i];
                    first[i + 1] = first[i] + (len[i] + kChunk - 1) / kChunk;
                }
            }
            uint64_t acc = 0;
            for (int i = 0; m > 0;) {
                if (stop.load(std::memory_order_relaxed)) break;
                const size_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= first[m]) break;
                while (c >= first[i + 1]) ++i;   // chunks are taken in order: the item index only grows
                const size_t off = (c - first[i]) * kChunk, end = std::min(l[i], off + kChunk);
                const volatile uint8_t* q = p[i];
                for (size_t o = off; o < end; o += 64) acc += q[o];
            }
            sink.fetch_add(acc, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu);
                --busy;
            }
            cv_done.notify_all();
        }
    }
    void halt() {   // the tier, before its pool runs: the warm threads stop within one chunk
        std::unique_lock<std::mutex> lk(mu);
        stop = true;
        cv_done.wait(lk, [&] { return busy == 0; });
    }
    void start(const uint8_t* const* p, const size_t* l, int m) {
        std::unique_lock<std::mutex> lk(mu);
        stop = true;
        cv_done.wait(lk, [&] { return busy == 0; });   // no thread runs, and none snapshots before we unlock
        n = std::min(m, kMaxItems);
        for (int i = 0; i < n; ++i) { ptr[i] = p[i]; len[i] = l[i]; n_bytes += (int64_t) l[i]; }
        n_items += n;
        next = 0;
        stop = false;
        ++gen;
        lk.unlock();
        cv.notify_all();
    }
};

/// STRATA_GPU_TIER_STATS=1: the device-side tier decision's
/// shadow - measurement only.  gpu_tier_snap(l) takes what a plan kernel queued behind layer l's router would read
/// (each expert's VRAM slot address, 0 = not resident); gpu_run_n_ex asks whether that plan would have served the whole
/// call (every distinct expert VRAM-resident and nothing host-only in play: the "fast" case) and whether the host's own
/// classification agrees, slot address for slot address (a mismatch would make the device path inexact).
struct GpuTierShadow {
    std::vector<unsigned long long> snap;   ///< [n_experts] slot address per expert at the snapshot (0: not resident)
    int64_t snap_layer = -1;                ///< the layer snapped (-1: none pending)
    bool snap_ok = false;                   ///< the caller allowed the device path for it
    struct Win {
        int64_t calls = 0, refused = 0, dev = 0, host_hit = 0, host_hit_pf = 0, mismatch = 0;
        int64_t why[8] = {};                ///< refusals: 0 no snapshot / caller, 1 host sum, 2 fixed split, 3 remote,
                                            ///< 4 defer, 5 CPU q8_1, 6 no VRAM cache
        int64_t rows[8] = {}, rows_dev[8] = {};   ///< calls / device-plan calls by pass rows (1..7, 8+)
        double ms_all = 0, ms_dev = 0;      ///< host ms in the tier calls, all / the ones the plan would take
    } w, tot;
};

/// pf_e's size: the regular prefetch uses kMaxPf of it, an STRATA_IDLE_PREFETCH bank up to kIpfSlotsMax
constexpr int kIpfSlotsMax = 16;

#if defined(DS4_MOE_CUDA)
/// STRATA_IDLE_PREFETCH=1 (default off = the D3 prefetch
/// exactly as before).  Prefetch that never queues ahead of a demand copy.  Measured: a 10 MB prefetch copy
/// sitting in the one H2D queue ahead of a layer's demand copies (and readbacks) cost 14-15%; CUDA stream priorities
/// do not help (cuda_runtime_api.h, cudaStreamCreateWithPriority: "only compute kernels launched in priority streams
/// are affected ... no effect on host-to-device and device-to-host memory operations"), so the order is decided on
/// the HOST:
///   - a feeder thread copies predicted experts in chunks (STRATA_IDLE_PF_CHUNK_KB, default 1024) on its own stream,
///     with at most STRATA_IDLE_PF_INFLIGHT (default 1) chunks on the bus, and issues a chunk only while no demand copy
///     is pending: from the moment a tier call starts (the routing is known) until the copy stream it queued its
///     demand copies on has drained, nothing is issued.  A demand copy (or readback) waits at most the chunks already
///     in flight when its call began: 1 x 1 MiB = ~45 us at 23.5 GB/s.
///   - targets: layer l + STRATA_IDLE_PF_AHEAD (default 2) from the D3 spec prediction made on the state entering l
///     (the file-tier read-ahead's prediction when that runs, else the same graph queued for this), refreshed by layer
///     l's own prediction (prefetch_multi) at its start: up to STRATA_IDLE_PF_SLOTS (default 8) non-resident, pinned
///     arena experts among the first STRATA_IDLE_PF_TOPN (default 16) of the ranked union.  A refresh drops the
///     not-yet-complete experts that fell out of the list (their remaining chunks are never issued).
///   - each target layer has a bank of staging slots (ahead + 1 banks, VRAM = banks x slots x blob).  The tier call of
///     layer l uses its bank's COMPLETE experts as prefetch slots (the regular staging path: a routed one is a hit and
///     is admitted to the VRAM cache by vram_lru's device copy); partial and unrouted ones are dropped.  Nothing is
///     ever written into the VRAM cache by the prefetch itself, so it never evicts an expert a layer needs.
///   - a bank is rewritten only after the call that read it is done on the card (an event, checked on the host).
/// Placement only (class B): the maths is unchanged, but route bias reads residency, so at bias 0.28 the text may move.
/// STRATA_IDLE_PF_EVERY=N (default 64): the "idlepf:" stats line every N passes.
struct IdlePfCfg {
    bool on = false;
    int64_t chunk = 1 << 20;
    int ahead = 2, inflight = 1, slots = 8, topn = 16, every = 64;
};
static const IdlePfCfg& idle_cfg() {
    static const IdlePfCfg c = [] {
        IdlePfCfg r;
        auto iv = [](const char* k, int d) { const char* v = std::getenv(k); return v && *v ? std::atoi(v) : d; };
        const char* on = std::getenv("STRATA_IDLE_PREFETCH");
        r.on = on && on[0] == '1';
        r.chunk = (int64_t) std::max(64, std::min(16384, iv("STRATA_IDLE_PF_CHUNK_KB", 1024))) * 1024;
        r.ahead = std::max(0, std::min(4, iv("STRATA_IDLE_PF_AHEAD", 2)));
        r.inflight = std::max(1, std::min(8, iv("STRATA_IDLE_PF_INFLIGHT", 1)));
        r.slots = std::max(1, std::min(kIpfSlotsMax, iv("STRATA_IDLE_PF_SLOTS", 8)));
        r.topn = std::max(1, std::min(64, iv("STRATA_IDLE_PF_TOPN", 16)));
        r.every = std::max(1, iv("STRATA_IDLE_PF_EVERY", 64));
        return r;
    }();
    return c;
}

struct IdlePf {
    struct Ent {
        int32_t e = -1;
        const uint8_t* src = nullptr;
        int64_t bytes = 0, off = 0;   ///< blob bytes; bytes issued so far (off == bytes: every chunk is on its way)
        int rank = 0;                 ///< position in the latest plan (the feeder takes the lowest first)
        bool live = false;
    };
    struct Bank {
        int64_t layer = -1;           ///< the layer its live entries are for (-1: none)
        Ent ent[kIpfSlotsMax];
        uint8_t* dev = nullptr;       ///< slots x blob bytes of VRAM
        cudaEvent_t ready = nullptr;  ///< recorded on `s` at the take: every chunk issued until then (the tier waits)
        cudaEvent_t freed = nullptr;  ///< recorded on the tier stream after the call that read the bank
        bool free_pending = false;    ///< `freed` recorded and not yet seen complete: no chunk may write the bank
    };
    struct St {   ///< one window (printed every cfg.every passes)
        int64_t passes = 0, takes = 0, takes_bank = 0;
        int64_t chunks = 0, bytes = 0;              ///< issued
        int64_t exp_full = 0;                       ///< experts whose last chunk was issued
        int64_t used = 0, used_bytes = 0;           ///< complete at the take and routed (served from the bank)
        int64_t full_unrouted = 0, full_unrouted_bytes = 0;
        int64_t partial = 0, partial_bytes = 0, partial_routed = 0;   ///< incomplete at the take (bytes issued)
        int64_t cancelled = 0, cancelled_bytes = 0; ///< dropped by a refresh / pass end with chunks issued
        int64_t unissued = 0;                       ///< planned, never started (no bytes spent)
        int64_t inflight_takes = 0, inflight_bytes = 0;   ///< calls that began with chunks still on the bus
        double delay_ms = 0, delay_max = 0;         ///< measured: prefetch-stream busy after the call's start
        int64_t delay_n = 0, delay_skipped = 0;
        int64_t distinct = 0, resident = 0, covered = 0;   ///< routed distinct experts / VRAM-resident / from the bank
        double lock_ms = 0;                         ///< host ms the tier calls waited for the feeder's mutex (a submit)
        int64_t adapt_syncs = 0;                    ///< --arena-adapt calls that drained the prefetch stream
    } st;
    std::vector<Bank> bank;
    int nbank = 0;
    int64_t B = 0;                    ///< slot stride (the tier's blob)
    void* d_mem = nullptr;
    cudaStream_t s = nullptr;
    std::vector<cudaEvent_t> cev;     ///< chunk completion events, a ring of cfg.inflight
    std::vector<int64_t> cbytes;
    int c_head = 0, c_n = 0;
    cudaEvent_t dem = nullptr;        ///< the last tier call's demand-copy stream drained
    bool dem_pend = false, dem_open = false, armed = false, stop = false;
    int64_t cur = 0;                  ///< the next layer whose tier call comes (the feeder serves it first)
    int took = -1;                    ///< the bank the running call reads (restored by idle_after)
    void* d_pf_own = nullptr;
    cudaEvent_t ev_pf_own = nullptr;
    int64_t full_pend = 0;            ///< experts completed since the last take (-> Ds41MoeStats::prefetch_issued)
    static constexpr int kPairs = 32; ///< demand-delay timing pairs {a: demand stream at the call's start, b: `s`}
    cudaEvent_t tev[2 * kPairs] = {};
    int t_head = 0, t_n = 0;
    int device = -1;
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
};
#endif

struct Ds41MoeImpl {
    Ds41MoeGeom g;
    int64_t top_k_init = 0;           ///< g.top_k at init: every K-sized buffer's size (set_active_top_k's ceiling)
    Ds41MoeConfig cfg;
    Ds41BlobSource* blobs = nullptr;
    std::unique_ptr<Ds41BlobSource> owned_blobs;
    cpu::NativeFmt f;                 ///< the largest routed layer's (buffer sizing; the uniform geometry's only one)
    int64_t blob = 0;                 ///< the largest blob (buffer strides)
    std::vector<cpu::NativeFmt> fl;   ///< per MODEL layer; fl[l].bytes == 0 for a layer without routed experts
    std::vector<int64_t> bl;          ///< per layer blob bytes
    bool mixed_sizes = false;         ///< blob size differs between routed layers (MiMo): cache opened at seed
    std::shared_ptr<cpu::ExpertPool> pool;   ///< own, or Ds41MoeConfig::shared_pool (--gpus)
    std::vector<uint8_t> nact;        ///< the Q8_K activation the CPU kernel consumes
    cpu::ActQ actq;                   ///< the same for a Q2_0 class on Strata's own Q2_0 kernels (q2_native_kernels)
    std::vector<cpu::ActQ> actq_n;    ///< gpu_run_n_ex: one per pass token, for its Q2_0-class CPU jobs
    std::vector<uint8_t> nact_n;      ///< run_multi: kMaxTok of them, f.act_bytes apart
    /// One input-activation buffer per DISTINCT gate/up activation format among the classes (kNativeActBytes
    /// each, `nact_multi_act[b]` its `gu_act`), so the one-dispatch-per-layer path quantizes the layer's
    /// activation once per format instead of once per class.  The Q2_0-native classes share `actq`.
    std::vector<uint8_t> nact_multi;
    std::vector<int> nact_multi_act;
    std::vector<uint8_t> nact_multi_n;   ///< run_multi per-expert: kMaxTok x nact_multi_act x kNativeActBytes
    std::vector<float> parts_n;       ///< run_multi: the pool's outputs, one row per (token, k) entry
    std::vector<float> parts;         ///< top_k * n_embd, one expert output per routing index
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<uint8_t> ftmp;        ///< the file tier's read buffer, top_k blobs
    Ds41MoeStats st;
    std::vector<double> sal_sum;      ///< REAP: sum over routed tokens of w * ||expert output|| (cfg.saliency)
    std::vector<int64_t> sal_cnt;
    std::vector<float> sal_parts;
    bool inited = false;
    int64_t admitted = 0;
    double pcie_carry = 0.0, pf_carry = 0.0;
    // STRATA_BALANCE: the per-layer CPU / PCIe split's cost model (microseconds).  The CPU rate is learned online from
    // the pool's own wall time; the card's DMA rate is the measured pinned H2D rate (~23 GB/s); hits cost a kernel each.
    double bal_cpu_us_mb = 30.0, bal_cpu_fix_us = 40.0, bal_gpu_us_mb = 43.5, bal_gpu_fix_us = 25.0, bal_hit_us = 20.0;
    int32_t pf_e[kIpfSlotsMax] = {};  ///< kMaxPf for the regular prefetch; an STRATA_IDLE_PREFETCH bank's slots (-1: none)
    int pf_n = 0;                     ///< staging slots the last prefetch() filled
    int32_t pf_next_e[Ds41MoeConfig::kMaxPf] = {};   ///< STRATA_D3_PF_EARLY: prefetch_next's experts (d_pf_next)
    int pf_next_n = 0;
    int64_t pf_next_layer = -1;       ///< the layer they are for (-1: none)
    std::unique_ptr<Gpu> gpu;         ///< null in a CPU-only tier
    std::unique_ptr<DeferWork> defer; ///< STRATA_DEFER: the background pool and its one batch in flight
    std::unique_ptr<L3Warm> l3warm;   ///< STRATA_D3_L3WARM: the cache-warming threads (warm_multi)
    std::vector<int64_t> last_use;    ///< arena_adapt: (layer, expert) -> the run() call that last used it
    int64_t tick = 0;
    bool prompt_pass = false;         ///< STRATA_PASS_SPLIT_FIXED=1: inside the caller's short-prompt passes (set_prompt_pass)
    bool fixed_snap = false;          ///< STRATA_PASS_SPLIT_FIXED: fixed_res taken (at the first fixed-split call)
    std::vector<uint8_t> fixed_res;   ///< ... (layer, expert) -> resident in VRAM then (the seed): the GPU side of the split
    bool sum_rec = false;             ///< STRATA_SUM_NOSYNC: ev_sum recorded, its copies may still read host staging
    bool sum_take = false;            ///< ... and the caller has not taken it yet (take_sum_event)
    int64_t run_seq = 0;              ///< gpu_run calls (spec_read tags its slots with the call that will use them)
    int64_t run_layer = -1;           ///< the layer of the last gpu_run call
    std::vector<int64_t> vlast;       ///< vram_lru: (layer, expert) -> the run() call that last used its VRAM copy
    std::vector<int64_t> vmiss;       ///< vram_lru: (layer, expert) -> the layer's call count at its last miss
    std::vector<int64_t> lcalls;      ///< vram_lru: run() calls per layer (= decode tokens)
    FILE* trace = nullptr;            ///< trace_open: the session-13 routing trace (measurement only)
    Ds41DmaTrace dtr;                 ///< STRATA_DMA_TRACE: the counters since the last dma_trace_take
    /// warm_reseed: (layer, expert) that held a VRAM slot when the cache was last released, most recently used
    /// first.  A seed consumes it: those experts fill the first STRATA_WARM_SHARE (default 500) per mille of the
    /// slots, the global rank the rest.  Empty = off.
    std::vector<std::pair<int32_t, int32_t>> warm;
#if defined(DS4_MOE_CUDA)
    std::unique_ptr<ChunkStage> cstage;   ///< chunk_prefetch: the two pinned slabs
    std::unique_ptr<RaStage> rstage;      ///< STRATA_BM_PREFILL_READAHEAD: the guessed experts' two pinned slabs
    bool ra_failed = false;               ///< ... their allocation failed once: off for this tier
    std::unique_ptr<IdlePf> ipf;          ///< STRATA_IDLE_PREFETCH (null = off)
#endif
    std::unique_ptr<Rebal> rebal;         ///< STRATA_ARENA_REBAL (null = off)
    std::vector<std::array<int32_t, 3>> shrunk;   ///< shrink_cache_for: (slot, layer, expert) evicted, for regrow_cache
    /// STRATA_PROMPT_SEED_VRAM=1 (off by default): (layer, expert) -> tokens routed to it since the last
    /// shrink_cache_for (the prompt batch, plus any lazy-regrow decode), counted while `pseed_on`.  regrow_cache
    /// refills the freed tail slots from these counts first (most-routed first), the evicted experts after.
    std::vector<int32_t> pseed;
    std::unique_ptr<GpuTierShadow> gts;   ///< STRATA_GPU_TIER_STATS (null: off)
    bool pseed_on = false;
};

/// STRATA_PROMPT_SEED_VRAM=1: seed the freed VRAM tail after a kept-cache prompt batch from that batch's routing
inline bool d11_prompt_seed_on() {
    static const bool on = ds41_env("STRATA_PROMPT_SEED_VRAM", "STRATA_D11_PROMPT_SEED_VRAM") && std::atoi(ds41_env("STRATA_PROMPT_SEED_VRAM", "STRATA_D11_PROMPT_SEED_VRAM")) > 0;
    return on;
}

void rebal_count(Ds41MoeImpl& im, int64_t layer, const int32_t* ids, int64_t n);   // defined with rebalance_*
#if defined(DS4_MOE_CUDA)
static bool idle_open(Ds41MoeImpl& im);    // STRATA_IDLE_PREFETCH (defined with the prefetch)
static void idle_reset(Ds41MoeImpl& im);
#endif
std::vector<std::pair<int32_t, int32_t>> rebal_ranked(const Ds41MoeImpl& im);       // defined with rebalance_*


// ---- the one place a blob's address is decided: the arena first, the blob source second ----------------

/// Returns `(layer, expert)`'s blob and sets `*from_file` when it had to be read into slot `scratch` of `ftmp`.
/// The pointer is valid until the next call with the same `scratch` slot, which is all `run` needs.
const uint8_t* acquire(Ds41MoeImpl& im, int64_t layer, int64_t expert, int scratch, bool* from_file) {
#if defined(DS4_MOE_CUDA)
    if (im.gpu) {
        if (const uint8_t* p = im.gpu->arena.ptr(layer, expert)) {
            *from_file = false;
            return p;
        }
    }
#endif
    *from_file = true;
    ++im.st.file_tier;
    if (im.ftmp.size() < (size_t) (scratch + 1) * (size_t) im.blob)
        im.ftmp.resize((size_t) std::max<int64_t>(im.g.top_k, scratch + 1) * (size_t) im.blob);
    uint8_t* dst = im.ftmp.data() + (size_t) scratch * (size_t) im.blob;   // max-blob stride, layer's bytes
    const double t0 = now_ms();
    im.blobs->read(layer, expert, dst);
    im.st.file_ms += now_ms() - t0;
    return dst;
}

/// Sizes `ftmp` for `n` file-tier slots BEFORE a batch's first acquire().  acquire() grows `ftmp` on demand, and a
/// grow reallocates - so in a batch whose slot index passes top_k (a multi-token pass: up to kMaxEnt distinct
/// CPU misses) every earlier job's `blob` pointer into `ftmp` dangled, and the pool then read freed memory (the D3
/// SIGSEGV in ggml_vec_dot_q3_K_q8_K).  Call it with the batch's CPU-miss count; acquire() then never grows.
void reserve_ftmp(Ds41MoeImpl& im, int n) {
    const size_t need = (size_t) std::max<int64_t>(im.g.top_k, n) * (size_t) im.blob;
    if (im.ftmp.size() < need) im.ftmp.resize(need);
}

// ================================ prompt-prefill expert staging ================================
//
// The measured prompt (4096 tokens, chunk 2048) spends 52.9 s of its 85 s waiting on its own file-tier reads:
// run_chunk(l) reads layer l's file-tier experts on its critical path, so the NVMe reads never overlap the dense
// half or the previous layer.  antirez's ds4 does the opposite during prefill - one background thread reads EVERY
// routed expert of layer l+1 with its own fds while layer l computes (ds4.c:42471-42484, ds4_cuda.cu:29290-29393,
// report §A4), which is what turns the latency-bound reads into a bandwidth-bound pipeline.  This is that
// mechanism for our tier: two pinned host slabs ping-pong.  While layer l runs, a reader pool fills the other slab
// with layer l+1's file-tier experts (every expert of l+1 that is neither VRAM-resident nor in the RAM arena - at a
// prompt batch of >= 256 rows nearly all 384 are routed); run_chunk(l+1) then DMAs straight out of the slab.  A blob
// is published only when its read is complete (the job is joined before the slab is consumed), the reads are issued
// in file order by expert id (= the order run_chunk wants them), and a layer whose file tier does not fit the slabs
// is left to run_chunk's own wave reader (no behaviour change).

#if defined(DS4_MOE_CUDA)

/// MIMO_CHUNK_PROF: the staging's own numbers (the layer's file wait is no longer inside run_chunk, so the chunk
/// profile alone would not show that the reads happened at all).
struct ChunkPfProf {
    int64_t layers = 0;    ///< whole layers prefetched (read to completion)
    int64_t blobs = 0;     ///< blobs read into the slabs
    int64_t used = 0;      ///< file-tier DMAs served out of a slab by run_chunk
    int64_t dmas = 0;      ///< file-tier DMAs run_chunk issued (covered + not covered)
    int64_t off = 0;       ///< passes whose file tier the slab did NOT cover (they fell back to the wave reader)
    int64_t checked = 0;   ///< DS41_PF_CHECK: staged blobs re-read with read() and compared
    int64_t bad = 0;       ///< ...of which the staged bytes differed
    double gb = 0;         ///< bytes read into the slabs
    double ms = 0;         ///< summed reader-job wall time (across 8-16 threads)
};
ChunkPfProf g_pf;

struct ChunkStage {
    uint8_t* slab[2] = {nullptr, nullptr};
    int64_t cap = 0;                 ///< bytes of EACH slab (sized to one layer's file tier)
    int cur = 0;                     ///< the slab holding the layer being run
    int64_t layer[2] = {-1, -1};     ///< the layer each slab holds (-1 = none)
    std::vector<int32_t> e[2];       ///< staged expert ids (ascending)
    std::vector<int64_t> off[2];     ///< the slab offset of each staged expert
    std::vector<uint32_t> len[2];    ///< its blob bytes
    std::vector<int32_t> idx[2];     ///< expert id -> index into e[], or -1 (size n_experts)
    std::atomic<int64_t> done[2];    ///< blobs finished (published as they complete)
    std::atomic<int> cancel[2];      ///< the readers stop between blobs when this is set
    std::thread th[2];
    bool running[2] = {false, false};
    double ms[2] = {0, 0};           ///< the reader job's own wall time
    int64_t bytes[2] = {0, 0};       ///< what it read
    std::atomic<int64_t> total[2];   ///< blobs the job was asked for
};

int chunk_pf_threads() {
    static const int n = [] {
        const char* e = std::getenv("DS41_PF_THREADS");
        const int v = e ? std::atoi(e) : 16;
        return v < 1 ? 1 : (v > 32 ? 32 : v);
    }();
    return n;
}

/// The next routed layer after `layer` (chunk_prestage's own rule), or -1 when `layer` is the last one.
int64_t chunk_next_routed(const Ds41MoeImpl& im, int64_t layer) {
    for (int64_t k = 1; k < im.g.n_layers; ++k) {
        const int64_t nl = (layer + k) % im.g.n_layers;
        if (im.g.routed(nl)) return nl;
    }
    return -1;
}

/// The bytes `layer`'s file-tier experts occupy (the slab a prefetch of it would need).
int64_t chunk_stage_want(Ds41MoeImpl& im, int64_t layer) {
    Gpu& gp = *im.gpu;
    int64_t at = 0;
    for (int64_t e = 0; e < im.g.n_experts; ++e) {
        if (gp.cache && !im.cfg.no_cache && gp.cache->slot_of(layer, e) >= 0) continue;
        if (gp.arena.base && gp.arena.ptr(layer, e)) continue;
        at += (int64_t) im.bl[(size_t) im.g.cls(layer, e)];
    }
    return at;
}

/// The staged expert list for slab `s`: `layer`'s file-tier experts, ascending id = the order run_chunk's own
/// `order[2]` uses (so a lookup is an index).  -1 when a layer does not fit the slab (the caller falls back).
int64_t chunk_stage_build(Ds41MoeImpl& im, int s, int64_t layer) {
    ChunkStage& cs = *im.cstage;
    cs.layer[s] = -1;   // a partial build must never look like a staged layer
    cs.e[s].clear();
    cs.off[s].clear();
    cs.len[s].clear();
    if (cs.idx[s].size() != (size_t) im.g.n_experts) cs.idx[s].assign((size_t) im.g.n_experts, -1);
    else std::fill(cs.idx[s].begin(), cs.idx[s].end(), -1);
    Gpu& gp = *im.gpu;
    int64_t at = 0;
    for (int64_t e = 0; e < im.g.n_experts; ++e) {
        if (gp.cache && !im.cfg.no_cache && gp.cache->slot_of(layer, e) >= 0) continue;
        if (gp.arena.base && gp.arena.ptr(layer, e)) continue;
        const uint32_t bl = (uint32_t) im.bl[(size_t) im.g.cls(layer, e)];
        if (at + (int64_t) bl > cs.cap) return -1;
        cs.idx[s][(size_t) e] = (int32_t) cs.e[s].size();
        cs.e[s].push_back((int32_t) e);
        cs.off[s].push_back(at);
        cs.len[s].push_back(bl);
        at += (int64_t) bl;
    }
    cs.done[s].store(0);
    cs.cancel[s].store(0);
    cs.total[s].store((int64_t) cs.e[s].size());
    cs.layer[s] = layer;
    return at;
}

/// Start the reader job for slab `s` on its own thread (which fans out to `chunk_pf_threads()` preads).  The caller
/// must have joined the slab first.
void chunk_stage_run(Ds41MoeImpl& im, int s) {
    ChunkStage& cs = *im.cstage;
    if (cs.running[s]) return;
    if (cs.e[s].empty()) {   // nothing file-tier in this layer: staged-empty is a valid, complete answer
        cs.bytes[s] = 0;
        cs.ms[s] = 0;
        return;
    }
    cs.running[s] = true;
    cs.th[s] = std::thread([&im, s] {
        ChunkStage& c = *im.cstage;
        const int64_t n = (int64_t) c.e[s].size();
        const int64_t L = c.layer[s];
        const double t0 = now_ms();
        std::atomic<int64_t> next{0}, got{0};
        const int nth = (int) std::min<int64_t>(n, (int64_t) chunk_pf_threads());
        const size_t sc = std::max<size_t>(im.blobs->read_staged_scratch(), 4096);
        std::vector<std::thread> rd;
        for (int k = 0; k < nth; ++k)
            rd.emplace_back([&, k] {
                void* q = nullptr;
                uint8_t* scratch = ds41_sys::posix_memalign(&q, 4096, sc) == 0 ? (uint8_t*) q : nullptr;
                for (int64_t i; (i = next.fetch_add(1)) < n;) {
                    if (c.cancel[s].load(std::memory_order_relaxed)) break;
                    uint8_t* dst = c.slab[s] + c.off[s][(size_t) i];
                    if (scratch) im.blobs->read_staged(L, c.e[s][(size_t) i], dst, scratch, sc);
                    else im.blobs->read(L, c.e[s][(size_t) i], dst);
                    got.fetch_add((int64_t) c.len[s][(size_t) i], std::memory_order_relaxed);
                    c.done[s].fetch_add(1, std::memory_order_release);
                }
                ds41_sys::aligned_free(scratch);
            });
        for (auto& t : rd) t.join();
        c.bytes[s] = got.load();
        c.ms[s] = now_ms() - t0;
        // DS41_PF_CHECK=1: the staged bytes against the buffered read() they replace, byte for byte.  The read_staged
        // path slices an O_DIRECT span, and a wrong alignment would look exactly like the GPU prefill's own run-to-run
        // drift in the logits - so the identity is checked here instead of inferred from the outputs.
        static const bool check = std::getenv("DS41_PF_CHECK") != nullptr;
        if (check) {
            const int64_t nd = std::min<int64_t>(c.done[s].load(), n);
            std::vector<uint8_t> ref((size_t) im.blob), gotb((size_t) im.blob);
            int64_t bad = 0;
            for (int64_t i = 0; i < nd; ++i) {
                const uint32_t len = c.len[s][(size_t) i];
                im.blobs->read(L, c.e[s][(size_t) i], ref.data());
                std::memcpy(gotb.data(), c.slab[s] + c.off[s][(size_t) i], len);
                if (std::memcmp(ref.data(), gotb.data(), len) != 0) ++bad;
            }
            g_pf.bad += bad;
            g_pf.checked += nd;
            std::fprintf(stderr, "chunk prefetch CHECK: layer %lld - %lld of %lld staged blobs differ from read()\n",
                         (long long) L, (long long) bad, (long long) nd);
        }
        g_pf.blobs += c.done[s].load();
        g_pf.gb += (double) c.bytes[s] / 1e9;
        g_pf.ms += c.ms[s];
        if (c.done[s].load() >= n) ++g_pf.layers;
    });
}

void chunk_stage_join(Ds41MoeImpl& im, int s) {
    ChunkStage& cs = *im.cstage;
    if (!cs.running[s]) return;
    cs.th[s].join();
    cs.running[s] = false;
}

/// Allocate the two slabs once, sized to the largest routed layer's file tier and capped by cfg.chunk_prefetch_gib
/// (else by what host RAM can spare above cfg.mem_floor_gib).  False = prefetch off (a layer would not fit, or the
/// pinned allocation failed) - the caller then leaves run_chunk's on-demand reader in charge.
bool chunk_stage_alloc(Ds41MoeImpl& im) {
    if (im.cstage) return true;
    if (im.cfg.cpu_only || !im.gpu) return false;
    im.cstage.reset(new ChunkStage());
    int64_t want = 0;
    for (int64_t l = 0; l < im.g.n_layers; ++l)
        if (im.g.routed(l)) want = std::max(want, chunk_stage_want(im, l));
    int64_t cap = want;
    if (im.cfg.chunk_prefetch_gib > 0) cap = std::min(cap, (int64_t) (im.cfg.chunk_prefetch_gib * 1073741824.0 / 2.0));
    const int64_t avail = mem_available_gib();
    if (avail >= 0) cap = std::min(cap, std::max<int64_t>(0, (avail - (int64_t) im.cfg.mem_floor_gib - 2) * 1073741824LL / 2));
    if (want <= 0 || cap < want) {
        std::fprintf(stderr, "chunk prefetch: off - a layer's file tier is %.2f GiB, the slab budget is %.2f GiB\n",
                     want / 1073741824.0, (want <= 0 ? 0.0 : cap / 1073741824.0));
        im.cstage.reset();
        return false;
    }
    ChunkStage& cs = *im.cstage;
    cs.cap = cap;
    for (int i = 0; i < 2; ++i) {
        cs.done[i].store(0);
        cs.cancel[i].store(0);
        cs.total[i].store(0);
        if (cudaMallocHost((void**) &cs.slab[i], (size_t) cap) != cudaSuccess) {
            std::fprintf(stderr, "chunk prefetch: off - a pinned slab of %.2f GiB failed\n", cap / 1073741824.0);
            for (int j = 0; j < i; ++j) cudaFreeHost(cs.slab[j]);
            im.cstage.reset();
            return false;
        }
    }
    std::fprintf(stderr, "chunk prefetch: two %.2f GiB pinned slabs, %d reader threads (layer file tier up to %.2f GiB)\n",
                 cap / 1073741824.0, chunk_pf_threads(), want / 1073741824.0);
    return true;
}

/// Makes `layer`'s file-tier experts available in a slab (a synchronous fill when they were not prefetched), then
/// starts the NEXT routed layer's fill into the other slab.  Returns the slab holding `layer`, or -1 (use the
/// on-demand reader).  Called once per run_chunk(layer), before its class passes consume the slab.
int chunk_pf_prepare(Ds41MoeImpl& im, int64_t layer, int n) {
    if (!im.cfg.chunk_prefetch || !im.gpu || im.cfg.cpu_only) return -1;
    // STRATA_CHUNK_PF_MIN (rows; default: never - see below): the slabs stage a layer's WHOLE file tier before its routing is known -
    // a win only when the call routes most of it.  s11 (512K serve turns, batch s, prefetch on / off): fresh 8000
    // 33.7 / 38.8, +1000 tokens 19.2 / 22.0, +272 tokens 18.3 / 14.5 (it routes ~39% of the file tier) -> break-even
    // ~690 rows.  Below the cut the class passes read only the routed file-tier experts (the on-demand reader).
    // After the wave reader went to 32 threads x 8 parts (5.3 GB/s for the ROUTED experts only), reading on demand
    // beats the whole-layer prefetch at every size measured (512K turns, gate 640 / never: fresh 8000 33.6 / 32.4 s,
    // +1000 19.1 / 16.6 s, +272 10.5 / 10.5 s) -> default never; the slabs (2 x 2.71 GiB pinned) are then never
    // allocated either.  STRATA_CHUNK_PF_MIN=<rows> brings it back.
    static const int pf_min = std::getenv("STRATA_CHUNK_PF_MIN") ? std::atoi(std::getenv("STRATA_CHUNK_PF_MIN")) : (1 << 30);
    if (n < pf_min) return -1;
    if (!chunk_stage_alloc(im)) return -1;
    ChunkStage& cs = *im.cstage;
    int s = -1;
    for (int i = 0; i < 2; ++i)
        if (cs.layer[i] == layer) s = i;
    if (s < 0) {   // the first chunk's layer 0, a non-consecutive call, or a previous miss: fill synchronously
        s = 0;
        chunk_stage_join(im, s);
        if (chunk_stage_build(im, s, layer) < 0) {
            cs.layer[s] = -1;
            return -1;
        }
        chunk_stage_run(im, s);
    }
    chunk_stage_join(im, s);   // the whole layer must be in the slab before its DMAs start (antirez's publish rule)
    cs.cur = s;                // the slab gpu_run_chunk consumes (and the covers check looks at)
    const int64_t nx = chunk_next_routed(im, layer);
    if (nx >= 0 && nx != layer) {
        const int o = 1 - s;
        if (cs.layer[o] != nx) {
            cs.cancel[o].store(1);
            chunk_stage_join(im, o);
            cs.layer[o] = -1;
            if (chunk_stage_build(im, o, nx) >= 0) chunk_stage_run(im, o);
        }
    }
    return cs.layer[s] == layer ? s : -1;
}

/// Join the readers and free the slabs (pinned host memory; safe to call at any time, called only from close()).
void chunk_stage_close(Ds41MoeImpl& im) {
    if (!im.cstage) return;
    for (int i = 0; i < 2; ++i) {
        im.cstage->cancel[i].store(1);
        chunk_stage_join(im, i);
        if (im.cstage->slab[i]) cudaFreeHost(im.cstage->slab[i]);
        im.cstage->slab[i] = nullptr;
    }
    im.cstage.reset();
}

// ================================ STRATA_BM_PREFILL_READAHEAD ================================
//
// Router-guessed read-ahead for prompt batches (Big-MoE-Small-Box, src/bigmoe/engine/warm_prefill.py: _start_ahead /
// _take_ahead; their claim -17..-25% TTFT at 1.6-6K tokens).  chunk_prefetch above reads a layer's WHOLE file tier
// before its routing is known and lost to the on-demand wave reader (round notes at chunk_pf_prepare); today the
// routed file-tier experts of layer l+1 are only read once run_chunk(l+1) has its routing, i.e. after layer l's experts
// AND layer l+1's attention.  Here the caller guesses layer l+1's routing right after layer l's attention (l+1's router
// on l's expert input: Ds41Dense::guess_route), and the most-picked FILE-TIER guesses start reading into a pinned slab
// on chunk_pf_threads() readers, most likely first, while run_chunk(l) and the attention of l+1 run.  When l+1 routes:
//   - guesses it does not route and nobody has started reading are dropped (ra_retarget: queued -> dropped);
//   - routed guesses DMA out of the slab (waiting for any still being read);
//   - routed experts that were not guessed (or were dropped by an earlier piece of the layer) go to the wave reader,
//     which starts at once - the misses read alongside the guesses still in flight.
// The DMAed bytes are the same blob bytes read() gives and the entry layout / launch order of run_chunk is unchanged
// (only a file blob's SOURCE pointer differs): exact.  Two slabs ping-pong (the one being filled is never the one the
// next run_chunk consumes); a slab is reused only after the DMAs out of it completed (its `used` event).

struct RaProf {
    int64_t hints = 0;     ///< layers guessed
    int64_t guessed = 0;   ///< experts queued for reading
    int64_t read = 0;      ///< ... read into a slab
    int64_t dropped = 0;   ///< ... dropped unread by the real routing
    int64_t wasted = 0;    ///< ... read (or being read) but not routed
    int64_t hit = 0;       ///< routed file-tier DMAs served from a slab
    int64_t miss = 0;      ///< routed file-tier DMAs left to the wave reader on a guessed layer
    double gb = 0;         ///< bytes read into the slabs
    double ms = 0;         ///< summed reader-job wall time
    double wait_ms = 0;    ///< run_chunk waiting for a guess still being read
};
RaProf g_ra;

struct RaStage {
    uint8_t* slab[2] = {nullptr, nullptr};
    int64_t cap = 0;                    ///< bytes of each slab
    int next = 0;                       ///< the slab the next hint fills
    int64_t layer[2] = {-1, -1};        ///< the layer each slab holds guesses of (-1 = none)
    std::vector<int32_t> e[2];          ///< the guessed experts, most picked first (= read order)
    std::vector<int64_t> off[2];        ///< each one's slab offset
    std::vector<uint32_t> len[2];       ///< its blob bytes
    std::vector<int32_t> idx[2];        ///< expert id -> index into e[], or -1 (size n_experts)
    std::unique_ptr<std::atomic<int>[]> state[2];   ///< per index: 0 queued, 1 reading, 2 in the slab, 3 dropped
    std::atomic<int> cancel[2];         ///< readers stop between blobs (slab reuse / close)
    std::thread th[2];
    bool running[2] = {false, false};
    int64_t r_n[2] = {0, 0}, r_bytes[2] = {0, 0};   ///< the job's blobs and bytes read (added up at its join)
    double r_ms[2] = {0, 0};                         ///< its wall time
    cudaEvent_t used[2] = {nullptr, nullptr};   ///< recorded on s_cp after run_chunk's last DMA out of the slab
    bool used_rec[2] = {false, false};
};

bool ra_env_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_BM_PREFILL_READAHEAD"); return e && *e && std::strcmp(e, "0") != 0; }();
    return on;
}

/// STRATA_BM_PREFILL_READAHEAD_MIN (rows, default 1024): narrower calls are not guessed (Big-MoE reads ahead only
/// past 1,024 rows; a small turn routes a small share of the file tier and its guesses would mostly be wasted reads).
int ra_min_rows() {
    static const int n = [] {
        const char* e = std::getenv("STRATA_BM_PREFILL_READAHEAD_MIN");
        return e && *e ? std::max(1, std::atoi(e)) : 1024;
    }();
    return n;
}

void ra_join(Ds41MoeImpl& im, int s) {
    RaStage& rs = *im.rstage;
    if (!rs.running[s]) return;
    rs.th[s].join();
    rs.running[s] = false;
    g_ra.read += rs.r_n[s];
    g_ra.gb += (double) rs.r_bytes[s] / 1e9;
    g_ra.ms += rs.r_ms[s];
}

/// Stop the readers, wait for the DMAs out of the slabs and forget what they hold (the slabs stay allocated).
void ra_quiesce(Ds41MoeImpl& im) {
    if (!im.rstage) return;
    RaStage& rs = *im.rstage;
    for (int s = 0; s < 2; ++s) {
        rs.cancel[s].store(1);
        ra_join(im, s);
        if (rs.used_rec[s]) ck(cudaEventSynchronize(rs.used[s]), "read-ahead used");
        rs.used_rec[s] = false;
        rs.layer[s] = -1;
    }
}

void ra_close(Ds41MoeImpl& im) {
    if (!im.rstage) return;
    ra_quiesce(im);
    RaStage& rs = *im.rstage;
    for (int s = 0; s < 2; ++s) {
        if (rs.slab[s]) cudaFreeHost(rs.slab[s]);
        rs.slab[s] = nullptr;
        if (rs.used[s]) cudaEventDestroy(rs.used[s]);
        rs.used[s] = nullptr;
    }
    im.rstage.reset();
}

/// The two pinned slabs, once: STRATA_BM_PREFILL_READAHEAD_MIB each (default 768; at least one blob), capped by what
/// host RAM can spare above cfg.mem_floor_gib.  False = off for this tier (logged once).
bool ra_alloc(Ds41MoeImpl& im) {
    if (im.rstage) return true;
    if (im.ra_failed || im.cfg.cpu_only || !im.gpu) return false;
    const char* mib = std::getenv("STRATA_BM_PREFILL_READAHEAD_MIB");
    int64_t cap = (int64_t) (mib && *mib ? std::max(1, std::atoi(mib)) : 768) * 1048576;
    const int64_t avail = mem_available_gib();
    if (avail >= 0) cap = std::min(cap, std::max<int64_t>(0, (avail - (int64_t) im.cfg.mem_floor_gib - 2) * 1073741824LL / 2));
    if (cap < im.blob) {
        std::fprintf(stderr, "prefill read-ahead: off - %.0f MiB a slab is less than one blob\n", cap / 1048576.0);
        im.ra_failed = true;
        return false;
    }
    im.rstage.reset(new RaStage());
    RaStage& rs = *im.rstage;
    rs.cap = cap;
    for (int s = 0; s < 2; ++s) {
        rs.cancel[s].store(0);
        rs.state[s].reset(new std::atomic<int>[(size_t) std::max<int64_t>(1, im.g.n_experts)]);
        rs.idx[s].assign((size_t) im.g.n_experts, -1);
        if (cudaMallocHost((void**) &rs.slab[s], (size_t) cap) != cudaSuccess ||
            cudaEventCreateWithFlags(&rs.used[s], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "prefill read-ahead: off - a pinned slab of %.0f MiB failed (the pinned budget is full)\n",
                         cap / 1048576.0);
            ra_close(im);
            im.ra_failed = true;
            return false;
        }
    }
    std::fprintf(stderr, "prefill read-ahead (STRATA_BM_PREFILL_READAHEAD): two %.0f MiB pinned slabs, %d reader threads, "
                         "batches of >= %d rows - exact (only which experts are read early changes)\n",
                 cap / 1048576.0, chunk_pf_threads(), ra_min_rows());
    return true;
}

/// A guess of `layer`'s routing (n rows of k ids): rank its file-tier experts by guessed picks and start reading the
/// most picked ones (as many as fit a slab) into the slab the previous hint did not fill.
void ra_hint(Ds41MoeImpl& im, int64_t layer, const int32_t* ids, int n, int k) {
    if (!ra_alloc(im)) return;
    RaStage& rs = *im.rstage;
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    const int s = rs.next;
    rs.next ^= 1;
    rs.cancel[s].store(1);   // its previous job (two hints ago; that layer has run) stops between blobs
    ra_join(im, s);
    if (rs.used_rec[s]) ck(cudaEventSynchronize(rs.used[s]), "read-ahead used");   // the DMAs out of it are done
    rs.used_rec[s] = false;
    rs.layer[s] = -1;
    if (rs.layer[1 - s] == layer) rs.layer[1 - s] = -1;   // a re-hint of the same layer: the newer guess wins
    for (int32_t e : rs.e[s]) rs.idx[s][(size_t) e] = -1;
    rs.e[s].clear();
    rs.off[s].clear();
    rs.len[s].clear();
    std::vector<int32_t> cnt((size_t) NX, 0);
    for (int64_t j = 0; j < (int64_t) n * k; ++j)
        if (ids[j] >= 0 && ids[j] < NX) ++cnt[(size_t) ids[j]];
    std::vector<int32_t> cand;
    for (int64_t e = 0; e < NX; ++e) {
        if (!cnt[(size_t) e]) continue;
        if (gp.cache && !im.cfg.no_cache && gp.cache->slot_of(layer, e) >= 0) continue;   // VRAM-resident
        if (gp.arena.base && gp.arena.ptr(layer, e)) continue;                            // in the RAM arena
        cand.push_back((int32_t) e);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int32_t x, int32_t y) { return cnt[(size_t) x] > cnt[(size_t) y]; });
    int64_t at = 0;
    for (int32_t e : cand) {
        const uint32_t bl = (uint32_t) im.bl[(size_t) im.g.cls(layer, e)];
        if (at + (int64_t) bl > rs.cap) continue;   // a smaller class blob further down may still fit
        rs.idx[s][(size_t) e] = (int32_t) rs.e[s].size();
        rs.state[s][rs.e[s].size()].store(0, std::memory_order_relaxed);
        rs.e[s].push_back(e);
        rs.off[s].push_back(at);
        rs.len[s].push_back(bl);
        at += (int64_t) bl;
    }
    ++g_ra.hints;
    g_ra.guessed += (int64_t) rs.e[s].size();
    if (rs.e[s].empty()) return;   // nothing file-tier guessed: the slab stays unclaimed (layer -1)
    rs.cancel[s].store(0);
    rs.layer[s] = layer;
    rs.running[s] = true;
    rs.th[s] = std::thread([&im, s, layer] {
        RaStage& r = *im.rstage;
        const int64_t m = (int64_t) r.e[s].size();
        const double t0 = now_ms();
        std::atomic<int64_t> next{0}, got{0}, nread{0};
        const int nth = (int) std::min<int64_t>(m, (int64_t) chunk_pf_threads());
        const size_t sc = std::max<size_t>(im.blobs->read_staged_scratch(), 4096);
        std::vector<std::thread> rd;
        for (int t = 0; t < nth; ++t)
            rd.emplace_back([&] {
                void* q = nullptr;
                uint8_t* scratch = ds41_sys::posix_memalign(&q, 4096, sc) == 0 ? (uint8_t*) q : nullptr;
                for (int64_t i; (i = next.fetch_add(1)) < m;) {
                    if (r.cancel[s].load(std::memory_order_relaxed)) break;
                    int queued = 0;   // dropped by the real routing meanwhile: skip it
                    if (!r.state[s][(size_t) i].compare_exchange_strong(queued, 1, std::memory_order_acq_rel)) continue;
                    uint8_t* dst = r.slab[s] + r.off[s][(size_t) i];
                    if (scratch) im.blobs->read_staged(layer, r.e[s][(size_t) i], dst, scratch, sc);
                    else im.blobs->read(layer, r.e[s][(size_t) i], dst);
                    got.fetch_add((int64_t) r.len[s][(size_t) i], std::memory_order_relaxed);
                    nread.fetch_add(1, std::memory_order_relaxed);
                    r.state[s][(size_t) i].store(2, std::memory_order_release);
                    r.state[s][(size_t) i].notify_all();
                }
                ds41_sys::aligned_free(scratch);
            });
        for (auto& t : rd) t.join();
        r.r_n[s] = nread.load();
        r.r_bytes[s] = got.load();
        r.r_ms[s] = now_ms() - t0;
    });
}

/// `layer` is about to run (n rows, ids token-major): its guesses that no row routes and no reader has started are
/// dropped, so the readers move on to the guesses that matter (Big-MoE's retarget).  Once per run_chunk call.
void ra_retarget(Ds41MoeImpl& im, int64_t layer, int n, const int32_t* ids) {
    if (!im.rstage) return;
    RaStage& rs = *im.rstage;
    int s = -1;
    for (int i = 0; i < 2; ++i)
        if (rs.layer[i] == layer) s = i;
    if (s < 0) return;
    const int64_t NX = im.g.n_experts, NE = (int64_t) n * im.g.top_k;
    std::vector<char> routed((size_t) NX, 0);
    for (int64_t j = 0; j < NE; ++j)
        if (ids[j] >= 0 && ids[j] < NX) routed[(size_t) ids[j]] = 1;
    for (size_t i = 0; i < rs.e[s].size(); ++i) {
        if (routed[(size_t) rs.e[s][i]]) continue;
        int queued = 0;
        if (rs.state[s][i].compare_exchange_strong(queued, 3, std::memory_order_acq_rel)) ++g_ra.dropped;
        else if (queued != 3) ++g_ra.wasted;   // already read or being read
    }
}

#endif  // DS4_MOE_CUDA


// ---- one input-activation buffer per distinct `gu_act` (the one-dispatch-per-layer path) ----------------------
/// The buffer for the gate/up activation format `gu_act` (built in `init`), or the single `nact` when the
/// geometry has no such class.  Two classes with the same `gu_act` share it: the quantized activation is a pure
/// function of the format and the hidden state, so quantizing once per format is byte-identical to per class.
uint8_t* nact_slot(Ds41MoeImpl& im, int gu_act) {
    for (size_t b = 0; b < im.nact_multi_act.size(); ++b)
        if (im.nact_multi_act[b] == gu_act) return im.nact_multi.data() + b * cpu::kNativeActBytes;
    return im.nact.data();
}
/// run_multi with per-expert classes: one slot per (token, distinct gate/up format).  `nact_slot` is shared
/// across tokens because a single-token gpu_run quantizes one activation; a batched pass must hold every
/// token's activation for every class its CPU experts use, so they cannot share.
int nact_act_idx(const Ds41MoeImpl& im, int gu_act) {
    for (size_t b = 0; b < im.nact_multi_act.size(); ++b) if (im.nact_multi_act[b] == gu_act) return (int) b;
    return -1;
}
uint8_t* nact_slot_n(Ds41MoeImpl& im, int t, int gu_act) {
    const int b = nact_act_idx(im, gu_act);
    if (b < 0) return im.nact.data();
    return im.nact_multi_n.data() + ((size_t) t * im.nact_multi_act.size() + (size_t) b) * cpu::kNativeActBytes;
}

// ================================ geometry ================================

bool ds41_moe_blob_layout(const Ds41MoeGeom& g, cpu::NativeFmt& f, std::string& err) {
    if (g.n_embd <= 0 || g.n_ff <= 0 || g.n_layers <= 0 || g.n_experts <= 0) {
        err = "geometry has a non-positive dimension";
        return false;
    }
    if (g.top_k < 1 || g.top_k > cpu::MAXT) {
        err = "top_k " + std::to_string(g.top_k) + " is outside 1.." + std::to_string((int) cpu::MAXT);
        return false;
    }
    if (g.per_expert()) {   // the largest class's layout: what every per-call buffer is sized by
        bool any = false;
        for (int64_t c = 0; c < g.n_classes(); ++c) {
            cpu::NativeFmt fc;
            if (!ds41_moe_class_layout(g, c, fc, err)) return false;
            if (!any || fc.bytes > f.bytes) f = fc;
            any = true;
        }
        if (!any) err = "per-expert geometry with no class";
        return any;
    }
    if (g.per_layer()) {   // the largest routed layer's layout: what every per-call buffer is sized by
        bool any = false;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (!g.routed(l)) continue;
            cpu::NativeFmt fl;
            if (!ds41_moe_layer_layout(g, l, fl, err)) return false;
            if (!any || fl.bytes > f.bytes) f = fl;
            any = true;
        }
        if (!any) err = "per-layer geometry with no routed layer";
        return any;
    }
    std::string e;
    if (!cpu::native_fmt(g.gu_type, g.d_type, g.n_embd, g.n_ff, f, e)) {
        err = "native_fmt(" + std::to_string(g.gu_type) + "/" + std::to_string(g.d_type) + ") at " +
              std::to_string(g.n_embd) + "/" + std::to_string(g.n_ff) + ": " + e;
        return false;
    }
    f.swiglu_limit = g.swiglu_limit;
    return true;
}

bool ds41_moe_class_layout(const Ds41MoeGeom& g, int64_t c, cpu::NativeFmt& f, std::string& err) {
    if (!g.per_expert()) return ds41_moe_layer_layout(g, c, f, err);
    std::string e;
    const int gu = g.cls_gu[(size_t) c], dt = g.cls_d[(size_t) c];
    if (!cpu::native_fmt3(gu, gu, dt, g.n_embd, g.n_ff, f, e)) {
        err = "class " + std::to_string(c) + ": native_fmt3(" + std::to_string(gu) + "/" + std::to_string(dt) + "): " + e;
        return false;
    }
    f.swiglu_limit = g.swiglu_limit;
    return true;
}

bool ds41_moe_layer_layout(const Ds41MoeGeom& g, int64_t l, cpu::NativeFmt& f, std::string& err) {
    if (!g.per_layer()) return ds41_moe_blob_layout(g, f, err);
    if (!g.routed(l)) {
        err = "layer " + std::to_string(l) + " has no routed experts";
        return false;
    }
    if (g.top_k < 1 || g.top_k > cpu::MAXT) {
        err = "top_k " + std::to_string(g.top_k) + " is outside 1.." + std::to_string((int) cpu::MAXT);
        return false;
    }
    std::string e;
    if (!cpu::native_fmt3(g.gate_type(l), g.up_type(l), g.down_type(l), g.n_embd, g.n_ff, f, e)) {
        err = "layer " + std::to_string(l) + ": native_fmt3(" + std::to_string(g.gate_type(l)) + "/" +
              std::to_string(g.up_type(l)) + "/" + std::to_string(g.down_type(l)) + "): " + e;
        return false;
    }
    f.swiglu_limit = g.swiglu_limit;
    return true;
}

bool ds41_moe_geom_from_gguf(const std::string& gguf, Ds41MoeGeom& g, std::string& err) {
    try {
        GgufFile f(gguf);
        // the architecture's own key prefix: deepseek4.*, mimo2.*, ... (the key names are llama.cpp's, shared)
        std::string arch = "deepseek4";
        if (const MetaValue* a = f.get("general.architecture"); a && a->type == MetaType::STRING) arch = a->s;
        int64_t v = 0;
        const std::pair<std::string, int64_t*> keys[] = {
            {arch + ".block_count", &g.n_layers},
            {arch + ".embedding_length", &g.n_embd},
            {arch + ".expert_count", &g.n_experts},
            {arch + ".expert_used_count", &g.top_k},
            {arch + ".expert_feed_forward_length", &g.n_ff},
        };
        for (const auto& k : keys) {
            if (!meta_i64(f, k.first, v)) {
                err = "no metadata " + k.first + " (is this an MoE GGUF?)";
                return false;
            }
            *k.second = v;
        }
        g.model_top_k = g.top_k;
        g.top_k = ds41_experts_used(g.top_k);   // STRATA_EXPERTS_USED (ds41_geometry.hpp; unset: unchanged)
        // every layer's three expert types; a layer with none of the tensors has no routed experts (MiMo's layer 0)
        const char* roles[3] = {"gate", "up", "down"};
        std::vector<int> ty[3];
        for (int64_t l = 0; l < g.n_layers; ++l) {
            int have = 0;
            int t3[3] = {-1, -1, -1};
            for (int r = 0; r < 3; ++r) {
                char name[64];
                std::snprintf(name, sizeof name, "blk.%lld.ffn_%s_exps.weight", (long long) l, roles[r]);
                const TensorInfo* ti = f.find(name);
                if (!ti) continue;
                ++have;
                // ne0 is the input width: gate/up are [n_embd, n_ff, n_experts], down is [n_ff, n_embd, n_experts].
                if ((int64_t) ti->shape.at(0) != (r == 2 ? g.n_ff : g.n_embd)) {
                    err = std::string(name) + " has ne0 " + std::to_string(ti->shape.at(0));
                    return false;
                }
                t3[r] = (int) ti->type;
            }
            if (have != 0 && have != 3) {
                err = "layer " + std::to_string(l) + " has " + std::to_string(have) + " of the 3 expert tensors";
                return false;
            }
            for (int r = 0; r < 3; ++r) ty[r].push_back(t3[r]);
        }
        int first = -1;
        bool uniform = true;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (ty[0][(size_t) l] < 0) { uniform = false; continue; }
            if (first < 0) first = (int) l;
            uniform = uniform && ty[0][(size_t) l] == ty[0][(size_t) first] &&
                      ty[1][(size_t) l] == ty[0][(size_t) first] && ty[2][(size_t) l] == ty[2][(size_t) first];
        }
        if (first < 0) {
            err = "no layer has routed expert tensors";
            return false;
        }
        g.gu_type = ty[0][(size_t) first];
        g.d_type = ty[2][(size_t) first];
        g.gate_types.clear();
        g.up_types.clear();
        g.down_types.clear();
        if (!uniform) {   // per-layer formats (or layers without experts): the vectors carry them
            g.gate_types = ty[0];
            g.up_types = ty[1];
            g.down_types = ty[2];
        }
        // the SwiGLU clamp: one limit for the whole tier (it has one NativeFmt / layout), so every layer must agree
        std::vector<double> lim;
        const std::string le = strata::ds4_key_f64_arr(f, (arch + ".swiglu_clamp_exp").c_str(), lim);
        if (le.empty() && !lim.empty()) {
            for (double x : lim)
                if (x != lim[0]) {
                    err = arch + ".swiglu_clamp_exp differs between layers; the tier supports one limit";
                    return false;
                }
            if (lim[0] > 0.0) g.swiglu_limit = (float) lim[0];   // <= 0 means "no clamp" in llama.cpp
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

// ================================ blob sources ================================

struct Ds41GgufBlobs::Impl {
    std::unique_ptr<GgufModel> model;
    std::vector<const uint8_t*> src[3];   // per role, per layer (null: no routed experts)
    std::vector<size_t> stride[3];        // per role, per layer: bytes of one expert's slice
    // ds41_sys::pread() path: per role, per layer, the shard's fd and the slice array's file offset.  A cold mmap memcpy
    // faults page by page (MiMo on ntfs3: ~1.1 GB/s even with 8 readers, FINDINGS s10); pread asks for each slice
    // in one request.  Same bytes.  STRATA_BLOB_MMAP=1 keeps the memcpy path.
    std::vector<int> fd[3];
    std::vector<uint64_t> foff[3];
    std::vector<int> fds;
    // O_DIRECT twins of `fds` (-1 where the filesystem refused it): 4 KiB-aligned spans into a per-thread bounce,
    // bypassing the page cache (MiMo's NVMe: 5.5 GB/s direct vs 2.6 buffered sequential).  STRATA_BLOB_DIRECT=0 off.
    std::vector<int> dfds;
    std::vector<int> dfd[3];
    std::vector<size_t> shard[3];         // per role, per layer: the shard index (STRATA_FILE_TIER_UNMAP's fallback reopens it)
    bool unmapped = false;                // STRATA_FILE_TIER_UNMAP: mappings released, buffered fds closed, src[] null
    ~Impl() {
        for (int f : fds) if (f >= 0) ds41_sys::close(f);
        for (int f : dfds) if (f >= 0) ds41_sys::close(f);
    }
};

Ds41GgufBlobs::Ds41GgufBlobs(Ds41MoeGeom g, std::string gguf) : im_(new Impl), g_(g), path_(std::move(gguf)) {}
Ds41GgufBlobs::~Ds41GgufBlobs() = default;

bool Ds41GgufBlobs::open(std::string& err) {
    cpu::NativeFmt f;
    if (!ds41_moe_blob_layout(g_, f, err)) return false;
    blob_ = f.bytes;   // the largest layer's
    try {
        im_->model.reset(new GgufModel(gguf_split_paths(path_)));
        const char* roles[3] = {"gate", "up", "down"};
        for (int r = 0; r < 3; ++r) {
            im_->src[r].assign((size_t) g_.n_layers, nullptr);
            im_->stride[r].assign((size_t) g_.n_layers, 0);
            im_->shard[r].assign((size_t) g_.n_layers, 0);
        }
        for (int64_t l = 0; l < g_.n_layers; ++l) {
            if (!g_.routed(l)) continue;
            cpu::NativeFmt fl;
            if (!ds41_moe_layer_layout(g_, l, fl, err)) return false;
            im_->stride[0][(size_t) l] = fl.up_off;
            im_->stride[1][(size_t) l] = fl.down_off - fl.up_off;
            im_->stride[2][(size_t) l] = fl.bytes - fl.down_off;
            const int want[3] = {g_.gate_type(l), g_.up_type(l), g_.down_type(l)};
            for (int r = 0; r < 3; ++r) {
                char name[64];
                std::snprintf(name, sizeof name, "blk.%lld.ffn_%s_exps.weight", (long long) l, roles[r]);
                size_t at = 0;
                const TensorInfo* ti = im_->model->find(name, &at);
                if (!ti) {
                    err = std::string("no tensor ") + name;
                    return false;
                }
                if (ti->type != (uint32_t) want[r]) {
                    err = std::string(name) + " has type " + ti->type_name();
                    return false;
                }
                im_->src[r][(size_t) l] = im_->model->shard(at).tensor_data(*ti);
                im_->shard[r][(size_t) l] = at;
                if (!std::getenv("STRATA_BLOB_MMAP")) {
                    if (im_->fds.size() < im_->model->size()) im_->fds.assign(im_->model->size(), -1);
                    int& fdv = im_->fds[at];
                    if (fdv < 0) fdv = ds41_sys::open(im_->model->shard(at).path().c_str(), O_RDONLY | O_CLOEXEC);
                    if (im_->fd[r].empty()) { im_->fd[r].assign((size_t) g_.n_layers, -1); im_->foff[r].assign((size_t) g_.n_layers, 0); }
                    im_->fd[r][(size_t) l] = fdv;
                    const char* dv = std::getenv("STRATA_BLOB_DIRECT");
                    if (!(dv && dv[0] == '0')) {
                        if (im_->dfds.size() < im_->model->size()) im_->dfds.assign(im_->model->size(), -2);
                        int& dfv = im_->dfds[at];
                        if (dfv == -2) dfv = ds41_sys::open(im_->model->shard(at).path().c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
                        if (im_->dfd[r].empty()) im_->dfd[r].assign((size_t) g_.n_layers, -1);
                        im_->dfd[r][(size_t) l] = dfv;
                    }
                    im_->foff[r][(size_t) l] = im_->model->shard(at).data_start() + ti->offset;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    // STRATA_FILE_TIER_UNMAP (ds41_unmap.hpp, default off): when every routed slice has its O_DIRECT fd, release the mappings
    // and close the buffered fds, so read_span's unbuffered reads do not queue on NTFS's coherency check; the fallbacks
    // then reopen the shard for the one read.  (Ds41FileBlobs is the engine's file tier; this source has the same rule.)
    if (ds41_p3_unmap() && !std::getenv("STRATA_BLOB_MMAP")) {
        bool all = true;
        for (int r = 0; r < 3 && all; ++r)
            for (int64_t l = 0; l < g_.n_layers && all; ++l)
                if (g_.routed(l)) all = !im_->dfd[r].empty() && im_->dfd[r][(size_t) l] >= 0;
        if (all) {
            for (int& f : im_->fds) {
                if (f >= 0) ds41_sys::close(f);
                f = -1;
            }
            std::vector<std::string> paths;
            for (size_t s = 0; s < im_->model->size(); ++s) {
                im_->model->release_mapping(s);
                paths.push_back(im_->model->shard(s).path());
            }
            for (int r = 0; r < 3; ++r) {
                std::fill(im_->src[r].begin(), im_->src[r].end(), nullptr);
                std::fill(im_->fd[r].begin(), im_->fd[r].end(), -1);
            }
            im_->unmapped = true;
            ds41_unbuffered_touch(paths);
        }
    }
    return true;
}

size_t Ds41GgufBlobs::blob_bytes(int64_t l) const {
    if (l < 0 || l >= g_.n_layers) return 0;
    return im_->stride[0][(size_t) l] + im_->stride[1][(size_t) l] + im_->stride[2][(size_t) l];
}

void Ds41GgufBlobs::read_span(int r, int64_t layer, int64_t expert, size_t lo, size_t hi, uint8_t* dst) const {
    const size_t sz = im_->stride[r][(size_t) layer];
    if (hi > sz) hi = sz;
    if (lo >= hi) return;
    const size_t n = hi - lo;
    const int fdv = im_->fd[r].empty() ? -1 : im_->fd[r][(size_t) layer];
    const int dfv = im_->dfd[r].empty() ? -1 : im_->dfd[r][(size_t) layer];
    const uint64_t off = (fdv >= 0 || dfv >= 0) ? im_->foff[r][(size_t) layer] + (uint64_t) expert * sz + lo : 0;
    if (dfv >= 0) {   // O_DIRECT: the aligned span around the range, then the range out of it
        constexpr uint64_t A = 4096;
        const uint64_t a0 = off & ~(A - 1), a1 = (off + n + A - 1) & ~(A - 1);
        struct Bounce { uint8_t* p = nullptr; size_t n = 0; ~Bounce() { ds41_sys::aligned_free(p); } };
        thread_local Bounce bb;
        if (bb.n < a1 - a0) {
            ds41_sys::aligned_free(bb.p);
            bb.p = nullptr;
            bb.n = 0;
            void* q = nullptr;
            if (ds41_sys::posix_memalign(&q, A, (size_t) (a1 - a0)) == 0) { bb.p = (uint8_t*) q; bb.n = (size_t) (a1 - a0); }
        }
        if (bb.p) {
            size_t got = 0;
            while (got < a1 - a0) {
                const ssize_t k = ds41_sys::pread(dfv, bb.p + got, (size_t) (a1 - a0 - got), (int64_t) (a0 + got));
                if (k <= 0) break;
                got += (size_t) k;
            }
            if (got >= off + n - a0) {   // the file's last span may be short of a1; the range is all we need
                std::memcpy(dst, bb.p + (off - a0), n);
                return;
            }
        }
        g_fb_direct.fetch_add(1, std::memory_order_relaxed);   // B1: no bounce, or a short / refused O_DIRECT read
    }
    if (fdv >= 0) {   // pread the range; fall back to the mmap on any short read / error
        size_t got = 0;
        while (got < n) {
            const ssize_t k = ds41_sys::pread(fdv, dst + got, n - got, (int64_t) (off + got));
            if (k <= 0) break;
            got += (size_t) k;
        }
        if (got == n) return;
        g_fb_mmap.fetch_add(1, std::memory_order_relaxed);   // B1: a short / failed pread
    }
    if (im_->unmapped) {   // STRATA_FILE_TIER_UNMAP: no mapping and no buffered fd left - one buffered handle for this read
        const std::string& p = im_->model->shard(im_->shard[r][(size_t) layer]).path();
        const uint64_t at = im_->foff[r][(size_t) layer] + (uint64_t) expert * sz + lo;
        const int f = ds41_sys::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        size_t got = 0;
        while (f >= 0 && got < n) {
            const ssize_t k = ds41_sys::pread(f, dst + got, n - got, (int64_t) (at + got));
            if (k <= 0) break;
            got += (size_t) k;
        }
        if (f >= 0) ds41_sys::close(f);
        if (got != n) {
            std::fprintf(stderr, "Ds41GgufBlobs: read of %s at %llu failed\n", p.c_str(), (unsigned long long) at);
            std::abort();
        }
        return;
    }
    std::memcpy(dst, im_->src[r][(size_t) layer] + (size_t) expert * sz + lo, n);
}

void Ds41GgufBlobs::read(int64_t layer, int64_t expert, uint8_t* dst) const {
    // The three role slices back to back, [gate rows | up rows | down rows] (native_expert.hpp's layout).
    // Per-layer strides (gate and up may differ: MiMo).
    size_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t sz = im_->stride[r][(size_t) layer];
        read_span(r, layer, expert, 0, sz, dst + at);
        at += sz;
    }
}

void Ds41GgufBlobs::read_part(int64_t layer, int64_t expert, int part, int nparts, uint8_t* dst) const {
    if (nparts <= 1) {
        if (part == 0) read(layer, expert, dst);
        return;
    }
    const size_t bl = blob_bytes(layer);
    auto cut = [&](int q) { return q >= nparts ? bl : std::min(bl, (bl * (size_t) q / (size_t) nparts) & ~(size_t) 4095); };
    const size_t p0 = cut(part), p1 = cut(part + 1);
    size_t at = 0;
    for (int r = 0; r < 3 && at < p1; ++r) {
        const size_t sz = im_->stride[r][(size_t) layer];
        const size_t lo = std::max(p0, at), hi = std::min(p1, at + sz);
        if (lo < hi) read_span(r, layer, expert, lo - at, hi - at, dst + lo);
        at += sz;
    }
}

bool Ds41MemoryBlobs::open(std::string& err) {
    cpu::NativeFmt f;
    if (!ds41_moe_blob_layout(g_, f, err)) return false;
    if (f.bytes != blob_) {
        err = "blob size " + std::to_string(blob_) + " != the geometry's " + std::to_string(f.bytes);
        return false;
    }
    return true;
}

void Ds41MemoryBlobs::read(int64_t layer, int64_t expert, uint8_t* dst) const {
    const auto it = blobs_.find({layer, expert});
    if (it != blobs_.end()) std::memcpy(dst, it->second.data(), blob_);
    else std::memset(dst, 0, blob_);   // see the header: `has()` is the gate's assertion, this is the fallback
}

void Ds41MemoryBlobs::set(int64_t layer, int64_t expert, const uint8_t* blob) {
    if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_experts) return;
    blobs_[{layer, expert}].assign(blob, blob + blob_);
}

bool Ds41MemoryBlobs::has(int64_t layer, int64_t expert) const {
    return blobs_.find({layer, expert}) != blobs_.end();
}

// ================================ the tier ================================

Ds41MoeTier::Ds41MoeTier() : im_(new Ds41MoeImpl) {}
Ds41MoeTier::~Ds41MoeTier() { close(); }

bool Ds41MoeTier::init(const std::string& gguf, const Ds41MoeConfig& cfg, std::string& err) {
    DevGuard dev_guard(cfg.device);
    Ds41MoeGeom g;
    if (!ds41_moe_geom_from_gguf(gguf, g, err)) return false;
    std::unique_ptr<Ds41BlobSource> src(new Ds41GgufBlobs(g, gguf));
    if (!src->open(err)) return false;
    if (!init(g, src.get(), cfg, err)) return false;
    im_->owned_blobs = std::move(src);
    return true;
}

bool Ds41MoeTier::init(const Ds41MoeGeom& geom, Ds41BlobSource* blobs, const Ds41MoeConfig& cfg, std::string& err) {
    DevGuard dev_guard(cfg.device);
    close();
    im_->g = geom;
    im_->top_k_init = geom.top_k;
    im_->cfg = cfg;
    im_->blobs = blobs;
    // hand-port of sakamoto-sann b1e0db08: a NaN or negative auto budget would size the uniform cache nonsensically
    if (!std::isfinite(cfg.slot_gib) || cfg.slot_gib < 0) {
        err = "VRAM slot budget must be finite and nonnegative"; return false;
    }
    if (!ds41_moe_blob_layout(geom, im_->f, err)) return false;
    im_->blob = (int64_t) im_->f.bytes;
    // per-CLASS formats and blob sizes (class = layer unless the geometry is per-expert; all equal to f / blob for a
    // uniform geometry)
    const int64_t NCL = geom.n_classes();
    im_->fl.assign((size_t) NCL, cpu::NativeFmt());
    im_->bl.assign((size_t) NCL, 0);
    im_->mixed_sizes = false;
    for (int64_t c = 0; c < NCL; ++c) {
        if (!geom.per_expert() && !geom.routed(c)) continue;
        if (!geom.per_expert() && !geom.per_layer()) {
            im_->fl[(size_t) c] = im_->f;
        } else if (!ds41_moe_class_layout(geom, c, im_->fl[(size_t) c], err)) {
            return false;
        }
        im_->bl[(size_t) c] = (int64_t) im_->fl[(size_t) c].bytes;
        im_->mixed_sizes = im_->mixed_sizes || im_->bl[(size_t) c] != im_->blob;
    }
    if (!blobs->open(err)) return false;
    if ((int64_t) blobs->blob_bytes() != im_->blob) {
        err = "blob source is " + std::to_string(blobs->blob_bytes()) + " bytes, the geometry's is " +
              std::to_string(im_->blob);
        return false;
    }
    {
        // STRATA_POOL_TASKS=N (default 0 = 3 per thread, 42 here): the tasks each pool phase is cut into.  Claimed
        // dynamically, so finer tasks shorten the tail the slower E-cores leave (a community config used 256).  Exact.
        const char* pt = std::getenv("STRATA_POOL_TASKS");
        const int tasks = pt ? std::max(0, std::min(4096, std::atoi(pt))) : 0;
        if (cfg.shared_pool) im_->pool = cfg.shared_pool;
        else im_->pool.reset(new cpu::ExpertPool(cfg.threads > 0 ? cfg.threads : 0, true, true, cpu::PoolAffinity::All, tasks));
    }
    im_->jobs.resize((size_t) geom.top_k);
    im_->parts.assign((size_t) geom.top_k * (size_t) geom.n_embd, 0.0f);
    im_->nact.assign(cpu::kNativeActBytes, 0);
    im_->nact_n.assign((size_t) kMaxTok * cpu::kNativeActBytes, 0);
    im_->actq_n.resize((size_t) kMaxTok);
    // the input-activation formats the classes of this model need (a Q2_0 gate/up uses `actq`, not one of these)
    im_->nact_multi_act.clear();
    for (int64_t c = 0; c < NCL; ++c) {
        if (!geom.per_expert() && !geom.routed(c)) continue;
        const int a = im_->fl[(size_t) c].gu_act;
        if (std::find(im_->nact_multi_act.begin(), im_->nact_multi_act.end(), a) == im_->nact_multi_act.end())
            im_->nact_multi_act.push_back(a);
    }
    im_->nact_multi.assign(im_->nact_multi_act.size() * cpu::kNativeActBytes, 0);
    im_->nact_multi_n.assign((size_t) kMaxTok * im_->nact_multi_act.size() * cpu::kNativeActBytes, 0);
    im_->parts_n.assign((size_t) kMaxEnt * (size_t) geom.n_embd, 0.0f);

    if (cfg.cpu_only) {
        im_->inited = true;
        return true;
    }

#if !defined(DS4_MOE_CUDA)
    err = "this build has no CUDA tier (compiled without DS4_MOE_CUDA); set cfg.cpu_only";
    return false;
#else
    Gpu& gp = *(im_->gpu = std::unique_ptr<Gpu>(new Gpu()));
    gp.arena.blob = im_->blob;
    gp.arena.n_layers = geom.n_layers;
    gp.arena.n_experts = geom.n_experts;
    gp.gl = strata::kernels::native_expert_layout(geom.gu_type, geom.d_type, geom.n_embd, geom.n_ff);
    gp.gl.swiglu_limit = geom.swiglu_limit;
    gp.gll.assign((size_t) NCL, gp.gl);
    for (int64_t l = 0; l < NCL; ++l) {   // l = a class (= the layer unless per-expert)
        if (!geom.per_expert() && !geom.routed(l)) continue;
        const int gt = geom.per_expert() ? geom.cls_gu[(size_t) l] : geom.gate_type(l);
        const int ut = geom.per_expert() ? gt : geom.up_type(l);
        const int dt = geom.per_expert() ? geom.cls_d[(size_t) l] : geom.down_type(l);
        if (!strata::kernels::native_expert_supported3(gt, ut, dt, geom.n_embd, geom.n_ff)) {
            err = "native_expert_grouped has no kernel for layer " + std::to_string(l) + "'s types " +
                  std::to_string(gt) + "/" + std::to_string(ut) + "/" + std::to_string(dt);
            return false;
        }
        strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout3(gt, ut, dt, geom.n_embd, geom.n_ff);
        L.swiglu_limit = geom.swiglu_limit;
        if ((int64_t) L.bytes != im_->bl[(size_t) l]) {
            err = "layer " + std::to_string(l) + ": GPU blob " + std::to_string(L.bytes) + " != CPU blob " +
                  std::to_string(im_->bl[(size_t) l]);
            return false;
        }
        gp.gll[(size_t) l] = L;
    }
    ck(cudaStreamCreate(&gp.s), "stream");
    const size_t H4 = (size_t) geom.n_embd * 4;
    ck(cudaMalloc(&gp.d_x, (size_t) kMaxTok * H4), "d_x");
    // d_xq: kMaxTok q8_1 rows.  native_q8_1_bytes (like the quantizer) takes at most 8 columns, so size one column
    // and check the layout is per-column contiguous - quantize_rows_q8_1 steps through > 8 rows on that
    const size_t xq_col = strata::kernels::native_q8_1_bytes((int) geom.n_embd, 1);
    if (strata::kernels::native_q8_1_bytes((int) geom.n_embd, 8) != 8 * xq_col) {
        err = "q8_1 layout is not per-column contiguous";
        return false;
    }
    ck(cudaMalloc(&gp.d_xq, (size_t) kMaxTok * xq_col), "d_xq");
    ck(cudaMalloc(&gp.d_parts, (size_t) kMaxEnt * H4), "d_parts");
    ck(cudaMalloc(&gp.d_grp_ptr, sizeof(unsigned long long) * kMaxEnt), "d_grp_ptr");
    ck(cudaMalloc(&gp.d_grp_start, sizeof(int32_t) * (kMaxEnt + 1)), "d_grp_start");
    ck(cudaMalloc(&gp.d_ngroups, sizeof(int32_t)), "d_ngroups");
    ck(cudaMalloc(&gp.d_ent_dst, sizeof(int32_t) * kMaxEnt), "d_ent_dst");
    ck(cudaMalloc(&gp.d_ent_tok, sizeof(int32_t) * kMaxEnt), "d_ent_tok");
    ck(cudaMalloc(&gp.d_scratch, strata::kernels::native_expert_scratch_bytes(kMaxEnt, geom.n_ff)), "d_scratch");
    // STRATA_D3_DMA_STREAM=1 (default off): gpu_run_n_ex's PCIe site copies on a stream of their own (Gpu::s_dn), into
    // two banks of staging slots.  STRATA_D3_STAGE_SLOTS=N: the d_stage slots (default kMaxParts, 2 * kMaxParts with
    // the stream on); d_stage holds max(kMaxParts, N) blobs, and gpu_run (and the stream-off path) use the first
    // kMaxParts as before.
    {
        const char* dn = std::getenv("STRATA_D3_DMA_STREAM");
        const bool dn_on = dn && dn[0] == '1';
        const char* ns = std::getenv("STRATA_D3_STAGE_SLOTS");
        const int want = ns && *ns ? std::max(1, std::atoi(ns)) : (dn_on ? 2 * kMaxParts : kMaxParts);
        gp.n_stage = std::max(kMaxParts, want);
        if (dn_on) {
            gp.d3_bank = std::max(1, std::min(kMaxParts, want / 2));
            ck(cudaStreamCreateWithFlags(&gp.s_dn, cudaStreamNonBlocking), "d3 dma stream");
            for (cudaEvent_t& e : gp.dn_ev) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "d3 dma event");
            std::fprintf(stderr, "ds41_moe: STRATA_D3_DMA_STREAM on: %d staging slots, 2 banks x %d\n", gp.n_stage, gp.d3_bank);
        }
    }
    ck(cudaMalloc(&gp.d_stage, (size_t) gp.n_stage * (size_t) im_->blob), "d_stage");
    for (int i = 0; i < 4; ++i) ck(cudaEventCreate(&gp.ev[i]), "event");
    ck(cudaMallocHost((void**) &gp.h_x, (size_t) kMaxTok * H4), "h_x");
    ck(cudaMallocHost(&gp.h_parts, (size_t) kMaxEnt * H4), "h_parts");
    ck(cudaMalloc(&gp.d_meta, kMetaBytes), "d_meta");
    ck(cudaMallocHost((void**) &gp.h_meta, kMetaBytes), "h_meta");
    if (const char* rn = std::getenv("STRATA_DS41_REMOTE")) {
        std::unique_ptr<RemoteHelper> r(new RemoteHelper());
        std::string e2;
        if (!r->map.open(rn, false, e2)) {
            err = "STRATA_DS41_REMOTE=" + std::string(rn) + ": " + e2 + " (start ds41_helper first)";
            return false;
        }
        r->s = r->map.shm();
        // the helper loads its experts from the model file: wait for it (up to STRATA_DS41_REMOTE_WAIT s, default 600)
        const double wait_s = std::getenv("STRATA_DS41_REMOTE_WAIT") ? std::atof(std::getenv("STRATA_DS41_REMOTE_WAIT")) : 600.0;
        const double tw = now_ms();
        while (r->s->ready.load(std::memory_order_acquire) == 0 && now_ms() - tw < wait_s * 1000.0)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (r->s->ready.load(std::memory_order_acquire) != 1) {
            err = "STRATA_DS41_REMOTE=" + std::string(rn) + ": the helper is not serving (failed, or still loading after " +
                  std::to_string((int) wait_s) + " s)";
            return false;
        }
        if (r->s->magic != Ds41RemoteShm::kMagic || r->s->version != Ds41RemoteShm::kVersion ||
            r->s->n_layers != geom.n_layers || r->s->n_experts != geom.n_experts || r->s->n_embd != geom.n_embd) {
            err = "STRATA_DS41_REMOTE=" + std::string(rn) + ": the helper serves another model or protocol";
            return false;
        }
        // pinned in this process too: the rows are DMA'd straight out of the segment
        ck(cudaHostRegister(r->s, sizeof(Ds41RemoteShm), cudaHostRegisterDefault), "register the remote segment");
        r->n = r->s->done.load(std::memory_order_acquire);
        std::fprintf(stderr, "ds41_moe: STRATA_DS41_REMOTE=%s: the helper holds %lld experts (%.2f GiB)\n", rn,
                     (long long) r->s->held, r->s->held_bytes / 1073741824.0);
        gp.helper = std::move(r);
    }
    // STRATA_DMA_OVERLAP=1 (slice A, docs/ds4/V41_DECODE_OVERLAP_PLAN.md): a separate stream for the demand copies
    // so a layer's PCIe/file DMA overlaps that layer's resident-expert kernels.  Off by default: unproven until the
    // nsys overlap metric (max concurrent kernels > 1) and repeated forced-token identity both hold.
    if (std::getenv("STRATA_DMA_OVERLAP")) {
        ck(cudaStreamCreateWithFlags(&gp.s_dc, cudaStreamNonBlocking), "dc stream");
        ck(cudaEventCreateWithFlags(&gp.ev_dc, cudaEventDisableTiming), "ev_dc");
    }
    if (cfg.pf_b > 0) {
        ck(cudaStreamCreateWithFlags(&gp.s_pf, cudaStreamNonBlocking), "pf stream");
        ck(cudaMalloc(&gp.d_pf, (size_t) Ds41MoeConfig::kMaxPf * (size_t) im_->blob), "d_pf");
        ck(cudaEventCreateWithFlags(&gp.ev_pf, cudaEventDisableTiming), "ev_pf");
        ck(cudaMallocHost((void**) &gp.h_dummy, (size_t) im_->blob), "h_dummy");
        std::memset(gp.h_dummy, 0, (size_t) im_->blob);
    }
    if (idle_cfg().on) idle_open(*im_);   // STRATA_IDLE_PREFETCH (says why when it stays off)
    // a geometry whose blob size varies per layer opens its cache at the seed, sized to the ranked experts
    // A uniform geometry with an AUTO slot budget (slot_gib > 0, no --slots) opens at the seed too, sized by that
    // budget: there cfg.slots is the whole model (ds41_generate: n_layers * n_experts), so opening here asked for every
    // expert (all-Q3_K V4.1: 217.5 GiB) and failed tier init, and serve's release_cache() + seed never reopened it
    if (!cfg.no_cache && cfg.slots > 0 && !im_->mixed_sizes && !cfg.defer_cache && !(cfg.slot_gib > 0)) {   // defer_cache: opened at the seed
        std::vector<int64_t> sizes((size_t) cfg.slots, im_->blob);
        gp.cache.reset(new strata::core::ExpertCache());
        if (!gp.cache->open_sized(sizes, geom.n_layers, geom.n_experts, err)) return false;
    }
    // NO ARENA HERE.  The arena is 52-73 GiB of the real model and it is ORDERED (build_arena): building it twice -
    // once in index order here, once from the profile when the caller seeds - would read the file twice and page
    // the second read through the first's cache.  The first build wins (build_arena), and the first build is the
    // seed's; a caller that never seeds gets the file tier for every expert, which is slower but not wrong.
    im_->inited = true;
    return true;
#endif
}


/// The arena's ranking: with `arena_skip_resident`, minus the head the VRAM seed takes
/// (the same walk as the cache seed: ranked order, up to `slots` experts or the `slot_gib` bytes).
std::vector<std::pair<int32_t, int32_t>> arena_order(const Ds41MoeImpl& im, const std::vector<std::pair<int32_t, int32_t>>& ranked) {
    // STRATA_ARENA_RESIDENT_LAST=1 (Windows): the arena keeps every expert, but the VRAM-seeded head goes to its END.
    // Windows pins only ~half of RAM (STRATA_ARENA_PIN_GIB), and the arena's front is what gets pinned; the head is
    // already on the card, so the pinned front then holds the experts that actually miss - their uploads DMA from
    // pinned memory (~24 GB/s, async) instead of pageable (~8 GB/s, blocking).  Same experts, same bytes: exact.
    static const bool resident_last = [] { const char* v = std::getenv("STRATA_ARENA_RESIDENT_LAST"); return v && v[0] == '1'; }();
    const bool skip = im.cfg.arena_skip_resident;
    if (!((skip || resident_last) && !im.cfg.no_cache && im.cfg.slots > 0)) return ranked;
    const double budget = im.cfg.slot_gib > 0 ? im.cfg.slot_gib * 1073741824.0 : (double) im.cfg.slots * (double) im.blob;
    std::vector<char> res((size_t) (im.g.n_layers * im.g.n_experts), 0);
    double used = 0;
    int64_t n = 0;
    for (const auto& le : ranked) {
        if (n >= im.cfg.slots) break;
        if (!im.g.routed(le.first) || le.second < 0 || le.second >= im.g.n_experts) continue;
        char& r = res[(size_t) (le.first * im.g.n_experts + le.second)];
        if (r) continue;
        const int64_t b = im.bl[(size_t) im.g.cls(le.first, le.second)];
        if (used + (double) b > budget) break;
        r = 1;
        used += (double) b;
        ++n;
    }
    std::vector<std::pair<int32_t, int32_t>> rest;
    rest.reserve(ranked.size());
    for (const auto& le : ranked)
        if (le.first < 0 || le.first >= im.g.n_layers || le.second < 0 || le.second >= im.g.n_experts ||
            !res[(size_t) (le.first * im.g.n_experts + le.second)])
            rest.push_back(le);
    if (!skip) {   // resident_last: the seeded head after the rest, in its ranked order
        const size_t n_rest = rest.size();
        for (const auto& le : ranked)
            if (le.first >= 0 && le.first < im.g.n_layers && le.second >= 0 && le.second < im.g.n_experts &&
                res[(size_t) (le.first * im.g.n_experts + le.second)] == 1) {
                res[(size_t) (le.first * im.g.n_experts + le.second)] = 2;   // once, even if ranked repeats it
                rest.push_back(le);
            }
        std::fprintf(stderr, "ds41_moe: arena order: %zu resident experts moved behind %zu others (STRATA_ARENA_RESIDENT_LAST)\n",
                     rest.size() - n_rest, n_rest);
    }
    return rest;
}

bool Ds41MoeTier::build_arena(const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if !defined(DS4_MOE_CUDA)
    (void) ranked;
    (void) err;
    return true;   // no arena in a CPU-only tier: every blob comes from the source
#else
    if (!im_->gpu || im_->cfg.cpu_only) return true;
    idle_reset(*im_);   // STRATA_IDLE_PREFETCH: no planned copy may read the arena being rebuilt
    Gpu& gp = *im_->gpu;
    const int64_t total = im_->g.n_layers * im_->g.n_experts;
    // An arena that already holds every expert has nothing to gain from another ordering, and a rebuild would
    // re-read up to 72 GiB of the model for no change in behaviour.  Neither has a re-seed with a ranking when the
    // arena was already built from one: the first ranking wins, exactly as it does for the cache, where `admit`
    // hands out the free slots to the first seed and never evicts.
    if (gp.arena.built && (gp.arena.used >= total || (gp.arena.from_ranked && !ranked.empty()))) return true;
    gp.arena.close();

    const double budget_gib = std::min(im_->cfg.arena_gib, im_->cfg.max_arena_gib);
    if (budget_gib <= 0) {
        gp.arena.built = true;
        return true;
    }
    const uint64_t cap_bytes = (uint64_t) (budget_gib * 1073741824.0);
    std::vector<std::pair<int32_t, int32_t>> order = ranked;
    if (order.empty()) {
        order.reserve((size_t) total);
        for (int64_t l = 0; l < im_->g.n_layers; ++l)
            for (int64_t e = 0; e < im_->g.n_experts; ++e)
                if (im_->g.routed(l)) order.push_back({(int32_t) l, (int32_t) e});
    }
    gp.arena.slot_of.assign((size_t) total, -1);
    gp.arena.off.assign(1, 0);
    std::vector<std::pair<int32_t, int32_t>> first;
    first.reserve(order.size());
    for (const auto& le : order) {
        const int64_t l = le.first, e = le.second;
        if (l < 0 || l >= im_->g.n_layers || e < 0 || e >= im_->g.n_experts) continue;
        if (!im_->g.routed(l)) continue;
        if (gp.arena.slot_of[(size_t) (l * im_->g.n_experts + e)] >= 0) continue;
        const uint64_t b = (uint64_t) im_->bl[(size_t) im_->g.cls(l, e)];
        if (gp.arena.off.back() + b > cap_bytes) {   // the budget in BYTES: blobs differ per layer (MiMo)
            ++gp.arena.file_tier;
            continue;
        }
        gp.arena.slot_of[(size_t) (l * im_->g.n_experts + e)] = (int32_t) first.size();
        first.push_back({(int32_t) l, (int32_t) e});
        gp.arena.off.push_back(gp.arena.off.back() + b);
    }
    gp.arena.used = (int64_t) first.size();
    gp.arena.bytes = gp.arena.off.back();
    gp.arena.built = true;
    gp.arena.from_ranked = !ranked.empty();
    if (gp.arena.bytes == 0) {
        gp.arena.backing = "empty";
        return true;
    }
    const int64_t avail = mem_available_gib();
    const int64_t gib = (int64_t) (gp.arena.bytes / 1073741824ull);
    if (avail >= 0 && gib + (int64_t) im_->cfg.mem_floor_gib > avail) {
        err = "an arena of " + std::to_string(gib) + " GiB would leave less than " +
              std::to_string((int64_t) im_->cfg.mem_floor_gib) + " GiB free (MemAvailable " +
              std::to_string(avail) + " GiB)";
        gp.arena.close();
        return false;
    }
    if (im_->cfg.pin) {
        // 1 GiB slice bounds (the last one to the end): when the driver refuses one registration of the whole
        // arena (Windows: cudaHostRegister of 120 GiB -> out of memory), PinnedArena pins it slice by slice instead
        // of leaving all of it pageable
        // cut only at slot starts: one blob must never straddle two registrations (a copy spanning them is
        // rejected: "stream dma: invalid argument")
        std::vector<uint64_t> abounds{0};
        for (size_t i = 1; i < gp.arena.off.size(); ++i) {
            const uint64_t o = (uint64_t) gp.arena.off[i];
            if (o >= gp.arena.bytes) break;
            if (o - abounds.back() >= (1ull << 30)) abounds.push_back(o);
        }
        abounds.push_back(gp.arena.bytes);
        // --gpus: this card's share of the pin budget (0 = none of its own)
        const uint64_t pin_cap = im_->cfg.pin_cap_gib > 0 ? (uint64_t) (im_->cfg.pin_cap_gib * 1073741824.0) : 0;
        gp.arena.owner.reset(new strata::core::PinnedArena(gp.arena.bytes, abounds, pin_cap));
        if (!gp.arena.owner->valid()) {
            err = "pinned arena allocation of " + std::to_string(gib) + " GiB failed";
            gp.arena.close();
            return false;
        }
        gp.arena.base = gp.arena.owner->base;
        gp.arena.pinned = true;
        gp.arena.backing = "pinned (" + gp.arena.owner->note + ")";
        std::fprintf(stderr, "arena: %s\n", gp.arena.backing.c_str());
    } else {
        void* p = nullptr;
        if (ds41_sys::posix_memalign(&p, 4096, gp.arena.bytes) != 0 || !p) {
            err = "anonymous arena allocation failed";
            gp.arena.close();
            return false;
        }
        gp.arena.base = p;
        gp.arena.backing = "anonymous (pageable: the PCIe DMAs stage through the driver)";
    }
    int nt = im_->cfg.threads > 0 ? im_->cfg.threads : 8;
    nt = std::min<int>(nt, 16);
    // STRATA_ARENA_FILL_THREADS=N (up to 64): more synchronous ~3 MB reads in flight while the arena fills - 8 keep a
    // 6 GB/s NVMe at ~2.4 GB/s (queue depth, not bandwidth).  Load time only: the same bytes land in the same places.
    if (const char* ft = std::getenv("STRATA_ARENA_FILL_THREADS")) nt = std::max(1, std::min(64, std::atoi(ft)));
    const double t0 = now_ms();
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    for (int c = 0; c < nt; ++c)
        th.emplace_back([&]() {
            for (;;) {
                const int64_t i = next.fetch_add(1);
                if (i >= gp.arena.used) break;
                im_->blobs->read(first[(size_t) i].first, first[(size_t) i].second,
                                 (uint8_t*) gp.arena.base + (size_t) gp.arena.off[(size_t) i]);
            }
        });
    for (auto& t : th) t.join();
    gp.arena.seconds = (now_ms() - t0) / 1000.0;
    return true;
#endif
}

bool Ds41MoeTier::seed_from_routes(const std::string& routes_bin, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    return seed_from_routes(routes_bin, kBatch, err);
}

bool Ds41MoeTier::seed_from_routes(const std::string& routes_bin, int batch_tokens, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    std::string e;
    const std::vector<std::pair<int32_t, int32_t>> ranked =
        rank_routes(routes_bin, im_->g.n_routed(), im_->g.model_top_k > 0 ? im_->g.model_top_k : im_->g.top_k, e, batch_tokens);
    if (ranked.empty()) {
        err = e.empty() ? "empty routing profile" : e;
        return false;
    }
    return seed_from_ranked(ranked, err);
}

/// `ranked` minus the pruned experts (Ds41MoeConfig::exclude)
std::vector<std::pair<int32_t, int32_t>> drop_excluded(const Ds41MoeImpl& im, const std::vector<std::pair<int32_t, int32_t>>& ranked) {
    const std::vector<char>& ex = im.cfg.exclude;
    if (ex.empty()) return ranked;
    std::vector<std::pair<int32_t, int32_t>> kept;
    kept.reserve(ranked.size());
    for (const auto& le : ranked) {
        const int64_t at = (int64_t) le.first * im.g.n_experts + le.second;
        if (at < 0 || at >= (int64_t) ex.size() || !ex[(size_t) at]) kept.push_back(le);
    }
    return kept;
}

/// warm_reseed: the order a seed fills the VRAM cache in, after a released cache.  The first `share` per mille of
/// `want` slots go to the experts released with a slot, most recently used first - those are the ones this
/// conversation routes to.  The rest, and everything when there is nothing warm, come from the global rank.
/// Consumes `im.warm` (a release always writes a fresh list).
/// STRATA_VRAM_CONV=N (per mille, upstream 35f0f36; 0 = off) goes before both: the first N per mille of the slots
/// go to the experts this conversation routes most (rebal_ranked: the new prompt's routing included), so the decode
/// after a batch turn starts from the conversation's hot set rather than the calibration set's.
std::vector<std::pair<int32_t, int32_t>> warm_first(Ds41MoeImpl& im, const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t want) {
    static const int64_t conv = std::getenv("STRATA_VRAM_CONV") ? std::max(0, std::min(1000, std::atoi(std::getenv("STRATA_VRAM_CONV")))) : 0;
    const std::vector<std::pair<int32_t, int32_t>> cv = conv > 0 && want > 0 ? rebal_ranked(im) : std::vector<std::pair<int32_t, int32_t>>();
    if ((im.warm.empty() && cv.empty()) || want <= 0) { im.warm.clear(); return ranked; }
    const char* ws = std::getenv("STRATA_WARM_SHARE");
    const int64_t share = ws ? std::max(0, std::min(1000, std::atoi(ws))) : 500;
    if (share <= 0 && cv.empty()) { im.warm.clear(); return ranked; }
    std::vector<char> seen((size_t) (im.g.n_layers * im.g.n_experts), 0);
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve(ranked.size() + im.warm.size() + cv.size());
    auto take_from = [&](const std::vector<std::pair<int32_t, int32_t>>& src, int64_t take) {
        int64_t n = 0;
        for (const auto& le : src) {
            if (n >= take) break;
            if (!im.g.routed(le.first) || le.second < 0 || le.second >= im.g.n_experts) continue;
            char& sn = seen[(size_t) (le.first * im.g.n_experts + le.second)];
            if (sn) continue;
            sn = 1;
            out.push_back(le);
            ++n;
        }
        return n;
    };
    if (!cv.empty()) {
        const int64_t n = take_from(cv, std::max<int64_t>(1, (want * conv) / 1000));
        std::fprintf(stderr, "vram seed: %lld of %lld slots from the conversation's routing (%zu experts routed)\n",
                     (long long) n, (long long) want, cv.size());
    }
    if (share > 0 && !im.warm.empty()) take_from(im.warm, std::max<int64_t>(1, (want * share) / 1000));
    im.warm.clear();
    for (const auto& le : ranked) {
        if (!im.g.routed(le.first) || le.second < 0 || le.second >= im.g.n_experts) continue;
        char& sn = seen[(size_t) (le.first * im.g.n_experts + le.second)];
        if (sn) continue;
        sn = 1;
        out.push_back(le);
    }
    return out;
}

bool Ds41MoeTier::build_arena_ranked(const std::vector<std::pair<int32_t, int32_t>>& ranked_all, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (im_->cfg.cpu_only) return true;
    return build_arena(arena_order(*im_, drop_excluded(*im_, ranked_all)), err);
}

void Ds41MoeTier::set_slot_gib(double gib) { im_->cfg.slot_gib = gib; }

// STRATA_EXPERTS_USED_DECODE: every run* path reads K = g.top_k at call time (the ids / weights stride, the split
// loops, the LRU / arena / rebalance counts), and every K-sized buffer was sized at init for top_k_init (jobs, parts,
// ftmp, the decode d_parts / meta, kMaxParts = 8) - so a smaller K between two calls is safe.  The prompt chunk's
// lazily grown buffers (c_parts, c_scratch, ...) are sized by n * K per call and only ever see the prompt's K.
void Ds41MoeTier::set_active_top_k(int64_t k) {
    if (!im_ || im_->top_k_init < 1) return;
    im_->g.top_k = std::max<int64_t>(1, std::min<int64_t>(k, im_->top_k_init));
}
int64_t Ds41MoeTier::active_top_k() const { return im_ ? im_->g.top_k : 0; }

void Ds41MoeTier::set_cache_enabled(bool on) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_) return;
#if defined(DS4_MOE_CUDA)
    // an open cache is release_cache()'s to drop, not a config flip's.  UNION (xolotl): the CPU flavour's stub Gpu
    // has no cache member, so this has to be guarded - the fork never hit it because its configure has no ggml-cpu
    // target and v41_engine.cmake only creates ds41_moe_cpu under `if(TARGET strata_kernels_cpu AND TARGET ggml-cpu)`;
    // the merged dense lineage enables ggml-cpu, which wakes the CPU flavour up.
    if (!on && im_->gpu && im_->gpu->cache) return;
#endif
    im_->cfg.no_cache = !on;
}

bool Ds41MoeTier::seed_from_ranked(const std::vector<std::pair<int32_t, int32_t>>& ranked_all, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (im_->cfg.cpu_only) return true;   // a CPU-only tier has neither a cache nor an arena to seed
    const std::vector<std::pair<int32_t, int32_t>> ranked = drop_excluded(*im_, ranked_all);
    if (!build_arena(arena_order(*im_, ranked), err)) return false;
#if !defined(DS4_MOE_CUDA)
    (void) ranked;
    err = "the VRAM cache needs the CUDA tier (compiled without DS4_MOE_CUDA)";
    return false;
#else
    // A per-layer-sized geometry (MiMo) opens its cache now: one slot per ranked expert, each the size of ITS
    // layer's blob, until `slots` experts or `slot_gib` bytes.  The seed below admits in the same order, so slot i
    // is ranked[i]'s and fits it exactly; the cache never evicts, so a slot never meets another layer's blob.
    if (im_->mixed_sizes && im_->gpu && !im_->gpu->cache && !im_->cfg.no_cache && im_->cfg.slots > 0) {
        const double budget = im_->cfg.slot_gib > 0 ? im_->cfg.slot_gib * 1073741824.0
                                                     : (double) im_->cfg.slots * (double) im_->blob;
        std::vector<int64_t> sizes;
        std::vector<char> seen((size_t) (im_->g.n_layers * im_->g.n_experts), 0);
        double used = 0;
        for (const auto& le : ranked) {
            if ((int64_t) sizes.size() >= im_->cfg.slots) break;
            if (!im_->g.routed(le.first) || le.second < 0 || le.second >= im_->g.n_experts) continue;
            char& sn = seen[(size_t) (le.first * im_->g.n_experts + le.second)];
            if (sn) continue;
            const int64_t b = im_->bl[(size_t) im_->g.cls(le.first, le.second)];
            if (used + (double) b > budget) break;
            sn = 1;
            sizes.push_back(b);
            used += (double) b;
        }
        if (!sizes.empty()) {
            im_->gpu->cache.reset(new strata::core::ExpertCache());
            if (keep_cache_mode()) im_->gpu->cache->set_segment_bytes((int64_t) 64 << 20);   // shrink_cache_for
            if (!im_->gpu->cache->open_sized(sizes, im_->g.n_layers, im_->g.n_experts, err)) return false;
        }
    }
    // uniform blobs: the cache opens (or REOPENS after release_cache()) now, after the prompt chunks gave their VRAM
    // back, at most `slots` experts and slot_gib bytes of whole 256-aligned slots (open_sized's padding).  This used to
    // require defer_cache or an auto budget (slot_gib > 0), so a fixed --slots N (slot_gib 0, opened at init) lost its
    // VRAM cache for good at serve's first release_cache() and decoded from RAM after the first long prompt (PITFALLS
    // "Pinned --slots loses the VRAM cache"; upstream b33cfab3, PR #130: +19-27% decode at --slots 780).  An open cache
    // is never touched here, so the launcher's auto budget and every run without a release are unchanged.
    int64_t n_uni = im_->cfg.slots;
    if (im_->cfg.slot_gib > 0)
        n_uni = std::min<int64_t>(n_uni, (int64_t) (im_->cfg.slot_gib * 1073741824.0 / (double) ((im_->blob + 255) / 256 * 256)));
    if (!im_->mixed_sizes && im_->gpu && !im_->gpu->cache && !im_->cfg.no_cache && n_uni > 0) {
        std::vector<int64_t> sizes((size_t) n_uni, im_->blob);
        im_->gpu->cache.reset(new strata::core::ExpertCache());
        if (keep_cache_mode()) im_->gpu->cache->set_segment_bytes((int64_t) 64 << 20);
        if (!sizes.empty() && !im_->gpu->cache->open_sized(sizes, im_->g.n_layers, im_->g.n_experts, err)) return false;
    }
    if (!im_->gpu || !im_->gpu->cache) return true;   // no cache: nothing to seed
    const int64_t want = std::min<int64_t>(im_->cfg.slots, im_->gpu->cache->full_slots());
    // the order the slots fill in.  A per-layer-sized cache (MiMo) keeps the rank: its sizes list above pairs slot
    // i with ranked[i].  Everywhere else a preceding release_cache() supplies the warm set.
    const std::vector<std::pair<int32_t, int32_t>> fill_order = im_->mixed_sizes ? ranked : warm_first(*im_, ranked, want);
    int64_t filled = 0;
    // vram_lru: the LRU's starting order = the fill order: the last-seeded expert goes out first
    auto lru_seed_order = [&](int64_t n_seeded) {
        if (!im_->cfg.vram_lru) return;
        const int64_t NX = im_->g.n_experts;
        im_->vlast.assign((size_t) (im_->g.n_layers * NX), -1);
        int64_t r = 0;
        for (const auto& le : fill_order) {
            if (r >= n_seeded) break;
            if (!im_->g.routed(le.first) || le.second < 0 || le.second >= NX) continue;
            int64_t& v = im_->vlast[(size_t) (le.first * NX + le.second)];
            if (v != -1 || im_->gpu->cache->slot_of(le.first, le.second) < 0) continue;
            v = -2 - r++;   // rank 0 -> -2 (most recent of the seeds), the last seeded -> the oldest
        }
    };
    if (im_->mixed_sizes || !std::getenv("DS4_SERIAL_SEED")) {
        // MiMo (and DS4 since 2026-10-08: the serial seed below took 8 s for 2226 slots after chunked prefill): the
        // same admissions in the same order, but the copies overlap - arena blobs queued straight from the
        // pinned arena, file-tier blobs read by 8 threads into pinned buffers (the serial seed read one blob at a time:
        // ~7 s for ~1850 experts after a prompt).  Same slots, same bytes.
        strata::core::ExpertCache& cache = *im_->gpu->cache;
        std::vector<std::array<int64_t, 3>> fjobs;   // slot, layer, expert
        for (const auto& le : fill_order) {
            if (filled >= want) break;
            if (!im_->g.routed(le.first) || le.second < 0 || le.second >= im_->g.n_experts) continue;
            if (cache.slot_of(le.first, le.second) >= 0) continue;
            const int32_t s = cache.admit(le.first, le.second);
            if (s < 0) break;
            if (const uint8_t* p = im_->gpu->arena.ptr(le.first, le.second)) {
                if (!cache.fill_slot_queued(s, p, err, im_->bl[(size_t) im_->g.cls(le.first, le.second)])) return false;
            } else {
                fjobs.push_back({s, le.first, le.second});
            }
            ++filled;
        }
        std::atomic<size_t> nx{0};
        std::atomic<bool> bad{false};
        std::mutex mu;
        std::string terr;
        std::vector<std::thread> th;
        const double t0 = now_ms();
        const int nth = (int) std::min<size_t>(8, fjobs.size());
        for (int k = 0; k < nth; ++k)
            th.emplace_back([&]() {
                uint8_t* buf = nullptr;
                if (cudaMallocHost((void**) &buf, (size_t) im_->blob) != cudaSuccess) {
                    bad = true;
                    return;
                }
                for (size_t q; !bad && (q = nx.fetch_add(1)) < fjobs.size();) {
                    const auto& j = fjobs[q];
                    im_->blobs->read(j[1], j[2], buf);
                    std::lock_guard<std::mutex> lk(mu);   // the cache's counters; the copy is ~0.4 ms of a ~2 ms read
                    std::string e;
                    if (!cache.fill_slot_blocking((int32_t) j[0], buf, e, im_->bl[(size_t) im_->g.cls(j[1], j[2])])) {
                        terr = e;
                        bad = true;
                    }
                }
                cudaFreeHost(buf);
            });
        for (auto& t : th) t.join();
        if (cudaStreamSynchronize((cudaStream_t) 0) != cudaSuccess && !bad) {
            terr = "seed: queued fills failed";
            bad = true;
        }
        im_->st.file_tier += (int64_t) fjobs.size();
        im_->st.file_ms += now_ms() - t0;
        lru_seed_order(filled);
        if (bad) {
            err = terr.empty() ? "seed: pinned buffer allocation failed" : terr;
            return false;
        }
        im_->admitted = filled;
        return true;
    }
    for (const auto& le : fill_order) {
        if (filled >= want) break;
        if (im_->mixed_sizes) {   // keep slot i == the i-th distinct routed entry (the sizes list above)
            if (!im_->g.routed(le.first) || le.second < 0 || le.second >= im_->g.n_experts) continue;
            if (im_->gpu->cache->slot_of(le.first, le.second) >= 0) continue;
        }
        const int32_t s = im_->gpu->cache->admit(le.first, le.second);
        if (s < 0) break;
        bool from_file = false;
        const uint8_t* p = acquire(*im_, le.first, le.second, 0, &from_file);
        if (!im_->gpu->cache->fill_slot_blocking(s, p, err, im_->bl[(size_t) im_->g.cls(le.first, le.second)])) return false;
        ++filled;
    }
    lru_seed_order(filled);
    im_->admitted = filled;
    return true;
#endif
}

void Ds41MoeTier::advise_file(int64_t layer, const int32_t* ids, int n) {
    if (!im_->inited || !im_->blobs || !ids || n <= 0 || layer < 0 || layer >= im_->g.n_layers || !im_->g.routed(layer)) return;
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= im_->g.n_experts || resident(layer, e) || in_arena(layer, e)) continue;
        im_->blobs->advise(layer, e);
        ++im_->st.advised;
    }
}

// the 'H' header and the 'S' snapshots (trace_snapshot: the server re-seeds the VRAM cache per request, so the
// replay restarts its state from the snapshot the request's decode began with) share one body
static void trace_write_snapshot(Ds41MoeTier& t, Ds41MoeImpl& im, int32_t tag) {
    const int64_t L = im.g.n_layers, X = im.g.n_experts;
    const int32_t hdr[3] = { tag, (int32_t) L, (int32_t) X };
    std::fwrite(hdr, 4, 3, im.trace);
    std::vector<int32_t> v((size_t) (L * X * 3));
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < X; ++e) {
            int32_t* r = v.data() + (size_t) (l * X + e) * 3;
            r[0] = im.g.cls(l, e); r[1] = t.resident(l, e) ? 1 : 0; r[2] = t.in_arena(l, e) ? 1 : 0;
        }
    std::fwrite(v.data(), 4, v.size(), im.trace);
    // 'B' n, then n x bytes per class: what an arena / VRAM budget in GiB holds (place_sim.py's --arena-gib / --slots)
    std::vector<int32_t> b;
    b.push_back('B'); b.push_back((int32_t) im.bl.size());
    for (int64_t x : im.bl) b.push_back((int32_t) x);
    std::fwrite(b.data(), 4, b.size(), im.trace);
    std::fflush(im.trace);
}

void Ds41MoeTier::trace_open(const std::string& path) {
    if (im_->trace) std::fclose(im_->trace);
    im_->trace = std::fopen(path.c_str(), "wb");
    if (!im_->trace) return;
    trace_write_snapshot(*this, *im_, 'H');
}

void Ds41MoeTier::trace_snapshot() {
    if (!im_->trace) return;
    trace_write_snapshot(*this, *im_, 'S');
}

bool Ds41MoeTier::tracing() const { return im_ && im_->trace; }

void Ds41MoeTier::trace_mark(const float* v, int n) {
    if (!im_->trace) return;
    const int32_t hdr[2] = { 'P', n };
    std::fwrite(hdr, 4, 2, im_->trace);
    std::fwrite(v, 4, (size_t) n, im_->trace);
    std::fflush(im_->trace);
}

void Ds41MoeTier::trace_rec(int32_t tag, const int32_t* v, int n) {
    if (!im_->trace) return;
    const int32_t hdr[2] = { tag, n };
    std::fwrite(hdr, 4, 2, im_->trace);
    std::fwrite(v, 4, (size_t) n, im_->trace);
}

#if defined(DS4_MOE_CUDA)
// STRATA_WDDM_FLUSH (default on; =0 off): under the Windows display driver model, launches and async copies are
// batched in a software queue that is submitted to the card only when the queue fills or something waits on it - so
// work queued before the CPU pool runs could sit idle until the pool is done and the layer's sync arrives, and the
// "while the card works" overlap would never happen.  cudaStreamQuery is the documented cheap way to force the
// submission; it never blocks.  It changes no work and no order: exact.  (On Linux it is just a query.)
static void wddm_flush(cudaStream_t a, cudaStream_t b = nullptr, cudaStream_t c = nullptr) {
    static const bool on = !(std::getenv("STRATA_WDDM_FLUSH") && std::getenv("STRATA_WDDM_FLUSH")[0] == '0');
    if (!on) return;
    for (cudaStream_t st : { a, b, c }) {
        if (!st) continue;
        if (cudaStreamQuery(st) == cudaErrorNotReady && cudaPeekAtLastError() == cudaErrorNotReady)
            (void) cudaGetLastError();   // "not ready" is a status, not an error: keep it out of the sticky slot
    }
}

// STRATA_DMA_TRACE: timing-event pairs for the tier stream's DMA waits.  dtr_open records `b` on the copy stream right
// where the event the waiter will wait on was recorded; dtr_close records `a` on the waiting stream right before its
// cudaStreamWaitEvent.  b - a (when > 0) is the time the waiter sat idle for those copies.  Harvested at the next
// gpu_run_n_ex (every pair is complete by then: that call starts behind the last one's sum).  Timing only.
constexpr int kTrPairs = 64;
static int dtr_open(Ds41MoeImpl& im, cudaStream_t copier, int kind) {
    if (!ds41_dma_trace_on() || !copier) return -1;
    Gpu& gp = *im.gpu;
    if (gp.tr_ev.empty()) {
        gp.tr_ev.assign(2 * (size_t) kTrPairs, nullptr);
        for (cudaEvent_t& e : gp.tr_ev) ck(cudaEventCreate(&e), "dma trace event");
    }
    if (gp.tr_n >= kTrPairs) { ++im.dtr.waits_lost; return -1; }
    const int i = gp.tr_n++;
    ck(cudaEventRecord(gp.tr_ev[2 * (size_t) i + 1], copier), "dma trace b");
    gp.tr_kind[i] = (uint8_t) (kind | 2);   // bit 1: `a` not recorded yet
    return i;
}
static void dtr_close(Ds41MoeImpl& im, int i, cudaStream_t waiter) {
    if (i < 0) return;
    Gpu& gp = *im.gpu;
    ck(cudaEventRecord(gp.tr_ev[2 * (size_t) i], waiter), "dma trace a");
    gp.tr_kind[i] &= 1;
}
static void dtr_pair(Ds41MoeImpl& im, cudaStream_t waiter, cudaStream_t copier, int kind) {
    dtr_close(im, dtr_open(im, copier, kind), waiter);
}
static void dtr_harvest(Ds41MoeImpl& im) {
    Gpu& gp = *im.gpu;
    for (int i = 0; i < gp.tr_n; ++i) {
        if (gp.tr_kind[i] & 2) continue;   // never waited on
        cudaEvent_t a = gp.tr_ev[2 * (size_t) i], b = gp.tr_ev[2 * (size_t) i + 1];
        float ms = 0.0f;
        if (cudaEventSynchronize(a) != cudaSuccess || cudaEventSynchronize(b) != cudaSuccess ||
            cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
            (void) cudaGetLastError();
            ++im.dtr.waits_lost;
            continue;
        }
        if (ms > 0.0f) (gp.tr_kind[i] ? im.dtr.wait_dn_ms : im.dtr.wait_pf_ms) += ms;
        ++im.dtr.waits;
    }
    gp.tr_n = 0;
    for (int s = 0; s < 2; ++s) {   // the router round trips whose B is recorded and whose A is not handed out again
        if (!gp.rt_pend[s] || (s == gp.rt_slot && gp.rt_req)) continue;
        gp.rt_pend[s] = false;
        float ms = 0.0f;
        if (cudaEventSynchronize(gp.rt_ev[2 * s]) != cudaSuccess || cudaEventSynchronize(gp.rt_ev[2 * s + 1]) != cudaSuccess ||
            cudaEventElapsedTime(&ms, gp.rt_ev[2 * s], gp.rt_ev[2 * s + 1]) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        if (ms > 0.0f) im.dtr.router_gap_ms += ms;
        ++im.dtr.router_gaps;
    }
}
// STRATA_DMA_TRACE: the call's first submission - B of the router round trip the caller opened (if any)
static void dtr_router_b(Ds41MoeImpl& im) {
    Gpu& gp = *im.gpu;
    if (!gp.rt_req || gp.rt_slot < 0) return;
    ck(cudaEventRecord(gp.rt_ev[2 * gp.rt_slot + 1], gp.s), "dma trace router b");
    gp.rt_req = false;
    gp.rt_pend[gp.rt_slot] = true;
}
#endif

void* Ds41MoeTier::dma_trace_router_event() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!ds41_dma_trace_on() || !im_ || !im_->gpu || im_->cfg.cpu_only) return nullptr;
    Gpu& gp = *im_->gpu;
    if (!gp.rt_ev[0])
        for (cudaEvent_t& e : gp.rt_ev) ck(cudaEventCreate(&e), "dma trace router event");
    const int s = gp.rt_slot < 0 ? 0 : gp.rt_slot ^ 1;
    if (gp.rt_pend[s]) gp.rt_pend[s] = false;   // never harvested (no call since): dropped, its A is reused now
    gp.rt_slot = s;
    gp.rt_req = true;
    return (void*) gp.rt_ev[2 * s];
#else
    return nullptr;
#endif
}

void Ds41MoeTier::spec_read(int64_t layer, const int32_t* ids, int n, bool d3) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    Ds41MoeImpl& im = *im_;
    // d3: the caller is the verify pass, whose FILEG path takes stashed blobs under arena_adapt too (gpu_run's
    // arena_adapt path reads into arena slots and never looks at the stash)
    if (!im.inited || !im.gpu || !im.blobs || im.cfg.cpu_only || (im.cfg.arena_adapt && !d3) || !ids || n <= 0) return;
    if (layer <= im.run_layer || layer >= im.g.n_layers || !im.g.routed(layer)) return;
    Gpu& gp = *im.gpu;
    if (!gp.spec) {
        gp.spec = std::make_unique<SpecStash>();
        if (!gp.spec->open(im.blobs, im.blob)) { gp.spec.reset(); return; }
    }
    const int64_t seq = im.run_seq + (layer - im.run_layer);   // decode: one gpu_run per layer
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= im.g.n_experts || resident(layer, e) || in_arena(layer, e)) continue;
        if (gp.spec->issue(layer, e, seq, im.run_seq)) ++im.st.spec_issued;
    }
#else
    (void) layer; (void) ids; (void) n;
#endif
}

void Ds41MoeTier::warm_multi(int64_t layer, const int32_t* ids, int n, int k) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_->gpu || im_->cfg.cpu_only || !im_->gpu->cache || !ids || n <= 0 || k <= 0 || !im_->g.routed(layer)) return;
    Gpu& gp = *im_->gpu;
    const uint8_t* p[L3Warm::kMaxItems];
    size_t l[L3Warm::kMaxItems];
    int m = 0;
    k = std::min(k, L3Warm::kMaxItems);
    for (int i = 0; i < n && m < k; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= im_->g.n_experts || gp.cache->slot_of(layer, e) >= 0) continue;
        bool skip = false;
        for (int j = 0; j < im_->pf_n; ++j) skip = skip || im_->pf_e[j] == e;   // on its way to the card already
        for (int j = 0; j < m && !skip; ++j) skip = p[j] == gp.arena.ptr(layer, e);
        const uint8_t* src = skip ? nullptr : gp.arena.ptr(layer, e);
        if (!src) continue;
        p[m] = src;
        l[m++] = (size_t) im_->bl[(size_t) im_->g.cls(layer, e)];
    }
    if (m == 0) return;
    if (!im_->l3warm) {
        const char* t = std::getenv("STRATA_D3_L3WARM_THREADS");
        im_->l3warm.reset(new L3Warm(t ? std::max(1, std::atoi(t)) : 4));
    }
    im_->l3warm->start(p, l, m);
#else
    (void) layer; (void) ids; (void) n; (void) k;
#endif
}

#if defined(DS4_MOE_CUDA)
// ---- STRATA_IDLE_PREFETCH (the design is at struct IdlePf) ------------------------------------------------------------

/// cudaEventQuery as a yes / no ("not ready" is a status: kept out of this thread's sticky error slot, as wddm_flush)
static bool ipf_done(cudaEvent_t e) {
    const cudaError_t r = cudaEventQuery(e);
    if (r == cudaSuccess) return true;
    if (r != cudaErrorNotReady) ck(r, "idle prefetch: event query");
    if (cudaPeekAtLastError() == cudaErrorNotReady) (void) cudaGetLastError();
    return false;
}

/// an entry leaves its bank without being used: its spent bytes go to the waste counters (caller holds mu)
static void ipf_drop(IdlePf& P, IdlePf::Ent& en) {
    if (!en.live) return;
    if (en.off == 0) ++P.st.unissued;
    else { ++P.st.cancelled; P.st.cancelled_bytes += en.off; }
    en.live = false;
}

/// the timing pairs whose events are complete: how long the prefetch stream stayed busy after a call's start
static void ipf_harvest(IdlePf& P) {
    while (P.t_n > 0) {
        cudaEvent_t a = P.tev[2 * P.t_head], b = P.tev[2 * P.t_head + 1];
        if (!ipf_done(a) || !ipf_done(b)) break;
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "idle prefetch: delay pair");
        if (ms > 0.0f) {
            P.st.delay_ms += ms;
            P.st.delay_max = std::max(P.st.delay_max, (double) ms);
        }
        ++P.st.delay_n;
        P.t_head = (P.t_head + 1) % IdlePf::kPairs;
        --P.t_n;
    }
}

static void ipf_print(IdlePf& P) {
    const IdlePf::St& s = P.st;
    if (s.takes == 0) return;
    const double MB = 1048576.0, pp = (double) std::max<int64_t>(1, s.passes);
    const int64_t nonres = s.distinct - s.resident;
    std::fprintf(stderr,
                 "idlepf: %lld passes, %lld calls (%lld with a bank) | issued %.1f MB/pass (%lld chunks, %lld experts) | "
                 "used %.1f MB/pass (%lld experts, %.0f%% of issued) | wasted %.1f MB/pass (complete unrouted %lld, partial "
                 "%lld [%lld routed], cancelled %lld, never started %lld) | demand delay: %lld calls began with chunks in "
                 "flight (%.2f MB/pass), measured %.3f ms/pass (max %.3f ms, %lld pairs, %lld unmeasured) | hit rate %.1f%% "
                 "-> %.1f%% (VRAM -> + idle pf; %lld non-resident uses, %.1f%% covered) | call start waited %.3f ms/pass for a submit | arena-adapt drains %lld\n",
                 (long long) s.passes, (long long) s.takes, (long long) s.takes_bank, s.bytes / MB / pp, (long long) s.chunks,
                 (long long) s.exp_full, s.used_bytes / MB / pp, (long long) s.used,
                 s.bytes > 0 ? 100.0 * (double) s.used_bytes / (double) s.bytes : 0.0,
                 (double) std::max<int64_t>(0, s.bytes - s.used_bytes) / MB / pp, (long long) s.full_unrouted,
                 (long long) s.partial, (long long) s.partial_routed, (long long) s.cancelled, (long long) s.unissued,
                 (long long) s.inflight_takes, s.inflight_bytes / MB / pp, s.delay_ms / pp, s.delay_max,
                 (long long) s.delay_n, (long long) s.delay_skipped,
                 s.distinct > 0 ? 100.0 * (double) s.resident / (double) s.distinct : 0.0,
                 s.distinct > 0 ? 100.0 * (double) (s.resident + s.covered) / (double) s.distinct : 0.0, (long long) nonres,
                 nonres > 0 ? 100.0 * (double) s.covered / (double) nonres : 0.0, s.lock_ms / pp, (long long) s.adapt_syncs);
}

/// The feeder: one chunk at a time, nearest layer and best rank first, only while no demand copy is pending and fewer
/// than cfg.inflight chunks are on the bus.  Holds mu while it issues, so a tier call that opens the demand window
/// (idle_take, under mu) is never overtaken by a chunk issued after it.
static void ipf_feeder(IdlePf* P) {
    if (P->device >= 0) cudaSetDevice(P->device);
    const IdlePfCfg& c = idle_cfg();
    std::unique_lock<std::mutex> lk(P->mu);
    // waiting on the bus: a few microseconds between event queries, the core offered to the pool's threads meanwhile
    auto spin = [&] {
        lk.unlock();
#if defined(_MSC_VER)
        for (int i = 0; i < 64; ++i) _mm_pause();
#endif
        std::this_thread::yield();
        lk.lock();
    };
    while (!P->stop) {
        if (!P->armed || P->dem_open) { P->cv.wait(lk); continue; }   // between passes / a tier call is running
        while (P->c_n > 0 && ipf_done(P->cev[(size_t) P->c_head])) {
            P->c_head = (P->c_head + 1) % c.inflight;
            --P->c_n;
        }
        if (P->dem_pend && ipf_done(P->dem)) P->dem_pend = false;
        if (P->dem_pend || P->c_n >= c.inflight) { spin(); continue; }   // demand copies still on the bus / window full
        IdlePf::Bank* kb = nullptr;
        int kj = -1;
        int64_t best_d = 0;
        int best_r = 0;
        bool blocked = false;
        for (IdlePf::Bank& k : P->bank) {
            if (k.layer < P->cur) continue;   // none, or its call has passed
            const int64_t d = k.layer - P->cur;
            if (kb && d > best_d) continue;
            bool want = false;
            for (int j = 0; j < c.slots && !want; ++j) want = k.ent[j].live && k.ent[j].off < k.ent[j].bytes;
            if (!want) continue;
            if (k.free_pending) {   // the card may still read it (the call that took it): no write yet
                if (!ipf_done(k.freed)) { blocked = true; continue; }
                k.free_pending = false;
            }
            for (int j = 0; j < c.slots; ++j) {
                const IdlePf::Ent& en = k.ent[j];
                if (!en.live || en.off >= en.bytes) continue;
                if (!kb || d < best_d || (d == best_d && en.rank < best_r)) { kb = &k; kj = j; best_d = d; best_r = en.rank; }
            }
        }
        if (!kb) {
            if (blocked) spin(); else P->cv.wait(lk);
            continue;
        }
        IdlePf::Ent& en = kb->ent[kj];
        const int64_t n = std::min(c.chunk, en.bytes - en.off);
        ck(cudaMemcpyAsync(kb->dev + (size_t) kj * (size_t) P->B + (size_t) en.off, en.src + en.off, (size_t) n,
                           cudaMemcpyHostToDevice, P->s), "idle prefetch chunk");
        const int slot = (P->c_head + P->c_n) % c.inflight;
        ck(cudaEventRecord(P->cev[(size_t) slot], P->s), "idle prefetch chunk event");
        P->cbytes[(size_t) slot] = n;
        ++P->c_n;
        wddm_flush(P->s);   // on the bus now, not at the next batch flush
        en.off += n;
        ++P->st.chunks;
        P->st.bytes += n;
        if (en.off == en.bytes) { ++P->st.exp_full; ++P->full_pend; }
    }
}

static bool idle_open(Ds41MoeImpl& im) {
    const IdlePfCfg& c = idle_cfg();
    if (!c.on || im.ipf || !im.gpu || im.cfg.cpu_only || im.cfg.no_cache) return false;
    // --arena-adapt (the shipped launcher's) coexists: see idle_arena_sync
    std::unique_ptr<IdlePf> P(new IdlePf());
    P->nbank = c.ahead + 1;
    P->B = im.blob;
    P->device = im.cfg.device;
    const size_t bank_bytes = (size_t) c.slots * (size_t) im.blob;
    if (cudaMalloc(&P->d_mem, bank_bytes * (size_t) P->nbank) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "idlepf: STRATA_IDLE_PREFETCH off - no VRAM for %d x %.1f MB banks\n", P->nbank, bank_bytes / 1048576.0);
        return false;
    }
    P->bank.resize((size_t) P->nbank);
    for (int b = 0; b < P->nbank; ++b) {
        IdlePf::Bank& k = P->bank[(size_t) b];
        k.dev = (uint8_t*) P->d_mem + (size_t) b * bank_bytes;
        ck(cudaEventCreateWithFlags(&k.ready, cudaEventDisableTiming), "idle prefetch ready event");
        ck(cudaEventCreateWithFlags(&k.freed, cudaEventDisableTiming), "idle prefetch freed event");
    }
    // a plain stream: a priority would not reorder copies (see IdlePf), the feeder does
    ck(cudaStreamCreateWithFlags(&P->s, cudaStreamNonBlocking), "idle prefetch stream");
    P->cev.resize((size_t) c.inflight);
    P->cbytes.assign((size_t) c.inflight, 0);
    for (cudaEvent_t& e : P->cev) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "idle prefetch chunk event");
    ck(cudaEventCreateWithFlags(&P->dem, cudaEventDisableTiming), "idle prefetch demand event");
    for (cudaEvent_t& e : P->tev) ck(cudaEventCreate(&e), "idle prefetch timing event");
    std::fprintf(stderr, "idlepf: STRATA_IDLE_PREFETCH on - %d banks x %d slots x %.1f MB = %.0f MB VRAM, chunk %lld KiB, "
                         "%d in flight, %d layers ahead, top %d\n",
                 P->nbank, c.slots, im.blob / 1048576.0, bank_bytes * (double) P->nbank / 1048576.0, (long long) (c.chunk >> 10),
                 c.inflight, c.ahead, c.topn);
    P->th = std::thread(ipf_feeder, P.get());
    im.ipf = std::move(P);
    return true;
}

static void idle_close(Ds41MoeImpl& im) {
    if (!im.ipf) return;
    IdlePf& P = *im.ipf;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.stop = true;
        P.armed = false;
    }
    P.cv.notify_all();
    if (P.th.joinable()) P.th.join();
    if (P.st.passes > 0) ipf_print(P);
    if (im.gpu && P.took >= 0) {   // (a call cannot be running here; belt and braces)
        im.gpu->d_pf = P.d_pf_own;
        im.gpu->ev_pf = P.ev_pf_own;
    }
    cudaStreamSynchronize(P.s);
    for (IdlePf::Bank& k : P.bank) {
        if (k.ready) cudaEventDestroy(k.ready);
        if (k.freed) cudaEventDestroy(k.freed);
    }
    for (cudaEvent_t e : P.cev) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : P.tev) if (e) cudaEventDestroy(e);
    if (P.dem) cudaEventDestroy(P.dem);
    if (P.s) cudaStreamDestroy(P.s);
    if (P.d_mem) cudaFree(P.d_mem);
    im.ipf.reset();
}

/// The arena is rebuilt / the cache released: drop every plan and bank (the copies in flight finish first).
static void idle_reset(Ds41MoeImpl& im) {
    if (!im.ipf) return;
    IdlePf& P = *im.ipf;
    std::lock_guard<std::mutex> lk(P.mu);
    ck(cudaStreamSynchronize(P.s), "idle prefetch reset sync");
    P.c_n = 0;
    for (IdlePf::Bank& k : P.bank) {
        for (IdlePf::Ent& en : k.ent) ipf_drop(P, en);
        k.layer = -1;
    }
}

/// --arena-adapt: before a call's reader threads write file-tier blobs into victim arena slots from the CPU
/// (outside stream order - gpu_run's `direct` path and gpu_run_n_ex's `any_vic`), no feeder chunk may still be reading
/// one.  Every arena slot that changes hands belongs to the CALL's layer (arena_victim, and vram_lru's demotions into
/// the promoted expert's slot): plans for other layers never read those slots, and the call's own bank was taken (its
/// entries dropped) when the call began.  So: drain the prefetch stream (at most cfg.inflight chunks, ~45 us each)
/// while holding mu (the feeder cannot issue meanwhile; it is gated by the open call anyway), and drop any entry of
/// `layer` still planned (none in a verify pass; this covers a call outside one).  Plans read slot_of at plan time and
/// die with the pass, so a later swap never leaves a stale source behind.
static void idle_arena_sync(Ds41MoeImpl& im, int64_t layer) {
    if (!im.ipf) return;
    IdlePf& P = *im.ipf;
    std::lock_guard<std::mutex> lk(P.mu);
    ck(cudaStreamSynchronize(P.s), "idle prefetch arena-adapt sync");
    ++P.st.adapt_syncs;
    for (IdlePf::Bank& k : P.bank) {
        if (k.layer != layer) continue;
        for (IdlePf::Ent& en : k.ent) ipf_drop(P, en);
        k.layer = -1;
    }
}

/// Start of layer `layer`'s tier call (run_multi_to_dev, the routing in `ids`): the demand window opens (the feeder
/// stops issuing), the bank's complete experts become the call's prefetch slots (pf_e / d_pf / ev_pf, as take_early
/// does), and everything else in the bank is dropped.
static void idle_take(Ds41MoeImpl& im, int64_t layer, const int32_t* ids, int ne) {
    if (!im.ipf || !im.gpu) return;
    IdlePf& P = *im.ipf;
    const IdlePfCfg& c = idle_cfg();
    Gpu& gp = *im.gpu;
    const double tl = now_ms();
    std::lock_guard<std::mutex> lk(P.mu);
    if (!P.armed || P.dem_open) return;
    P.st.lock_ms += now_ms() - tl;
    P.dem_open = true;
    P.cur = layer + 1;
    ++P.st.takes;
    im.st.prefetch_issued += P.full_pend;   // (experts, as the regular prefetch counts them)
    P.full_pend = 0;
    while (P.c_n > 0 && ipf_done(P.cev[(size_t) P.c_head])) {
        P.c_head = (P.c_head + 1) % c.inflight;
        --P.c_n;
    }
    ipf_harvest(P);
    if (P.c_n > 0) {   // chunks still on the bus: this call's first demand copy may wait for them
        ++P.st.inflight_takes;
        for (int i = 0; i < P.c_n; ++i) P.st.inflight_bytes += P.cbytes[(size_t) ((P.c_head + i) % c.inflight)];
        if (P.t_n < IdlePf::kPairs) {
            const int t = (P.t_head + P.t_n) % IdlePf::kPairs;
            ck(cudaEventRecord(P.tev[2 * t], gp.s_dn ? gp.s_dn : gp.s), "idle prefetch delay a");
            ck(cudaEventRecord(P.tev[2 * t + 1], P.s), "idle prefetch delay b");
            ++P.t_n;
        } else {
            ++P.st.delay_skipped;
        }
    }
    // the call's distinct experts: VRAM-resident / covered by the bank (the hit-rate change)
    int32_t ue[kMaxEnt];
    int nu = 0;
    for (int j = 0; j < ne && nu < kMaxEnt; ++j) {
        bool seen = false;
        for (int i = 0; i < nu && !seen; ++i) seen = ue[i] == ids[j];
        if (!seen && ids[j] >= 0) ue[nu++] = ids[j];
    }
    int nres = 0;
    for (int i = 0; i < nu; ++i) nres += gp.cache && gp.cache->slot_of(layer, ue[i]) >= 0;
    auto routed = [&](int32_t e) { for (int i = 0; i < nu; ++i) if (ue[i] == e) return true; return false; };
    IdlePf::Bank& k = P.bank[(size_t) (layer % P.nbank)];
    int pfn = 0, cov = 0;
    if (k.layer == layer) {
        ++P.st.takes_bank;
        for (int j = 0; j < c.slots; ++j) {
            IdlePf::Ent& en = k.ent[j];
            im.pf_e[j] = -1;   // matches no expert
            if (!en.live) continue;
            const bool r = routed(en.e);
            if (en.off == en.bytes) {
                im.pf_e[j] = en.e;
                pfn = j + 1;
                if (r) {
                    ++P.st.used;
                    P.st.used_bytes += en.bytes;
                    cov += !(gp.cache && gp.cache->slot_of(layer, en.e) >= 0);
                } else {
                    ++P.st.full_unrouted;
                    P.st.full_unrouted_bytes += en.bytes;
                }
            } else if (en.off > 0) {
                ++P.st.partial;
                P.st.partial_bytes += en.off;
                P.st.partial_routed += r;
            } else {
                ++P.st.unissued;
            }
            en.live = false;
        }
        k.layer = -1;
    }
    P.st.distinct += nu;
    P.st.resident += nres;
    P.st.covered += cov;
    im.pf_n = pfn;
    if (pfn > 0) {
        P.d_pf_own = gp.d_pf;
        P.ev_pf_own = gp.ev_pf;
        ck(cudaEventRecord(k.ready, P.s), "idle prefetch ready");   // every chunk issued so far, the bank's among them
        gp.d_pf = k.dev;
        gp.ev_pf = k.ready;
        P.took = (int) (layer % P.nbank);
    }
}

/// End of the tier call: the bank it read is free once the tier stream passes this point; the demand window closes
/// once the demand-copy stream (D3_DMA_STREAM's s_dn, else the tier stream) drains.
static void idle_after(Ds41MoeImpl& im) {
    if (!im.ipf || !im.gpu) return;
    IdlePf& P = *im.ipf;
    Gpu& gp = *im.gpu;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        if (!P.dem_open) return;   // no take (not armed)
        if (P.took >= 0) {
            IdlePf::Bank& k = P.bank[(size_t) P.took];
            ck(cudaEventRecord(k.freed, gp.s), "idle prefetch freed");
            k.free_pending = true;
            gp.d_pf = P.d_pf_own;
            gp.ev_pf = P.ev_pf_own;
            P.took = -1;
        }
        im.pf_n = 0;
        ck(cudaEventRecord(P.dem, gp.s_dn ? gp.s_dn : gp.s), "idle prefetch demand");
        P.dem_pend = true;
        P.dem_open = false;
    }
    P.cv.notify_one();
}
#endif

bool Ds41MoeTier::idle_pf_on() const {
#if defined(DS4_MOE_CUDA)
    return im_ && im_->ipf;
#else
    return false;
#endif
}

int Ds41MoeTier::idle_pf_ahead() const {
#if defined(DS4_MOE_CUDA)
    return idle_pf_on() ? idle_cfg().ahead : 0;
#else
    return 0;
#endif
}

void Ds41MoeTier::idle_pass(bool begin) {
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->ipf) return;
    IdlePf& P = *im_->ipf;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        if (begin) {
            P.armed = true;
            P.cur = 0;
        } else {
            P.armed = false;
            for (IdlePf::Bank& k : P.bank) {   // the pass's plans end with it (the copies in flight just land)
                for (IdlePf::Ent& en : k.ent) ipf_drop(P, en);
                k.layer = -1;
            }
            if (++P.st.passes >= idle_cfg().every) {
                ipf_print(P);
                P.st = IdlePf::St();
            }
        }
    }
    P.cv.notify_one();
#else
    (void) begin;
#endif
}

void Ds41MoeTier::idle_plan(int64_t layer, const int32_t* ids, int n) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->ipf || !im_->gpu || !im_->gpu->cache || !ids || n <= 0 || !im_->g.routed(layer)) return;
    IdlePf& P = *im_->ipf;
    const IdlePfCfg& c = idle_cfg();
    Gpu& gp = *im_->gpu;
    // the candidates: the first topn of the ranked union that are not VRAM-resident and sit in the DMA-able arena
    // (dma_ok: with STRATA_PCIE_PINNED_ONLY the pinned prefix - a pageable copy would block the feeder)
    int32_t ce[kIpfSlotsMax];
    const uint8_t* cs[kIpfSlotsMax];
    int nc = 0;
    for (int i = 0; i < n && i < c.topn && nc < c.slots; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= im_->g.n_experts || gp.cache->slot_of(layer, e) >= 0) continue;
        bool dup = false;
        for (int j = 0; j < nc && !dup; ++j) dup = ce[j] == e;
        if (dup || !gp.arena.dma_ok(layer, e)) continue;
        const uint8_t* src = gp.arena.ptr(layer, e);
        if (!src) continue;
        ce[nc] = e;
        cs[nc++] = src;
    }
    {
        std::lock_guard<std::mutex> lk(P.mu);
        // (a layer passed, or further than the banks reach: its bank still belongs to a nearer layer)
        if (!P.armed || layer < P.cur || layer - P.cur >= P.nbank) return;
        IdlePf::Bank& k = P.bank[(size_t) (layer % P.nbank)];
        if (k.layer != layer) {   // a new plan: what the bank held for another layer is dropped
            for (IdlePf::Ent& en : k.ent) ipf_drop(P, en);
            k.layer = layer;
        }
        // a refresh: complete experts stay (their bytes are spent), the rest must still be in the list
        for (int j = 0; j < c.slots; ++j) {
            IdlePf::Ent& en = k.ent[j];
            if (!en.live) continue;
            int r = -1;
            for (int i = 0; i < nc && r < 0; ++i) if (ce[i] == en.e) r = i;
            if (r >= 0) en.rank = r;
            else if (en.off == en.bytes) en.rank = 1000 + j;
            else ipf_drop(P, en);   // its remaining chunks are never issued
        }
        for (int i = 0; i < nc; ++i) {
            bool have = false;
            for (int j = 0; j < c.slots && !have; ++j) have = k.ent[j].live && k.ent[j].e == ce[i];
            if (have) continue;
            int fj = -1;
            for (int j = 0; j < c.slots && fj < 0; ++j) if (!k.ent[j].live) fj = j;
            if (fj < 0) break;
            // (a dropped entry's chunks may still be landing in this slot: the stream is in order, these land after)
            IdlePf::Ent& en = k.ent[fj];
            en.e = ce[i];
            en.src = cs[i];
            en.bytes = im_->bl[(size_t) im_->g.cls(layer, ce[i])];
            en.off = 0;
            en.rank = i;
            en.live = true;
        }
    }
    P.cv.notify_one();
#else
    (void) layer; (void) ids; (void) n;
#endif
}

#if defined(DS4_MOE_CUDA)
// STRATA_D3_PF_EARLY: the experts prefetch_next() sent ahead for `layer` become its staging - d_pf / d_pf_next and their
// events swap, so every reader of d_pf / pf_e / pf_n / ev_pf works unchanged.  Safe to swap: the old d_pf belonged to
// the previous layer, whose expert kernels finished before this layer's attention ran (the routing readback waited on
// it).  A no-op unless an early prefetch is waiting for exactly this layer.
static void take_early(Ds41MoeImpl& im, int64_t layer) {
    if (im.pf_next_layer != layer || !im.gpu) return;
    Gpu& gp = *im.gpu;
    std::swap(gp.d_pf, gp.d_pf_next);
    std::swap(gp.ev_pf, gp.ev_pf_next);
    std::memcpy(im.pf_e, im.pf_next_e, sizeof(im.pf_next_e));
    im.pf_n = im.pf_next_n;
    im.pf_next_n = 0;
    im.pf_next_layer = -1;
}
#endif

void Ds41MoeTier::prefetch_next(int64_t layer, const int32_t* ids, int n, int max_slots) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    im_->pf_next_n = 0;
    im_->pf_next_layer = -1;
    if (im_->ipf) return;   // STRATA_IDLE_PREFETCH replaces it (its banks are the look-ahead staging)
    if (!im_->gpu || im_->cfg.cpu_only || im_->cfg.no_cache || !im_->gpu->cache) return;
    if (!ids || n <= 0 || max_slots <= 0 || !im_->g.routed(layer)) return;
    Gpu& gp = *im_->gpu;
    if (!gp.s_pf || !gp.d_pf) return;
    if (!gp.d_pf_next) {   // kMaxPf more blobs of VRAM (~60 MB), only once the early prefetch is used
        if (cudaMalloc(&gp.d_pf_next, (size_t) Ds41MoeConfig::kMaxPf * (size_t) im_->blob) != cudaSuccess) {
            gp.d_pf_next = nullptr;
            (void) cudaGetLastError();
            static bool said = false;
            if (!said) { said = true; std::fprintf(stderr, "ds41_moe: STRATA_D3_PF_EARLY: no VRAM for the second staging - off\n"); }
            return;
        }
        ck(cudaEventCreateWithFlags(&gp.ev_pf_next, cudaEventDisableTiming), "ev_pf_next");
    }
    im_->pf_next_layer = layer;
    const int nb = std::min(max_slots, (int) Ds41MoeConfig::kMaxPf);
    for (int i = 0; i < n && im_->pf_next_n < nb; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= im_->g.n_experts) continue;
        if (gp.cache->slot_of(layer, e) >= 0) continue;
        bool dup = false;
        for (int j = 0; j < im_->pf_next_n; ++j) dup = dup || im_->pf_next_e[j] == e;
        if (dup) continue;
        const uint8_t* src = gp.arena.ptr(layer, e);
        if (!src || !gp.arena.dma_ok(layer, e)) continue;   // the file tier / pageable: no early copy
        ck(cudaMemcpyAsync((uint8_t*) gp.d_pf_next + (size_t) im_->pf_next_n * (size_t) im_->blob, src,
                           (size_t) im_->bl[(size_t) im_->g.cls(layer, e)], cudaMemcpyHostToDevice, gp.s_pf), "early prefetch dma");
        im_->pf_next_e[im_->pf_next_n++] = e;
    }
    if (im_->pf_next_n > 0) {
        ck(cudaEventRecord(gp.ev_pf_next, gp.s_pf), "record early prefetch");
        wddm_flush(gp.s_pf);
    }
    im_->st.prefetch_issued += im_->pf_next_n;
    if (ds41_dma_trace_on())   // STRATA_DMA_TRACE
        for (int j = 0; j < im_->pf_next_n; ++j) {
            ++im_->dtr.pf_issued;
            im_->dtr.pf_bytes += (double) im_->bl[(size_t) im_->g.cls(layer, im_->pf_next_e[j])];
        }
#else
    (void) layer; (void) ids; (void) n; (void) max_slots;
#endif
}

void Ds41MoeTier::prefetch_multi(int64_t layer, const int32_t* ids, int n, int max_slots) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    im_->pf_n = 0;
#if defined(DS4_MOE_CUDA)
    // STRATA_IDLE_PREFETCH: the layer's own prediction refreshes its bank (no copy here: the feeder issues it in idle
    // bus time; the tier call takes the bank)
    if (im_->ipf) { (void) max_slots; idle_plan(layer, ids, n); return; }
    take_early(*im_, layer);   // STRATA_D3_PF_EARLY: what is already on its way for this layer; the slots below append
    const int pf0 = im_->pf_n;
    if (!im_->gpu || im_->cfg.cpu_only || im_->cfg.no_cache || !im_->gpu->cache) return;
    if (!ids || n <= 0 || max_slots <= 0 || !im_->g.routed(layer)) return;
    Gpu& gp = *im_->gpu;
    if (!gp.s_pf || !gp.d_pf) return;   // allocated with pf_b > 0 (the decode default)
    const int nb = std::min(pf0 + max_slots, (int) Ds41MoeConfig::kMaxPf);
    for (int i = 0; i < n && im_->pf_n < nb; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= im_->g.n_experts) continue;
        if (gp.cache->slot_of(layer, e) >= 0) continue;
        bool dup = false;
        for (int j = 0; j < im_->pf_n; ++j) dup = dup || im_->pf_e[j] == e;
        if (dup) continue;
        const uint8_t* src = gp.arena.ptr(layer, e);
        if (!src) continue;   // file tier: no DMA source; the pass reads it on demand
        if (!gp.arena.dma_ok(layer, e)) continue;   // STRATA_PCIE_PINNED_ONLY: no blocking pageable prefetch
        ck(cudaMemcpyAsync((uint8_t*) gp.d_pf + (size_t) im_->pf_n * (size_t) im_->blob, src,
                           (size_t) im_->bl[(size_t) im_->g.cls(layer, e)], cudaMemcpyHostToDevice, gp.s_pf), "prefetch dma");
        im_->pf_e[im_->pf_n++] = e;
    }
    if (im_->pf_n > pf0) ck(cudaEventRecord(gp.ev_pf, gp.s_pf), "record prefetch");   // covers the early ones too (in order)
    if (im_->pf_n > pf0) wddm_flush(gp.s_pf);   // the prefetch DMAs start now, under the attention
    im_->st.prefetch_issued += im_->pf_n - pf0;
    if (ds41_dma_trace_on())   // STRATA_DMA_TRACE
        for (int j = pf0; j < im_->pf_n; ++j) {
            ++im_->dtr.pf_issued;
            im_->dtr.pf_bytes += (double) im_->bl[(size_t) im_->g.cls(layer, im_->pf_e[j])];
        }
#else
    (void) layer; (void) ids; (void) n; (void) max_slots;
#endif
}

void Ds41MoeTier::prefetch(int64_t layer, const int32_t* top16, int n) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    im_->pf_n = 0;
#if defined(DS4_MOE_CUDA)
    if (!im_->gpu || im_->cfg.cpu_only || im_->cfg.pf_b <= 0 || im_->cfg.no_cache || !im_->gpu->cache) return;
    if (!top16 || n <= 0 || !im_->g.routed(layer)) return;
    Gpu& gp = *im_->gpu;
    n = std::min(n, (int) Ds41MoeConfig::kPredW);
    int nb;
    if (im_->cfg.dither) {
        const double want = im_->cfg.pf_b + im_->pf_carry;
        nb = (int) std::floor(want);
        im_->pf_carry = want - std::floor(want);
    } else {
        nb = (int) std::lround(im_->cfg.pf_b);
    }
    nb = std::min(nb, (int) Ds41MoeConfig::kMaxPf);
    // STRATA_PF_TOPR=R (default 0 = the pf_b budget above): only the prediction's first R ranks, each
    // one that is not resident (up to R DMAs a layer, no dither).  A row routes its rank 0 / 1 prediction with p = 95% /
    // 89%, rank 2 80% and falling: ranks 0-1 alone took single-step prefetch precision from 62% to 84% (held out).
    static const int topr = std::getenv("STRATA_PF_TOPR") ? std::atoi(std::getenv("STRATA_PF_TOPR")) : 0;
    if (topr > 0) {
        n = std::min(n, topr);
        nb = std::min(topr, (int) Ds41MoeConfig::kMaxPf);
    }
    for (int i = 0; i < n && im_->pf_n < nb; ++i) {
        const int32_t e = top16[i];
        if (e < 0 || e >= im_->g.n_experts) continue;
        if (gp.cache->slot_of(layer, e) >= 0) continue;
        bool dup = false;
        for (int j = 0; j < im_->pf_n; ++j) dup = dup || im_->pf_e[j] == e;
        if (dup) continue;
        const uint8_t* src = gp.arena.ptr(layer, e);
        if (src && !gp.arena.dma_ok(layer, e)) continue;   // STRATA_PCIE_PINNED_ONLY: no blocking pageable prefetch
        bool dummy = false;
        if (!src) {
            src = gp.h_dummy;   // a guess outside the arena still costs its DMA (the replay's own rule)
            ++im_->st.prefetch_dummy;
            dummy = true;
        }
        // STRATA_PF_NO_DUMMY=1: no DMA for a guess outside the arena (its slot is -1 below either way, so routing and
        // tokens are unchanged) - the zero blob only kept the replay's timing, and it shares the H2D engine with the
        // demand misses
        static const bool no_dummy = std::getenv("STRATA_PF_NO_DUMMY") && std::getenv("STRATA_PF_NO_DUMMY")[0] == '1';
        if (!(dummy && no_dummy))
            ck(cudaMemcpyAsync((uint8_t*) gp.d_pf + (size_t) im_->pf_n * (size_t) im_->blob, src,
                               (size_t) im_->bl[(size_t) im_->g.cls(layer, e)], cudaMemcpyHostToDevice, gp.s_pf), "prefetch dma");
        // A dummy slot holds ZEROS, not the expert: it must never be matched by run() (found by
        // tools/mimo/test_mimo_moe: prefetched experts outside the arena were computed from the zero blob, rel 0.2-0.5).
        // -1 matches no expert id; the DMA above still happens, so the replay-measured timing is unchanged.
        im_->pf_e[im_->pf_n++] = dummy ? -1 : e;
    }
    if (im_->pf_n > 0) ck(cudaEventRecord(gp.ev_pf, gp.s_pf), "record prefetch");
    if (im_->pf_n > 0) wddm_flush(gp.s_pf);   // the prefetch DMAs start now, under the attention
    im_->st.prefetch_issued += im_->pf_n;
#else
    (void) layer;
    (void) top16;
    (void) n;
#endif
}

// ---- the CPU path: the whole expert half, and the fallback for every miss the GPU does not take ----------

/// DS41_CHECK_POOL_BATCH=1, the bitwise determinism gate: recompute a layer's `nk` CPU experts (routing indices
/// `idx`) the pre-batching way - one `run_split_multi_native` per format class, `fmt` unset - into `im.parts`,
/// and assert every row is bitwise identical to the single-batch result already written there.  Same blobs,
/// same activation buffers (the per-`gu_act` ones, quantized again here), same kernels; only the pool's
/// park/drain scheduling differs, so a difference is a batching bug, not arithmetic.  False (and a printed row)
/// on the first mismatch.
bool check_pool_batch(Ds41MoeImpl& im, int64_t layer, const int32_t* ids6, const int32_t* idx, int nk,
                      const std::vector<const uint8_t*>& held, const float* x) {
    static bool announced = false;
    if (!announced) { announced = true; std::fprintf(stderr, "[pool-batch] per-class vs one-batch bitwise check active\n"); }
    const int64_t H = im.g.n_embd;
    std::vector<float> ref((size_t) nk * (size_t) H);
    for (int i = 0; i < nk; ++i)
        std::memcpy(ref.data() + (size_t) i * H, im.parts.data() + (size_t) idx[i] * H, (size_t) H * 4);
    std::vector<char> done((size_t) nk, 0);
    for (int a = 0; a < nk; ++a) {
        if (done[(size_t) a]) continue;
        const int c = im.g.cls(layer, ids6[idx[a]]);
        const cpu::NativeFmt& fc = im.fl[(size_t) c];
        if (cpu::q2_native_kernels(fc.gu_type)) cpu::act_quant_any(x, (int) fc.n_embd, im.actq);
        else cpu::native_quant_act(fc, x, nact_slot(im, fc.gu_act));
        int nj = 0;
        for (int b = a; b < nk; ++b) {
            if (done[(size_t) b] || im.g.cls(layer, ids6[idx[b]]) != c) continue;
            done[(size_t) b] = 1;
            cpu::ExpertJobMulti& j = im.jobs[(size_t) nj++];
            j.blob = held[(size_t) b];
            j.fmt = nullptr;   // the single-format path this check is against
            j.nt = 1;
            for (int t = 0; t < cpu::MAXT; ++t) { j.nact[t] = nullptr; j.out[t] = nullptr; }
            j.nact[0] = nact_slot(im, fc.gu_act);
            j.act[0] = &im.actq;
            j.out[0] = im.parts.data() + (size_t) idx[b] * H;
        }
        im.pool->run_split_multi_native(fc, im.jobs.data(), nj);
    }
    for (int i = 0; i < nk; ++i) {
        const float* g = im.parts.data() + (size_t) idx[i] * H;
        const float* r = ref.data() + (size_t) i * H;
        for (int64_t h = 0; h < H; ++h)
            if (std::memcmp(&g[h], &r[h], sizeof(float)) != 0) {
                std::fprintf(stderr, "[pool-batch] L%lld e%d differs at row %lld: batched %.9g, per-class %.9g\n",
                             (long long) layer, ids6[idx[i]], (long long) h, (double) g[h], (double) r[h]);
                return false;
            }
    }
    return true;
}

#if defined(DS4_MOE_CUDA)
/// A host staging buffer that is pinned lazily, in the middle of a request (h_fstage on the first
/// file-tier miss, c_hparts when a prompt chunk is wider than any before), after the arena and the prompt read-ahead's
/// 2 x 768 MiB slabs may have taken the pinned budget.  A refused cudaMallocHost used to end the engine (ck = abort);
/// it now falls back to 4 KiB-aligned pageable memory, as run_chunk's bounce halves already do: the same bytes, a
/// driver-staged (slower) copy.  Counted (ds41_read_fallbacks().pinned_to_pageable) and said on stderr.
static uint8_t* host_stage_alloc(size_t bytes, const char* what, bool& pageable) {
    pageable = false;
    void* p = nullptr;
    if (cudaMallocHost(&p, bytes) == cudaSuccess) return (uint8_t*) p;
    (void) cudaGetLastError();   // (an allocation failure is not sticky; clear it so the next ck does not see it)
    uint8_t* q = bounce_alloc_pageable(bytes);
    if (!q) {
        std::fprintf(stderr, "ds4_moe: %s: no pinned or pageable memory for %.0f MiB\n", what, (double) bytes / 1048576.0);
        ds41_fatal_exit();
    }
    pageable = true;
    g_fb_pageable.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "ds4_moe: %s: pinned memory refused - %.0f MiB of pageable memory instead (slower copies, the same bytes)\n",
                 what, (double) bytes / 1048576.0);
    return q;
}

static void fstage_ensure(Gpu& gp, size_t bytes) {
    if (!gp.h_fstage) gp.h_fstage = host_stage_alloc(bytes, "h_fstage", gp.h_fstage_pg);
}
#endif

bool cpu_run(Ds41MoeImpl& im, int64_t layer, const int32_t* ids6, const float* w6, const float* x, float* out) {
    const int64_t H = im.g.n_embd;
    const int64_t K = im.g.top_k;
    const double t0 = now_ms();
    std::vector<const uint8_t*> held((size_t) K, nullptr);
    for (int64_t k = 0; k < K; ++k) {
        bool from_file = false;
        held[(size_t) k] = acquire(im, layer, ids6[k], (int) k, &from_file);
    }
    // ONE pool dispatch for the whole layer: every class present goes into the same batch (each job carries its
    // own format), and the activation is quantized once per DISTINCT format - the Q2_0-native classes share
    // `actq`, every native class quantizes into the buffer of its `gu_act`.  Was one dispatch per class.
    const double c0 = now_ms();
    bool q2_done = false;
    std::vector<char> act_done(im.nact_multi_act.size(), 0);
    int nj = 0;
    for (int64_t k = 0; k < K; ++k) {
        const int c = im.g.cls(layer, ids6[k]);
        const cpu::NativeFmt& f = im.fl[(size_t) c];
        if (cpu::q2_native_kernels(f.gu_type)) {
            if (!q2_done) { cpu::act_quant_any(x, (int) f.n_embd, im.actq); q2_done = true; }
        } else {
            for (size_t b = 0; b < im.nact_multi_act.size(); ++b)
                if (im.nact_multi_act[b] == f.gu_act && !act_done[b]) {
                    cpu::native_quant_act(f, x, im.nact_multi.data() + b * cpu::kNativeActBytes);
                    act_done[b] = 1;
                }
        }
        cpu::ExpertJobMulti& jb = im.jobs[(size_t) nj++];
        jb.blob = held[(size_t) k];
        jb.fmt = &f;
        jb.nt = 1;
        for (int t = 0; t < cpu::MAXT; ++t) {
            jb.nact[t] = nullptr;
            jb.out[t] = nullptr;
        }
        jb.nact[0] = nact_slot(im, f.gu_act);
        jb.act[0] = &im.actq;
        jb.out[0] = im.parts.data() + (size_t) k * H;
    }
    im.pool->run_split_multi_native(im.fl[(size_t) im.g.cls(layer, ids6[0])], im.jobs.data(), nj);
    static const bool check_pool_batch_on = std::getenv("DS41_CHECK_POOL_BATCH") != nullptr;   // read once (hot path)
    if (check_pool_batch_on) {   // the bitwise gate: the pool's per-class path must agree
        std::vector<int32_t> ident((size_t) K);
        for (int64_t k = 0; k < K; ++k) ident[(size_t) k] = (int32_t) k;
        if (!check_pool_batch(im, layer, ids6, ident.data(), (int) K, held, x)) return false;
    }
    im.st.cpu_ms += now_ms() - c0;
    for (int64_t i = 0; i < H; ++i) {
        double s = 0;
        for (int64_t k = 0; k < K; ++k) s += (double) w6[k] * (double) im.parts[(size_t) (k * H + i)];
        out[i] = (float) s;
    }
    im.st.cpu += K;
    im.st.wall_ms += now_ms() - t0;
    return true;
}

#if defined(DS4_MOE_CUDA)

/// STRATA_TIER_GRAPH (slice B, docs/ds4/V41_DECODE_OVERLAP_PLAN.md §3): capture each (site, class) grouped launch
/// ONCE, over a fixed per-class metadata layout.  native_expert_grouped takes ptr/st/ng/dst/tok as device pointers,
/// reads the group/entry counts from device memory and launches a grid pinned by its host args, so captured nodes'
/// parameters never change - only the CONTENTS of the metadata block do, once a token.  The launcher gives every
/// ENTRY its own group (grp_start = 0..n), so ng = the class's entry count and the group loop strides by gridDim.y:
/// one group row still covers all of them and grid.x spreads the rows over the card, while the direct path's `n`
/// rows dispatched n-1 that iterated zero times.  Measured, that fixed one-row grid is within 0.6 ms/token of the
/// direct launches, against 3-4 ms/token for the single 9-class graph this first tried (see the report): a graph is
/// a FIXED kernel set, so "cheap when absent" cannot be a property of a node - only a per-class graph may be
/// skipped.  A class launch is three kernels (gate/up, SwiGLU+quantize, down) plus `ck`'s cudaGetLastError, so a
/// replay replaces six host calls with one.  Returns false, leaving the direct per-class path in place, when the
/// geometry has no fixed class set or CUDA refuses any part of the capture.
constexpr int kTierGraphGroups = 1;   ///< the fixed group rows per class (the kernels stride the real ng themselves)
static bool tier_graph_capture(Gpu& gp) {
    const int ncls = (int) gp.gll.size();
    const size_t slot = meta_off(0, kMaxParts).end;
    const size_t span = (size_t) ncls * slot;
    if (ncls <= 0 || ncls > kMetaClsMax || (size_t) kMetaSites * span + sizeof(float) * 64 > kMetaBytes) return false;
    cudaStream_t cs = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = true;
    for (int st = 0; st < kMetaSites && ok; ++st) {
        for (int c = 0; c < ncls && ok; ++c) {
            const uint8_t* dm = (const uint8_t*) gp.d_meta + (size_t) st * span + (size_t) c * slot;
            const MetaOff o = meta_off(0, kMaxParts);
            if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { ok = false; break; }
            strata::kernels::native_expert_grouped(
                gp.gll[(size_t) c], (const unsigned long long*) (dm + o.ptr), (const int32_t*) (dm + o.st),
                (const int32_t*) (dm + o.ng), (const int32_t*) (dm + o.dst), (const int32_t*) (dm + o.tok),
                kTierGraphGroups, kMaxParts, gp.d_xq, gp.d_scratch, (float*) gp.d_parts, cs, 0);
            cudaGraph_t g = nullptr;
            if (cudaStreamEndCapture(cs, &g) != cudaSuccess) { ok = false; break; }
            ok = cudaGraphInstantiate(&gp.tier_g[(size_t) st * ncls + (size_t) c], g, nullptr, nullptr, 0) == cudaSuccess;
            cudaGraphDestroy(g);
        }
    }
    cudaStreamDestroy(cs);
    if (!ok) {
        for (cudaGraphExec_t g : gp.tier_g)
            if (g) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t& g : gp.tier_g) g = nullptr;
        return false;
    }
    gp.tier_graph_cls = ncls;
    gp.tier_site_span = span;
    gp.tier_w_off = (size_t) kMetaSites * span;
    return true;
}

/// One layer of the three-tier path.  The shape is `moe_replay.cpp`'s `Engine::layer`, with the replay's
/// synthetic dense gap and `--serial` wait removed: `run` is called AFTER the layer's dense work by contract, so
/// there is nothing to overlap the CPU tier against except the GPU tier, which is what runs beside it.
// DS4_TIER_PROF=1: where a layer's wall time goes inside gpu_run (summed, printed by close())
double g_prof[9] = {};
int64_t g_prof_n = 0;
const char* const g_prof_name[9] = {"split", "activation", "gpu launch", "cpu pool", "layer sync", "d2h parts",
                                    "sum", "admission", "pcie budget"};
/// arena_adapt: expert `e`'s bytes now sit in `victim`'s arena slot - hand the slot over (returns the slot).
/// arena_check_swap, DS41_CHECK_ARENA=1: the swapped-in expert's arena bytes AND the next slot's owner (what an overrun
/// would corrupt) against the file, byte for byte.  Shared by gpu_run (pool path) and gpu_run_n_ex (D3 FILEG path).
/// Publish ALL of a call's swaps before checking any (arena_check_swap): two victims in adjacent slots would otherwise
/// make the neighbour check read the second one's NEW bytes against its old owner - a false BAD.
int32_t arena_publish_swap(Ds41MoeImpl& im, int64_t layer, int32_t e, int32_t victim) {
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    const int32_t slot = gp.arena.slot_of[(size_t) (layer * NX + victim)];
    gp.arena.slot_of[(size_t) (layer * NX + victim)] = -1;
    gp.arena.slot_of[(size_t) (layer * NX + e)] = slot;
    ++im.st.arena_swaps;
    return slot;
}

void arena_check_swap(Ds41MoeImpl& im, int64_t layer, int32_t e, int32_t slot) {
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    static const bool check_arena = std::getenv("DS41_CHECK_ARENA") != nullptr;
    if (!check_arena) return;
    static int64_t n_chk = 0, n_bad = 0;
    std::vector<uint8_t> ref((size_t) im.blob);
    im.blobs->read(layer, e, ref.data());
    bool ok = std::memcmp((const uint8_t*) gp.arena.base + gp.arena.off[(size_t) slot], ref.data(),
                          (size_t) im.bl[(size_t) im.g.cls(layer, e)]) == 0;
    const int64_t total = (int64_t) gp.arena.slot_of.size();
    for (int64_t k = 0; k < total; ++k) {
        if (gp.arena.slot_of[(size_t) k] != slot + 1) continue;
        const int64_t nl = k / NX, ne = k % NX;
        im.blobs->read(nl, ne, ref.data());
        const bool okn = std::memcmp((const uint8_t*) gp.arena.base + gp.arena.off[(size_t) slot + 1], ref.data(),
                                     (size_t) im.bl[(size_t) im.g.cls(nl, ne)]) == 0;
        if (!okn) std::fprintf(stderr, "[arena-chk] L%lld e%d -> slot %d: NEIGHBOUR L%lld e%lld CORRUPT\n", (long long) layer, e, slot,
                               (long long) nl, (long long) ne);
        ok = ok && okn;
        break;
    }
    ++n_chk; n_bad += !ok;
    if (!ok) std::fprintf(stderr, "[arena-chk] L%lld e%d slot %d BAD\n", (long long) layer, e, slot);
    if (n_chk % 200 == 0) std::fprintf(stderr, "[arena-chk] %lld swaps checked, %lld bad\n", (long long) n_chk, (long long) n_bad);
}

/// arena_adapt: the layer's least-recently-used arena expert whose slot holds `need` bytes, not routed by this call
/// (last_use < tick) and not in `taken` - or -1.
int32_t arena_victim(Ds41MoeImpl& im, int64_t layer, uint64_t need, const int32_t* taken, int ntaken) {
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    int32_t victim = -1;
    int64_t best = INT64_MAX;
    for (int64_t v = 0; v < NX; ++v) {
        const int32_t vs = gp.arena.slot_of[(size_t) (layer * NX + v)];
        if (vs < 0) continue;
        if (gp.arena.off[(size_t) vs + 1] - gp.arena.off[(size_t) vs] < need) continue;
        const int64_t u = im.last_use[(size_t) (layer * NX + v)];
        if (u >= im.tick) continue;   // routed now
        bool t = false;
        for (int r = 0; r < ntaken && !t; ++r) t = taken[r] == (int32_t) v;
        if (t) continue;
        if (u < best) { best = u; victim = (int32_t) v; }
    }
    return victim;
}

static bool sum_nosync() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SUM_NOSYNC"); return v && v[0] == '1'; }();
    return on;
}

bool gpu_run(Ds41MoeImpl& im, int64_t layer, const int32_t* ids6, const float* w6, const float* x_host,
             const void* x_dev, float* out, void* out_dev = nullptr) {
    static const bool prof = std::getenv("DS4_TIER_PROF") != nullptr;
    double tp = prof ? now_ms() : 0;
    auto mark = [&](int i) { if (prof) { const double t = now_ms(); g_prof[i] += t - tp; tp = t; } };
    Gpu& gp = *im.gpu;
    const int64_t H = im.g.n_embd;
    const int64_t K = im.g.top_k;
    const int64_t B = im.blob;                        // staging STRIDE (the largest blob)
    if (im.sum_rec) {   // STRATA_SUM_NOSYNC: the last call's copies out of h_x / h_parts / h_meta must be done before
        // this one rewrites them - normally long done (the dense stream was synchronized in between), so ~free
        ck(cudaEventSynchronize(gp.ev_sum), "sum event");
        im.sum_rec = false;
    }
    auto BLX = [&](int32_t e) { return im.bl[(size_t) im.g.cls(layer, e)]; };   // an expert's blob (the bytes a DMA moves)
    const bool lru = im.cfg.vram_lru && gp.cache && !im.cfg.no_cache;   // uniform (DS4) too: every slot fits any blob
    if (im.defer && im.defer->pending && (!out_dev || im.defer->multi || im.defer->layer + 1 != layer)) {   // STRATA_DEFER: nobody adds it
        im.defer->wait_ready();
        im.defer->pending = false;
        ++im.defer->n_stale;
    }
    ++im.run_seq;
    im.run_layer = layer;
    if (lru && !im.cfg.arena_adapt) ++im.tick;   // (arena_adapt bumps it below)
    if (im.cfg.arena_adapt) {   // every lookup of this layer is a use (the LRU the arena swaps below evict by)
        const int64_t NX = im.g.n_experts;
        if (im.last_use.empty()) im.last_use.assign((size_t) (im.g.n_layers * NX), -1);
        ++im.tick;
        for (int64_t k = 0; k < K; ++k) im.last_use[(size_t) (layer * NX + ids6[k])] = im.tick;
    }
    const double t0 = now_ms();
    Ds41MoeStats st;

    // ---- split the routed experts: resident, prefetched (also computed on the GPU), CPU, PCIe ----
    int32_t hit_i[kMaxParts], cpu_i[kMaxParts], pcie_i[kMaxParts], slot_i[kMaxParts] = {};
    unsigned long long pf_ptr[kMaxParts] = {};
    int nh = 0, nc = 0, np = 0, npf_hit = 0;
    for (int64_t k = 0; k < K; ++k) {
        const int32_t e = ids6[k];
        const int32_t s = (gp.cache && !im.cfg.no_cache) ? gp.cache->slot_of(layer, e) : -1;
        slot_i[k] = s;
        int pf_at = -1;
        for (int j = 0; j < im.pf_n && s < 0; ++j)
            if (im.pf_e[j] == e) pf_at = j;
        if (s >= 0) {
            hit_i[nh++] = (int32_t) k;
        } else if (pf_at >= 0) {
            pf_ptr[k] = (unsigned long long) gp.d_pf + (size_t) pf_at * (size_t) B;
            hit_i[nh++] = (int32_t) k;
            ++npf_hit;
        } else {
            cpu_i[nc++] = (int32_t) k;
        }
    }
    st.prefetched_useful = npf_hit;
    // skip_miss: a miss with a small gate weight is dropped - its 6.75 MB never moves (wloc = the weights the sum uses)
    float wloc[kMaxParts];
    for (int64_t k = 0; k < K; ++k) wloc[k] = w6[k];
    if (im.cfg.skip_file > 0.0f && nc > 0) {   // file-tier misses only (not in the arena)
        double ws = 0;
        for (int64_t k = 0; k < K; ++k) ws += (double) w6[k];
        int keep = 0;
        for (int i = 0; i < nc; ++i) {
            const int32_t k = cpu_i[i];
            if (!gp.arena.ptr(layer, ids6[k]) && (double) w6[k] < (double) im.cfg.skip_file * ws) { wloc[k] = 0.0f; ++st.skipped; }
            else cpu_i[keep++] = k;
        }
        nc = keep;
    }
    if (im.cfg.skip_miss > 0.0f && nc > 0) {
        double ws = 0;
        for (int64_t k = 0; k < K; ++k) ws += (double) w6[k];
        int keep = 0;
        for (int i = 0; i < nc; ++i) {
            const int32_t k = cpu_i[i];
            if ((double) w6[k] < (double) im.cfg.skip_miss * ws) { wloc[k] = 0.0f; ++st.skipped; }
            else cpu_i[keep++] = k;
        }
        nc = keep;
    }
    mark(0);

    // The PCIe share of the misses, with the replay's error-diffused budget AND its eligibility rule: the DMA
    // reads straight out of the pinned host arena, so a blob the arena does not hold (the file tier) stays on the
    // CPU rather than being staged through the driver - which is what the replay measured, and the reason its
    // PCIe percentage is a percentage of what the arena held.
    {
        int eligible = 0;
        for (int i = 0; i < nc; ++i)
            if (gp.arena.dma_ok(layer, ids6[cpu_i[i]])) ++eligible;
        // STRATA_BALANCE=1: instead of a fixed share, each miss goes to whichever side finishes this layer sooner -
        // the card (its hits plus the DMAs so far) or the pool (its experts so far) - largest blob first.  The pool's
        // rate is learned from its measured wall time (below); a layer with three misses no longer stalls the card
        // on one side while the other idles.  Which side computes an expert changes its rounding (pool Q8_K, card
        // q8_1) and whether it is admitted to the VRAM cache, so this is measured for quality like any split.
        static const bool balance = std::getenv("STRATA_BALANCE") && std::getenv("STRATA_BALANCE")[0] == '1';
        if (balance) {
            const double MB = 1.0 / 1048576.0;
            double cpu_t = 0.0, gpu_t = (double) nh * im.bal_hit_us;
            int ncpu = 0;
            int32_t el[kMaxParts];
            int nel = 0;
            for (int i = 0; i < nc; ++i) {
                const int k = cpu_i[i];
                if (gp.arena.dma_ok(layer, ids6[k])) el[nel++] = (int32_t) k;
                else { cpu_t += (ncpu++ ? 0.0 : im.bal_cpu_fix_us) + (double) BLX(ids6[k]) * MB * im.bal_cpu_us_mb; }
            }
            std::sort(el, el + nel, [&](int32_t x, int32_t y) { return BLX(ids6[x]) > BLX(ids6[y]); });
            for (int i = 0; i < nel; ++i) {
                const double mb = (double) BLX(ids6[el[i]]) * MB;
                const double c = (ncpu ? 0.0 : im.bal_cpu_fix_us) + mb * im.bal_cpu_us_mb;
                const double g = im.bal_gpu_fix_us + mb * im.bal_gpu_us_mb;
                if (gpu_t + g <= cpu_t + c) { pcie_i[np++] = el[i]; gpu_t += g; }
                else { cpu_t += c; ++ncpu; }
            }
        } else {
        int budget;
        if (im.cfg.dither) {
            const double want = (double) eligible * im.cfg.pcie_frac + im.pcie_carry;
            budget = (int) std::floor(want);
            im.pcie_carry = want - budget;
        } else {
            budget = (int) std::lround((double) eligible * im.cfg.pcie_frac);
        }
        for (int i = 0; i < nc && np < budget; ++i) {
            const int k = cpu_i[nc - 1 - i];
            if (gp.arena.dma_ok(layer, ids6[k])) pcie_i[np++] = (int32_t) k;
        }
        }
    }
    mark(8);
    int32_t cpu_keep[kMaxParts], nk = 0;
    bool cpu_k[kMaxParts] = {};   ///< routing index -> the pool computed it (the sum's source selector)
    for (int i = 0; i < nc; ++i) {
        bool in_pcie = false;
        for (int j = 0; j < np; ++j) in_pcie = in_pcie || pcie_i[j] == cpu_i[i];
        if (!in_pcie) {
            cpu_keep[nk++] = cpu_i[i];
            cpu_k[cpu_i[i]] = true;
        }
    }
    // STRATA_DEFER (DeferWork): this layer's deferred CPU misses - out of the pool batch and of this layer's sum
    // (weight 0 here: decode_rows_sum skips the row), dispatched after the sum, added by the next layer's call
    static const int defer_n = [] { const char* v = std::getenv("STRATA_DEFER"); return v ? std::max(0, std::min(2, std::atoi(v))) : 0; }();
    int32_t dfk[kMaxParts];
    float dfw[kMaxParts];
    int ndf = 0;
    if (defer_n > 0) {   // why a call defers nothing, every 4096 calls (measured: it never fired, cause unknown)
        static int64_t dc[6] = {};
        ++dc[0];
        if (!out_dev) ++dc[1];
        else if (!x_host) ++dc[2];
        else if (layer + 1 >= im.g.n_layers) ++dc[3];
        else if (nk == 0) ++dc[4];
        if (dc[0] % 4096 == 0)
            std::fprintf(stderr, "defer: %lld calls: no out_dev %lld, no x_host %lld, last layer %lld, no CPU miss %lld; deferred %lld\n",
                         (long long) dc[0], (long long) dc[1], (long long) dc[2], (long long) dc[3], (long long) dc[4],
                         (long long) (im.defer ? im.defer->n_def : 0));
    }
    if (defer_n > 0 && out_dev && x_host && layer + 1 < im.g.n_layers && nk > 0 && K + defer_n <= kMaxParts) {
        int32_t cand[kMaxParts];
        int nca = 0;
        for (int i = 0; i < nk; ++i) {
            const int32_t k = cpu_keep[i];
            if (wloc[k] == 0.0f) continue;
            if (!gp.arena.ptr(layer, ids6[k])) {   // not in the RAM arena (file tier): its bytes are not stable
                static int64_t no_arena = 0;
                if (++no_arena % 1024 == 1) std::fprintf(stderr, "defer: %lld CPU misses skipped (not arena-held)\n", (long long) no_arena);
                continue;
            }
            cand[nca++] = k;   // any format: the deferred pool quantizes the activation per job (DeferWork::loop)
        }
        std::sort(cand, cand + nca, [&](int32_t a, int32_t b) { return wloc[a] < wloc[b]; });
        for (int i = 0; i < nca && ndf < defer_n; ++i) {
            dfk[ndf] = cand[i];
            dfw[ndf++] = wloc[cand[i]];
        }
        if (ndf > 0) {
            int keep = 0;
            for (int i = 0; i < nk; ++i) {
                bool d = false;
                for (int j = 0; j < ndf; ++j) d = d || cpu_keep[i] == dfk[j];
                if (d) { cpu_k[cpu_keep[i]] = false; wloc[cpu_keep[i]] = 0.0f; }
                else cpu_keep[keep++] = cpu_keep[i];
            }
            nk = keep;
            if (!im.defer) {
                const char* dt = std::getenv("STRATA_DEFER_THREADS");
                im.defer.reset(new DeferWork(H, dt ? std::max(1, std::atoi(dt)) : 4));
            }
        }
    }

    // ---- the activation, on both sides: Q8_K for the pool, q8_1 for the card ----
    // The host copy feeds only the CPU pool (nk > 0) and the two diagnostics.  Without them the card quantizes x_dev
    // where it lies (attn_router's output, already synchronized; this call's layer sync ends before the next graph can
    // rewrite it): no D2H, stream sync and H2D on ~39 of 40 layers a token.  The same bytes -> the same q8_1, bit for
    // bit.  STRATA_X_HOST=1 = always through the host (the old path).
    static const bool x_host_always = std::getenv("STRATA_X_HOST") || std::getenv("DS41_CHECK_POOL_BATCH") ||
                                      std::getenv("DS4_CHECK_GPU");
    if (x_dev && nk == 0 && !x_host_always) {
        strata::kernels::native_quantize_q8_1((const float*) x_dev, gp.d_xq, (int) H, 1, gp.s);
    } else if (x_dev && x_host && !x_host_always) {
        // both copies given (run_to_dev with the dense half's device tensor): the card quantizes where the activation
        // already lies and the pool reads the host copy attn_router read back - the same bytes, so the same q8_1 and
        // the same Q8_K as the H2D path, without its upload, its WDDM submission and the gap before the quantize
        strata::kernels::native_quantize_q8_1((const float*) x_dev, gp.d_xq, (int) H, 1, gp.s);
        std::memcpy(gp.h_x, x_host, (size_t) H * 4);
    } else {
        if (x_dev) {
            ck(cudaMemcpyAsync(gp.h_x, x_dev, (size_t) H * 4, cudaMemcpyDeviceToHost, gp.s), "x d2h");
            ck(cudaStreamSynchronize(gp.s), "x sync");   // the pool needs it on the host, now
        } else {
            std::memcpy(gp.h_x, x_host, (size_t) H * 4);
        }
        ck(cudaMemcpyAsync(gp.d_x, gp.h_x, (size_t) H * 4, cudaMemcpyHostToDevice, gp.s), "x h2d");
        strata::kernels::native_quantize_q8_1((const float*) gp.d_x, gp.d_xq, (int) H, 1, gp.s);
    }
    ck(cudaEventRecord(gp.ev[0], gp.s), "record activation");
    mark(1);

    // STRATA_TIER_GRAPH: capture the three sites' class launches once, on the first layer that gets here - gp.gll
    // and the env-selected kernels are final by now.  Declared before the launch lambdas because they capture it by
    // reference.  Default OFF (nothing set), like STRATA_DMA_OVERLAP; the direct per-class path stays when CUDA
    // refuses the capture (a geometry without a fixed class set, or a non-capturable call under it).
    static const bool tier_graph_on = [] {
        const char* v = std::getenv("STRATA_TIER_GRAPH");
        return v != nullptr && v[0] != '0';
    }();
    if (tier_graph_on && !gp.tier_graph_ready && !gp.tier_graph_off) {
        if (tier_graph_capture(gp)) gp.tier_graph_ready = true;
        else {
            gp.tier_graph_off = true;
            std::fprintf(stderr, "ds4_moe: STRATA_TIER_GRAPH: CUDA refused the capture; keeping the per-class launches\n");
        }
    }
    const bool grp_graph = gp.tier_graph_ready;

    // ---- one group's metadata, then the grouped kernel: site 0 = the GPU's hits, 1 = the PCIe share, 2 = the file
    // misses.  One launch per format class among the entries (dst = routing index -> the expert's class); the metadata
    // buffers are reused between launches on the same stream, so they are uploaded per launch, in order
    // the five metadata arrays of a launch go into one region of the pinned h_meta block and up in ONE async copy
    // (they were five pageable copies per launch, ~20 per layer); regions are never reused within this call, and the
    // next call starts after this one's layer sync, so no copy can read a region that is being rewritten
    size_t meta_at = 0;
    // The five metadata arrays of ONE class sit in a region of the pinned h_meta block, laid out at `b` (meta_off) -
    // and under STRATA_TIER_GRAPH every class has its own FIXED region at that same layout, capacity kMaxParts.
    auto moff = [](size_t b, int n) { return meta_off(b, n); };
    auto pack_group1 = [&](int n, const std::vector<unsigned long long>& ptr, const std::vector<int32_t>& start,
                           const std::vector<int32_t>& dst, const std::vector<int32_t>& tok) -> size_t {
        const MetaOff o = moff(meta_at, n);
        const int32_t one = n;
        std::memcpy(gp.h_meta + o.ptr, ptr.data(), sizeof(unsigned long long) * (size_t) n);
        std::memcpy(gp.h_meta + o.st, start.data(), sizeof(int32_t) * (size_t) (n + 1));
        std::memcpy(gp.h_meta + o.ng, &one, sizeof(int32_t));
        std::memcpy(gp.h_meta + o.dst, dst.data(), sizeof(int32_t) * (size_t) n);
        std::memcpy(gp.h_meta + o.tok, tok.data(), sizeof(int32_t) * (size_t) n);
        meta_at = o.end;
        return o.ptr;
    };
    auto launch_group1 = [&](const strata::kernels::NativeExpertLayout& GL, int n, size_t off) {
        const MetaOff o = moff(off, n);
        uint8_t* dm = (uint8_t*) gp.d_meta;
        strata::kernels::native_expert_grouped(GL, (const unsigned long long*) (dm + o.ptr),
                                              (const int32_t*) (dm + o.st), (const int32_t*) (dm + o.ng),
                                              (const int32_t*) (dm + o.dst), (const int32_t*) (dm + o.tok),
                                              kMaxParts, n, gp.d_xq, gp.d_scratch, (float*) gp.d_parts, gp.s, n);
    };
    // Group the entries by format class (one kernel launch per class), but pack EVERY class's metadata into the
    // block first and copy the whole span up in ONE cudaMemcpyAsync - the old shape copied per class, ~7 extra
    // host calls a layer.  The classes read disjoint regions and gp.s orders them after the copy, so this is
    // bit-identical: same kernels, same bytes, same order.  STRATA_GRP_ONE_COPY=0 = the per-class copy.
    static const bool grp_one_copy = !std::getenv("STRATA_GRP_ONE_COPY") || std::atoi(std::getenv("STRATA_GRP_ONE_COPY")) != 0;
    auto launch_group = [&](int site, int n, const std::vector<unsigned long long>& ptr,
                            const std::vector<int32_t>& start, const std::vector<int32_t>& dst,
                            const std::vector<int32_t>& tok) {
        (void) start;
        if (n <= 0) return;   // a site with nothing to run is skipped: all nine of its classes are idle anyway
        struct Cls { int c = -1; int n = 0; size_t off = 0; std::vector<unsigned long long> p2;
                     std::vector<int32_t> d2, t2, s2; };
        std::vector<Cls> gs;
        int done = 0;
        bool used[kMaxParts] = {};
        while (done < n) {
            Cls g;
            for (int i = 0; i < n; ++i) {
                if (used[i]) continue;
                const int ci = im.g.cls(layer, ids6[dst[(size_t) i]]);
                if (g.c < 0) g.c = ci;
                if (ci != g.c) continue;
                used[i] = true;
                g.s2.push_back((int32_t) g.p2.size());
                g.p2.push_back(ptr[(size_t) i]);
                g.d2.push_back(dst[(size_t) i]);
                g.t2.push_back(tok[(size_t) i]);
            }
            g.s2.push_back((int32_t) g.p2.size());
            g.n = (int) g.p2.size();
            done += g.n;
            gs.push_back(std::move(g));
        }
        if (grp_graph) {
            // Slice B: this site's block is FIXED - one slot per class (kMetaClsMax), each laid out for kMaxParts
            // entries, which is exactly what the capture used, so a class's slot is a stable address for the graph.
            // Only the classes the routing produced are written AND launched: an unrouted class costs nothing here
            // (a graph is a fixed kernel set, so cheap-or-absent cannot be a property of a node - see the note on
            // tier_g).  One cudaMemcpyAsync of the site's whole block, then one cudaGraphLaunch per class.
            const size_t span = gp.tier_site_span;
            const size_t base = (size_t) site * span;
            const size_t slot = moff(0, kMaxParts).end;
            for (const Cls& g : gs) {
                const MetaOff o = moff(base + (size_t) g.c * slot, kMaxParts);
                std::memcpy(gp.h_meta + o.ptr, g.p2.data(), sizeof(unsigned long long) * (size_t) g.n);
                std::memcpy(gp.h_meta + o.st, g.s2.data(), sizeof(int32_t) * (size_t) (g.n + 1));
                std::memcpy(gp.h_meta + o.ng, &g.n, sizeof(g.n));
                std::memcpy(gp.h_meta + o.dst, g.d2.data(), sizeof(int32_t) * (size_t) g.n);
                std::memcpy(gp.h_meta + o.tok, g.t2.data(), sizeof(int32_t) * (size_t) g.n);
            }
            ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + base, gp.h_meta + base, span, cudaMemcpyHostToDevice, gp.s),
               "tier graph meta");
            for (const Cls& g : gs)
                ck(cudaGraphLaunch(gp.tier_g[(size_t) site * (size_t) gp.tier_graph_cls + (size_t) g.c], gp.s),
                   "tier graph launch");
            return;
        }
        bool one_copy = grp_one_copy;
        if (one_copy) {
            size_t end = meta_at;   // top-k 6 -> <= 12 launches: the block always fits
            for (const Cls& g : gs) end = moff(end, g.n).end;
            if (end > kMetaBytes) {   // cannot happen with top-k 6; wrap once, and if it STILL does not fit
                ck(cudaStreamSynchronize(gp.s), "meta wrap");   // fall back to the per-class path below -
                meta_at = 0;                                    // never drop a group
                end = 0;
                for (const Cls& g : gs) end = moff(end, g.n).end;
                one_copy = end <= kMetaBytes;
            }
        }
        if (one_copy) {
            const size_t lo = meta_at;
            for (Cls& g : gs) g.off = pack_group1(g.n, g.p2, g.s2, g.d2, g.t2);
            const size_t hi = meta_at;
            ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + lo, gp.h_meta + lo, hi - lo, cudaMemcpyHostToDevice, gp.s),
               "grp meta");
            for (const Cls& g : gs) launch_group1(gp.gll[(size_t) g.c], g.n, g.off);
        } else {
            for (Cls& g : gs) {
                if (moff(meta_at, g.n).end > kMetaBytes) {   // one class at a time: wrap like the old code did
                    ck(cudaStreamSynchronize(gp.s), "meta wrap");
                    meta_at = 0;
                }
                g.off = pack_group1(g.n, g.p2, g.s2, g.d2, g.t2);
                ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + g.off, gp.h_meta + g.off, moff(g.off, g.n).end - g.off,
                                   cudaMemcpyHostToDevice, gp.s), "grp meta");
                launch_group1(gp.gll[(size_t) g.c], g.n, g.off);
            }
        }
    };

    int ev_hit = -1, ev_pcie = -1;
    if (nh > 0) {
        std::vector<unsigned long long> ptr((size_t) nh);
        std::vector<int32_t> start((size_t) nh + 1), dst((size_t) nh, 0), tok((size_t) nh, 0);
        for (int i = 0; i < nh; ++i) {
            ptr[(size_t) i] = pf_ptr[hit_i[i]] ? pf_ptr[hit_i[i]]
                                               : (unsigned long long) gp.cache->device_slot(slot_i[hit_i[i]]);
            start[(size_t) i] = i;
            dst[(size_t) i] = hit_i[i];
        }
        start[(size_t) nh] = nh;
        if (npf_hit > 0) ck(cudaStreamWaitEvent(gp.s, gp.ev_pf, 0), "wait prefetch");
        launch_group(0, nh, ptr, start, dst, tok);
        ck(cudaEventRecord(gp.ev[2], gp.s), "record hits");
        ev_hit = 2;
    }
    // ---- vram_lru: the layer's least-recently-used resident expert not routed to now gives up its slot ----
    const int64_t NXL = im.g.n_experts;
    int32_t lru_new[2 * kMaxParts], lru_old[2 * kMaxParts], lru_dem[2 * kMaxParts];   // dem: arena slot or -1
    int n_lru = 0;
    // Exclusive tiers: a victim with no arena copy (the seed leaves VRAM experts out of the arena) is DEMOTED into the
    // arena slot the incoming expert vacates - else its next use would be a file read (FINDINGS s16: 5.9 -> 16.6
    // file reads/token without this).  Both copies run on gp.s: the D2H after the incoming blob left the arena slot,
    // the slot write after the D2H.
    auto arena_slot = [&](int32_t e) { return gp.arena.base ? gp.arena.slot_of[(size_t) (layer * NXL + e)] : -1; };
    auto demote = [&](int32_t victim_slot, int32_t into_arena, int64_t bytes, cudaStream_t st) {
        // reads the victim cache slot: it MUST be on the same stream as whoever overwrites that slot afterwards (the
        // lru pf copy, or the pcie group's stage copy under STRATA_DMA_OVERLAP), or the demoted blob is corrupted.
        ck(cudaMemcpyAsync((uint8_t*) gp.arena.base + (size_t) gp.arena.off[(size_t) into_arena],
                           gp.cache->device_slot(victim_slot), (size_t) bytes, cudaMemcpyDeviceToHost, st), "lru demote");
    };
    auto lru_victim = [&](int32_t incoming) -> int32_t {
        int32_t v = -1;
        int64_t best = INT64_MAX;
        const int ci = im.g.cls(layer, incoming);
        for (int64_t e = 0; e < NXL; ++e) {
            if (gp.cache->slot_of(layer, e) < 0) continue;
            if (im.g.cls(layer, e) != ci) continue;   // same class = same slot size
            const int64_t u = im.vlast[(size_t) (layer * NXL + e)];
            if (u >= im.tick) continue;   // used by this call (a hit) or already taken by it
            if (u < best) { best = u; v = (int32_t) e; }
        }
        return v;
    };
    // admission filter (cache_sim: admit-all 61.6% hit at 144 swaps/token; "second miss within 4 tokens" 63.0% at
    // 24.6): an expert takes a slot only if it also missed in one of the layer's previous kLruWin calls
    static const int64_t kLruWin = std::getenv("STRATA_LRU_WIN") ? std::atoll(std::getenv("STRATA_LRU_WIN")) : 4;   // admission window (calls)
    int64_t lc = 0;
    auto admit_ok = [&](int32_t e) {
        const int64_t m = im.vmiss[(size_t) (layer * NXL + e)];
        return m >= 0 && lc - m <= kLruWin;
    };
    if (lru) {
        if (im.vlast.empty()) im.vlast.assign((size_t) (im.g.n_layers * NXL), -1);
        if (im.vmiss.empty()) im.vmiss.assign((size_t) (im.g.n_layers * NXL), -1);
        if (im.lcalls.empty()) im.lcalls.assign((size_t) im.g.n_layers, 0);
        lc = ++im.lcalls[(size_t) layer];
        for (int64_t k = 0; k < K; ++k) im.vlast[(size_t) (layer * NXL + ids6[k])] = im.tick;
        // prefetched experts the routing used: device-to-device into a victim slot (the hits kernel above read the
        // staging copy; this copy only reads it too, and the next prefetch waits for the layer sync)
        for (int i = 0; i < nh; ++i) {
            const int k = hit_i[i];
            if (!pf_ptr[k] || !admit_ok(ids6[k])) continue;
            const int32_t v = lru_victim(ids6[k]);
            if (v < 0) continue;
            const int32_t sl = gp.cache->slot_of(layer, v);
            int32_t dem = -1;
            if (arena_slot(v) < 0) {
                dem = arena_slot(ids6[k]);   // prefetches come from the arena (never the dummy: pf_e = -1 then)
                if (dem < 0) continue;
                demote(sl, dem, BLX(v), gp.s);
            }
            ck(cudaMemcpyAsync(gp.cache->device_slot(sl), (const void*) pf_ptr[k], (size_t) BLX(ids6[k]), cudaMemcpyDeviceToDevice,
                               gp.s), "lru pf copy");
            im.vlast[(size_t) (layer * NXL + v)] = im.tick;   // not again in this call
            lru_old[n_lru] = v;
            lru_dem[n_lru] = dem;
            lru_new[n_lru++] = ids6[k];
        }
    }
    if (np > 0) {
        // STRATA_DMA_OVERLAP (see the Gpu::s_dc comment): the copies go on the demand-copy stream so they overlap the
        // resident-expert kernels already launched on gp.s, then ONE event orders gp.s before this group's kernels.
        // Sources are this call's arena experts and destinations are d_stage (or their own victim slot); the pool's
        // readers only write victims, and a victim is never routed this call, so the two sets are disjoint.
        const cudaStream_t cs = gp.s_dc ? gp.s_dc : gp.s;
        std::vector<unsigned long long> ptr((size_t) np);
        std::vector<int32_t> start((size_t) np + 1), dst((size_t) np, 0), tok((size_t) np, 0);
        for (int i = 0; i < np; ++i) {
            const uint8_t* p = gp.arena.ptr(layer, ids6[pcie_i[i]]);
            uint8_t* to = (uint8_t*) gp.d_stage + (size_t) i * (size_t) B;
            int32_t v = lru && admit_ok(ids6[pcie_i[i]]) ? lru_victim(ids6[pcie_i[i]]) : -1;
            const int64_t BL = BLX(ids6[pcie_i[i]]);
            if (v >= 0 && arena_slot(v) < 0 && arena_slot(ids6[pcie_i[i]]) < 0) v = -1;   // nowhere to demote to
            if (v >= 0) {
                uint8_t* vs = gp.cache->device_slot(gp.cache->slot_of(layer, v));
                im.vlast[(size_t) (layer * NXL + v)] = im.tick;
                int32_t dem = -1;
                if (arena_slot(v) < 0) {   // demote: arena -> stage, victim -> arena slot, stage -> victim slot
                    dem = arena_slot(ids6[pcie_i[i]]);
                    ck(cudaMemcpyAsync(to, p, (size_t) BL, cudaMemcpyHostToDevice, cs), "pcie dma");
                    demote(gp.cache->slot_of(layer, v), dem, BL, cs);
                    ck(cudaMemcpyAsync(vs, to, (size_t) BL, cudaMemcpyDeviceToDevice, cs), "lru stage copy");
                } else {   // the DMA lands in the victim slot: the kernel below reads it there, and it stays
                    to = vs;
                    ck(cudaMemcpyAsync(to, p, (size_t) BL, cudaMemcpyHostToDevice, cs), "pcie dma");
                }
                lru_old[n_lru] = v;
                lru_dem[n_lru] = dem;
                lru_new[n_lru++] = ids6[pcie_i[i]];
            } else {
                ck(cudaMemcpyAsync(to, p, (size_t) BL, cudaMemcpyHostToDevice, cs), "pcie dma");
            }
            ptr[(size_t) i] = (unsigned long long) to;
            start[(size_t) i] = i;
            dst[(size_t) i] = pcie_i[i];
        }
        start[(size_t) np] = np;
        if (gp.s_dc) {   // this group's bytes must be home before its kernels run - one wait covers the whole group
            ck(cudaEventRecord(gp.ev_dc, cs), "record demand copies");
            ck(cudaStreamWaitEvent(gp.s, gp.ev_dc, 0), "wait demand copies");
        }
        launch_group(1, np, ptr, start, dst, tok);
        ck(cudaEventRecord(gp.ev[3], gp.s), "record pcie");
        ev_pcie = 3;
    }

    // ---- file-tier misses (in neither VRAM nor the RAM arena) on the card: read with O_DIRECT into a pinned staging
    // block on reader threads WHILE the pool computes the arena misses below, then DMA'd into free d_stage slots and
    // run by the grouped kernel - the pool took ~1.4 ms per such expert after its ~2 ms read, the DMA ~0.35 ms.
    // STRATA_FILE_GPU=0: the pool computes them (the old path); off with arena_adapt (it reads into arena slots).
    static const bool file_gpu = !(std::getenv("STRATA_FILE_GPU") && std::getenv("STRATA_FILE_GPU")[0] == '0');
    // STRATA_PAGEABLE_STAGE=1 (with STRATA_PCIE_PINNED_ONLY): a miss whose arena copy lies in the part Windows could
    // not pin goes to the card like a file-tier blob - copied by a small persistent pool into the pinned h_fstage, then
    // an async DMA and the grouped kernel - instead of to the CPU pool.  Same bytes and the same card kernels as a PCIe
    // miss (the CPU pool rounds activations per 256 instead of per 32: measurably different), without the blocking
    // pageable cudaMemcpyAsync.
    static const bool pg_stage = std::getenv("STRATA_PAGEABLE_STAGE") && std::getenv("STRATA_PAGEABLE_STAGE")[0] == '1';
    int32_t fg_k[kMaxParts];
    const uint8_t* fg_arena[kMaxParts] = {};   // a staged pageable arena blob's source (null: a file-tier read)
    int nfg = 0;
    if (nk > 0 && ((file_gpu && !im.cfg.arena_adapt) || pg_stage)) {
        int keep = 0;
        for (int i = 0; i < nk; ++i) {
            const int32_t k = cpu_keep[i];
            const uint8_t* ap = gp.arena.ptr(layer, ids6[k]);
            const bool take = ap ? (pg_stage && !gp.arena.dma_ok(layer, ids6[k])) : (file_gpu && !im.cfg.arena_adapt);
            if (take && np + nfg < kMaxParts) {
                fg_arena[nfg] = ap;
                fg_k[nfg++] = k;
                cpu_k[k] = false;   // the sum reads its row from the card's parts
            } else {
                cpu_keep[keep++] = k;
            }
        }
        nk = keep;
    }
    std::vector<std::thread> frd;
    std::atomic<size_t> fnx{0};
    double tfg = 0;
    const uint8_t* fsrc[kMaxParts] = {};   // where each file-tier miss's bytes are: a spec_read slot or h_fstage
    int fread_b[kMaxParts], nfr = 0;       // the ones read now
    if (nfg > 0) {
        fstage_ensure(gp, (size_t) kMaxFg * (size_t) B);
        tfg = now_ms();
        int pg_b[kMaxParts], npg = 0;   // pageable arena blobs to stage (memcpy, not a file read)
        for (int b = 0; b < nfg; ++b) {
            if (fg_arena[b]) { fsrc[b] = gp.h_fstage + (size_t) b * (size_t) B; pg_b[npg++] = b; continue; }
            fsrc[b] = gp.spec ? gp.spec->take(layer, ids6[fg_k[b]], im.run_seq) : nullptr;
            if (fsrc[b]) ++im.st.spec_hits;
            else { fsrc[b] = gp.h_fstage + (size_t) b * (size_t) B; fread_b[nfr++] = b; }
        }
        if (npg > 0) {   // pool-staged: 1 MiB chunks over STRATA_STAGE_THREADS (4) persistent threads
            static const int st_threads = std::getenv("STRATA_STAGE_THREADS") ? std::max(1, std::atoi(std::getenv("STRATA_STAGE_THREADS"))) : 4;
            if (!gp.stpool) gp.stpool = std::make_unique<ReadPool>(st_threads);
            constexpr size_t kChunk = (size_t) 1 << 20;
            std::vector<std::pair<int, size_t>> jobs;   // (b, offset)
            for (int j = 0; j < npg; ++j) {
                const size_t bl = (size_t) BLX(ids6[fg_k[pg_b[j]]]);
                for (size_t o = 0; o < bl; o += kChunk) jobs.push_back({pg_b[j], o});
            }
            auto jv = std::make_shared<std::vector<std::pair<int, size_t>>>(std::move(jobs));
            gp.stpool->start(jv->size(), [&, jv](size_t r) {
                const int b = (*jv)[r].first;
                const size_t o = (*jv)[r].second;
                const size_t bl = (size_t) BLX(ids6[fg_k[b]]);
                std::memcpy(gp.h_fstage + (size_t) b * (size_t) B + o, fg_arena[b] + o, std::min(kChunk, bl - o));
            });
            im.st.pageable_staged += npg;
        }
        const int parts = nfr > 0 ? std::max(1, std::min(8, 8 / nfr)) : 1;
        const size_t tasks = (size_t) nfr * (size_t) parts;
        const int nth = (int) std::min<size_t>(8, tasks);
        for (int q = 0; q < nth; ++q)
            frd.emplace_back([&, parts, tasks]() {
                for (size_t r; (r = fnx.fetch_add(1)) < tasks;) {
                    const int b = fread_b[r / (size_t) parts];
                    im.blobs->read_part(layer, ids6[fg_k[b]], (int) (r % (size_t) parts), parts,
                                        gp.h_fstage + (size_t) b * (size_t) B);
                }
            });
    }

    wddm_flush(gp.s, gp.s_dc);   // the card starts on everything queued above while the pool works below
    mark(2);
    // ---- the CPU tier on what is left, WHILE the card works ----
    if (nk > 0) {
        std::vector<const uint8_t*> held((size_t) nk, nullptr);
        // arena blobs by address; file-tier blobs read IN PARALLEL (an NVMe needs several reads in flight - serial
        // 9 MB reads measured 1.6-5.3 ms each on MiMo, FINDINGS s9/s10) into their own ftmp slots - same bytes as
        // acquire() reads one by one
        std::vector<int> fi;
        for (int i = 0; i < nk; ++i) {
            held[(size_t) i] = gp.arena.ptr(layer, ids6[cpu_keep[i]]);
            if (!held[(size_t) i]) fi.push_back(i);
        }
        // ONE pool dispatch for the whole layer (see the join below): the batch used to be issued once per format
        // class, twice (arena-held, then file-tier) with the file reads overlapping the first pass.  The card
        // kernels launched above overlap this entire section either way, and the read wall (1-5 ms, latency-bound,
        // on the critical path) dwarfs the pool (sub-ms), so the trade is the collapse of 2 x classes park/drain
        // cycles into one for the small arena-vs-read overlap - and one activation quant per distinct format
        // instead of per class.
        std::vector<std::thread> rd;
        std::atomic<size_t> nx{0};
        double tf = 0;
        // File-tier blobs: with arena_adapt each is read STRAIGHT into the arena slot it will take (the layer's
        // least-recently-used arena expert not routed now) - no scratch copy - and one blob is split over up to 8
        // threads (read_part), since one 9 MB read alone ran ~3.3 ms (FINDINGS s16).  Same bytes as acquire().
        const int64_t NX = im.g.n_experts;
        const bool direct = im.cfg.arena_adapt && gp.arena.base && !im.last_use.empty();
        std::vector<uint8_t*> fdst(fi.size(), nullptr);
        std::vector<int32_t> fvic(fi.size(), -1);
        if (!fi.empty()) {
            if (im.ftmp.size() < (size_t) nk * (size_t) im.blob) im.ftmp.resize((size_t) nk * (size_t) im.blob);
            if (direct && gp.s_pf) ck(cudaStreamSynchronize(gp.s_pf), "pf sync");   // no prefetch DMA reads a victim
            // ... and no async copy from an EARLIER call touches a victim slot: the decode path skips its per-layer sync
            // (layer_synced), so a vram_lru demotion (D2H into an arena slot) or a PCIe DMA (reading one) can still be in
            // flight - and the reads below write arena memory from CPU threads, outside stream order.  Found by
            // DS41_CHECK_ARENA: 1 bad swap in 2200 (the demoted expert's late D2H landing on the new one).
            if (direct) {
                idle_arena_sync(im, layer);   // STRATA_IDLE_PREFETCH: its chunks in flight too
                ck(cudaStreamSynchronize(gp.s), "arena-adapt sync");
                if (gp.s_dc) ck(cudaStreamSynchronize(gp.s_dc), "arena-adapt dc sync");
            }
            for (size_t q = 0; q < fi.size(); ++q) {
                fdst[q] = im.ftmp.data() + (size_t) fi[q] * (size_t) im.blob;
                if (!direct) continue;
                // The victim's SLOT must hold the incoming blob: arena slots are packed at each seeded expert's own blob
                // size, and DS4's 9 format classes differ in size - without this a larger blob read into a smaller slot
                // ran over into the next slot and corrupted that expert (garbage output under --arena-adapt).
                const int32_t victim = arena_victim(im, layer, (uint64_t) BLX(ids6[cpu_keep[fi[q]]]), fvic.data(), (int) q);
                if (victim < 0) continue;
                fvic[q] = (int32_t) victim;
                fdst[q] = (uint8_t*) gp.arena.base +
                          (size_t) gp.arena.off[(size_t) gp.arena.slot_of[(size_t) (layer * NX + victim)]];
            }
            tf = now_ms();
            const int parts = (int) std::max<size_t>(1, std::min<size_t>(8, 8 / fi.size()));
            const size_t tasks = fi.size() * (size_t) parts;
            const int nth = (int) std::min<size_t>(8, tasks);
            for (int q = 0; q < nth; ++q)
                rd.emplace_back([&, parts, tasks]() {
                    for (size_t r; (r = nx.fetch_add(1)) < tasks;) {
                        const size_t b = r / (size_t) parts;
                        im.blobs->read_part(layer, ids6[cpu_keep[fi[b]]], (int) (r % (size_t) parts), parts, fdst[b]);
                    }
                });
        }
        for (auto& t : rd) t.join();   // every CPU expert's bytes are home before the one batch goes out
        if (!fi.empty()) {
            im.st.file_tier += (int64_t) fi.size();
            im.st.file_ms += now_ms() - tf;   // the read wall, no longer overlapped with a first per-class batch
            static const bool check_read = std::getenv("DS4_CHECK_READ") != nullptr;
            for (size_t q = 0; q < fi.size(); ++q) {
                const int i = fi[q];
                held[(size_t) i] = fdst[q];
                if (check_read) {   // DS4_CHECK_READ=1: the split read against one whole read
                    std::vector<uint8_t> ref((size_t) im.blob);
                    im.blobs->read(layer, ids6[cpu_keep[i]], ref.data());
                    if (std::memcmp(ref.data(), fdst[q], (size_t) BLX(ids6[cpu_keep[i]])) != 0)
                        std::fprintf(stderr, "[read-chk] L%lld e%d: split read DIFFERS\n", (long long) layer,
                                     ids6[cpu_keep[i]]);
                    static int64_t n_chk = 0;
                    if (++n_chk % 200 == 0) std::fprintf(stderr, "[read-chk] %lld blobs checked\n", (long long) n_chk);
                }
            }
        }
        // ---- the single batch: all `nk` CPU experts, every class, each job with its own format; the activation
        // quantized once per DISTINCT gate/up format present (the Q2_0-native classes share `actq`) ----
        const double c0 = now_ms();
        bool q2_done = false;
        std::vector<char> act_done(im.nact_multi_act.size(), 0);
        for (int i = 0; i < nk; ++i) {
            const int c = im.g.cls(layer, ids6[cpu_keep[i]]);
            const cpu::NativeFmt& fc = im.fl[(size_t) c];
            if (cpu::q2_native_kernels(fc.gu_type)) {
                if (!q2_done) { cpu::act_quant_any(gp.h_x, (int) fc.n_embd, im.actq); q2_done = true; }
            } else {
                for (size_t b = 0; b < im.nact_multi_act.size(); ++b)
                    if (im.nact_multi_act[b] == fc.gu_act && !act_done[b]) {
                        cpu::native_quant_act(fc, gp.h_x, im.nact_multi.data() + b * cpu::kNativeActBytes);
                        act_done[b] = 1;
                    }
            }
            cpu::ExpertJobMulti& j = im.jobs[(size_t) i];
            j.blob = held[(size_t) i];
            j.fmt = &fc;
            j.nt = 1;
            for (int t = 0; t < cpu::MAXT; ++t) {
                j.nact[t] = nullptr;
                j.out[t] = nullptr;
            }
            j.nact[0] = nact_slot(im, fc.gu_act);
            j.act[0] = &im.actq;
            j.out[0] = im.parts.data() + (size_t) cpu_keep[i] * H;
        }
        im.pool->run_split_multi_native(im.fl[(size_t) im.g.cls(layer, ids6[cpu_keep[0]])], im.jobs.data(), nk);
        static const bool check_pool_batch_on = std::getenv("DS41_CHECK_POOL_BATCH") != nullptr;   // read once (hot path)
        if (check_pool_batch_on && !check_pool_batch(im, layer, ids6, cpu_keep, nk, held, gp.h_x))
            return false;
        st.cpu_ms = now_ms() - c0;
        if (fi.empty()) {   // STRATA_BALANCE's pool rate: an EMA of (wall - fixed) per MB, arena-held blobs only
            double mb = 0.0;
            for (int i = 0; i < nk; ++i) mb += (double) BLX(ids6[cpu_keep[i]]) / 1048576.0;
            if (mb > 0.5) {
                const double r = std::max(5.0, (st.cpu_ms * 1000.0 - im.bal_cpu_fix_us) / mb);
                im.bal_cpu_us_mb += 0.05 * (std::min(r, 200.0) - im.bal_cpu_us_mb);
            }
        }
        // arena_adapt: the blobs read above already sit in their victims' slots - publish the swaps
        std::vector<int32_t> fslot(fi.size(), -1);
        for (size_t q = 0; q < fi.size(); ++q)
            if (fvic[q] >= 0) fslot[q] = arena_publish_swap(im, layer, ids6[cpu_keep[fi[q]]], fvic[q]);
        for (size_t q = 0; q < fi.size(); ++q)
            if (fvic[q] >= 0) arena_check_swap(im, layer, ids6[cpu_keep[fi[q]]], fslot[q]);
    }

    if (nfg > 0) {   // the file-tier blobs are home: up to the card, one grouped launch behind the hits / PCIe share
        for (auto& t : frd) t.join();
        if (gp.stpool && pg_stage) gp.stpool->wait();
        im.st.file_tier += nfg;
        im.st.file_ms += now_ms() - tfg;
        std::vector<unsigned long long> ptr((size_t) nfg);
        std::vector<int32_t> start((size_t) nfg + 1), dst((size_t) nfg, 0), tok((size_t) nfg, 0);
        for (int j = 0; j < nfg; ++j) {
            uint8_t* to = (uint8_t*) gp.d_stage + (size_t) (np + j) * (size_t) B;
            ck(cudaMemcpyAsync(to, fsrc[j], (size_t) BLX(ids6[fg_k[j]]), cudaMemcpyHostToDevice,
                               gp.s), "file dma");
            ptr[(size_t) j] = (unsigned long long) to;
            start[(size_t) j] = j;
            dst[(size_t) j] = fg_k[j];
        }
        start[(size_t) nfg] = nfg;
        launch_group(2, nfg, ptr, start, dst, tok);
    }
    mark(3);
    // S4, the per-layer stream sync: it makes this layer's expert DMAs and kernels home before the bookkeeping
    // below publishes the slot swaps.  No GPU work inside this layer reads that bookkeeping, and the next
    // gpu_run (next token - a layer is visited once per token) reads it only after THIS call's own wait: the
    // sum on the run_to_dev path, the parts readback on the host path.  So on the decode path that later wait
    // already covers it and this sync is a second host round trip per layer (~40/token, measured 0.12 ms).
    // Kept where the caller reads parts on the host (there it IS that wait) and under DS4_CHECK_LRU, which
    // compares the slots against the file right here.  STRATA_LAYER_SYNC=1 = always sync (the old path).
    static const bool layer_sync_always = std::getenv("STRATA_LAYER_SYNC") != nullptr;
    static const bool check_lru_on = std::getenv("DS4_CHECK_LRU") != nullptr;   // read once (hot path)
    const bool layer_synced = !out_dev || layer_sync_always || check_lru_on;
    if (layer_synced) ck(cudaStreamSynchronize(gp.s), "layer sync");
    if (lru)   // every lookup that was not a VRAM hit is a miss for the admission filter
        for (int64_t k = 0; k < K; ++k)
            if (slot_i[k] < 0) im.vmiss[(size_t) (layer * NXL + ids6[k])] = lc;
    static const bool check_lru = std::getenv("DS4_CHECK_LRU") != nullptr;
    for (int i = 0; i < n_lru; ++i) {   // vram_lru: the copies are done - the slots now hold the new experts
        gp.cache->replace(layer, lru_old[i], lru_new[i]);
        if (lru_dem[i] >= 0) {   // the arena slot changed hands: the demoted expert in, the promoted one out
            gp.arena.slot_of[(size_t) (layer * NXL + lru_new[i])] = -1;
            gp.arena.slot_of[(size_t) (layer * NXL + lru_old[i])] = lru_dem[i];
            if (!im.last_use.empty()) im.last_use[(size_t) (layer * NXL + lru_old[i])] = im.tick;   // warm, keep it
            ++st.vram_demotes;
        }
        ++st.vram_swaps;
        if (check_lru) {   // DS4_CHECK_LRU=1: the slot and the demoted arena copy against the file, byte for byte
            std::vector<uint8_t> ref((size_t) im.blob);
            std::string e;
            im.blobs->read(layer, lru_new[i], ref.data());
            const int64_t BL = BLX(lru_new[i]);
            const bool ok_v = gp.cache->verify_slot(gp.cache->slot_of(layer, lru_new[i]), ref.data(), e, BL);
            bool ok_a = true;
            if (lru_dem[i] >= 0) {
                im.blobs->read(layer, lru_old[i], ref.data());
                ok_a = std::memcmp(gp.arena.ptr(layer, lru_old[i]), ref.data(), (size_t) BL) == 0;
            }
            static int64_t n_ok = 0, n_bad = 0;
            (ok_v && ok_a ? n_ok : n_bad) += 1;
            if (!(ok_v && ok_a) || (n_ok + n_bad) % 500 == 0)
                std::fprintf(stderr, "[lru-chk] L%lld new e%d slot %s, demoted e%d arena %s (%lld ok, %lld bad)\n",
                             (long long) layer, lru_new[i], ok_v ? "ok" : "BAD", lru_old[i],
                             lru_dem[i] < 0 ? "-" : ok_a ? "ok" : "BAD", (long long) n_ok, (long long) n_bad);
        }
    }
    mark(4);
    float ms = 0;
    // cudaEventElapsedTime on an event that has not yet completed returns cudaErrorNotReady, so these need the
    // launches finished: layer_synced says the sync above ran.  hit_ms/pcie_ms are diagnostics only (never printed).
    if (layer_synced && ev_hit > 0) {
        ck(cudaEventElapsedTime(&ms, gp.ev[0], gp.ev[ev_hit]), "hits elapsed");
        st.hit_ms = ms;
    }
    if (layer_synced && ev_pcie > 0) {
        ck(cudaEventElapsedTime(&ms, gp.ev[ev_hit > 0 ? ev_hit : 0], gp.ev[ev_pcie]), "pcie elapsed");
        st.pcie_ms = ms;
    }
    if (out_dev) {
        // ---- the weighted sum on the card, straight into the caller's device row (run_to_dev): the pool's rows go
        // up into their routing-index rows of d_parts (beside the card's own), the weights through the metadata
        // block, and decode_rows_sum adds them in k order in double - the host loop below, bit for bit - with no
        // parts readback and no host -> device trip for the sum
        for (int i = 0; i < nk; ++i) {
            const int k = cpu_keep[i];
            if (wloc[k] == 0.0f) continue;
            float* hrow = (float*) gp.h_parts + (size_t) k * (size_t) H;
            std::memcpy(hrow, im.parts.data() + (size_t) k * (size_t) H, (size_t) H * 4);
            ck(cudaMemcpyAsync((float*) gp.d_parts + (size_t) k * (size_t) H, hrow, (size_t) H * 4, cudaMemcpyHostToDevice,
                               gp.s), "cpu row h2d");
        }
        // STRATA_DEFER: the previous layer's deferred experts join this sum as extra rows after the K routing indices
        float wsum[kMaxParts];
        for (int64_t k = 0; k < K; ++k) wsum[k] = wloc[k];
        int KS = (int) K;
        if (im.defer && im.defer->pending) {   // (the guard at the top dropped any batch this call cannot add)
            DeferWork& d = *im.defer;
            const double tw = now_ms();
            d.wait_ready();
            d.wait_ms += now_ms() - tw;
            for (int i = 0; i < d.n && KS < kMaxParts; ++i, ++KS) {
                float* hrow = (float*) gp.h_parts + (size_t) KS * (size_t) H;
                std::memcpy(hrow, d.out.data() + (size_t) i * (size_t) H, (size_t) H * 4);
                ck(cudaMemcpyAsync((float*) gp.d_parts + (size_t) KS * (size_t) H, hrow, (size_t) H * 4, cudaMemcpyHostToDevice,
                                   gp.s), "deferred row h2d");
                wsum[KS] = d.w[i];
            }
            d.pending = false;
        }
        // the sum weights live AFTER the captured blocks under STRATA_TIER_GRAPH (the graph's nodes must never see
        // them rewritten), and in the running region otherwise
        size_t o_w = grp_graph ? gp.tier_w_off : ((meta_at + 15) & ~(size_t) 15);
        if (o_w + sizeof(float) * (size_t) KS > kMetaBytes) {
            ck(cudaStreamSynchronize(gp.s), "meta wrap");
            o_w = 0;
        }
        std::memcpy(gp.h_meta + o_w, wsum, sizeof(float) * (size_t) KS);
        ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + o_w, gp.h_meta + o_w, sizeof(float) * (size_t) KS, cudaMemcpyHostToDevice,
                           gp.s), "sum weights");
        strata::kernels::decode_rows_sum((const float*) gp.d_parts, (const float*) ((uint8_t*) gp.d_meta + o_w), KS, H,
                                         (float*) out_dev, gp.s);
        if (ndf > 0) {   // STRATA_DEFER: this layer's deferred experts start now, under the finish + next attention
            DeferWork& d = *im.defer;
            std::memcpy(d.x.data(), x_host, (size_t) H * 4);
            d.multi = false;
            d.n = ndf;
            d.layer = layer;
            for (int j = 0; j < ndf; ++j) {
                const int32_t e = ids6[dfk[j]];
                d.blob[j] = gp.arena.ptr(layer, e);
                d.fmt[j] = &im.fl[(size_t) im.g.cls(layer, e)];
                d.w[j] = dfw[j];
            }
            {
                std::lock_guard<std::mutex> lk(d.mu);
                d.ready = false;
                d.queued = true;
            }
            d.pending = true;
            d.n_def += ndf;
            d.cv.notify_one();
        }
        // STRATA_SUM_NOSYNC=1: no host wait here - the event marks "out_dev holds the sum" and the caller makes the dense
        // half's stream wait on it (Ds41Dense::wait_event) before finish() reads it.  The host staging this call wrote
        // (h_x, h_parts rows, h_meta) is safe to reuse next layer: that layer's attn_router synchronizes the dense
        // stream, which by then has waited on this event, which follows every copy out of those buffers.  Same kernels,
        // same order on the card: exact.  Saves one host round trip per layer (~40 a token).
        if (sum_nosync()) {
            if (!gp.ev_sum) ck(cudaEventCreateWithFlags(&gp.ev_sum, cudaEventDisableTiming), "ev_sum");
            ck(cudaEventRecord(gp.ev_sum, gp.s), "record sum");
            im.sum_rec = im.sum_take = true;
        } else {
            ck(cudaStreamSynchronize(gp.s), "sum sync");
        }
    } else {
    ck(cudaMemcpyAsync(gp.h_parts, gp.d_parts, (size_t) std::max<int64_t>(kMaxParts, K) * (size_t) H * 4,
                       cudaMemcpyDeviceToHost, gp.s), "d2h parts");
    ck(cudaStreamSynchronize(gp.s), "parts sync");
    const float* gpu_parts = (const float*) gp.h_parts;
    mark(5);
    // DS4_CHECK_GPU=1: every card-computed expert recomputed on the CPU from the arena's bytes (diagnostic, slow)
    static const bool check_gpu = std::getenv("DS4_CHECK_GPU") != nullptr;
    if (check_gpu) {
        std::vector<float> ref((size_t) H);
        for (int64_t k = 0; k < K; ++k) {
            if (cpu_k[k]) continue;
            const uint8_t* p = gp.arena.ptr(layer, ids6[k]);
            for (int j = 0; j < nfg && !p; ++j)   // a file-tier miss run on the card: its staged bytes
                if (fg_k[j] == k) p = fsrc[j];
            if (!p) continue;
            ds41_moe_cpu_expert(im.fl[(size_t) im.g.cls(layer, ids6[k])], H, im.g.n_ff, p, gp.h_x, ref.data(), *im.pool);
            double num = 0, den = 0;
            const float* g = gpu_parts + (size_t) k * (size_t) H;
            for (int64_t i = 0; i < H; ++i) { const double d = g[i] - ref[(size_t) i]; num += d * d; den += (double) ref[(size_t) i] * ref[(size_t) i]; }
            bool is_pcie = false, is_file = false;
            for (int j = 0; j < np; ++j) is_pcie = is_pcie || pcie_i[j] == k;
            for (int j = 0; j < nfg; ++j) is_file = is_file || fg_k[j] == k;
            std::fprintf(stderr, "[chk] L%lld e%d %s rel %.3e\n", (long long) layer, ids6[k], is_file ? "file" : is_pcie ? "pcie" : "hit ",
                         std::sqrt(num / std::max(den, 1e-30)));
        }
    }

    // ---- the weighted sum.  Routing-indexed, so all three tiers write into one layout without a scatter ----
    // The pool's results are `im.parts` (host) and the card's are the readback above: the D2H is one bulk copy, so
    // it cannot be told to leave the pool's indices alone - the index's own source selects which buffer to read.
    // Reading `gpu_parts` for a CPU-computed index would sum uninitialized device memory, which is why this is not
    // a detail (the gate's file-tier arm caught it: the replay is speed-only and never sums a layer).
    for (int64_t i = 0; i < H; ++i) {
        double s = 0;
        for (int64_t k = 0; k < K; ++k) {
            if (wloc[k] == 0.0f) continue;   // a dropped miss: its parts row was never computed (0 * NaN is NaN)
            const float* p = cpu_k[k] ? im.parts.data() + (size_t) k * (size_t) H
                                      : gpu_parts + (size_t) k * (size_t) H;
            s += (double) wloc[k] * (double) p[(size_t) i];
        }
        out[i] = (float) s;
    }
    }   // host sum

    mark(6);
    // ---- admission: a compulsory miss takes a free slot and is filled for the NEXT token ----
    if (gp.cache && !im.cfg.no_cache && !im.mixed_sizes) {   // mixed: the seed sized every slot to its expert
        for (int i = 0; i < nc; ++i) {
            const int32_t e = ids6[cpu_i[i]];
            if (gp.cache->slot_of(layer, e) >= 0) continue;   // vram_lru already gave it a slot this call
            const uint8_t* p = gp.arena.ptr(layer, e);
            if (!p) continue;
            const int32_t s = gp.cache->admit(layer, e);
            if (s < 0) continue;
            std::string e2;
            if (!gp.cache->fill_slot_blocking(s, p, e2, BLX(e))) {
                std::fprintf(stderr, "ds4_moe: fill_slot: %s\n", e2.c_str());
                ds41_fatal_exit();
            }
            ++im.admitted;
        }
    }

    mark(7);
    if (prof) ++g_prof_n;
    st.hits = nh;
    st.pcie = np + nfg;   // file-tier misses run on the card count with the PCIe share (DMA'd too)
    st.cpu = nk;
    st.wall_ms = now_ms() - t0;
    im.st.add(st);
    im.pf_n = 0;   // the staging is per layer; the caller must run(l) before prefetch(l+1)
    return true;
}


/// STRATA_CPU_Q8_1: the card's q8_1 activation rows from the HOST quantizer (cpu::q8_1_quant_row,
/// the pool's own function) instead of the card's - the pool and the card then read the same bytes (the card's
/// quantizer is fast-math, so its rounding can differ in the last place).  The layout is quantize_rows_q8_1's: one
/// row of H / 32 blocks per token, contiguous.  A pageable copy: it returns once staged, so the buffer is reusable.
void upload_q8_1_rows(Gpu& gp, const float* x_host, int64_t H, int nt) {
    thread_local std::vector<uint8_t> hq;
    const size_t col = cpu::q8_1_row_bytes(H);
    hq.resize(col * (size_t) nt);
    for (int t = 0; t < nt; ++t) cpu::q8_1_quant_row(x_host + (size_t) t * (size_t) H, hq.data() + (size_t) t * col, H);
    ck(cudaMemcpyAsync(gp.d_xq, hq.data(), col * (size_t) nt, cudaMemcpyHostToDevice, gp.s), "q8_1 rows h2d");
}

/// STRATA_PASS_SPLIT_FIXED: 1 = the caller's short-prompt passes (set_prompt_pass),
/// 2 = every multi-token gpu_run_n_ex call (verify windows too); 0 / unset = off.
int pass_split_fixed_mode() {
    static const int m = [] {
        const int v = std::getenv("STRATA_PASS_SPLIT_FIXED") ? std::atoi(std::getenv("STRATA_PASS_SPLIT_FIXED")) : 0;
        if (v > 0)   // once, at the first multi-token call, whether or not a prompt pass ever engages it
            std::fprintf(stderr, "ds41_moe: STRATA_PASS_SPLIT_FIXED=%d on (%s; STRATA_PASS_GPU_FRAC %s)\n", v,
                         v >= 2 ? "every multi-token call" : "prompt passes: feed_steps and the DSpark tail",
                         std::getenv("STRATA_PASS_GPU_FRAC") ? std::getenv("STRATA_PASS_GPU_FRAC") : "0");
        return v;
    }();
    return m;
}
/// The fixed split's side for (layer, expert): the GPU if the expert was resident in VRAM at the first fixed-split
/// call of the launch (the seed - the same set every launch with the same rank file and VRAM), or if a hash of
/// (layer, expert) falls under STRATA_PASS_GPU_FRAC (default 0; 1 = every expert on the GPU, the all-GPU arm).
/// Nothing that a request changes enters: not the cache's current contents, the prefetch, the dither carry or the
/// LRU / recency state.
bool fixed_gpu_side(Ds41MoeImpl& im, int64_t layer, int32_t e) {
    static const double frac = std::getenv("STRATA_PASS_GPU_FRAC") ? std::atof(std::getenv("STRATA_PASS_GPU_FRAC")) : 0.0;
    if (!im.fixed_res.empty() && im.fixed_res[(size_t) (layer * im.g.n_experts + e)]) return true;
    if (frac <= 0.0) return false;
    if (frac >= 1.0) return true;
    uint64_t h = ((uint64_t) layer << 32) ^ (uint64_t) (uint32_t) e ^ 0x5851F42D4C957F2Dull;   // splitmix64
    h += 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    h ^= h >> 31;
    return (double) (h >> 11) * (1.0 / 9007199254740992.0) < frac;
}

/// q8_1 rows for `nt` tokens (nt <= kMaxTok) of `H` floats each: native_quantize_q8_1 takes at most 8 columns
/// per call (MAX_NCOLS), so a wider call steps through them 8 at a time.  The columns are contiguous (init checks the
/// layout) and every 32-element block lies inside one column, so the bytes are those of one call; nt <= 8 is the
/// single call it always was.
void quantize_rows_q8_1(const float* x, void* xq, int64_t H, int nt, cudaStream_t s) {
    if (nt <= 8) { strata::kernels::native_quantize_q8_1(x, xq, (int) H, nt, s); return; }
    const size_t col = strata::kernels::native_q8_1_bytes((int) H, 1);
    for (int c0 = 0; c0 < nt; c0 += 8)
        strata::kernels::native_quantize_q8_1(x + (size_t) c0 * (size_t) H, (uint8_t*) xq + (size_t) c0 * col, (int) H,
                                              std::min(8, nt - c0), s);
}

/// `nt` tokens of one layer in one pass (draft verification): the distinct experts across the tokens are each
/// fetched/read ONCE - a group with one entry per token that routed to it - so the second token's experts cost only
/// what the first did not already pay.  Entry j = t*K + k writes output row j; token t's sum is taken over its own k
/// in order, exactly as gpu_run does for one token.
bool gpu_run_n(Ds41MoeImpl& im, int64_t layer, int nt, const int32_t* ids, const float* w, const float* x_host,
               float* out) {
    Gpu& gp = *im.gpu;
    const int64_t H = im.g.n_embd;
    const int64_t K = im.g.top_k;
    const int64_t B = im.blob;                        // staging stride
    const int64_t BL = im.bl[(size_t) layer];         // this layer's blob
    const cpu::NativeFmt& f = im.fl[(size_t) layer];
    const strata::kernels::NativeExpertLayout& GL = gp.gll[(size_t) layer];
    const int NE = nt * (int) K;
    const double t0 = now_ms();
    Ds41MoeStats st;

    // ---- distinct experts, first-seen order ----
    int32_t ue[kMaxEnt], ent_u[kMaxEnt];
    int nu = 0;
    for (int j = 0; j < NE; ++j) {
        int u = -1;
        for (int i = 0; i < nu && u < 0; ++i)
            if (ue[i] == ids[j]) u = i;
        if (u < 0) { u = nu; ue[nu++] = ids[j]; }
        ent_u[j] = u;
    }
    // ---- classify: resident slot / prefetch staging / miss ----
    enum { HIT = 0, PCIE = 1, CPU = 2 };
    int cls[kMaxEnt];
    unsigned long long dptr[kMaxEnt] = {};
    int32_t miss[kMaxEnt];
    int nmiss = 0, npf = 0;
    for (int u = 0; u < nu; ++u) {
        const int32_t e = ue[u];
        const int32_t sl = (gp.cache && !im.cfg.no_cache) ? gp.cache->slot_of(layer, e) : -1;
        int pf_at = -1;
        for (int j = 0; j < im.pf_n && sl < 0; ++j)
            if (im.pf_e[j] == e) pf_at = j;
        if (sl >= 0) {
            cls[u] = HIT;
            dptr[u] = (unsigned long long) gp.cache->device_slot(sl);
        } else if (pf_at >= 0) {
            cls[u] = HIT;
            dptr[u] = (unsigned long long) gp.d_pf + (size_t) pf_at * (size_t) B;
            ++npf;
        } else {
            cls[u] = CPU;
            miss[nmiss++] = u;
        }
    }
    // ---- the PCIe share of the distinct misses (same budget rule as gpu_run), at most kMaxParts staged ----
    int np = 0;
    {
        int eligible = 0;
        for (int i = 0; i < nmiss; ++i)
            if (gp.arena.dma_ok(layer, ue[miss[i]], true)) ++eligible;
        int budget;
        if (im.cfg.dither) {
            const double want = (double) eligible * im.cfg.pcie_frac + im.pcie_carry;
            budget = (int) std::floor(want);
            im.pcie_carry = want - budget;
        } else {
            budget = (int) std::lround((double) eligible * im.cfg.pcie_frac);
        }
        budget = std::min(budget, kMaxParts);
        for (int i = 0; i < nmiss && np < budget; ++i) {
            const int u = miss[nmiss - 1 - i];
            if (gp.arena.dma_ok(layer, ue[u], true)) { cls[u] = PCIE; ++np; }
        }
    }

    // ---- activations: Q8_K per token for the pool, q8_1 rows for the card ----
    std::memcpy(gp.h_x, x_host, (size_t) nt * (size_t) H * 4);
    for (int t = 0; t < nt; ++t)
        cpu::native_quant_act(f, gp.h_x + (size_t) t * H, im.nact_n.data() + (size_t) t * im.f.act_bytes);
    ck(cudaMemcpyAsync(gp.d_x, gp.h_x, (size_t) nt * (size_t) H * 4, cudaMemcpyHostToDevice, gp.s), "x h2d");
    if (cpu::cpu_q8_1_act(f.gu_act)) upload_q8_1_rows(gp, gp.h_x, H, nt);   // STRATA_CPU_Q8_1: the pool's bytes
    else quantize_rows_q8_1((const float*) gp.d_x, gp.d_xq, H, nt, gp.s);   // > 8 rows: 8 per quantizer call

    // ---- one grouped launch per GPU class (hits, PCIe), groups = distinct experts, entries = their tokens ----
    auto launch = [&](int want) {
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> start, dst, tok;
        int si = 0;
        for (int u = 0; u < nu; ++u) {
            if (cls[u] != want) continue;
            if (want == PCIE) {
                ck(cudaMemcpyAsync((uint8_t*) gp.d_stage + (size_t) si * (size_t) B, gp.arena.ptr(layer, ue[u]),
                                   (size_t) BL, cudaMemcpyHostToDevice, gp.s), "pcie dma");
                dptr[u] = (unsigned long long) gp.d_stage + (size_t) si * (size_t) B;
                ++si;
            }
            ptr.push_back(dptr[u]);
            start.push_back((int32_t) dst.size());
            for (int j = 0; j < NE; ++j)
                if (ent_u[j] == u) { dst.push_back(j); tok.push_back(j / (int) K); }
        }
        const int ng = (int) ptr.size();
        if (ng == 0) return;
        start.push_back((int32_t) dst.size());
        const int32_t ngv = ng;
        ck(cudaMemcpyAsync(gp.d_grp_ptr, ptr.data(), sizeof(unsigned long long) * ng, cudaMemcpyHostToDevice, gp.s), "grp_ptr");
        ck(cudaMemcpyAsync(gp.d_grp_start, start.data(), sizeof(int32_t) * (ng + 1), cudaMemcpyHostToDevice, gp.s), "grp_start");
        ck(cudaMemcpyAsync(gp.d_ngroups, &ngv, sizeof(int32_t), cudaMemcpyHostToDevice, gp.s), "ngroups");
        ck(cudaMemcpyAsync(gp.d_ent_dst, dst.data(), sizeof(int32_t) * dst.size(), cudaMemcpyHostToDevice, gp.s), "ent_dst");
        ck(cudaMemcpyAsync(gp.d_ent_tok, tok.data(), sizeof(int32_t) * tok.size(), cudaMemcpyHostToDevice, gp.s), "ent_tok");
        strata::kernels::native_expert_grouped(GL, (const unsigned long long*) gp.d_grp_ptr,
                                              (const int32_t*) gp.d_grp_start, (const int32_t*) gp.d_ngroups,
                                              (const int32_t*) gp.d_ent_dst, (const int32_t*) gp.d_ent_tok, ng,
                                              (int64_t) dst.size(), gp.d_xq, gp.d_scratch, (float*) gp.d_parts, gp.s, ng);
    };
    if (npf > 0) ck(cudaStreamWaitEvent(gp.s, gp.ev_pf, 0), "wait prefetch");
    launch(HIT);
    launch(PCIE);
    wddm_flush(gp.s, gp.s_dc);

    // ---- the pool on the CPU misses, while the card works: one job per distinct expert, one row per token ----
    int nj = 0, ns = 0;   // ns: the distinct CPU experts so far (acquire's staging slot; a split job shares its blob)
    { int nc = 0; for (int u = 0; u < nu; ++u) nc += cls[u] == CPU; reserve_ftmp(im, nc); }
    if ((int) im.jobs.size() < nu * kJobSplit) im.jobs.resize((size_t) nu * kJobSplit);
    for (int u = 0; u < nu; ++u) {
        if (cls[u] != CPU) continue;
        bool from_file = false;
        const uint8_t* blob = acquire(im, layer, ue[u], ns++, &from_file);
        cpu::ExpertJobMulti* jb = nullptr;
        for (int j = 0; j < NE; ++j)
            if (ent_u[j] == u) {
                if (!jb || jb->nt == cpu::MAXT) {   // a new job: the first slice, or the previous one is full
                    jb = &im.jobs[(size_t) nj++];
                    jb->blob = blob;
                    jb->nt = 0;
                    jb->fmt = nullptr;   // this batch is one format (`f`); a stale per-job fmt from a prior call must not leak in
                    for (int t = 0; t < cpu::MAXT; ++t) { jb->nact[t] = nullptr; jb->out[t] = nullptr; }
                }
                jb->nact[jb->nt] = im.nact_n.data() + (size_t) (j / (int) K) * im.f.act_bytes;
                jb->out[jb->nt] = im.parts_n.data() + (size_t) j * (size_t) H;
                ++jb->nt;
            }
    }
    if (nj > 0) {
        const double c0 = now_ms();
        im.pool->run_split_multi_native(f, im.jobs.data(), nj);
        st.cpu_ms = now_ms() - c0;
    }
    ck(cudaMemcpyAsync(gp.h_parts, gp.d_parts, (size_t) NE * (size_t) H * 4, cudaMemcpyDeviceToHost, gp.s), "d2h parts");
    ck(cudaStreamSynchronize(gp.s), "layer sync");
    const float* gpu_parts = (const float*) gp.h_parts;

    // ---- per-token weighted sums, k in order ----
    for (int t = 0; t < nt; ++t)
        for (int64_t i = 0; i < H; ++i) {
            double acc = 0;
            for (int64_t k = 0; k < K; ++k) {
                const int j = t * (int) K + (int) k;
                const float* p = cls[ent_u[j]] == CPU ? im.parts_n.data() + (size_t) j * H : gpu_parts + (size_t) j * H;
                acc += (double) w[j] * (double) p[(size_t) i];
            }
            out[(size_t) t * H + i] = (float) acc;
        }

    // ---- admission of the distinct misses (as gpu_run) ----
    if (gp.cache && !im.cfg.no_cache && !im.mixed_sizes) {
        for (int u = 0; u < nu; ++u) {
            if (cls[u] == HIT) continue;
            const uint8_t* p = gp.arena.ptr(layer, ue[u]);
            if (!p) continue;
            const int32_t sl = gp.cache->admit(layer, ue[u]);
            if (sl < 0) continue;
            std::string e2;
            if (!gp.cache->fill_slot_blocking(sl, p, e2, BL)) {
                std::fprintf(stderr, "ds4_moe: fill_slot: %s\n", e2.c_str());
                ds41_fatal_exit();
            }
            ++im.admitted;
        }
    }
    // stats per (token, expert) lookup, so hit rates stay comparable with single-token runs
    for (int j = 0; j < NE; ++j) {
        const int c = cls[ent_u[j]];
        if (c == HIT) ++st.hits; else if (c == PCIE) ++st.pcie; else ++st.cpu;
    }
    st.prefetched_useful = npf;
    st.wall_ms = now_ms() - t0;
    im.st.add(st);
    im.pf_n = 0;
    return true;
}

/// D3: gpu_run_n for a PER-EXPERT model (DS4 = 9 gate/up format classes).  Same union sharing as gpu_run_n -
/// each distinct expert is fetched/read ONCE, a group with one entry per token that routed to it - but the
/// grouped kernel takes ONE layout per launch, so the groups are split by format class and one
/// native_expert_grouped is launched per (class, site).  blob / fmt / layout are per expert's class.  A verify
/// pass of nt tokens is ONE call per layer instead of nt run_to_dev calls, so the union's experts, the PCIe
/// staging and the CPU pool are shared across the pass's tokens.
/// `out_dev != nullptr` = the weighted sum on the card, per token (bit-identical to nt run_to_dev calls);
/// `out_dev == nullptr` = the host sum into `out`.  Q2_0-native classes batch too: their CPU jobs read a per-token
/// ActQ (act_quant_any), the rest a native act slot.
bool gpu_run_n_ex(Ds41MoeImpl& im, int64_t layer, int nt, const int32_t* ids, const float* w,
                  const float* x_host, float* out, void* out_dev) {
    Gpu& gp = *im.gpu;
    const int64_t H = im.g.n_embd;
    const int64_t K = im.g.top_k;
    const int64_t B = im.blob;                        // staging stride
    const int   NE = nt * (int) K;
    const double t0 = now_ms();
    Ds41MoeStats st;
    ++im.run_seq;   // spec_read tags its stash slots with the call that will use them (one call per layer per pass)
    im.run_layer = layer;
    if (im.sum_rec) {   // STRATA_PASS_NOSYNC / STRATA_SUM_NOSYNC: the last call's copies out of the host staging are done first
        ck(cudaEventSynchronize(gp.ev_sum), "sum event");
        im.sum_rec = false;
    }
    if (ds41_dma_trace_on()) dtr_harvest(im);   // STRATA_DMA_TRACE: the last call's waits (complete: behind its sum)
    if (im.defer && im.defer->pending &&   // STRATA_DEFER: a batch this call cannot add (not the previous layer of this pass)
        (!out_dev || !im.defer->multi || im.defer->layer + 1 != layer || im.defer->nt != nt)) {
        im.defer->wait_ready();
        im.defer->pending = false;
        ++im.defer->n_stale;
    }
    if (ds41_dbg_x()) std::fprintf(stderr, "[dbg_x] ENTER gpu_run_n_ex layer=%lld nt=%d nact_multi_n=%zu nfmt=%zu kNativeActBytes=%d\n",
                                                  (long long) layer, nt, im.nact_multi_n.size(), im.nact_multi_act.size(), (int) cpu::kNativeActBytes);
    auto BLX = [&](int32_t e) { return im.bl[(size_t) im.g.cls(layer, e)]; };   // an expert's blob (the bytes a DMA moves)
    // DS41_PROF_X=1: wall ms per phase, summed over calls, printed every 640 calls (16 passes x 40 layers)
    // DS41_PROF_X=2: count only verify/decode-sized calls (nt <= 8) - a prompt's wide calls swamp the averages
    static const int xprof_mode = std::getenv("DS41_PROF_X") ? std::atoi(std::getenv("DS41_PROF_X")) : 0;
    const bool xprof = xprof_mode == 1 || (xprof_mode >= 2 && nt <= 8);
    static double xp[8] = {};
    static double xpool0[3] = {};
    static int64_t xpool_b0 = 0;
    static long xp_n = 0, xp_nu = 0, xp_cpu = 0, xp_file = 0;
    double xt = xprof ? now_ms() : 0;
    auto xmark = [&](int i) { if (xprof) { const double t = now_ms(); xp[i] += t - xt; xt = t; } };

    // ---- distinct experts, first-seen order (entries keep their routing index j = t*K + k) ----
    int32_t ue[kMaxEnt], ent_u[kMaxEnt];
    int nu = 0;
    for (int j = 0; j < NE; ++j) {
        int u = -1;
        for (int i = 0; i < nu && u < 0; ++i)
            if (ue[i] == ids[j]) u = i;
        if (u < 0) { u = nu; ue[nu++] = ids[j]; }
        ent_u[j] = u;
    }
    // ---- classify: resident slot / prefetch staging / miss ----
    // FILEG: a file-tier miss read to pinned staging, run on the card; REMOTE: held by the STRATA_DS41_REMOTE helper
    enum { HIT = 0, PCIE = 1, CPU = 2, FILEG = 3, REMOTE = 4 };
    int cls[kMaxEnt];
    bool from_pf[kMaxEnt] = {};   // a hit served out of a prefetch slot (prefetch_multi) - LRU-admitted below
    unsigned long long dptr[kMaxEnt] = {};
    int32_t miss[kMaxEnt];
    int nmiss = 0, npf = 0;
    for (int u = 0; u < nu; ++u) {
        const int32_t e = ue[u];
        const int32_t sl = (gp.cache && !im.cfg.no_cache) ? gp.cache->slot_of(layer, e) : -1;
        int pf_at = -1;
        for (int j = 0; j < im.pf_n && sl < 0; ++j)
            if (im.pf_e[j] == e) pf_at = j;
        if (sl >= 0) { cls[u] = HIT; dptr[u] = (unsigned long long) gp.cache->device_slot(sl); }
        else if (pf_at >= 0) { cls[u] = HIT; from_pf[u] = true; dptr[u] = (unsigned long long) gp.d_pf + (size_t) pf_at * (size_t) B; ++npf; }
        else if (gp.helper && gp.helper->s->holds[(size_t) (layer * im.g.n_experts + e)]) cls[u] = REMOTE;
        else { cls[u] = CPU; miss[nmiss++] = u; }
    }
    // ---- STRATA_GPU_TIER_STATS: would the device plan (the snapshot taken behind the router) take this call, and does
    // it agree with the classification just made?  Measurement only: nothing below reads these. ----
    int gts_take = -1;   // -1 off, 0 the host path, 1 the device plan would serve the whole call
    if (im.gts) {
        GpuTierShadow& S = *im.gts;
        GpuTierShadow::Win& Wn = S.w;
        ++Wn.calls;
        ++Wn.rows[std::min(nt, 8) - 1];
        const bool snapped = S.snap_layer == layer;
        bool hit = true, hit_pf = true, dev = snapped, agree = true;
        for (int u = 0; u < nu; ++u) {
            const bool vram = cls[u] == HIT && !from_pf[u];   // the host's own classification: a VRAM-cache hit
            hit = hit && vram;
            hit_pf = hit_pf && cls[u] == HIT;
            const unsigned long long sp = snapped ? S.snap[(size_t) ue[u]] : 0ull;
            if (snapped && ((sp != 0ull) != vram || (vram && sp != dptr[u]))) agree = false;   // resident or not, or another slot
            dev = dev && sp != 0ull;
        }
        if (snapped && !agree) ++Wn.mismatch;
        Wn.host_hit += hit;
        Wn.host_hit_pf += hit_pf;
        int why = -1;
        if (S.snap_layer != layer || !S.snap_ok) why = 0;
        else if (!out_dev) why = 1;
        else if (pass_split_fixed_mode() >= 2 || (pass_split_fixed_mode() == 1 && im.prompt_pass)) why = 2;
        else if (gp.helper) why = 3;
        else if ((im.defer && im.defer->pending) || (std::getenv("STRATA_DEFER_MULTI") && std::getenv("STRATA_DEFER"))) why = 4;
        else if (cpu::cpu_q8_1_on()) why = 5;
        else if (!gp.cache || im.cfg.no_cache) why = 6;
        if (why >= 0) { ++Wn.refused; ++Wn.why[why]; gts_take = 0; }
        else gts_take = dev && agree ? 1 : 0;
        if (gts_take == 1) { ++Wn.dev; ++Wn.rows_dev[std::min(nt, 8) - 1]; }
        S.snap_layer = -1;   // one call per snapshot
    }
    // ---- STRATA_DS41_REMOTE: the helper's entries go out now and come back before the sum, so its round trip runs
    // under this call's own launches.  Entry i of the request is routing index rrow[i]. ----
    int32_t rrow[kMaxEnt];
    int nr = 0;
    if (gp.helper) {
        Ds41RemoteShm& RS = *gp.helper->s;
        for (int j = 0; j < NE; ++j)
            if (cls[ent_u[j]] == REMOTE && w[j] != 0.0f) {
                RS.ent_expert[nr] = ids[j];
                RS.ent_tok[nr] = j / (int) K;
                rrow[nr++] = j;
            }
        // the card's misses (all CPU-class here; the PCIe share is picked below) as hints: the helper admits the ones
        // that recur (ds41_helper's dynamic slots)
        int64_t hw = RS.hint_w.load(std::memory_order_relaxed);
        for (int u = 0; u < nu; ++u)
            if (cls[u] == CPU) RS.hint_le[(size_t) (hw++ % Ds41RemoteShm::kHint)] = (int32_t) (layer * im.g.n_experts + ue[u]);
        RS.hint_w.store(hw, std::memory_order_release);
        if (nr > 0) {
            std::memcpy(RS.x, x_host, (size_t) nt * (size_t) H * 4);
            RS.layer = (int32_t) layer;
            RS.nt = nt;
            RS.n_ent = nr;
            RS.req.store(++gp.helper->n, std::memory_order_release);
            gp.helper->map.signal();   // the helper blocks on it when idle
        }
    }
    // ---- STRATA_PASS_SPLIT_FIXED: GPU or CPU by routing only.  Each distinct expert's
    // side is fixed_gpu_side(layer, expert): a GPU-side expert runs on the card - from its VRAM slot or prefetch slot
    // if it has one, else DMA'd from the arena (pinned or pageable, as STRATA_MULTI_PAGEABLE=1) or read from the file
    // tier (FILEG, at most kMaxFg a call - beyond that the pool) - and a CPU-side expert runs in the pool even when
    // it is resident.  So the same prompt computes each expert on the same side whatever the cache, the prefetch,
    // the dither carry or the recency state hold.  Placement only, not the routing.  Off: the classification above. ----
    const int fixed_mode = pass_split_fixed_mode();
    const bool fixed = fixed_mode >= 2 || (fixed_mode == 1 && im.prompt_pass);
    bool cpu_res[kMaxEnt] = {};   // a VRAM / prefetch hit the fixed split computes in the pool (bookkeeping: as before)
    bool gpu_des[kMaxEnt] = {};   // the fixed split's GPU side
    bool vm0[kMaxEnt] = {};       // the vram_lru miss flag of the classification above (cls != HIT || from_pf)
    if (fixed) {
        if (!im.fixed_snap) {   // the GPU side's seed set: VRAM residency at the launch's first fixed-split call
            im.fixed_snap = true;
            if (gp.cache && !im.cfg.no_cache) {
                const int64_t NX = im.g.n_experts;
                im.fixed_res.assign((size_t) (im.g.n_layers * NX), 0);
                int64_t nres = 0;
                for (int64_t l = 0; l < im.g.n_layers; ++l)
                    for (int64_t e = 0; e < NX; ++e)
                        if (gp.cache->slot_of(l, e) >= 0) { im.fixed_res[(size_t) (l * NX + e)] = 1; ++nres; }
                std::fprintf(stderr, "ds41_moe: STRATA_PASS_SPLIT_FIXED=%d: GPU side = %lld seed-resident experts%s\n", fixed_mode,
                             (long long) nres, std::getenv("STRATA_PASS_GPU_FRAC") ? " + the STRATA_PASS_GPU_FRAC hash share" : "");
            } else {
                std::fprintf(stderr, "ds41_moe: STRATA_PASS_SPLIT_FIXED=%d: no VRAM cache - GPU side = the STRATA_PASS_GPU_FRAC hash share only\n",
                             fixed_mode);
            }
        }
        nmiss = 0;
        for (int u = 0; u < nu; ++u) {
            vm0[u] = cls[u] != HIT || from_pf[u];
            if (cls[u] == REMOTE) continue;
            gpu_des[u] = fixed_gpu_side(im, layer, ue[u]);
            if (cls[u] == HIT) {
                if (!gpu_des[u]) {
                    cpu_res[u] = true;
                    if (from_pf[u]) { from_pf[u] = false; --npf; }
                    cls[u] = CPU;
                }
            } else if (gpu_des[u] && gp.arena.ptr(layer, ue[u])) {
                cls[u] = PCIE;   // dma_ok's pinned-only rule does not apply: the side must not depend on the arena's pin
            }
        }
    }
    // ---- the PCIe share of the distinct misses (same budget rule as gpu_run) ----
    int np = 0;
    if (!fixed) {
        int eligible = 0;
        for (int i = 0; i < nmiss; ++i)
            if (gp.arena.dma_ok(layer, ue[miss[i]], true)) ++eligible;
        // D3's OWN PCIe share (STRATA_TIER_BATCH_PCIE, default 1 = every arena miss over PCIe): the pool's cost per
        // expert grows with the pass's token count (it computes every routed token) while a DMA does not, and the
        // pool runs serially after the card's launches - measured (DS41_PROF_X): pool ~2 ms per expert, the critical
        // path of the whole pass.  --pcie (cfg.pcie_frac) stays the single-token decode's knob; this one is
        // --tier-batch-pcie (cfg.tier_batch_pcie), which also governs every DSpark/serve decode and verify call.
        static const double d3_env = std::getenv("STRATA_TIER_BATCH_PCIE") ? std::atof(std::getenv("STRATA_TIER_BATCH_PCIE")) : 1.0;
        const double d3_frac = im.cfg.tier_batch_pcie >= 0.0 ? std::min(1.0, im.cfg.tier_batch_pcie) : d3_env;
        int budget;
        if (im.cfg.dither) {
            const double want = (double) eligible * d3_frac + im.pcie_carry;
            budget = (int) std::floor(want);
            im.pcie_carry = want - budget;
        } else {
            budget = (int) std::lround((double) eligible * d3_frac);
        }
        budget = std::min(budget, kMaxEnt);   // the PCIe site streams through the d_stage slots in waves
        // STRATA_TIER_LOAD_FIRST=1 (budget short of the eligible misses): the misses routed by the MOST of the pass's
        // tokens cross PCIe first (a DMA costs the same for 1 row or 5, the pool's cost grows with every row - Apex,
        // arXiv 2610.23006, "load-aware assignment"); ties keep the recency order below.  Placement only: exact.
        static const bool load_first = std::getenv("STRATA_TIER_LOAD_FIRST") && std::getenv("STRATA_TIER_LOAD_FIRST")[0] == '1';
        if (load_first && budget < eligible && nmiss > 1) {
            int rows[kMaxEnt] = {};
            for (int j = 0; j < NE; ++j) ++rows[ent_u[j]];
            // stable by load, newest-first within a load (the order the loops below walk: miss[nmiss - 1 - i])
            std::stable_sort(miss, miss + nmiss, [&](int32_t a, int32_t b) { return rows[a] < rows[b]; });
        }
        // q* (budget short of the eligible misses): the RECURRING misses cross PCIe first - missed again inside the
        // vram_lru admission window, so the DMA also admits them to VRAM - and the one-offs go to the CPU pool
        // (FreeToken's BY_RECENCY rule; the admission filter is our recency signal).  STRATA_TIER_QSTAR_RECENCY=0: the
        // old order (the last-seen misses first).
        static const bool qs_recency = !(std::getenv("STRATA_TIER_QSTAR_RECENCY") && std::getenv("STRATA_TIER_QSTAR_RECENCY")[0] == '0');
        if (qs_recency && !load_first && budget < eligible && !im.vmiss.empty() && !im.lcalls.empty()) {
            static const int64_t win = std::getenv("STRATA_LRU_WIN") ? std::atoll(std::getenv("STRATA_LRU_WIN")) : 4;
            const int64_t lc_next = im.lcalls[(size_t) layer] + 1;
            for (int pass = 0; pass < 2 && np < budget; ++pass)
                for (int i = 0; i < nmiss && np < budget; ++i) {
                    const int u = miss[nmiss - 1 - i];
                    if (cls[u] == PCIE || !gp.arena.dma_ok(layer, ue[u], true)) continue;
                    const int64_t m = im.vmiss[(size_t) (layer * im.g.n_experts + ue[u])];
                    const bool recurring = m >= 0 && lc_next - m <= win;
                    if (recurring == (pass == 0)) { cls[u] = PCIE; ++np; }
                }
        } else {
            for (int i = 0; i < nmiss && np < budget; ++i) {
                const int u = miss[nmiss - 1 - i];
                if (gp.arena.dma_ok(layer, ue[u], true)) { cls[u] = PCIE; ++np; }
            }
        }
    }
    // ---- file-tier misses (in neither VRAM nor the arena) ON THE CARD: read in parallel (8 threads, split
    // blobs) into pinned h_fstage WHILE the hit kernels are launched and run, then DMA'd behind the PCIe share and
    // run in its grouped launch.  They used to be acquire()'d one at a time on the critical path before the pool
    // (DS41_PROF_X: 1.6 ms of a 2.9 ms call).  STRATA_FILE_GPU=0: the pool computes them (the old path).
    static const bool file_gpu = !(std::getenv("STRATA_FILE_GPU") && std::getenv("STRATA_FILE_GPU")[0] == '0');
    int fg_u[kMaxFg], nfg = 0;
    if (file_gpu) {
        for (int u = 0; u < nu; ++u)
            if (cls[u] == CPU && !gp.arena.ptr(layer, ue[u]) && nfg < kMaxFg && (!fixed || gpu_des[u])) { cls[u] = FILEG; fg_u[nfg++] = u; }   // h_fstage: kMaxFg blobs
    }
    // arena_adapt (as gpu_run): every lookup is a use; each FILEG blob is read STRAIGHT into the arena slot of the
    // layer's least-recently-used arena expert not routed now (its slot big enough) - the DMA then sources it there,
    // and the slot changes hands at the end of the call.  The arena is pinned, so the DMA is the same as from
    // h_fstage.  No copy of this call writes a victim slot: the vram_lru demotions D2H into the slot of an expert
    // routed NOW (never a victim), and FILEG experts are not LRU-admitted.
    const bool adapt = im.cfg.arena_adapt && gp.arena.base;
    const uint8_t* fg_src[kMaxFg];
    int32_t fg_vic[kMaxFg];
    if (im.cfg.arena_adapt) {
        const int64_t NXA = im.g.n_experts;
        if (im.last_use.empty()) im.last_use.assign((size_t) (im.g.n_layers * NXA), -1);
        ++im.tick;
        for (int u = 0; u < nu; ++u) im.last_use[(size_t) (layer * NXA + ue[u])] = im.tick;
    }
    if (nfg > 0) fstage_ensure(gp, (size_t) kMaxFg * (size_t) B);
    bool any_vic = false;
    // a blob a spec_read (STRATA_D3_SPEC) already brought in sits in the stash: the DMA sources it there, and under
    // arena_adapt it is copied into its victim slot after the DMAs are queued (fg_copy); the rest are read now
    uint8_t* fg_copy[kMaxFg] = {};
    int fread_b[kMaxFg], nfr = 0;
    for (int b = 0; b < nfg; ++b) {
        fg_vic[b] = adapt ? arena_victim(im, layer, (uint64_t) BLX(ue[fg_u[b]]), fg_vic, b) : -1;
        uint8_t* vslot = fg_vic[b] >= 0
            ? (uint8_t*) gp.arena.base + (size_t) gp.arena.off[(size_t) gp.arena.slot_of[(size_t) (layer * im.g.n_experts + fg_vic[b])]]
            : nullptr;
        const uint8_t* stashed = gp.spec ? gp.spec->take(layer, ue[fg_u[b]], im.run_seq) : nullptr;
        if (stashed) {
            ++im.st.spec_hits;
            fg_src[b] = stashed;
            fg_copy[b] = vslot;
        } else {
            fg_src[b] = vslot ? vslot : gp.h_fstage + (size_t) b * (size_t) B;
            fread_b[nfr++] = b;
        }
        any_vic = any_vic || fg_vic[b] >= 0;
    }
    if (im.trace) {   // trace_open: 'C' layer nt nu, then per distinct expert {expert, first row, class, from_pf}
        int32_t rec[4 + 4 * kMaxEnt];
        int n = 0;
        rec[n++] = 'C'; rec[n++] = (int32_t) layer; rec[n++] = nt; rec[n++] = nu;
        for (int u = 0; u < nu; ++u) {
            int first = 0;
            while (first < NE && ent_u[first] != u) ++first;
            rec[n++] = ue[u]; rec[n++] = first / (int) K; rec[n++] = cls[u]; rec[n++] = from_pf[u] ? 1 : 0;
        }
        std::fwrite(rec, 4, (size_t) n, im.trace);
        // 'D' nt K, then nt*K expert ids row-major: which ROW routes which expert, for the draft-row
        // questions (GAMEPLAN A5: what the trailing rows alone cost) that the per-expert 'C' record cannot answer
        const int32_t dh[3] = { 'D', nt, (int32_t) K };
        std::fwrite(dh, 4, 3, im.trace);
        std::fwrite(ids, 4, (size_t) NE, im.trace);
    }
    if (any_vic) {   // nothing still in flight from an EARLIER call (a gpu_run decode skips its layer sync) reads or
                     // writes a victim slot while the reader threads below fill it from the CPU
        if (gp.s_pf) ck(cudaStreamSynchronize(gp.s_pf), "d3 arena-adapt pf sync");
        idle_arena_sync(im, layer);   // STRATA_IDLE_PREFETCH: its chunks in flight too
        ck(cudaStreamSynchronize(gp.s), "d3 arena-adapt sync");
        if (gp.s_dc) ck(cudaStreamSynchronize(gp.s_dc), "d3 arena-adapt dc sync");
        if (gp.s_dn) ck(cudaStreamSynchronize(gp.s_dn), "d3 arena-adapt dn sync");   // idle between calls; cheap
    }
    const double tfg = nfg > 0 ? now_ms() : 0;
    // STRATA_FG_PART_DMA=1 (Maya #570): a read blob's parts are DMA'd as they come home (the parts home so
    // far in one copy each run) instead of the whole blob after the pool's last part - the copy overlaps the rest of
    // the read, and the arena misses queued ahead of a file-tier one no longer wait for every read of the call.  The
    // same bytes into the same slot, in the same launches: exact.
    static const bool part_dma = std::getenv("STRATA_FG_PART_DMA") && std::getenv("STRATA_FG_PART_DMA")[0] == '1';
    int fg_parts = 0;
    int fg_ri[kMaxFg];   // blob b -> its index among the read blobs (-1 = stashed: nothing to wait for)
    std::atomic<int>* fg_pd = nullptr;   // [nfr * fg_parts] part home, then [nfr] parts home per read blob
    if (nfr > 0) {
        if (!gp.rpool) gp.rpool = std::make_unique<ReadPool>();
        // STRATA_D3_PARTS: a call's read budget in parts (default 32 = the readers, split over its blobs)
        static const int d3_parts = std::getenv("STRATA_D3_PARTS") ? std::max(1, std::atoi(std::getenv("STRATA_D3_PARTS"))) : 32;
        const int parts = std::max(1, std::min(d3_parts, d3_parts / nfr));
        uint64_t lo, hi;
        if (part_dma && parts <= 64 && im.blobs->part_range(layer, ue[fg_u[fread_b[0]]], 0, parts, lo, hi)) {
            const size_t need = (size_t) nfr * (size_t) (parts + 1);
            if (gp.fg_pd_n < need) {
                gp.fg_pd.reset(new std::atomic<int>[need]);
                gp.fg_pd_n = need;
            }
            fg_pd = gp.fg_pd.get();
            for (size_t i = 0; i < need; ++i) fg_pd[i].store(0, std::memory_order_relaxed);
            fg_parts = parts;
            for (int b = 0; b < nfg; ++b) fg_ri[b] = -1;
            for (int i = 0; i < nfr; ++i) fg_ri[fread_b[i]] = i;
        }
        gp.rpool->start((size_t) nfr * (size_t) parts, [&, parts](size_t r) {
            const int b = fread_b[r / (size_t) parts];
            im.blobs->read_part(layer, ue[fg_u[b]], (int) (r % (size_t) parts), parts, (uint8_t*) fg_src[b]);
            if (fg_pd) {
                std::atomic<int>& home = fg_pd[(size_t) nfr * (size_t) parts + r / (size_t) parts];
                fg_pd[r].store(1, std::memory_order_release);
                home.fetch_add(1, std::memory_order_release);
                home.notify_one();
            }
        });
    }
    xmark(0);
    // STRATA_D3_DMA_STREAM: the cross-call barrier.  Older work still queued on `s` (a gpu_run decode that skipped its
    // layer sync, its FILEG staging, ...) may read d_stage or the victim / arena slots this call's copies write: the
    // copy stream waits for all of it ONCE here, so this call's copies overlap only this call's own work below.
    const bool dn = gp.s_dn != nullptr;
    const cudaStream_t cs = dn ? gp.s_dn : gp.s;   // the PCIe site's copies
    // STRATA_D3_DMA_EARLY=1 (default off; needs STRATA_D3_DMA_STREAM): the demand misses' copies leave the host FIRST.
    // The legacy order queues them only after x, the resident-hit launches (one metadata upload + kernel per class),
    // the prefetch LRU copies and - with file-tier misses - after every NVMe read of the call, and the PCIe site's
    // launches each upload their metadata behind the DMA they wait for (measured: 33 small H2D a pass gated so).
    // Here the call is PLANNED first by the very same code (launch_site / pf_lru in record mode: every class, group,
    // staging slot, LRU victim and demotion decided as before, in the same order), then issued: every launch's
    // metadata in ONE upload and x (both ahead of the big copies on the one H2D engine), the barrier, every arena-miss
    // copy at once on s_dn (flushed), and only then quantize, the hit kernels, the prefetch LRU copies, the file-tier
    // copies (after their reads) and the PCIe-site kernels, each waiting for an event recorded right after its OWN
    // copies.  The same kernels on the same groups, pointers and bytes: exact.  Planned only when the call's staging
    // copies fit both banks (no bank is reused inside the call, so no reuse wait is needed) and no part-wise file DMA
    // (STRATA_FG_PART_DMA) is on; otherwise the legacy path below.
    static const bool early_env = std::getenv("STRATA_D3_DMA_EARLY") && std::getenv("STRATA_D3_DMA_EARLY")[0] == '1';
    const bool early = early_env && dn && !fg_pd && np + nfg > 0 && np + nfg <= 2 * gp.d3_bank;
    if (dn && !early) {
        ck(cudaEventRecord(gp.dn_ev[0], gp.s), "d3 dn barrier record");
        ck(cudaStreamWaitEvent(gp.s_dn, gp.dn_ev[0], 0), "d3 dn barrier wait");
    }
    // ---- activations: q8_1 rows for the card (one per token); the pool's per-class quant runs with its jobs ----
    if (!early) {   // (STRATA_D3_DMA_EARLY: issued with the plan below)
        dtr_router_b(im);   // STRATA_DMA_TRACE: the call's first submission
        std::memcpy(gp.h_x, x_host, (size_t) nt * (size_t) H * 4);
        ck(cudaMemcpyAsync(gp.d_x, gp.h_x, (size_t) nt * (size_t) H * 4, cudaMemcpyHostToDevice, gp.s), "x h2d");
        // STRATA_CPU_Q8_1: the host quantizer's bytes - the same the pool's native_quant_act writes for a Q8_K-activation
        // class (an EXL3 / Q2_0 / Q8_0-activation pool class reads its own type; the card reads these either way)
        if (cpu::cpu_q8_1_on()) upload_q8_1_rows(gp, gp.h_x, H, nt);
        else quantize_rows_q8_1((const float*) gp.d_x, gp.d_xq, H, nt, gp.s);   // > 8 rows: 8 per quantizer call
    }
    // STRATA_D3_PF_SPLIT=1 (default off): only the hits served from a prefetch slot wait for the prefetch DMAs - the
    // resident hits launch first (launch_site(HIT) below runs them in two groups).  Same kernels per expert: exact.
    static const bool pf_split = std::getenv("STRATA_D3_PF_SPLIT") && std::getenv("STRATA_D3_PF_SPLIT")[0] == '1';
    if (npf > 0 && !pf_split && !early) {
        dtr_pair(im, gp.s, gp.s_pf, 0);
        ck(cudaStreamWaitEvent(gp.s, gp.ev_pf, 0), "wait prefetch");
    }
    xmark(1);
    // ---- the CPU share: STRATA_DEFER_MULTI's choice, then the pool's jobs (one per distinct CPU expert) ----
    // STRATA_CPU_SHARE_FIRST=1 (after Basalt b3ffc0021, +1.2% there): they are built here and the pool's
    // gate/up phase is published BEFORE the card's launches below, so the workers compute while this thread spends
    // its time launching; the join (and the down phase) stays where the pool ran.  Exact: the jobs read only this
    // call's activation copy (h_x, set above), the CPU experts' arena / ftmp blobs and the routing - none of which the
    // launches write (their copies touch d_stage, VRAM slots, and the arena slots of PCIe / unrouted experts) - and
    // the pool's tasks, row ranges and kernels are the same.  Default off: the old order.
    static const bool cpu_first = std::getenv("STRATA_CPU_SHARE_FIRST") && std::getenv("STRATA_CPU_SHARE_FIRST")[0] == '1';
    bool dfu[kMaxEnt] = {};
    int mdj[DeferWork::kMaxJ], mnj = 0, mne = 0;
    int nj = 0, ns = 0;   // ns: the distinct CPU experts so far (acquire's staging slot; a split job shares its blob)
    auto cpu_jobs = [&] {
        // STRATA_DEFER=N with STRATA_DEFER_MULTI=1 (DeferWork): in a multi-row pass, the CPU misses of lowest weight - at most N
        // deferred entries per token, arena-held, each routed by <= cpu::MAXT of the pass's rows - leave this layer's pool
        // batch and sum and run in the background; the next layer's call adds them to the same rows' sums
        static const int mdefer_n = [] {
            const char* m = std::getenv("STRATA_DEFER_MULTI");
            const char* v = std::getenv("STRATA_DEFER");
            return (m && m[0] == '1' && v) ? std::max(0, std::min(4, std::atoi(v))) : 0;
        }();
        if (mdefer_n > 0 && out_dev && x_host && layer + 1 < im.g.n_layers && nt <= kMaxTok) {
            int cnt_t[kMaxTok] = {};
            std::pair<float, int> ord[kMaxEnt];
            int nca = 0;
            for (int u = 0; u < nu; ++u) {
                if (cls[u] != CPU || !gp.arena.ptr(layer, ue[u])) continue;
                int ne_u = 0;
                float mx = 0.0f;
                for (int j = 0; j < NE; ++j)
                    if (ent_u[j] == u) { ++ne_u; mx = std::max(mx, w[j]); }
                if (ne_u > 0 && ne_u <= cpu::MAXT) ord[nca++] = { mx, u };
            }
            std::sort(ord, ord + nca);
            for (int i = 0; i < nca && mnj < DeferWork::kMaxJ; ++i) {
                const int u = ord[i].second;
                bool ok = true;
                int ne_u = 0;
                for (int j = 0; j < NE; ++j)
                    if (ent_u[j] == u) { ++ne_u; ok = ok && cnt_t[j / (int) K] < mdefer_n; }
                // the next call (same nt) adds them as d_parts rows / weights past its NE routing indices
                if (!ok || mne + ne_u > std::min(DeferWork::kMaxE, kMaxEnt - NE)) continue;
                for (int j = 0; j < NE; ++j)
                    if (ent_u[j] == u) ++cnt_t[j / (int) K];
                dfu[u] = true;
                mdj[mnj++] = u;
                mne += ne_u;
            }
            if (mnj > 0 && !im.defer) {
                const char* dt = std::getenv("STRATA_DEFER_THREADS");
                im.defer.reset(new DeferWork(H, dt ? std::max(1, std::atoi(dt)) : 4));
            }
        }
        // ---- the pool on the CPU misses: one job per distinct expert (split into jobs of <= cpu::MAXT tokens, kJobSplit),
        // its class's fmt + per-(token,class) quant ----
        { int nc = 0; for (int u = 0; u < nu; ++u) nc += cls[u] == CPU; reserve_ftmp(im, nc); }
        if ((int) im.jobs.size() < nu * kJobSplit) im.jobs.resize((size_t) nu * kJobSplit);
        std::vector<char> act_done(im.nact_multi_act.size() * (size_t) kMaxTok, 0);
        bool q2_done[kMaxTok] = {};   // a Q2_0-class job reads the token's ActQ (act_quant_any), not a native act slot
        for (int u = 0; u < nu; ++u) {
            if (cls[u] != CPU || dfu[u]) continue;
            const cpu::NativeFmt& fc = im.fl[(size_t) im.g.cls(layer, ue[u])];
            bool from_file = false;
            const uint8_t* blob = acquire(im, layer, ue[u], ns++, &from_file);
            cpu::ExpertJobMulti* jb = nullptr;
            for (int j = 0; j < NE; ++j) {
                if (ent_u[j] != u) continue;
                if (!jb || jb->nt == cpu::MAXT) {   // a new job: the first slice, or the previous one is full
                    jb = &im.jobs[(size_t) nj++];
                    jb->blob = blob;
                    jb->nt = 0;
                    jb->fmt = &fc;
                    for (int t = 0; t < cpu::MAXT; ++t) { jb->nact[t] = nullptr; jb->out[t] = nullptr; jb->act[t] = nullptr; }
                }
                const int tt = j / (int) K;
                if (cpu::q2_native_kernels(fc.gu_type)) {
                    if (!q2_done[tt]) { cpu::act_quant_any(gp.h_x + (size_t) tt * H, (int) fc.n_embd, im.actq_n[(size_t) tt]); q2_done[tt] = true; }
                    jb->act[jb->nt] = &im.actq_n[(size_t) tt];
                } else {
                    uint8_t* slot = nact_slot_n(im, tt, fc.gu_act);
                    const size_t ai = (size_t) tt * im.nact_multi_act.size() + (size_t) std::max(0, nact_act_idx(im, fc.gu_act));
                    if (!act_done[ai]) {
                        cpu::native_quant_act(fc, gp.h_x + (size_t) tt * H, slot);
                        act_done[ai] = 1;
                    }
                    jb->nact[jb->nt] = slot;
                }
                jb->out[jb->nt] = im.parts_n.data() + (size_t) j * (size_t) H;
                ++jb->nt;
            }
        }
    };
    bool cpu_started = false;
    double cpu_c0 = 0;
    if (cpu_first) {
        cpu_jobs();
        if (nj > 0) {
            if (im.l3warm) im.l3warm->halt();   // STRATA_D3_L3WARM: as below, the warming stops before the pool runs
            cpu_c0 = now_ms();
            im.pool->start_split_multi_native(im.fl[(size_t) im.g.cls(layer, ue[0])], im.jobs.data(), nj);
            cpu_started = true;
        }
    }
    // ---- one grouped launch per (site, class); groups = distinct experts, entries = the tokens routing to them ----
    // ---- vram_lru, as gpu_run: a PCIe miss that passes the admission filter (it also missed in one of the layer's
    // last kLruWin calls) is DMA'd straight into the slot of the layer's least-recently-used same-class resident
    // expert not routed by this pass - the kernel reads it there and it stays resident.  A victim with no arena copy
    // is demoted into the arena slot the incoming expert vacates.  Without this the pass never admitted anything
    // (the old admission was off for mixed blob sizes - every DS4 model) and the hit rate decayed over a run
    // (DS41_PROF_X: sum+sync 1.44 -> 1.67 ms/call over 256 tokens). ----
    const bool lru = im.cfg.vram_lru && gp.cache && !im.cfg.no_cache;
    const int64_t NXL = im.g.n_experts;
    static const int64_t kLruWin = std::getenv("STRATA_LRU_WIN") ? std::atoll(std::getenv("STRATA_LRU_WIN")) : 4;   // admission window (calls)
    int64_t lc = 0;
    int32_t lru_new[kMaxEnt], lru_old[kMaxEnt], lru_dem[kMaxEnt];
    int n_lru = 0;
    auto arena_slot = [&](int32_t e) { return gp.arena.base ? gp.arena.slot_of[(size_t) (layer * NXL + e)] : -1; };
    auto admit_ok = [&](int32_t e) { const int64_t m = im.vmiss[(size_t) (layer * NXL + e)]; return m >= 0 && lc - m <= kLruWin; };
    auto lru_victim = [&](int32_t incoming) -> int32_t {
        int32_t v = -1;
        int64_t best = INT64_MAX;
        const int ci = im.g.cls(layer, incoming);
        for (int64_t e = 0; e < NXL; ++e) {
            if (gp.cache->slot_of(layer, e) < 0 || im.g.cls(layer, e) != ci) continue;   // same class = same slot size
            const int64_t u = im.vlast[(size_t) (layer * NXL + e)];
            if (u >= im.tick) continue;   // routed by this pass, or already taken by it
            if (u < best) { best = u; v = (int32_t) e; }
        }
        return v;
    };
    if (lru) {
        if (!im.cfg.arena_adapt) ++im.tick;
        if (im.vlast.empty()) im.vlast.assign((size_t) (im.g.n_layers * NXL), -1);
        if (im.vmiss.empty()) im.vmiss.assign((size_t) (im.g.n_layers * NXL), -1);
        if (im.lcalls.empty()) im.lcalls.assign((size_t) im.g.n_layers, 0);
        lc = ++im.lcalls[(size_t) layer];
        for (int u = 0; u < nu; ++u) im.vlast[(size_t) (layer * NXL + ue[u])] = im.tick;
    }
    // The launches' metadata goes into the pinned h_meta block at monotonic offsets (never reused within this call;
    // the call ends with a stream sync, so the next call can start over) and up in ONE async copy per launch - it was
    // five pageable cudaMemcpyAsync per launch, each staged synchronously by the driver.  Offsets [0, kMetaW) hold the
    // pass's routing weights (the out_dev sum below).
    constexpr size_t kMetaW = 1024;
    size_t meta_at = kMetaW;
    auto al16 = [](size_t x) { return (x + 15) & ~(size_t) 15; };
    // STRATA_D3_DMA_EARLY's plan (record mode, `early`): launch_group / pcie_launch / launch_site / pf_lru decide exactly
    // as below but record their launches (metadata already in h_meta) and copies instead of issuing them.  A PCIe-site
    // copy is tagged with the PCIe launch that follows it (the launch whose wave it belongs to).
    struct ECopy { void* dst; const void* src; size_t n; cudaMemcpyKind k; bool fg; int launch; };
    struct ELaunch { int c, ng; size_t ne, o_ptr, o_st, o_ng, o_dst, o_tok; int kind; };   // kind: 0 hit, 1 prefetched hit (PF_SPLIT), 2 PCIe site
    std::vector<ECopy> e_cp, e_gs;   // the PCIe site's copies (s_dn) / the prefetch LRU copies (s)
    std::vector<ELaunch> e_ln;
    int e_kind = 0, e_npl = 0;       // the kind launch_group records; PCIe launches recorded so far
    auto launch_group = [&](int c, const std::vector<unsigned long long>& ptr, std::vector<int32_t>& start,
                            const std::vector<int32_t>& dst, const std::vector<int32_t>& tok) {
        const int ng = (int) ptr.size();
        if (ng == 0) return;
        start.push_back((int32_t) dst.size());
        const size_t ne = dst.size();
        auto span = [&](size_t at) { return al16(al16(al16(al16(al16(at + 8 * (size_t) ng) + 4 * (size_t) (ng + 1)) + 4) + 4 * ne) + 4 * ne); };
        if (early && span(meta_at) > kMetaBytes) {   // a call's whole plan is < 26 KB (<= 2 nu + 4 launches, NE <= kMaxEnt)
            std::fprintf(stderr, "ds41_moe: STRATA_D3_DMA_EARLY: plan metadata overflow (layer %lld) - impossible, stopping\n", (long long) layer);
            ds41_fatal_exit();
        }
        if (span(meta_at) > kMetaBytes) {   // cannot happen for top-k 6 at kMaxTok 16 (a few KB); wrap behind a sync
            ck(cudaStreamSynchronize(gp.s), "meta wrap");   // every earlier copy out of h_meta is done
            meta_at = kMetaW;
        }
        const size_t o_ptr = meta_at, o_st = al16(o_ptr + 8 * (size_t) ng), o_ng = al16(o_st + 4 * (size_t) (ng + 1)),
                     o_dst = al16(o_ng + 4), o_tok = al16(o_dst + 4 * ne), o_end = al16(o_tok + 4 * ne);
        const int32_t ngv = ng;
        std::memcpy(gp.h_meta + o_ptr, ptr.data(), 8 * (size_t) ng);
        std::memcpy(gp.h_meta + o_st, start.data(), 4 * (size_t) (ng + 1));
        std::memcpy(gp.h_meta + o_ng, &ngv, 4);
        std::memcpy(gp.h_meta + o_dst, dst.data(), 4 * ne);
        std::memcpy(gp.h_meta + o_tok, tok.data(), 4 * ne);
        if (early) {   // record: uploaded with the whole plan, launched in emission
            e_ln.push_back({ c, ng, ne, o_ptr, o_st, o_ng, o_dst, o_tok, e_kind });
            meta_at = o_end;
            return;
        }
        ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + o_ptr, gp.h_meta + o_ptr, o_end - o_ptr, cudaMemcpyHostToDevice, gp.s),
           "grp meta");
        meta_at = o_end;
        uint8_t* dm = (uint8_t*) gp.d_meta;
        strata::kernels::native_expert_grouped(gp.gll[(size_t) c], (const unsigned long long*) (dm + o_ptr),
                                              (const int32_t*) (dm + o_st), (const int32_t*) (dm + o_ng),
                                              (const int32_t*) (dm + o_dst), (const int32_t*) (dm + o_tok), ng,
                                              (int64_t) ne, gp.d_xq, gp.d_scratch, (float*) gp.d_parts, gp.s, ng);
    };
    // ---- one grouped launch per (site, class); groups = distinct experts, entries = the tokens routing to them.
    // The PCIe site (arena misses + FILEG) DMAs into the kMaxParts d_stage slots IN WAVES: when the slots run out
    // mid-class, the group so far is launched and the slots are reused - every copy and kernel is on gp.s, so a
    // copy into a slot queues behind the kernel that reads it.
    // STRATA_D3_DMA_STREAM: the same copies, in the same order, on gp.s_dn into two banks of gp.d3_bank slots.  A wave
    // fills one bank (as above: `si` runs on across classes, and a full bank launches the group so far), then the
    // next wave fills the other bank while this one's kernel runs.  Before each launch `s` waits for the copies
    // issued so far (dn_ev[1]); after it, dn_ev[2 + bank] marks the bank's readers, and the copy stream waits on that
    // before it writes the bank again.  At d3_bank == kMaxParts the waves (and so every launch) are the stream-off
    // ones; only the slot addresses differ. ----
    const int bank_w = dn ? gp.d3_bank : kMaxParts;
    int bank = 0;                           // the bank being filled (dn only; bank 0 = the stream-off slots)
    bool bank_read[2] = {false, false};     // dn_ev[2 + b] is recorded after a kernel of this call that reads bank b
    auto pcie_launch = [&](int c, const std::vector<unsigned long long>& ptr, std::vector<int32_t>& start,
                           const std::vector<int32_t>& dst, const std::vector<int32_t>& tok) {
        if (ptr.empty()) return;
        if (early) {   // record (bank_read stays false: a planned call never writes a bank twice)
            e_kind = 2;
            launch_group(c, ptr, start, dst, tok);
            ++e_npl;
            return;
        }
        if (dn) {   // this wave's bytes (and every earlier PCIe-site copy) are home before its kernels run
            ck(cudaEventRecord(gp.dn_ev[1], gp.s_dn), "d3 dn copies record");
            dtr_pair(im, gp.s, gp.s_dn, 1);
            ck(cudaStreamWaitEvent(gp.s, gp.dn_ev[1], 0), "d3 dn copies wait");
        }
        launch_group(c, ptr, start, dst, tok);
        if (dn) {
            ck(cudaEventRecord(gp.dn_ev[2 + bank], gp.s), "d3 dn bank record");
            bank_read[bank] = true;
        }
    };
    // the PCIe site's copies on `cs` (STRATA_D3_DMA_EARLY's plan: recorded, tagged with the next PCIe launch)
    auto cs_copy = [&](void* to, const void* from, size_t n, cudaMemcpyKind k, bool fg, const char* what) {
        if (early) { e_cp.push_back({ to, from, n, k, fg, e_npl }); return; }
        ck(cudaMemcpyAsync(to, from, n, k, cs), what);
    };
    // STRATA_FG_PART_DMA: read blob `ri` (expert e) into `to` - each run of parts that came home since the last look
    // in one copy (any order: the ranges are disjoint), the last byte range out to BL as the whole-blob copy had it
    double fg_home = tfg;   // when the call's last file-tier part came home (its file_ms)
    auto fg_part_copy = [&](uint8_t* to, const uint8_t* src, int32_t e, int ri, int64_t BL) {
        const int P = fg_parts;
        std::atomic<int>* pd = fg_pd + (size_t) ri * (size_t) P;
        std::atomic<int>& home = fg_pd[(size_t) nfr * (size_t) P + (size_t) ri];
        uint64_t sent = 0;   // bit p: part p copied
        int seen = 0;
        while (seen < P) {
            const int now = home.load(std::memory_order_acquire);
            if (now == seen) {
                home.wait(seen, std::memory_order_acquire);
                continue;
            }
            seen = now;
            for (int p = 0; p < P;) {
                if ((sent >> p & 1) || !pd[p].load(std::memory_order_acquire)) { ++p; continue; }
                int q = p;
                while (q < P && !(sent >> q & 1) && pd[q].load(std::memory_order_acquire)) sent |= 1ull << q++;
                uint64_t lo, hi, lo2, hi2;
                im.blobs->part_range(layer, e, p, P, lo, hi);
                im.blobs->part_range(layer, e, q - 1, P, lo2, hi2);
                if (q == P) hi2 = (uint64_t) BL;
                ck(cudaMemcpyAsync(to + lo, src + lo, (size_t) (hi2 - lo), cudaMemcpyHostToDevice, cs), "pcie part dma");
                p = q;
            }
            wddm_flush(cs);   // WDDM queues copies until something submits them: this one must start now
        }
        fg_home = std::max(fg_home, now_ms());
    };
    auto launch_site = [&](int want, int pf_sel = -1) {   // pf_sel (HIT): 0 resident hits only, 1 prefetched only, -1 both
        bool used[kMaxEnt] = {};
        auto in_site = [&](int u) {
            return (cls[u] == want && (pf_sel < 0 || (int) from_pf[u] == pf_sel)) || (want == PCIE && cls[u] == FILEG);
        };
        int left = 0;
        for (int u = 0; u < nu; ++u) if (in_site(u)) ++left;
        int si = 0;   // the next d_stage slot (of the current bank)
        while (left > 0) {
            int c = -1;
            for (int u = 0; u < nu && c < 0; ++u)
                if (!used[u] && in_site(u)) c = im.g.cls(layer, ue[u]);
            if (c < 0) break;
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start, dst, tok;
            for (int u = 0; u < nu; ++u) {
                if (used[u] || !in_site(u) || im.g.cls(layer, ue[u]) != c) continue;
                used[u] = true; --left;
                if (want == PCIE) {
                    const int32_t e = ue[u];
                    const int64_t BL = BLX(e);
                    const uint8_t* src = gp.arena.ptr(layer, e);
                    int fri = -1;   // STRATA_FG_PART_DMA: its index among the read blobs (its parts land one by one)
                    if (cls[u] == FILEG) {   // its staging (or arena_adapt victim) slot = its index in fg_u
                        int b = 0;
                        while (fg_u[b] != u) ++b;
                        src = fg_src[b];
                        if (fg_pd) fri = fg_ri[b];
                    }
                    // LRU admission (arena-held PCIe misses only, as gpu_run)
                    int32_t v = (lru && cls[u] == PCIE && admit_ok(e)) ? lru_victim(e) : -1;
                    if (v >= 0 && arena_slot(v) < 0 && arena_slot(e) < 0) v = -1;   // nowhere to demote to
                    const bool demote = v >= 0 && arena_slot(v) < 0;
                    if (v < 0 || demote) {   // through a d_stage slot (the kernel reads it there)
                        if (si == bank_w) {   // the slots are all in this wave: launch it, then reuse them
                            pcie_launch(c, ptr, start, dst, tok);
                            ptr.clear(); start.clear(); dst.clear(); tok.clear();
                            si = 0;
                            if (dn) {   // the other bank; its last readers (an earlier wave) must be done first
                                bank ^= 1;
                                if (bank_read[bank]) ck(cudaStreamWaitEvent(gp.s_dn, gp.dn_ev[2 + bank], 0), "d3 dn bank wait");
                            }
                        }
                        uint8_t* to = (uint8_t*) gp.d_stage + (size_t) (bank * bank_w + si) * (size_t) B;
                        if (fri >= 0) fg_part_copy(to, src, e, fri, BL);
                        else cs_copy(to, src, (size_t) BL, cudaMemcpyHostToDevice, cls[u] == FILEG, "pcie dma");
                        dptr[u] = (unsigned long long) to;
                        ++si;
                    }
                    if (v >= 0) {
                        uint8_t* vs = gp.cache->device_slot(gp.cache->slot_of(layer, v));
                        im.vlast[(size_t) (layer * NXL + v)] = im.tick;   // not again in this pass
                        int32_t dem = -1;
                        if (demote) {   // stage holds e; victim -> e's arena slot (D2H after e's H2D read it), stage -> victim slot
                            dem = arena_slot(e);
                            cs_copy((uint8_t*) gp.arena.base + (size_t) gp.arena.off[(size_t) dem], vs, (size_t) BLX(v),
                                    cudaMemcpyDeviceToHost, false, "lru demote");
                            cs_copy(vs, (const void*) dptr[u], (size_t) BL, cudaMemcpyDeviceToDevice, false, "lru stage copy");
                        } else {        // the DMA lands in the victim slot: the kernel reads it there, and it stays
                            cs_copy(vs, src, (size_t) BL, cudaMemcpyHostToDevice, false, "pcie dma");
                            dptr[u] = (unsigned long long) vs;
                        }
                        lru_old[n_lru] = v;
                        lru_dem[n_lru] = dem;
                        lru_new[n_lru++] = e;
                    }
                }
                ptr.push_back(dptr[u]);
                start.push_back((int32_t) dst.size());
                for (int j = 0; j < NE; ++j)
                    if (ent_u[j] == u) { dst.push_back(j); tok.push_back(j / (int) K); }
            }
            if (want == PCIE) pcie_launch(c, ptr, start, dst, tok);
            else launch_group(c, ptr, start, dst, tok);
        }
    };
    // vram_lru, as gpu_run: a prefetched expert the pass used is copied device-to-device into a victim slot (the
    // hits kernel above read the staging copy; this copy only reads it too, and the next prefetch waits for the sync)
    auto gs_copy = [&](void* to, const void* from, size_t n, cudaMemcpyKind k, const char* what) {
        if (early) { e_gs.push_back({ to, from, n, k, false, -1 }); return; }   // STRATA_D3_DMA_EARLY: issued after the hits
        ck(cudaMemcpyAsync(to, from, n, k, gp.s), what);
    };
    auto pf_lru = [&]() {
        if (!(lru && npf > 0)) return;
        for (int u = 0; u < nu; ++u) {
            if (!from_pf[u] || !admit_ok(ue[u])) continue;
            const int32_t e = ue[u], v = lru_victim(e);
            if (v < 0) continue;
            const int32_t sl = gp.cache->slot_of(layer, v);
            int32_t dem = -1;
            if (arena_slot(v) < 0) {   // demote the victim into the arena slot the prefetched expert came from
                dem = arena_slot(e);
                if (dem < 0) continue;
                gs_copy((uint8_t*) gp.arena.base + (size_t) gp.arena.off[(size_t) dem], gp.cache->device_slot(sl),
                        (size_t) BLX(v), cudaMemcpyDeviceToHost, "lru demote");
            }
            gs_copy(gp.cache->device_slot(sl), (const void*) dptr[u], (size_t) BLX(e), cudaMemcpyDeviceToDevice, "lru pf copy");
            im.vlast[(size_t) (layer * NXL + v)] = im.tick;
            lru_old[n_lru] = v; lru_dem[n_lru] = dem; lru_new[n_lru++] = e;
        }
    };
    double t_issue = -1.0;   // STRATA_DMA_TRACE: when the call's demand copies were flushed to the card
    if (!early) {
        if (pf_split && npf > 0) {   // STRATA_D3_PF_SPLIT: the resident hits, then - behind the prefetch DMAs - the prefetched
            launch_site(HIT, 0);
            dtr_pair(im, gp.s, gp.s_pf, 0);
            ck(cudaStreamWaitEvent(gp.s, gp.ev_pf, 0), "wait prefetch");
            launch_site(HIT, 1);
        } else {
            launch_site(HIT);
        }
        pf_lru();
        if (nfg > 0 && !fg_pd) {   // the file-tier blobs must be home before their DMAs are queued
            if (nfr > 0) gp.rpool->wait();
            im.st.file_tier += nfg;
            im.st.file_ms += now_ms() - tfg;
        }
        launch_site(PCIE);
        if (fg_pd) {   // STRATA_FG_PART_DMA: launch_site waited for every part (as it queued its copy); the pool is done
            gp.rpool->wait();
            im.st.file_tier += nfg;
            im.st.file_ms += fg_home - tfg;
        }
        if (dn) {   // belt and braces: `s` has waited on every PCIe-site copy, so the sync that ends this call covers s_dn
            ck(cudaEventRecord(gp.dn_ev[1], gp.s_dn), "d3 dn tail record");
            dtr_pair(im, gp.s, gp.s_dn, 1);
            ck(cudaStreamWaitEvent(gp.s, gp.dn_ev[1], 0), "d3 dn tail wait");
        }
        if (np + nfg > 0 && ds41_dma_trace_on()) t_issue = now_ms();   // queued; they leave with the flush below
    } else {
        // ---- STRATA_D3_DMA_EARLY: the plan - the legacy branch's decisions, in its order, nothing issued ----
        if (pf_split && npf > 0) {
            e_kind = 0;
            launch_site(HIT, 0);
            e_kind = 1;
            launch_site(HIT, 1);
        } else {
            e_kind = 0;
            launch_site(HIT);
        }
        pf_lru();
        launch_site(PCIE);
        // ---- issue 1: every launch's metadata in one upload, then x - both ahead of the big copies on the H2D engine.
        // (The next call rewrites h_meta / h_x only after this call's copies out of them are done: the sum sync / event.)
        dtr_router_b(im);   // STRATA_DMA_TRACE: the call's first submission
        if (meta_at > kMetaW)
            ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + kMetaW, gp.h_meta + kMetaW, meta_at - kMetaW, cudaMemcpyHostToDevice, gp.s),
               "early meta");
        std::memcpy(gp.h_x, x_host, (size_t) nt * (size_t) H * 4);
        ck(cudaMemcpyAsync(gp.d_x, gp.h_x, (size_t) nt * (size_t) H * 4, cudaMemcpyHostToDevice, gp.s), "x h2d");
        // ---- issue 2: the cross-call barrier (as the legacy one: s_dn waits for everything on `s` so far), then every
        // arena-miss copy at once.  A PCIe launch's event is recorded right after its own last copy - after its last
        // file-tier copy when it has one (those go in issue 4, behind their reads).
        ck(cudaEventRecord(gp.dn_ev[0], gp.s), "d3 dn barrier record");
        ck(cudaStreamWaitEvent(gp.s_dn, gp.dn_ev[0], 0), "d3 dn barrier wait");
        constexpr int kEarlyEv = 2 * kMaxParts + 2;   // launches <= staging copies <= 2 * d3_bank <= 2 * kMaxParts
        if (gp.early_ev.empty()) {
            gp.early_ev.assign((size_t) kEarlyEv, nullptr);
            for (cudaEvent_t& ev : gp.early_ev) ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "early dma event");
        }
        if (e_npl > kEarlyEv) {
            std::fprintf(stderr, "ds41_moe: STRATA_D3_DMA_EARLY: %d PCIe launches > %d - impossible, stopping\n", e_npl, kEarlyEv);
            ds41_fatal_exit();
        }
        int last_nf[kEarlyEv], last_fg[kEarlyEv], tr_at[kEarlyEv];
        for (int k = 0; k < kEarlyEv; ++k) last_nf[k] = last_fg[k] = tr_at[k] = -1;
        for (int i = 0; i < (int) e_cp.size(); ++i) (e_cp[(size_t) i].fg ? last_fg : last_nf)[e_cp[(size_t) i].launch] = i;
        auto issue_cp = [&](int i) {
            const ECopy& c = e_cp[(size_t) i];
            ck(cudaMemcpyAsync(c.dst, c.src, c.n, c.k, gp.s_dn), c.fg ? "early file dma" : "early pcie dma");
            const int k = c.launch;
            if (i == (last_fg[k] >= 0 ? last_fg[k] : last_nf[k])) {
                ck(cudaEventRecord(gp.early_ev[(size_t) k], gp.s_dn), "early dma record");
                tr_at[k] = dtr_open(im, gp.s_dn, 1);
            }
        };
        for (int i = 0; i < (int) e_cp.size(); ++i)
            if (!e_cp[(size_t) i].fg) issue_cp(i);
        wddm_flush(gp.s_dn, gp.s);   // the copies start now
        if (ds41_dma_trace_on()) t_issue = now_ms();
        // ---- issue 3: quantize, the hit kernels (behind the prefetch), the prefetch LRU copies ----
        if (cpu::cpu_q8_1_on()) upload_q8_1_rows(gp, gp.h_x, H, nt);   // STRATA_CPU_Q8_1 (as the !early path)
        else quantize_rows_q8_1((const float*) gp.d_x, gp.d_xq, H, nt, gp.s);
        uint8_t* dm = (uint8_t*) gp.d_meta;
        auto emit = [&](const ELaunch& L) {
            strata::kernels::native_expert_grouped(gp.gll[(size_t) L.c], (const unsigned long long*) (dm + L.o_ptr),
                                                  (const int32_t*) (dm + L.o_st), (const int32_t*) (dm + L.o_ng),
                                                  (const int32_t*) (dm + L.o_dst), (const int32_t*) (dm + L.o_tok), L.ng,
                                                  (int64_t) L.ne, gp.d_xq, gp.d_scratch, (float*) gp.d_parts, gp.s, L.ng);
        };
        auto wait_pf = [&]() {
            dtr_pair(im, gp.s, gp.s_pf, 0);
            ck(cudaStreamWaitEvent(gp.s, gp.ev_pf, 0), "wait prefetch");
        };
        if (npf > 0 && !pf_split) wait_pf();
        bool pf_waited = !(pf_split && npf > 0);
        for (const ELaunch& L : e_ln) {
            if (L.kind == 2) continue;
            if (L.kind == 1 && !pf_waited) { wait_pf(); pf_waited = true; }
            emit(L);
        }
        if (!pf_waited) wait_pf();   // (as the legacy PF_SPLIT order: the wait comes even with no prefetched launch)
        for (const ECopy& c : e_gs)
            ck(cudaMemcpyAsync(c.dst, c.src, c.n, c.k, gp.s), c.k == cudaMemcpyDeviceToHost ? "lru demote" : "lru pf copy");
        // ---- issue 4: the file-tier copies, once their reads are home ----
        if (nfg > 0) {
            if (nfr > 0) gp.rpool->wait();
            im.st.file_tier += nfg;
            im.st.file_ms += now_ms() - tfg;
            for (int i = 0; i < (int) e_cp.size(); ++i)
                if (e_cp[(size_t) i].fg) issue_cp(i);
            wddm_flush(gp.s_dn);
        }
        // ---- issue 5: the PCIe-site kernels, each behind its own copies ----
        int k = 0;
        for (const ELaunch& L : e_ln) {
            if (L.kind != 2) continue;
            if (last_nf[k] >= 0 || last_fg[k] >= 0) {
                dtr_close(im, tr_at[k], gp.s);
                ck(cudaStreamWaitEvent(gp.s, gp.early_ev[(size_t) k], 0), "early dma wait");
            }
            emit(L);
            ++k;
        }
        // belt and braces, as the legacy tail: the sync that ends this call covers s_dn
        ck(cudaEventRecord(gp.dn_ev[1], gp.s_dn), "d3 dn tail record");
        ck(cudaStreamWaitEvent(gp.s, gp.dn_ev[1], 0), "d3 dn tail wait");
    }
    // stashed FILEG blobs -> their arena_adapt victim slots, on the CPU while the card runs the DMAs (both only read
    // the stash slot; the slot is not reissued before this call has returned)
    for (int b = 0; b < nfg; ++b)
        if (fg_copy[b]) std::memcpy(fg_copy[b], fg_src[b], (size_t) BLX(ue[fg_u[b]]));
    xmark(2);
    wddm_flush(gp.s, gp.s_dc);
    if (!cpu_first) cpu_jobs();   // STRATA_CPU_SHARE_FIRST: built and started before the launches instead
    if (nj > 0 && ds41_dbg_x()) {
        std::fprintf(stderr, "[dbg_x] nt=%d nu=%d nj=%d nact_multi_n=%zu nfmt=%zu\n", nt, nu, nj,
                     im.nact_multi_n.size(), im.nact_multi_act.size());
        for (int i = 0; i < nj; ++i) {
            const cpu::ExpertJobMulti& j = im.jobs[(size_t) i];
            std::fprintf(stderr, "[dbg_x] job%d blob=%p fmt=%p gu_act=%d gu_type=%d act_bytes=%d nt=%d nact0=%p out0=%p\n",
                         i, (const void*) j.blob, (const void*) j.fmt, j.fmt ? j.fmt->gu_act : -9, j.fmt ? j.fmt->gu_type : -9,
                         j.fmt ? j.fmt->act_bytes : -9, j.nt, j.nact[0], (void*) j.out[0]);
        }
    }
    xmark(3);
    if (cpu_started) {   // STRATA_CPU_SHARE_FIRST: the pool's gate/up phase ran under the launches; join it, then the rest
        im.pool->finish_split_multi_native();
        st.cpu_ms = now_ms() - cpu_c0;
    } else {
        if (im.l3warm) im.l3warm->halt();   // STRATA_D3_L3WARM: the warming stops here; the pool reads what it cached
        if (nj > 0) {
            const double c0 = now_ms();
            im.pool->run_split_multi_native(im.fl[(size_t) im.g.cls(layer, ue[0])], im.jobs.data(), nj);
            st.cpu_ms = now_ms() - c0;
        }
    }
    xmark(4);
    if (nr > 0) {   // STRATA_DS41_REMOTE: the helper's rows
        RemoteHelper& r = *gp.helper;
        const double tw = now_ms();
        while (r.s->done.load(std::memory_order_acquire) != r.n) {
            ds41_remote_pause();
            if (now_ms() - tw > 10000.0) {
                std::fprintf(stderr, "ds41_moe: STRATA_DS41_REMOTE: no answer from the helper in 10 s (layer %lld)\n", (long long) layer);
                ds41_fatal_exit();
            }
        }
        if (r.s->status.load(std::memory_order_relaxed) != 0) {
            std::fprintf(stderr, "ds41_moe: STRATA_DS41_REMOTE: the helper failed a request (status %d, layer %lld)\n",
                         (int) r.s->status.load(), (long long) layer);
            ds41_fatal_exit();
        }
        const double wt = now_ms() - tw;
        r.wait_ms += wt;
        r.wait_max = std::max(r.wait_max, wt);
        ++r.calls;
        r.entries += nr;
        // STRATA_DS41_REMOTE_PROF=1: how long this card waited for the helper after its own work, over the last 2000 calls
        static const bool rprof = std::getenv("STRATA_DS41_REMOTE_PROF") != nullptr;
        if (rprof && r.calls % 2000 == 0) {
            std::fprintf(stderr, "ds41_moe: remote %lld calls: last 2000 %.2f entries/call, %.1f us waited/call (max %.1f)\n",
                         (long long) r.calls, (double) r.entries / 2000.0, 1000.0 * r.wait_ms / 2000.0, 1000.0 * r.wait_max);
            r.entries = 0;
            r.wait_ms = 0;
            r.wait_max = 0;
        }
    }
    const float* rout = gp.helper ? gp.helper->s->out : nullptr;
    if (out_dev) {
        // the helper's rows into their routing-index rows of d_parts, straight from the (registered) segment; the
        // stream sync / sum event below ends them before the next request can rewrite the segment
        for (int i = 0; i < nr; ++i)
            ck(cudaMemcpyAsync((float*) gp.d_parts + (size_t) rrow[i] * (size_t) H, rout + (size_t) i * (size_t) H,
                               (size_t) H * 4, cudaMemcpyHostToDevice, gp.s), "remote row h2d");
        // ---- the weighted sum on the card, per token (as run_to_dev): the pool's rows go up into their
        // routing-index rows of d_parts, the pass's weights through the metadata block, and decode_rows_sum
        // adds one token's K rows in double - the host loop, bit for bit. ----
        // STRATA_DEFER_MULTI: wloc = w with this layer's deferred entries at 0 (their rows were not computed: skipped),
        // then the previous layer's deferred entries past NE, grouped by token (doff[t] .. doff[t + 1])
        float wloc[kMaxEnt];
        std::memcpy(wloc, w, sizeof(float) * (size_t) NE);
        for (int j = 0; j < NE; ++j)
            if (dfu[ent_u[j]]) wloc[j] = 0.0f;
        int doff[kMaxTok + 1] = {};
        int nwd = 0;
        if (im.defer && im.defer->pending) {   // (the guard at the top dropped any batch this call cannot add)
            DeferWork& d = *im.defer;
            const double tw = now_ms();
            d.wait_ready();
            d.wait_ms += now_ms() - tw;
            int fill[kMaxTok] = {};
            for (int e = 0; e < d.ne; ++e) ++doff[d.et[e] + 1];
            for (int t = 0; t < nt; ++t) doff[t + 1] += doff[t];
            for (int e = 0; e < d.ne; ++e) {
                const int t = d.et[e];
                const int r = NE + doff[t] + fill[t]++;
                float* hrow = (float*) gp.h_parts + (size_t) r * (size_t) H;
                std::memcpy(hrow, d.out.data() + (size_t) e * (size_t) H, (size_t) H * 4);
                ck(cudaMemcpyAsync((float*) gp.d_parts + (size_t) r * (size_t) H, hrow, (size_t) H * 4, cudaMemcpyHostToDevice,
                                   gp.s), "deferred row h2d");
                wloc[r] = d.ew[e];
            }
            nwd = d.ne;
            d.pending = false;
        }
        if (mnj > 0) {   // this layer's deferred batch starts now, under the sum, the finish and the next attention
            DeferWork& d = *im.defer;
            std::memcpy(d.x.data(), x_host, (size_t) nt * (size_t) H * 4);
            d.multi = true;
            d.nt = nt;
            d.n = mnj;
            d.layer = layer;
            d.ne = 0;
            for (int i = 0; i < mnj; ++i) {
                const int u = mdj[i];
                d.blob[i] = gp.arena.ptr(layer, ue[u]);
                d.fmt[i] = &im.fl[(size_t) im.g.cls(layer, ue[u])];
                for (int j = 0; j < NE; ++j)
                    if (ent_u[j] == u) { d.ej[d.ne] = i; d.et[d.ne] = j / (int) K; d.ew[d.ne] = w[j]; ++d.ne; }
            }
            {
                std::lock_guard<std::mutex> lk(d.mu);
                d.ready = false;
                d.queued = true;
            }
            d.pending = true;
            d.n_def += d.ne;
            d.cv.notify_one();
        }
        for (int j = 0; j < NE; ++j) {
            if (wloc[j] == 0.0f) continue;
            if (cls[ent_u[j]] != CPU) continue;
            float* hrow = (float*) gp.h_parts + (size_t) j * (size_t) H;
            std::memcpy(hrow, im.parts_n.data() + (size_t) j * (size_t) H, (size_t) H * 4);
            ck(cudaMemcpyAsync((float*) gp.d_parts + (size_t) j * (size_t) H, hrow, (size_t) H * 4, cudaMemcpyHostToDevice,
                               gp.s), "cpu row h2d");
        }
        const size_t o_w = 0;   // [0, kMetaW): the pass's weights (NE <= kMaxEnt floats); the launches' metadata sits above
        static_assert(sizeof(float) * kMaxEnt <= 1024, "the weights must fit below kMetaW");
        std::memcpy(gp.h_meta + o_w, wloc, sizeof(float) * (size_t) (NE + nwd));
        ck(cudaMemcpyAsync((uint8_t*) gp.d_meta + o_w, gp.h_meta + o_w, sizeof(float) * (size_t) (NE + nwd),
                           cudaMemcpyHostToDevice, gp.s), "sum weights");
        const float* dw = (const float*) ((uint8_t*) gp.d_meta + o_w);
        for (int t = 0; t < nt; ++t) {
            strata::kernels::decode_rows_sum((const float*) gp.d_parts + (size_t) t * (size_t) K * (size_t) H,
                                             dw + (size_t) t * (size_t) K,
                                             (int) K, H, (float*) out_dev + (size_t) t * (size_t) H, gp.s);
            if (doff[t + 1] > doff[t])
                strata::kernels::decode_rows_add((const float*) gp.d_parts + (size_t) (NE + doff[t]) * (size_t) H,
                                                 dw + NE + doff[t], doff[t + 1] - doff[t], H,
                                                 (float*) out_dev + (size_t) t * (size_t) H, gp.s);
        }
        // STRATA_PASS_NOSYNC=1 (default off): as STRATA_SUM_NOSYNC for gpu_run - no host wait; ev_sum marks "out_dev holds
        // the pass's sums" and pass_v makes the dense stream wait on it (take_sum_event) before finish.  The host-side
        // bookkeeping below touches only this layer's slots, which no later call reads before the next layer's
        // attn_router / predict_multi has synchronized the dense stream (so this event); the next call checks the event
        // before it rewrites the host staging.  Same kernels in the same order: exact.
        static const bool pass_nosync = [] {
            const char* v = std::getenv("STRATA_PASS_NOSYNC");
            return v && v[0] == '1' && !std::getenv("DS41_CHECK_LRU");   // the LRU check reads the slots below
        }();
        if (pass_nosync) {
            if (!gp.ev_sum) ck(cudaEventCreateWithFlags(&gp.ev_sum, cudaEventDisableTiming), "ev_sum");
            ck(cudaEventRecord(gp.ev_sum, gp.s), "record sum");
            im.sum_rec = im.sum_take = true;
        } else {
            ck(cudaStreamSynchronize(gp.s), "sum sync");
        }
    } else {
        ck(cudaMemcpyAsync(gp.h_parts, gp.d_parts, (size_t) NE * (size_t) H * 4, cudaMemcpyDeviceToHost, gp.s), "d2h parts");
        ck(cudaStreamSynchronize(gp.s), "layer sync");
        const float* gpu_parts = (const float*) gp.h_parts;
        int32_t rrow_of[kMaxEnt];   // routing index -> the helper's row (-1: not sent, weight 0)
        for (int j = 0; j < NE; ++j) rrow_of[j] = -1;
        for (int i = 0; i < nr; ++i) rrow_of[rrow[i]] = i;
        for (int t = 0; t < nt; ++t)
            for (int64_t i = 0; i < H; ++i) {
                double acc = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const int j = t * (int) K + (int) k;
                    if (cls[ent_u[j]] == REMOTE && rrow_of[j] < 0) continue;   // weight 0: not sent
                    const float* p = cls[ent_u[j]] == CPU ? im.parts_n.data() + (size_t) j * H
                                   : cls[ent_u[j]] == REMOTE ? rout + (size_t) rrow_of[j] * (size_t) H
                                                             : gpu_parts + (size_t) j * H;
                    acc += (double) w[j] * (double) p[(size_t) i];
                }
                out[(size_t) t * H + i] = (float) acc;
            }
    }
    xmark(5);
    // ---- vram_lru bookkeeping (the stream is synced above: every copy is home) ----
    if (lru) {
        for (int u = 0; u < nu; ++u)   // every lookup that was not a VRAM hit is a miss for the admission filter
            if (fixed ? vm0[u] : (cls[u] != HIT || from_pf[u])) im.vmiss[(size_t) (layer * NXL + ue[u])] = lc;
        for (int i = 0; i < n_lru; ++i) {   // the slots now hold the new experts
            gp.cache->replace(layer, lru_old[i], lru_new[i]);
            if (lru_dem[i] >= 0) {   // the arena slot changed hands: the demoted expert in, the promoted one out
                gp.arena.slot_of[(size_t) (layer * NXL + lru_new[i])] = -1;
                gp.arena.slot_of[(size_t) (layer * NXL + lru_old[i])] = lru_dem[i];
                if (!im.last_use.empty()) im.last_use[(size_t) (layer * NXL + lru_old[i])] = im.tick;
                ++st.vram_demotes;
            }
            ++st.vram_swaps;
            static const bool check_lru = std::getenv("DS41_CHECK_LRU") != nullptr;
            if (check_lru) {   // the slot and the demoted arena copy against the file, byte for byte
                static int64_t n_chk = 0, n_bad = 0;
                std::vector<uint8_t> ref((size_t) im.blob);
                std::string e;
                im.blobs->read(layer, lru_new[i], ref.data());
                const bool ok_v = gp.cache->verify_slot(gp.cache->slot_of(layer, lru_new[i]), ref.data(), e, BLX(lru_new[i]));
                bool ok_a = true;
                if (lru_dem[i] >= 0) {
                    im.blobs->read(layer, lru_old[i], ref.data());
                    ok_a = std::memcmp(gp.arena.ptr(layer, lru_old[i]), ref.data(), (size_t) BLX(lru_old[i])) == 0;
                }
                ++n_chk; n_bad += !(ok_v && ok_a);
                if (!(ok_v && ok_a)) std::fprintf(stderr, "[d3-lru-chk] L%lld new e%d slot %s, demoted e%d arena %s\n", (long long) layer,
                                                  lru_new[i], ok_v ? "ok" : "BAD", lru_old[i], ok_a ? "ok" : "BAD");
                if (n_chk % 200 == 0) std::fprintf(stderr, "[d3-lru-chk] %lld swaps checked, %lld bad\n", (long long) n_chk, (long long) n_bad);
            }
        }
    }
    // ---- admission of the distinct misses (the pre-LRU rule; uniform blob sizes only) ----
    if (!lru && gp.cache && !im.cfg.no_cache && !im.mixed_sizes) {
        for (int u = 0; u < nu; ++u) {
            if (cls[u] == HIT || cpu_res[u]) continue;
            const uint8_t* p = gp.arena.ptr(layer, ue[u]);
            if (!p) continue;
            const int32_t sl = gp.cache->admit(layer, ue[u]);
            if (sl < 0) continue;
            std::string e2;
            if (!gp.cache->fill_slot_blocking(sl, p, e2, BLX(ue[u]))) {
                std::fprintf(stderr, "ds4_moe: fill_slot: %s\n", e2.c_str());
                ds41_fatal_exit();
            }
            ++im.admitted;
        }
    }
    // arena_adapt: the stream is synced above (every DMA out of a victim slot is done) - the slots change hands
    int32_t fg_slot[kMaxFg];
    for (int b = 0; b < nfg; ++b)
        if (fg_vic[b] >= 0) fg_slot[b] = arena_publish_swap(im, layer, ue[fg_u[b]], fg_vic[b]);
    for (int b = 0; b < nfg; ++b)
        if (fg_vic[b] >= 0) arena_check_swap(im, layer, ue[fg_u[b]], fg_slot[b]);
    for (int j = 0; j < NE; ++j) {
        const int c = cls[ent_u[j]];
        if (c == HIT) ++st.hits; else if (c == PCIE || c == FILEG) ++st.pcie; else if (c == REMOTE) ++st.remote; else ++st.cpu;
    }
    st.prefetched_useful = npf;
    st.wall_ms = now_ms() - t0;
    if (ds41_dma_trace_on()) {   // STRATA_DMA_TRACE: this call's distinct experts, demand bytes and host times
        Ds41DmaTrace& d = im.dtr;
        ++d.calls;
        d.pf_used += npf;
        d.early += early ? 1 : 0;
        for (int u = 0; u < nu; ++u) {
            if (cls[u] == HIT) ++d.hits;
            else if (cls[u] == CPU) ++d.cpu;
            else if (cls[u] == PCIE || cls[u] == FILEG) {
                ++(cls[u] == PCIE ? d.pcie : d.file);
                d.demand_bytes += (double) BLX(ue[u]);
            }
        }
        if (t_issue >= 0.0) d.issue_ms += t_issue - t0;
        d.call_ms += st.wall_ms;
    }
    if (xprof) {
        xmark(6);
        ++xp_n; xp_nu += nu;
        for (int u = 0; u < nu; ++u) if (cls[u] == CPU) { ++xp_cpu; if (!gp.arena.ptr(layer, ue[u])) ++xp_file; }
        if (xp_n % 640 == 0) {
            std::fprintf(stderr, "[prof_x] %ld calls, ms/call: classify %.3f xq %.3f launch %.3f jobs+reads %.3f pool %.3f "
                         "sum+sync %.3f admit %.3f | distinct %.2f/call, cpu %.2f, file %.2f\n", xp_n, xp[0] / xp_n,
                         xp[1] / xp_n, xp[2] / xp_n, xp[3] / xp_n, xp[4] / xp_n, xp[5] / xp_n, xp[6] / xp_n,
                         (double) xp_nu / xp_n, (double) xp_cpu / xp_n, (double) xp_file / xp_n);
            // the pool's own phases since the last print: gate/up, the ff quant, down, and its weight-read rate
            const cpu::ExpertPool& pl = *im.pool;
            const double g = pl.ms_multi_gu - xpool0[0], q = pl.ms_multi_q - xpool0[1], d = pl.ms_multi_down - xpool0[2];
            const int64_t by = pl.multi_bytes - xpool_b0;
            std::fprintf(stderr, "[prof_x] pool since last: gu %.1f ms, q %.1f ms, down %.1f ms, %.1f MB -> %.2f GB/s\n",
                         g, q, d, (double) by / 1e6, (double) by / 1e6 / std::max(1e-9, g + q + d));
            xpool0[0] = pl.ms_multi_gu; xpool0[1] = pl.ms_multi_q; xpool0[2] = pl.ms_multi_down; xpool_b0 = pl.multi_bytes;
        }
    }
    if (gts_take >= 0) {   // STRATA_GPU_TIER_STATS: the call's host time, and the "gputier:" line every 1280 calls
        GpuTierShadow& S = *im.gts;
        S.w.ms_all += st.wall_ms;
        if (gts_take == 1) S.w.ms_dev += st.wall_ms;
        if (S.w.calls >= 1280) {
            GpuTierShadow::Win& a = S.w;
            GpuTierShadow::Win& t = S.tot;
            t.calls += a.calls; t.refused += a.refused; t.dev += a.dev; t.host_hit += a.host_hit;
            t.host_hit_pf += a.host_hit_pf; t.mismatch += a.mismatch; t.ms_all += a.ms_all; t.ms_dev += a.ms_dev;
            for (int i = 0; i < 8; ++i) { t.why[i] += a.why[i]; t.rows[i] += a.rows[i]; t.rows_dev[i] += a.rows_dev[i]; }
            const double C = (double) a.calls;
            char rows[160];
            int at = 0;
            for (int i = 0; i < 8 && at < (int) sizeof(rows) - 24; ++i)
                if (a.rows[i] > 0)
                    at += std::snprintf(rows + at, sizeof(rows) - (size_t) at, " %d%s:%lld/%.0f%%", i + 1, i == 7 ? "+" : "",
                                        (long long) a.rows[i], 100.0 * (double) a.rows_dev[i] / (double) a.rows[i]);
            rows[at] = 0;
            std::fprintf(stderr, "gputier: %lld calls | device plan would take %.1f%% (host all-VRAM %.1f%%, + prefetch slots "
                         "%.1f%%) | refused %.1f%% (snap %lld host-sum %lld fixed %lld remote %lld defer %lld q8_1 %lld "
                         "nocache %lld) | MISMATCH %lld (total %lld of %lld) | host ms/call all %.3f, taken %.3f | rows:calls/taken%s\n",
                         (long long) a.calls, 100.0 * (double) a.dev / C, 100.0 * (double) a.host_hit / C,
                         100.0 * (double) a.host_hit_pf / C, 100.0 * (double) a.refused / C, (long long) a.why[0],
                         (long long) a.why[1], (long long) a.why[2], (long long) a.why[3], (long long) a.why[4],
                         (long long) a.why[5], (long long) a.why[6], (long long) a.mismatch, (long long) t.mismatch,
                         (long long) t.calls, a.ms_all / C, a.dev > 0 ? a.ms_dev / (double) a.dev : 0.0, rows);
            a = GpuTierShadow::Win();
        }
    }
    im.st.add(st);
    im.pf_n = 0;
    return true;
}
#endif  // DS4_MOE_CUDA


#if defined(DS4_MOE_CUDA)
/// Prompt chunk: `n` tokens of one layer, every expert on the GPU.  Distinct experts are groups; a resident one runs
/// from its slot (one launch for all of them), the rest are streamed - arena blobs by DMA straight from the pinned
/// arena, file-tier blobs read (8 threads) into a pinned bounce half and DMA'd from there - into two device halves,
/// batch k+1 copying while batch k computes.  Every entry (token, k) writes its own row of c_parts; the weighted sum
/// over k is done on the host.
// MIMO_CHUNK_PROF=1: run_chunk's time split (host waits on the copy events / final sync, GPU time of the grouped
// launches by event pairs), printed by release_chunk.  Timing only - the same work runs.
struct ChunkProf { double file_gb = 0, rd_busy = 0; double wall = 0, file = 0, file_rd = 0, wait_copied = 0, sync = 0, kern = 0, resident_kern = 0; int64_t calls = 0, launches = 0;
                   double tc = 0, tc_gb = 0; int64_t tc_launches = 0, mmq_subruns = 0;
                   double ccpu_ms = 0, ccpu_wait = 0; };   // + STRATA_CHUNK_CPU: the pool's busy time, the join's wait   // + the PTQ1_0 -> Q2_0 transcode inside MMQ
ChunkProf g_cprof;
bool chunk_prof() { static const bool on = [] { const char* e = std::getenv("MIMO_CHUNK_PROF"); return e && *e == '1'; }(); return on; }

#if defined(DS4_MOE_MMQ)
// run_chunk MMQ on PTQ1_0 (type 143, not an MMQ type): the run's ternary matrices are transcoded on the card into
// Q2_0 (ds41_transcode: same d, code = trit + 1 - every weight the same number) and multiplied as Q2_0.
// STRATA_MMQ_PTQ1=0: classes with a PTQ1_0 matrix stay on MMVQ (the old behaviour).
constexpr int kPtq1 = 143, kQ20 = 42;
bool mmq_ptq1() {
    static const bool on = [] { const char* e = std::getenv("STRATA_MMQ_PTQ1"); return !(e && e[0] == '0'); }();
    return on;
}
int mmq_eff(int t) { return t == kPtq1 && mmq_ptq1() ? kQ20 : t; }
/// One class's MMQ plan: covered or not, the staged-blob stride SL (BL rounded to whole blocks of every type MMQ reads
/// in place), and the transcode layout (offsets of the Q2_0 copies in one expert's slot, SL2 = the slot).
struct MmqPlan {
    bool ok = false;
    int64_t SL = 0;
    int gt = -1, ut = -1, dt = -1;         // the types MMQ multiplies (PTQ1_0 -> Q2_0)
    bool tg = false, tu = false, td = false;   // that matrix is a transcoded PTQ1_0 one
    size_t g_bytes = 0, u_bytes = 0, d_bytes = 0;   // PTQ1_0 bytes of each transcoded matrix in the staged blob
    size_t g2 = 0, u2 = 0, d2 = 0, SL2 = 0;         // its Q2_0 copy's offset in the slot; the slot size
};
MmqPlan mmq_plan(const strata::kernels::NativeExpertLayout& GL, int64_t BL) {
    namespace mmq = strata::prefill::mmq;
    MmqPlan P;
    P.SL = BL;
    const int ogt = GL.gu_type, out_ = GL.up_type >= 0 ? GL.up_type : GL.gu_type, odt = GL.d_type;
    P.gt = mmq_eff(ogt);
    P.ut = mmq_eff(out_);
    P.dt = mmq_eff(odt);
    P.tg = P.gt != ogt;
    P.tu = P.ut != out_;
    P.td = P.dt != odt;
    if (!(mmq::fits(P.gt, GL.n_ff) && mmq::fits(P.ut, GL.n_ff) && mmq::fits(P.dt, GL.n_embd) && GL.up_off % 2 == 0 &&
          GL.down_off % 2 == 0))   // a finite swiglu_limit: mmq::swiglu_clamp
        return P;
    if ((P.tg || P.tu) && GL.n_embd % 128 != 0) return P;
    if (P.td && GL.n_ff % 128 != 0) return P;
    int64_t lcm = 16;   // whole blocks of every type read IN PLACE (a transcoded matrix is read by the transcode)
    auto gcd = [](int64_t a, int64_t b) { while (b) { const int64_t t = a % b; a = b; b = t; } return a; };
    const int in_place[3] = { P.tg ? -1 : P.gt, P.tu ? -1 : P.ut, P.td ? -1 : P.dt };
    for (int t : in_place) {
        if (t < 0) continue;
        const int64_t tsz = (int64_t) mmq::matrix_bytes(t, 1, 256);
        lcm = lcm / gcd(lcm, tsz) * tsz;
    }
    const int64_t SL = (BL + lcm - 1) / lcm * lcm;
    if (SL - BL > 1048576 - 4096) return P;
    P.SL = SL;
    const size_t ptq1_row_gu = (size_t) (GL.n_embd / 128) * 28, ptq1_row_d = (size_t) (GL.n_ff / 128) * 28;
    size_t at = 0;
    if (P.tg) { P.g_bytes = (size_t) GL.n_ff * ptq1_row_gu; P.g2 = at; at += ds41_q2_0_bytes_from_ptq1(P.g_bytes); }
    if (P.tu) { P.u_bytes = (size_t) GL.n_ff * ptq1_row_gu; P.u2 = at; at += ds41_q2_0_bytes_from_ptq1(P.u_bytes); }
    if (P.td) { P.d_bytes = (size_t) GL.n_embd * ptq1_row_d; P.d2 = at; at += ds41_q2_0_bytes_from_ptq1(P.d_bytes); }
    P.SL2 = at;   // a multiple of 18 (whole Q2_0 blocks): MMQ's expert stride is counted in blocks
    P.ok = true;
    return P;
}
#endif

// STRATA_PSTAGE_MMQ=1 (default off): the layer prestage region at the MMQ stride, and run_chunk's launches split into
// runs whose blobs are one stride apart, so prestaged experts take MMQ too (see chunk_pstage_fill)
bool pstage_mmq() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PSTAGE_MMQ"); return v && v[0] == '1'; }();
    return on;
}

// The stride run_chunk gives a streamed blob in a device half (BL, or BL rounded to whole blocks of every type when
// the layer runs on MMQ) - the same rule as in gpu_run_chunk (mmq_plan), for chunk_prestage
int64_t chunk_stride(Ds41MoeImpl& im, int64_t layer) {
    const int64_t BL = im.bl[(size_t) layer];
#if defined(DS4_MOE_MMQ)
    Gpu& gp = *im.gpu;
    namespace mmq = strata::prefill::mmq;
    if (!im.cfg.chunk_mmq || !mmq::built()) return BL;
    const MmqPlan P = mmq_plan(gp.gll[(size_t) layer], BL);
    return P.ok ? P.SL : BL;
#else
    return BL;
#endif
}

// chunk_prestage: DMA `layer`'s arena experts that are not VRAM-resident, ascending ids, into device half `h` at the
// run_chunk stride; run_chunk(layer) then only waits for c_copied[h].  The half must hold them all (else: skip).
void chunk_prestage(Ds41MoeImpl& im, int64_t layer, int h) {
    Gpu& gp = *im.gpu;
    gp.c_pre_layer = -1;
    if (!im.g.routed(layer) || !gp.s_cp) return;
    const int64_t BL = im.bl[(size_t) layer], SL = chunk_stride(im, layer), NX = im.g.n_experts;
    std::vector<int32_t> es;
    for (int64_t e = 0; e < NX; ++e) {
        if (gp.cache && !im.cfg.no_cache && gp.cache->slot_of(layer, e) >= 0) continue;
        if (gp.arena.ptr(layer, e)) es.push_back((int32_t) e);
    }
    if (es.empty() || (int64_t) es.size() * SL > gp.c_half) return;
    ck(cudaStreamWaitEvent(gp.s_cp, gp.c_used[h], 0), "prestage wait used");
    for (size_t i = 0; i < es.size(); ++i)
        ck(cudaMemcpyAsync((uint8_t*) gp.c_stage[h] + i * (size_t) SL, gp.arena.ptr(layer, es[i]), (size_t) BL,
                           cudaMemcpyHostToDevice, gp.s_cp), "prestage dma");
    ck(cudaEventRecord(gp.c_copied[h], gp.s_cp), "prestage copied");
    gp.c_pre_layer = (int) layer;
    gp.c_pre_half = h;
    gp.c_pre_sl = SL;
    gp.c_pre_e = std::move(es);
}

// Layer prestage: start DMAing `layer`'s arena experts into the prestage region (see Gpu::p_buf).  Called right after
// the previous layer's expert passes are queued, so the copies run on s_cp while the caller computes `layer`'s dense
// half (a different stream).  The region is reused only after the previous layer's launches from it (p_used).
/// STRATA_PRESTAGE_MIN (rows, default 4096): calls narrower than this get the LAZY prestage (see gpu_run_chunk).
int chunk_pstage_min() {
    static const int pmin = std::getenv("STRATA_PRESTAGE_MIN") ? std::atoi(std::getenv("STRATA_PRESTAGE_MIN")) : 4096;
    return pmin;
}

/// The prestage region, allocated once (false = prestage off for good: STRATA_PRESTAGE_GIB=0 or no room).
bool chunk_pstage_alloc(Ds41MoeImpl& im) {
    Gpu& gp = *im.gpu;
    if (gp.p_off) return false;
    if (!gp.p_buf) {
        const char* env = std::getenv("STRATA_PRESTAGE_GIB");
        const double gib = env ? std::atof(env) : 3.0;
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        fr = ds41_vram_quant(fr, "chunk prestage region");   // which experts a layer prestages (STRATA_VRAM_QUANT_MIB)
        // keep: VRAM left for the dense half's pass buffer, which grows with the context (2.3 GB at 20K); 1.5 GiB was
        // too little once the desktop held a few hundred MB more (fresh 20K prompt OOM, 2026-10-12)
        const char* kenv = std::getenv("STRATA_PRESTAGE_KEEP_GIB");
        const size_t want = (size_t) (gib * 1073741824.0), keep = (size_t) ((kenv ? std::atof(kenv) : 3.0) * 1073741824.0);
        gp.p_cap = fr > want + keep ? want : (fr > keep ? fr - keep : 0);
        ds41_vram_decision("chunk prestage region", "region %.1f MiB (want %.1f, keep %.1f)", gp.p_cap / 1048576.0,
                           want / 1048576.0, keep / 1048576.0);
        if (gib <= 0 || gp.p_cap < ((size_t) 256 << 20) || cudaMalloc(&gp.p_buf, gp.p_cap) != cudaSuccess) {
            (void) cudaGetLastError();
            gp.p_buf = nullptr;
            gp.p_off = true;
            // said every prompt (release_chunk re-arms the region): a wide batch that leaves too little free VRAM turns
            // the prestage off silently otherwise, and a width sweep then mixes 'fewer sweeps' with 'no prestage'
            if (gib > 0)
                std::fprintf(stderr, "chunk prestage: off for this prompt (%.2f GiB free; the region wants %.2f GiB over "
                                     "%.2f kept, at least 0.25 - STRATA_PRESTAGE_GIB / _KEEP_GIB)\n",
                             fr / 1073741824.0, want / 1073741824.0, keep / 1073741824.0);
            return false;
        }
        // STRATA_PSTAGE_MMQ: zero the region for MMQ's over-read - ON s_cp, the stream its DMAs run on.  A plain
        // cudaMemset runs on the legacy default stream, which does not order against the non-blocking s_cp: it raced
        // the first prestage DMAs and zeroed part of a layer's experts (measured: two identical deterministic runs
        // gave different logits, and the KL gate moved 0.0083 -> 0.0087)
        if (pstage_mmq()) ck(cudaMemsetAsync(gp.p_buf, 0, gp.p_cap, gp.s_cp), "pstage zero");
        ck(cudaEventCreateWithFlags(&gp.p_copied, cudaEventDisableTiming), "ev");
        ck(cudaEventCreateWithFlags(&gp.p_used, cudaEventDisableTiming), "ev");
        static bool said = false;
        if (gp.p_cap < want)   // squeezed by the free VRAM: every prompt, like the off line above
            std::fprintf(stderr, "chunk prestage: %.2f GiB device region (of %.2f: %.2f GiB free, %.2f kept)\n",
                         gp.p_cap / 1073741824.0, want / 1073741824.0, fr / 1073741824.0, keep / 1073741824.0);
        else if (!said) { said = true; std::fprintf(stderr, "chunk prestage: %.2f GiB device region\n", gp.p_cap / 1073741824.0); }
    }
    return true;
}

/// The prestage layout of `layer` (arena experts not VRAM-resident, ascending id, packed at 256 B, up to p_cap) into
/// p_ptr - DMAing every one (`routed` null: the eager prestage) or only those `routed` marks (the lazy one, below).
/// One loop for both, so an expert's region address - and with it the launch grouping and the kernel each run takes
/// (MMVQ from the region, MMQ when streamed) - never depends on which of the two filled it.
int chunk_pstage_fill(Ds41MoeImpl& im, int64_t layer, const int32_t* routed) {
    Gpu& gp = *im.gpu;
    if (gp.p_used_rec) ck(cudaStreamWaitEvent(gp.s_cp, gp.p_used, 0), "pstage wait used");
    const int64_t NX = im.g.n_experts;
    gp.p_ptr.assign((size_t) NX, 0ull);
    size_t off = 0;
    int nput = 0;
    // STRATA_PSTAGE_MMQ=1: the region at run_chunk's MMQ stride (chunk_stride: BL rounded to whole blocks
    // of every type) instead of 256-byte packing, so the launches out of it take MMQ like the streamed experts.  Packed
    // at 256 B the blobs were never one MMQ stride apart, and the ~200 experts a layer the region holds ran the
    // per-8-column MMVQ kernel: 16.3 of a 16K prompt's 29.5 kernel seconds (a measured profile).  1 MiB stays free at
    // the end (MMQ reads up to 4 KiB past a matrix; the region is zeroed once, so that tail decodes to finite numbers).
    const int64_t mmq_sl = pstage_mmq() && !im.g.per_expert() ? chunk_stride(im, layer) : 0;
    const bool at_sl = mmq_sl > 0 && mmq_sl != im.bl[(size_t) layer];
    for (int64_t e = 0; e < NX; ++e) {
        if (gp.cache && !im.cfg.no_cache && gp.cache->slot_of(layer, e) >= 0) continue;
        const uint8_t* src = gp.arena.ptr(layer, e);
        if (!src) continue;
        const size_t bl = (size_t) im.bl[(size_t) (im.g.per_expert() ? im.g.cls(layer, (int32_t) e) : layer)];
        if (at_sl ? off + (size_t) mmq_sl + ((size_t) 1 << 20) > gp.p_cap : off + bl > gp.p_cap) break;
        if (!routed || routed[e]) {
            ck(cudaMemcpyAsync((uint8_t*) gp.p_buf + off, src, bl, cudaMemcpyHostToDevice, gp.s_cp), "pstage dma");
            gp.p_ptr[(size_t) e] = (unsigned long long) gp.p_buf + off;
            ++nput;
        }
        off = at_sl ? off + (size_t) mmq_sl : (off + bl + 255) & ~(size_t) 255;
    }
    if (std::getenv("STRATA_PSTAGE_TRACE")) {   // diagnostic: which layers fill, how many, and the region's packing
        static int said = 0;
        if (said++ < 4) {
            const int64_t c = im.g.per_expert() ? -1 : layer;
            std::fprintf(stderr, "pstage fill L%lld %s: %d experts, blob %llu, packed %llu, MMQ stride %lld (cls %lld)\n",
                         (long long) layer, routed ? "lazy" : "eager", nput, (unsigned long long) im.bl[(size_t) (c >= 0 ? c : 0)],
                         (unsigned long long) ((im.bl[(size_t) (c >= 0 ? c : 0)] + 255) & ~(uint64_t) 255),
                         (long long) chunk_stride(im, c >= 0 ? c : 0), (long long) c);
        }
    }
    if (!nput) return 0;
    ck(cudaEventRecord(gp.p_copied, gp.s_cp), "pstage copied");
    gp.p_layer = (int) layer;
    return nput;
}

void chunk_pstage_issue(Ds41MoeImpl& im, int64_t layer) {
    Gpu& gp = *im.gpu;
    gp.p_layer = -1;
    gp.p_lazy_layer = -1;
    if (gp.p_off || !gp.s_cp || !gp.arena.base || !im.g.routed(layer)) return;
    if (!chunk_pstage_alloc(im)) return;
    chunk_pstage_fill(im, layer, nullptr);
}

// cf >= 0 (per-expert geometry): only the entries whose expert is of class cf; `first` uploads and quantizes the
// activations, `last` takes the weighted sum (each entry's parts row is written by exactly one class pass)
// STRATA_CHUNK_CPU=k (default 0 = off): in a layer-major batch of at most STRATA_CHUNK_CPU_MAXN tokens (default 1024),
// the RAM-arena experts that k or fewer of the batch's tokens route to are computed by the CPU pool, on a helper thread,
// while the card streams and computes the rest - instead of every non-resident expert crossing PCIe.  A short prompt
// routes ~180 of 384 experts a layer and 61% of them serve <= 3 tokens: a 1-token expert is 0.23 ms in the pool and
// 0.41 ms of PCIe at best (1.2 ms from the arena's unpinned tail, a blocking pageable copy) - C2's prefill profile
// 2026-11-02, prefill-ttft.md.  STRATA_CHUNK_CPU_PAGEABLE=1 also sends the arena's unpinned experts to the pool (any
// token count).  STRATA_CHUNK_CPU_BIG=k2 (default k): the k of a batch over 1,024 tokens: its experts carry more rows and each
// still costs a whole PCIe copy, so the right k grows with the batch (measured: k6 beats k3 from 1.3K tokens, k10 costs
// 2.6 s on a short prompt).  A fixed k, not a timed split: the same prompt rounds the same way run after run.
// The pool's rows land in the same parts rows the card's kernels would have written (scatter_rows_f32),
// so the weighted sum is unchanged; routing is unchanged; the pool's arithmetic rounds differently from the card's
// (the decode tier's CPU / PCIe mix does the same): same distribution, not bit-identical to the all-PCIe batch.
struct ChunkCpuBuf {
    float* h = nullptr;        ///< pinned: the pool's rows, compact, this layer's class passes one after another
    int32_t* hj = nullptr;     ///< pinned: each row's parts row (entry j)
    float* d = nullptr;        ///< device copy of h (scattered into c_parts from here)
    int32_t* dj = nullptr;
    int64_t hcap = 0, dcap = 0;  ///< rows h / d hold
    int64_t off = 0;           ///< rows used by this layer's earlier class passes
    std::vector<cpu::ActQ> aq; ///< per token (Q2_0-class formats)
    std::vector<uint8_t> na;   ///< per token, kNativeActBytes (native formats)
    std::vector<cpu::ExpertJobMulti> jobs;
};
static ChunkCpuBuf g_ccpu;

// the STRATA_CHUNK_CPU knobs (read once; gpu_run_chunk and Ds41MoeTier::chunk_cpu_wants agree on them)
struct ChunkCpuEnv { int k = 0; bool pg = false; int maxn = 1024; };
static const ChunkCpuEnv& chunk_cpu_env() {
    static const ChunkCpuEnv e = [] {
        ChunkCpuEnv v;
        v.k = std::getenv("STRATA_CHUNK_CPU") ? std::max(0, std::atoi(std::getenv("STRATA_CHUNK_CPU"))) : 0;
        v.pg = std::getenv("STRATA_CHUNK_CPU_PAGEABLE") && std::getenv("STRATA_CHUNK_CPU_PAGEABLE")[0] == '1';
        v.maxn = std::getenv("STRATA_CHUNK_CPU_MAXN") ? std::atoi(std::getenv("STRATA_CHUNK_CPU_MAXN")) : 1024;
        return v;
    }();
    return e;
}

static void chunk_cpu_release() {   // the device rows (the deferred VRAM seed wants them); the pinned ones persist
    if (g_ccpu.d) cudaFree(g_ccpu.d);
    if (g_ccpu.dj) cudaFree(g_ccpu.dj);
    g_ccpu.d = nullptr;
    g_ccpu.dj = nullptr;
    g_ccpu.dcap = g_ccpu.off = 0;
}

// room for `rows` rows of H floats past g_ccpu.off; a grow happens only at a layer's first rows (sized for every entry
// of the call, `ne`, so the later class passes of the layer fit), never under rows still queued for upload
static bool chunk_cpu_reserve(int64_t rows, int64_t ne, int64_t H) {
    const int64_t need = g_ccpu.off + rows;
    if (need > g_ccpu.hcap) {
        if (g_ccpu.off > 0) return false;
        if (g_ccpu.h) cudaFreeHost(g_ccpu.h);
        if (g_ccpu.hj) cudaFreeHost(g_ccpu.hj);
        g_ccpu.h = nullptr;
        g_ccpu.hj = nullptr;
        g_ccpu.hcap = 0;
        const int64_t c = std::max<int64_t>(std::max(rows, ne), 1024);
        if (cudaMallocHost((void**) &g_ccpu.h, (size_t) c * (size_t) H * 4) != cudaSuccess ||
            cudaMallocHost((void**) &g_ccpu.hj, (size_t) c * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        g_ccpu.hcap = c;
    }
    if (need > g_ccpu.dcap) {
        if (g_ccpu.off > 0) return false;
        chunk_cpu_release();
        const int64_t c = std::max(rows, ne);
        if (cudaMalloc((void**) &g_ccpu.d, (size_t) c * (size_t) H * 4) != cudaSuccess ||
            cudaMalloc((void**) &g_ccpu.dj, (size_t) c * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            chunk_cpu_release();
            return false;
        }
        g_ccpu.dcap = c;
    }
    return true;
}

// the arena expert's blob lies in the CUDA-registered prefix (a DMA out of it is async); the by-need layout is not a
// prefix - treated as pinned (no pageable preference)
static bool chunk_arena_pinned(const Arena& a, int64_t layer, int64_t e) {
    const uint8_t* p = a.ptr(layer, e);
    if (!p || !a.owner || a.owner->by_need) return true;
    return (uint64_t) (p - (const uint8_t*) a.base) + (uint64_t) a.blob <= a.owner->registered_bytes;
}

// x_dev (run_chunk_xdev, a "wide" call, STRATA_WIDE_PROMPT): the n input rows are already on the card and the sums
// go straight to out_dev - no c_x, no c_out, no pinned landing pad, and c_xq / c_scratch only when an MMVQ launch needs
// them (the MMQ path never does).  x_host may still be given: then it is read only by the STRATA_CHUNK_CPU pool.
// Same kernels on the same rows with the same cap_entries: the classic call's bits (see the MMQ cap note below).
bool gpu_run_chunk(Ds41MoeImpl& im, int64_t layer, int n, const int32_t* ids, const float* w, const float* x_host,
                   float* out, void* out_dev = nullptr, int cf = -1, bool first_pass = true, bool last_pass = true,
                   const float* x_dev = nullptr) {
    Gpu& gp = *im.gpu;
    const bool wide = x_dev != nullptr && out_dev != nullptr;
    const bool prof = chunk_prof();
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> kev;   // prof: one pair per grouped launch
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> tcev;  // prof: one pair per MMQ sub-run's PTQ1_0 transcode (inside kev)
    bool in_resident = true;
    std::vector<char> kev_res;
    const int64_t H = im.g.n_embd, K = im.g.top_k, NE = (int64_t) n * K;
    const int64_t CI = cf >= 0 ? cf : layer;          // the format class this pass computes
    const int64_t BL = im.bl[(size_t) CI];
    const strata::kernels::NativeExpertLayout& GL = gp.gll[(size_t) CI];
    auto in_pass = [&](int64_t j) { return cf < 0 || im.g.cls(layer, ids[j]) == cf; };
    const double t0 = now_ms();
    Ds41MoeStats st;

    ds41_heapcheck("chunk:enter", n);
    if (n > gp.c_tok) {   // (re)allocate the DEVICE buffers for n tokens (release_chunk gives them back)
        for (void* p : {gp.c_x, gp.c_xq, gp.c_parts, gp.c_scratch, gp.c_dst, gp.c_tokv, gp.c_w, gp.c_out}) if (p) cudaFree(p);
        gp.c_x = gp.c_xq = gp.c_scratch = gp.c_out = nullptr;   // a wide call leaves these out
        gp.c_xq_ok = false;
        gp.c_tok = n;
        const int64_t ne = (int64_t) n * K;
        if (!wide) ck(cudaMalloc(&gp.c_x, (size_t) n * (size_t) H * 4), "c_x");
        if (!wide) ck(cudaMalloc(&gp.c_xq, (size_t) n * strata::kernels::native_q8_1_bytes((int) H, 1)), "c_xq");   // its ncols <= 8
        ck(cudaMalloc(&gp.c_parts, (size_t) ne * (size_t) H * 4), "c_parts");
        if (!wide) ck(cudaMalloc(&gp.c_scratch, strata::kernels::native_expert_scratch_bytes(ne, im.g.n_ff)), "c_scratch");
        // MMQ (moe_mmq.cu Context::run) reads up to J_best - 1 (<= 127) ids past a product's last one: a run ending at
        // the buffer's end read past the allocation - "chunk sync: an illegal memory access" when it ended on a 2 MiB
        // page (upstream f4f17c0).  Every buffer passed as MMQ ids gets this slack.
        const int64_t ids_slack = 128;
        ck(cudaMalloc(&gp.c_dst, sizeof(int32_t) * (size_t) (ne + ids_slack)), "c_dst");
        ck(cudaMalloc(&gp.c_tokv, sizeof(int32_t) * (size_t) (ne + ids_slack)), "c_tok");
        ck(cudaMalloc(&gp.c_w, sizeof(float) * (size_t) ne), "c_w");
        if (!wide) ck(cudaMalloc(&gp.c_out, (size_t) n * (size_t) H * 4), "c_out");
        gp.c_mmvq_tok = wide ? 0 : n;
    } else if (!wide) {   // a classic call after wide ones: the buffers they left out, at the c_tok capacity
        const int64_t T = gp.c_tok;
        if (!gp.c_x) ck(cudaMalloc(&gp.c_x, (size_t) T * (size_t) H * 4), "c_x");
        if (gp.c_mmvq_tok < T) {   // none, or a wide call's (sized for its own n)
            for (void* p : {gp.c_xq, gp.c_scratch}) if (p) cudaFree(p);
            gp.c_xq = gp.c_scratch = nullptr;
            gp.c_xq_ok = false;
            ck(cudaMalloc(&gp.c_xq, (size_t) T * strata::kernels::native_q8_1_bytes((int) H, 1)), "c_xq");
            ck(cudaMalloc(&gp.c_scratch, strata::kernels::native_expert_scratch_bytes(T * K, im.g.n_ff)), "c_scratch");
            gp.c_mmvq_tok = T;
        }
        if (!gp.c_out) ck(cudaMalloc(&gp.c_out, (size_t) T * (size_t) H * 4), "c_out");
    }
    ds41_heapcheck("chunk:devbufs", n);
    if (n > gp.c_pin_tok && !wide) {   // the PINNED landing pad persists across prompts (see Gpu::c_pin_tok)
        if (gp.c_hparts) {
            if (gp.c_hparts_pg) bounce_free_pageable((uint8_t*) gp.c_hparts);
            else cudaFreeHost(gp.c_hparts);
        }
        gp.c_hparts = nullptr;
        gp.c_pin_tok = n;
        gp.c_hparts = (float*) host_stage_alloc((size_t) n * (size_t) H * 4, "c_hparts", gp.c_hparts_pg);   // the summed rows
    }
    if (!gp.c_ready) {
        const char* mib = std::getenv("MIMO_CHUNK_STAGE_MIB");
        gp.c_half = (int64_t) (mib ? std::atoll(mib) : 1024) * 1048576;
        gp.c_half = std::max<int64_t>(gp.c_half, im.blob);
        // The stage is a SPEED knob (how many file-tier blobs a chunk streams per wave), not a requirement: size it
        // from the VRAM that is actually free, so a card shared with other GPU users runs smaller waves instead of
        // failing the prompt ("ds4_moe: c_stage: out of memory" - s13 run10, 12.5 GiB held by another process, the
        // prompt answered HTTP 503).  768 MiB stays free for the batch's own columns / graph / part buffers (the
        // caller caps the batch width from what is left: ds41_generate.cpp's pb_cap).
        {
            size_t cfr = 0, ctot = 0;
            if (cudaMemGetInfo(&cfr, &ctot) == cudaSuccess) {
                cfr = ds41_vram_quant(cfr, "chunk stage halves");   // the wave size (STRATA_VRAM_QUANT_MIB)
                const int64_t room = ((int64_t) cfr - (int64_t) (768LL << 20)) / 2 - (int64_t) (1 << 20);
                // a hard floor too: a card with less than the reserve left still gets 16 MiB a half (one blob a wave),
                // never a failed allocation
                const int64_t floor_b = std::max<int64_t>(im.blob, (int64_t) (16LL << 20));
                const int64_t half = std::min<int64_t>(gp.c_half, std::max<int64_t>(room, floor_b));
                ds41_vram_decision("chunk stage halves", "stage half %.1f MiB (asked %.1f)", half / 1048576.0, gp.c_half / 1048576.0);
                if (half < gp.c_half) {
                    std::fprintf(stderr, "ds4_moe: chunk stage %.0f -> %.0f MiB (%.2f GiB of VRAM free)\n",
                                 (double) gp.c_half / 1048576.0, (double) half / 1048576.0, (double) cfr / 1073741824.0);
                    gp.c_half = half;
                }
            }
        }
        if (gp.c_bhalf <= 0) gp.c_bhalf = gp.c_half;   // the pinned bounce halves persist; keep their size
        else gp.c_bhalf = std::min<int64_t>(gp.c_bhalf, gp.c_half);   // a stage smaller than the bounce would overflow it
        // prestage: one device half holds a whole layer (every expert at the MMQ stride, <= blob + 1 MiB each)
        if (im.cfg.chunk_prestage)
            gp.c_half = std::max<int64_t>(gp.c_half, im.g.n_experts * (im.blob + 1048576));
        const int64_t ng = im.g.n_experts;
        ck(cudaMalloc(&gp.c_ptr, sizeof(unsigned long long) * (size_t) ng), "c_ptr");
        ck(cudaMalloc(&gp.c_start, sizeof(int32_t) * (size_t) (ng + 1)), "c_start");
        ck(cudaMalloc(&gp.c_ng, sizeof(int32_t)), "c_ng");
        for (int h = 0; h < 2; ++h) {
            // + 1 MiB: the MMQ slot stride rounds a blob up (<= ~0.3 MiB) and MMQ reads up to 4 KiB past a matrix;
            // zeroed once, so whatever MMQ reads past a blob decodes to finite numbers (llama.cpp zero-pads too)
            ck(cudaMalloc(&gp.c_stage[h], (size_t) gp.c_half + 1048576), "c_stage");
            ck(cudaMemset(gp.c_stage[h], 0, (size_t) gp.c_half + 1048576), "c_stage zero");
            // The bounce halves are PINNED host memory, and the arena's pin already takes all but ~4 GiB of the GPU's
            // shared-memory budget on Windows (WDDM): two 1 GiB halves can fail there ("c_bounce: out of memory" -
            // measured on UD-IQ3_XXS's first ~200-token prompt).  A half needs only one blob (the wave is
            // slots_half = c_bhalf / BL blobs), so halve the size down to one blob, then fall back to pageable aligned
            // memory (cudaMemcpyAsync stages it: slower, the same bytes).  Both halves end at the smaller size.
            if (!gp.c_bounce[h]) {
                int64_t want = gp.c_bhalf;
                cudaError_t e = cudaMallocHost((void**) &gp.c_bounce[h], (size_t) want);
                while (e != cudaSuccess && want > im.blob) {
                    (void) cudaGetLastError();
                    want = std::max<int64_t>(im.blob, want / 2);
                    e = cudaMallocHost((void**) &gp.c_bounce[h], (size_t) want);
                }
                if (e != cudaSuccess) {
                    (void) cudaGetLastError();
                    gp.c_bounce[h] = bounce_alloc_pageable((size_t) want);
                    if (!gp.c_bounce[h]) ck(e, "c_bounce");
                    gp.c_bounce_pg[h] = true;
                }
                if (want < gp.c_bhalf || gp.c_bounce_pg[h])
                    std::fprintf(stderr, "ds4_moe: chunk bounce half %d: %.0f -> %.0f MiB%s (the pinned budget is full)\n", h,
                                 (double) gp.c_bhalf / 1048576.0, (double) want / 1048576.0, gp.c_bounce_pg[h] ? ", pageable" : "");
                gp.c_bhalf = want;   // the other half (and later prompts) use at most this; a bigger half 0 is fine
            }
            ck(cudaEventCreateWithFlags(&gp.c_copied[h], cudaEventDisableTiming), "ev");
            ck(cudaEventCreateWithFlags(&gp.c_used[h], cudaEventDisableTiming), "ev");
            ck(cudaEventRecord(gp.c_used[h], gp.s), "ev");
        }
        ck(cudaStreamCreateWithFlags(&gp.s_cp, cudaStreamNonBlocking), "s_cp");
        gp.c_ready = true;
    }
    ds41_heapcheck("chunk:ready", n);
    im.pf_n = 0;   // a chunk does not use the decode prefetch staging
    im.pf_next_n = 0;
    im.pf_next_layer = -1;

    // ---- MMQ (Ds41MoeConfig::chunk_mmq): this layer's types covered -> streamed blobs sit `SL` apart in a half (BL
    // rounded up to whole blocks of every type, so each matrix is one MMQ "expert stride" away from the next)
    bool use_mmq = false;
    int64_t SL = BL;
#if defined(DS4_MOE_MMQ)
    namespace mmq = strata::prefill::mmq;
    MmqPlan MP;
    if (im.cfg.chunk_mmq && mmq::built()) {
        if (gp.m_ok.size() != gp.gll.size()) gp.m_ok.assign(gp.gll.size(), -1);
        int8_t& ok = gp.m_ok[(size_t) CI];
        MP = mmq_plan(GL, BL);
        if (ok < 0) {
            ok = MP.ok;
            if (!ok) std::fprintf(stderr, "ds4_moe: run_chunk: layer %lld stays on MMVQ (types %d/%d/%d)\n",
                                  (long long) layer, GL.gu_type, GL.up_type >= 0 ? GL.up_type : GL.gu_type, GL.d_type);
        }
        use_mmq = ok > 0 && MP.ok;
    }
    const int gt = MP.gt, ut = MP.ut, dt = MP.dt;   // the types MMQ multiplies (PTQ1_0 -> its Q2_0 copy)
    // STRATA_PROMPT_FUSED=1 (opt-in): this class's MMQ runs go to the fused kernels (ds41_pfused) when
    // they cover its gate/up and down types and the shape; any other class stays on MMQ.  Not MMQ's bits (see
    // ds41_pfused.hpp).  Decided once per class, said once.
    bool use_fused = false;
#if defined(DS4_MOE_PFUSED)
    if (use_mmq && ds41pf::enabled()) {
        if (gp.m_fz.size() != gp.gll.size()) gp.m_fz.assign(gp.gll.size(), -1);
        int8_t& fz = gp.m_fz[(size_t) CI];
        if (fz < 0) {
            const char* why = MP.tg || MP.tu || MP.td ? "a PTQ1_0 matrix (MMQ multiplies its Q2_0 copy)"
                              : ds41pf::uncovered(GL.gu_type, GL.up_type, GL.d_type, GL.n_embd, GL.n_ff, GL.up_off,
                                                  GL.down_off);
            fz = why == nullptr;
            std::fprintf(stderr, "ds4_moe: run_chunk: layer %lld class %lld (types %d/%d/%d): %s%s%s\n", (long long) layer,
                         (long long) CI, GL.gu_type, GL.up_type >= 0 ? GL.up_type : GL.gu_type, GL.d_type,
                         fz ? "fused prompt kernels" : "not covered by the fused kernels, stays on MMQ (",
                         fz ? "" : why, fz ? "" : ")");
        }
        use_fused = fz > 0;
    }
#endif
    if (use_mmq) {
        SL = MP.SL;
        int64_t cap = std::max<int64_t>(16384, n);
        // wide: a sub-run's rows are bounded by the call's largest expert run, not by its token count (the sub-run
        // split below keeps every launch under m_rows).  Up to 16384 tokens this is the classic cap; past it the MMQ
        // scratch (~35 KB a row) stops growing with the batch, and sub-runs split at m_rows instead of n rows.
        if (wide) {
            std::vector<int32_t> c((size_t) im.g.n_experts, 0);
            int32_t mx = 0;
            for (int64_t j = 0; j < NE; ++j)
                if (ids[j] >= 0 && ids[j] < im.g.n_experts) mx = std::max(mx, ++c[(size_t) ids[j]]);
            cap = std::max<int64_t>(16384, mx);
        }
        if (use_mmq && gp.m_rows < cap) {
            gp.free_mmq();
            gp.m_rows = cap;
            const int64_t FF = GL.n_ff;
            ck(cudaMalloc(&gp.m_gu, (size_t) cap * (size_t) (2 * FF) * 4), "m_gu");
            ck(cudaMalloc(&gp.m_h, (size_t) cap * (size_t) FF * 4), "m_h");
            ck(cudaMalloc(&gp.m_xg, mmq::q8_bytes(cap, H)), "m_xg");
            ck(cudaMalloc(&gp.m_xu, mmq::q8_bytes(cap, H)), "m_xu");
            ck(cudaMalloc(&gp.m_xd, mmq::q8_bytes(cap, FF)), "m_xd");
            ck(cudaMalloc(&gp.m_bnd, sizeof(int32_t) * (size_t) (im.g.n_experts + 1)), "m_bnd");
            ck(cudaMalloc(&gp.m_iota, sizeof(int32_t) * (size_t) (cap + 128)), "m_iota");   // + MMQ's id over-read (see c_dst)
            mmq::iota((int32_t*) gp.m_iota, cap + 128, gp.s);
            ds41_heapcheck("chunk:mmq-bufs", n);
            if (!gp.m_ctx) gp.m_ctx = new mmq::Context();   // never deleted (see Gpu::m_ctx)
        }
    }
#endif

    // ---- groups: distinct experts with their entries (token-major entry j = t*K + k writes parts row j) ----
    const int64_t NX = im.g.n_experts;
    ds41_heapcheck("chunk:buffers", n);
    std::vector<int32_t> cnt((size_t) NX, 0);
    int64_t NEP = 0;   // entries of this pass
    for (int64_t j = 0; j < NE; ++j) {
        if (ids[j] < 0 || ids[j] >= NX) return false;
        if (!in_pass(j)) continue;
        ++cnt[(size_t) ids[j]];
        ++NEP;
    }
    // processing order: VRAM-resident experts, then arena (DMA straight away), then file tier (read in the background
    // from the start of the call, so the arena DMAs and the reads overlap); entries are laid out in this order, so
    // consecutive experts of one class are adjacent in the sorted entry arrays (one launch per run)
    std::vector<int32_t> order[3];
    std::vector<int32_t> slot_e((size_t) NX, -1);
    for (int64_t e = 0; e < NX; ++e) {
        if (!cnt[(size_t) e]) continue;
        const int32_t sl = (gp.cache && !im.cfg.no_cache) ? gp.cache->slot_of(layer, e) : -1;
        slot_e[(size_t) e] = sl;
        order[sl >= 0 ? 0 : gp.arena.ptr(layer, e) ? 1 : 2].push_back((int32_t) e);
    }
    if (first_pass) rebal_count(im, layer, ids, NE);   // the conversation-adaptive arena's usage counts (all classes)
    // STRATA_ROUTE_LOG=<file> (diagnostic, off by default): every routed expert of this batch pass with its tier
    // (0 VRAM cache, 1 RAM arena, 2 file) and token count - turnbench's cross-turn overlap analysis reads it
    if (static FILE* rlog = std::getenv("STRATA_ROUTE_LOG") ? std::fopen(std::getenv("STRATA_ROUTE_LOG"), "a") : nullptr; rlog) {
        for (int t = 0; t < 3; ++t)
            for (int32_t e : order[t]) std::fprintf(rlog, "%lld %d %d %d\n", (long long) layer, e, t, cnt[(size_t) e]);
        std::fflush(rlog);
    }
    std::vector<int32_t> first((size_t) NX + 1, 0);
    {
        int32_t at = 0;
        for (const auto& o : order)
            for (int32_t e : o) {
                first[(size_t) e] = at;
                at += cnt[(size_t) e];
            }
    }
    std::vector<int32_t> dst((size_t) std::max<int64_t>(NEP, 1)), tok((size_t) std::max<int64_t>(NEP, 1)),
        fill(first.begin(), first.end() - 1);
    for (int64_t j = 0; j < NE; ++j) {
        if (!in_pass(j)) continue;
        const int32_t p = fill[(size_t) ids[j]]++;
        dst[(size_t) p] = (int32_t) j;
        tok[(size_t) p] = (int32_t) (j / K);
    }
    // entry arrays sorted by expert: uploaded once; each launch passes its groups' slices via grp_start offsets
    // (a later class pass reuses the buffers: same stream, so the previous pass's kernels read them first)
    ds41_heapcheck("chunk:plan", n);
    ck(cudaMemcpyAsync(gp.c_dst, dst.data(), sizeof(int32_t) * (size_t) NEP, cudaMemcpyHostToDevice, gp.s), "c_dst");
    ck(cudaMemcpyAsync(gp.c_tokv, tok.data(), sizeof(int32_t) * (size_t) NEP, cudaMemcpyHostToDevice, gp.s), "c_tok");

    // ---- activations (the first class pass only) ----
    const float* XD = wide ? x_dev : (const float*) gp.c_x;   // the input rows on the card
    if (first_pass && !wide) ck(cudaMemcpyAsync(gp.c_x, x_host, (size_t) n * (size_t) H * 4, cudaMemcpyHostToDevice, gp.s), "c_x h2d");
    const size_t xq_col = strata::kernels::native_q8_1_bytes((int) H, 1);
    if (first_pass && strata::kernels::native_q8_1_bytes((int) H, 8) != 8 * xq_col) {
        std::fprintf(stderr, "ds4_moe: run_chunk: q8_1 layout is not per-column contiguous\n");
        return false;
    }
    auto quantize_xq = [&]() {   // the MMVQ quantizer takes <= 8 columns per call; columns are contiguous per token, so step through them
        for (int c0 = 0; c0 < n; c0 += 8)
            strata::kernels::native_quantize_q8_1(XD + (size_t) c0 * (size_t) H, (uint8_t*) gp.c_xq + (size_t) c0 * xq_col,
                                                  (int) H, std::min(8, n - c0), gp.s);
    };
    if (first_pass) gp.c_xq_ok = false;
    if (first_pass && !wide) {
        quantize_xq();
        gp.c_xq_ok = true;
    }
    // a wide call's MMVQ inputs, made on its first MMVQ launch (VRAM-resident experts, a class MMQ does not cover, a
    // run that is not strided, a PTQ1_0 run with no room for m_tc): c_xq and c_scratch for THIS call's n tokens
    // (cap_entries stays NE = n * K, so the scratch layout, the kernels and their choices are the classic call's).  A
    // failed allocation gives both back and fails this call with c_mmvq_oom set; chunk_xdev_split then reruns it in
    // narrower pieces (the scratch is ~n * K rows, so it shrinks with the piece).
    bool mmvq_oom = false;
    auto ensure_mmvq = [&]() -> bool {
        if (gp.c_xq_ok) return true;
        if (gp.c_mmvq_tok < n) {
            for (void* p : {gp.c_xq, gp.c_scratch}) if (p) cudaFree(p);
            gp.c_xq = gp.c_scratch = nullptr;
            gp.c_mmvq_tok = 0;
            const bool got = cudaMalloc(&gp.c_xq, (size_t) n * xq_col) == cudaSuccess &&
                             cudaMalloc(&gp.c_scratch, strata::kernels::native_expert_scratch_bytes(NE, im.g.n_ff)) == cudaSuccess;
            if (!got) {
                (void) cudaGetLastError();
                if (gp.c_xq) cudaFree(gp.c_xq);   // (c_scratch is null: its cudaMalloc failed or never ran)
                gp.c_xq = gp.c_scratch = nullptr;
                return false;
            }
            gp.c_mmvq_tok = n;
        }
        quantize_xq();
        gp.c_xq_ok = true;
        return true;
    };

    // a launch over groups `es` (expert ids) whose blobs are at `ptrs`: grp_start are offsets into the sorted entries
    std::vector<int32_t> lstart;
#if defined(DS4_MOE_MMQ)
    // MMQ over experts es[q0, q1) at ptrs[q0] + (q - q0) * SL: three products (gate, up -> SwiGLU -> down) over their
    // sorted entries [r0, r1); the down product writes each entry's parts row through c_dst
    std::vector<int32_t> mbnd;
    auto mmq_launch = [&](const std::vector<int32_t>& es, const std::vector<unsigned long long>& ptrs, size_t q0,
                          size_t q1) {
        const int64_t r0 = first[(size_t) es[q0]], r1 = first[(size_t) es[q1 - 1]] + cnt[(size_t) es[q1 - 1]];
        const int64_t R = r1 - r0, FF = GL.n_ff;
        int64_t maxr = 0;
        mbnd.clear();
        for (size_t q = q0; q < q1; ++q) {
            mbnd.push_back(first[(size_t) es[q]] - (int32_t) r0);
            maxr = std::max<int64_t>(maxr, cnt[(size_t) es[q]]);
        }
        mbnd.push_back((int32_t) R);
        ck(cudaMemcpyAsync(gp.m_bnd, mbnd.data(), sizeof(int32_t) * mbnd.size(), cudaMemcpyHostToDevice, gp.s), "m_bnd");
        const int32_t* tokr = (const int32_t*) gp.c_tokv + r0;
        const uint8_t* base = (const uint8_t*) ptrs[q0];
#if defined(DS4_MOE_PFUSED)
        if (use_fused) {   // gate/up + clamped SwiGLU + H (int8) + down in two launches, rows from the same sorted entries
            if (prof) ++g_cprof.mmq_subruns;
            const int nq = (int) (q1 - q0);
            ds41pf::Run fr;
            fr.base = base;
            fr.stride = (size_t) SL;
            fr.n_exp = nq;
            fr.gu_type = GL.gu_type;
            fr.d_type = GL.d_type;
            fr.gu_row = GL.gu_row;
            fr.d_row = GL.d_row;
            fr.up_off = GL.up_off;
            fr.down_off = GL.down_off;
            fr.swiglu_limit = GL.swiglu_limit;
            fr.off = (const int32_t*) gp.m_bnd;
            fr.tr = ds41pf::pick_tile(R, nq);
            std::vector<int32_t> tl(ds41pf::tiles_bytes(R, nq) / sizeof(int32_t));
            fr.n_tiles = ds41pf::build_tiles(mbnd.data(), nq, fr.tr, tl.data());
            ck(cudaMemcpyAsync(gp.m_xg, tl.data(), sizeof(int32_t) * 2 * (size_t) fr.n_tiles, cudaMemcpyHostToDevice, gp.s),
               "fused tiles");
            fr.tiles = (const int32_t*) gp.m_xg;
            ds41pf::quantize_rows(XD, tokr, R, H, gp.m_h, gp.s);
            ds41pf::experts(fr, gp.m_h, gp.m_gu, (const int32_t*) gp.c_dst + r0, (float*) gp.c_parts, gp.s);
            return;
        }
#endif
        mmq::quantize(XD, tokr, gp.m_xg, gt, H, H, R, gp.s);
        if (ut != gt) mmq::quantize(XD, tokr, gp.m_xu, ut, H, H, R, gp.s);
        // PTQ1_0 matrices of the run -> their Q2_0 copies in m_tc (one launch per transcoded role; the staged blobs
        // are SL apart, the copies SL2 apart; same stream, so the copies are done before the products read them)
        const int nq = (int) (q1 - q0);
        uint8_t* tc = (uint8_t*) gp.m_tc;
        cudaEvent_t tc0 = nullptr, tc1 = nullptr;
        const bool tcp = prof && (MP.tg || MP.tu || MP.td);
        if (tcp) {
            cudaEventCreate(&tc0);
            cudaEventCreate(&tc1);
            cudaEventRecord(tc0, gp.s);
        }
        if (MP.tg) ds41_ptq1_to_q2_0_strided(base, (size_t) SL, tc + MP.g2, MP.SL2, MP.g_bytes, nq, gp.s);
        if (MP.tu) ds41_ptq1_to_q2_0_strided(base + GL.up_off, (size_t) SL, tc + MP.u2, MP.SL2, MP.u_bytes, nq, gp.s);
        if (MP.td) ds41_ptq1_to_q2_0_strided(base + GL.down_off, (size_t) SL, tc + MP.d2, MP.SL2, MP.d_bytes, nq, gp.s);
        if (tcp) {
            cudaEventRecord(tc1, gp.s);
            tcev.emplace_back(tc0, tc1);
            g_cprof.tc_gb += (double) nq * (double) (MP.g_bytes + MP.u_bytes + MP.d_bytes) / 1e9;
        }
        if (prof) ++g_cprof.mmq_subruns;
        mmq::Product p;
        p.n = nq;
        p.bounds = (const int32_t*) gp.m_bnd;
        p.total_rows = R;
        p.max_rows = maxr;
        p.w = MP.tg ? tc + MP.g2 : base; p.expert_bytes = MP.tg ? MP.SL2 : (size_t) SL;
        p.type = gt; p.w_rows = FF; p.w_cols = H; p.xq = gp.m_xg;
        p.ids = (const int32_t*) gp.m_iota; p.dst = (float*) gp.m_gu; p.ld_dst = 2 * FF;
        gp.m_ctx->run(p, gp.s);
        p.w = MP.tu ? tc + MP.u2 : base + GL.up_off; p.expert_bytes = MP.tu ? MP.SL2 : (size_t) SL;
        p.type = ut; p.xq = ut != gt ? gp.m_xu : gp.m_xg; p.dst = (float*) gp.m_gu + FF;
        gp.m_ctx->run(p, gp.s);
        if (std::isfinite(GL.swiglu_limit))   // DeepSeek-V4 (every layer clamps at 10)
            mmq::swiglu_clamp((const float*) gp.m_gu, (float*) gp.m_h, R, FF, false, GL.swiglu_limit, gp.s);
        else
            mmq::swiglu((const float*) gp.m_gu, (float*) gp.m_h, R, FF, false, gp.s);
        mmq::quantize((const float*) gp.m_h, nullptr, gp.m_xd, dt, FF, FF, R, gp.s);
        p.w = MP.td ? tc + MP.d2 : base + GL.down_off; p.expert_bytes = MP.td ? MP.SL2 : (size_t) SL;
        p.type = dt; p.w_rows = H; p.w_cols = FF; p.xq = gp.m_xd;
        p.ids = (const int32_t*) gp.c_dst + r0; p.dst = (float*) gp.c_parts; p.ld_dst = H;
        gp.m_ctx->run(p, gp.s);
    };
#endif
    auto launch1 = [&](const std::vector<int32_t>& es, const std::vector<unsigned long long>& ptrs) {
        if (es.empty()) return;
#if defined(DS4_MOE_MMQ)
        bool strided = use_mmq;
        for (size_t q = 1; strided && q < ptrs.size(); ++q) strided = ptrs[q] == ptrs[0] + q * (unsigned long long) SL;
        // the run's PTQ1_0 copies need m_tc: sized for one device half's experts, capped by free VRAM (a sub-run
        // then holds at most tc_max experts); none -> this run stays on MMVQ
        size_t tc_max = SIZE_MAX;
        if (strided && MP.SL2 > 0) {
            const size_t want = (size_t) std::max<int64_t>(1, gp.c_half / SL) * MP.SL2;
            if (gp.m_tc_cap < want) {
                if (gp.m_tc) cudaFree(gp.m_tc);
                gp.m_tc = nullptr;
                gp.m_tc_cap = 0;
                size_t fr = 0, tot = 0;
                cudaMemGetInfo(&fr, &tot);
                fr = ds41_vram_quant(fr, "mmq transcode buffer");   // the sub-run split (STRATA_VRAM_QUANT_MIB)
                const size_t keep = (size_t) 2 << 30;   // room for the dense pass buffer (grows with the prompt)
                // at most STRATA_MMQ_TC_GIB (1): taking all the free VRAM squeezed the next-layer prestage region
                // (3.00 -> 1.37 GiB) and cost the dense half ~1.2 s on an 8K prompt; 1 GiB = ~80 transcoded experts
                // per MMQ launch
                const char* tce = std::getenv("STRATA_MMQ_TC_GIB");
                const size_t tc_cap = (size_t) ((tce ? std::atof(tce) : 1.0) * 1073741824.0);
                size_t got = fr > keep ? std::min(std::min(want, tc_cap), fr - keep) : 0;
                got = got / MP.SL2 * MP.SL2;
                ds41_vram_decision("mmq transcode buffer", "transcode buffer %.1f MiB (want %.1f)", got / 1048576.0, want / 1048576.0);
                if (got >= MP.SL2 && cudaMalloc(&gp.m_tc, got) == cudaSuccess) gp.m_tc_cap = got;
                else { (void) cudaGetLastError(); gp.m_tc = nullptr; }
            }
            tc_max = gp.m_tc_cap / MP.SL2;
            if (tc_max == 0) strided = false;
        }
        if (strided) {   // sub-runs of at most m_rows entries (one expert has <= n <= m_rows) and tc_max experts
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            if (prof) {
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                cudaEventRecord(e0, gp.s);
            }
            size_t q0 = 0;
            int64_t rows = 0;
            for (size_t q = 0; q < es.size(); ++q) {
                if (rows + cnt[(size_t) es[q]] > gp.m_rows || q - q0 >= tc_max) {
                    mmq_launch(es, ptrs, q0, q);
                    q0 = q;
                    rows = 0;
                }
                rows += cnt[(size_t) es[q]];
            }
            mmq_launch(es, ptrs, q0, es.size());
            if (prof) {
                cudaEventRecord(e1, gp.s);
                kev.emplace_back(e0, e1);
                kev_res.push_back(in_resident ? 1 : 0);
            }
            return;
        }
#endif
        if (mmvq_oom) return;
        if (!ensure_mmvq()) {
            std::fprintf(stderr, "ds4_moe: run_chunk (wide): the MMVQ buffers for %d tokens did not fit - rerunning narrower\n", n);
            mmvq_oom = true;
            return;
        }
        lstart.clear();
        // cap_entries = NE, not this launch's count: the kernel's scratch regions are laid out by it and entries are
        // indexed absolutely (grp_start); its SwiGLU pass visits only [grp_start[0], grp_start[ng]).
        for (int32_t e : es) lstart.push_back(first[(size_t) e]);
        // the kernel walks entries [grp_start[g], grp_start[g+1]); groups here are not adjacent in the sorted
        // arrays, so each launch covers ONE contiguous run: callers pass experts in ascending id order and runs are
        // split where they are not adjacent (see below)
        lstart.push_back(first[(size_t) es.back()] + cnt[(size_t) es.back()]);
        const int32_t ng = (int32_t) es.size();
        ck(cudaMemcpyAsync(gp.c_ptr, ptrs.data(), sizeof(unsigned long long) * es.size(), cudaMemcpyHostToDevice, gp.s), "c_ptr");
        ck(cudaMemcpyAsync(gp.c_start, lstart.data(), sizeof(int32_t) * lstart.size(), cudaMemcpyHostToDevice, gp.s), "c_start");
        ck(cudaMemcpyAsync(gp.c_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice, gp.s), "c_ng");
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        if (prof) {
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, gp.s);
        }
        strata::kernels::native_expert_grouped(GL, (const unsigned long long*) gp.c_ptr, (const int32_t*) gp.c_start,
                                              (const int32_t*) gp.c_ng, (const int32_t*) gp.c_dst,
                                              (const int32_t*) gp.c_tokv, ng, NE, gp.c_xq, gp.c_scratch,
                                              (float*) gp.c_parts, gp.s, ng);
        if (prof) {
            cudaEventRecord(e1, gp.s);
            kev.emplace_back(e0, e1);
            kev_res.push_back(in_resident ? 1 : 0);
        }
        // the host vectors above are pageable: cudaMemcpyAsync has staged them before returning
    };
    // STRATA_PSTAGE_MMQ: a run out of the prestage region whose blobs are not all one MMQ stride apart (the region
    // keeps a slot for every arena expert of the layer, so one this call does not route leaves a gap) goes out as its
    // strided pieces, each on MMQ, instead of whole on MMVQ.  Resident (VRAM cache) runs are left as they were.
    auto launch = [&](const std::vector<int32_t>& es, const std::vector<unsigned long long>& ptrs) {
#if defined(DS4_MOE_MMQ)
        if (use_mmq && pstage_mmq() && !in_resident && ptrs.size() > 1) {
            size_t a = 0;
            for (size_t q = 1; q <= ptrs.size(); ++q) {
                if (q < ptrs.size() && ptrs[q] == ptrs[q - 1] + (unsigned long long) SL) continue;
                if (a == 0 && q == ptrs.size()) break;   // one strided run already
                launch1(std::vector<int32_t>(es.begin() + (std::ptrdiff_t) a, es.begin() + (std::ptrdiff_t) q),
                        std::vector<unsigned long long>(ptrs.begin() + (std::ptrdiff_t) a, ptrs.begin() + (std::ptrdiff_t) q));
                a = q;
            }
            if (a == ptrs.size()) return;
        }
#endif
        launch1(es, ptrs);
    };
    // ---- resident experts: adjacent in the entry order -> one launch
    std::vector<int32_t> run_e;
    std::vector<unsigned long long> run_p;
    int64_t ent_hit = 0, ent_str = 0;
    for (int32_t e : order[0]) {
        run_e.push_back(e);
        run_p.push_back((unsigned long long) gp.cache->device_slot(slot_e[(size_t) e]));
        ent_hit += cnt[(size_t) e];
    }
    launch(run_e, run_p);
    in_resident = false;

    // ---- streamed experts: arena ones, then the file tier, in batches that fit one device half.  File-tier blobs
    // are read by a background pool into pinned slots (both bounce halves, `cap` blobs; more = waves) from here on;
    // a batch waits only for the blobs it DMAs.
    // chunk_prestage: this layer's arena experts may already sit in a device half (issued by the previous call)
    std::vector<int32_t> arena_e(order[1]);
    // lazy prestage (a call narrower than STRATA_PRESTAGE_MIN, which skipped the eager one): the same region layout,
    // filled now that the routing is known with only the arena experts this call routes - production's kernels and
    // numerics, without DMAing the ~40% of a small turn's layer it never uses
    // (first_pass: once per layer, marking the routed arena experts of EVERY format class - the eager fill covers all
    // classes too, and a later class pass must find its experts in the region exactly as it would have)
    if (gp.p_lazy_layer == (int) layer && first_pass && gp.s_cp && gp.arena.base && !gp.p_off && chunk_pstage_alloc(im)) {
        gp.p_lazy_layer = -1;
        std::vector<int32_t> routed((size_t) NX, 0);
        int nr = 0;
        for (int64_t j = 0; j < NE; ++j) {
            const int32_t e = ids[j];
            if (routed[(size_t) e] || !gp.arena.ptr(layer, e)) continue;
            if (gp.cache && !im.cfg.no_cache && gp.cache->slot_of(layer, e) >= 0) continue;
            routed[(size_t) e] = 1;
            ++nr;
        }
        gp.p_layer = -1;
        if (nr) chunk_pstage_fill(im, layer, routed.data());
    }
    if (gp.p_layer == (int) layer && !arena_e.empty()) {   // layer prestage: launch the arena experts already on the card
        std::vector<int32_t> es, rest;
        std::vector<unsigned long long> ps;
        for (int32_t e : arena_e) {
            const unsigned long long pp = gp.p_ptr[(size_t) e];
            if (!pp) { rest.push_back(e); continue; }
            es.push_back(e);
            ps.push_back(pp);
            ent_str += cnt[(size_t) e];
        }
        if (!es.empty()) {
            ck(cudaStreamWaitEvent(gp.s, gp.p_copied, 0), "wait pstage");
            std::vector<int32_t> re;
            std::vector<unsigned long long> rp;
            for (size_t q = 0; q < es.size(); ++q) {
                if (!re.empty() && first[(size_t) re.back()] + cnt[(size_t) re.back()] != first[(size_t) es[q]]) {
                    launch(re, rp);
                    re.clear();
                    rp.clear();
                }
                re.push_back(es[q]);
                rp.push_back(ps[q]);
            }
            launch(re, rp);
            ck(cudaEventRecord(gp.p_used, gp.s), "pstage used");
            gp.p_used_rec = true;
        }
        arena_e = std::move(rest);
    }
    int h0 = 0;   // the first half the batch loop below uses
    bool used_pre = false;
    if (gp.c_pre_layer == (int) layer && gp.c_pre_sl == SL) {
        std::vector<int32_t> pidx((size_t) NX, -1);
        for (size_t i = 0; i < gp.c_pre_e.size(); ++i) pidx[(size_t) gp.c_pre_e[i]] = (int32_t) i;
        std::vector<int32_t> es, rest;
        std::vector<unsigned long long> ps;
        for (int32_t e : order[1]) {
            if (pidx[(size_t) e] < 0) { rest.push_back(e); continue; }
            es.push_back(e);
            ps.push_back((unsigned long long) ((uint8_t*) gp.c_stage[gp.c_pre_half] + (size_t) pidx[(size_t) e] * (size_t) SL));
            ent_str += cnt[(size_t) e];
        }
        if (!es.empty()) {
            ck(cudaStreamWaitEvent(gp.s, gp.c_copied[gp.c_pre_half], 0), "wait prestaged");
            // runs adjacent in the entry order AND in the half (strided: one MMQ launch per run)
            std::vector<int32_t> re;
            std::vector<unsigned long long> rp;
            for (size_t q = 0; q < es.size(); ++q) {
                if (!re.empty() && (first[(size_t) re.back()] + cnt[(size_t) re.back()] != first[(size_t) es[q]] ||
                                    rp.back() + (unsigned long long) SL != ps[q])) {
                    launch(re, rp);
                    re.clear();
                    rp.clear();
                }
                re.push_back(es[q]);
                rp.push_back(ps[q]);
            }
            launch(re, rp);
            ck(cudaEventRecord(gp.c_used[gp.c_pre_half], gp.s), "used prestaged");
            used_pre = true;
        }
        arena_e = std::move(rest);
        h0 = 1 - gp.c_pre_half;
    }
    gp.c_pre_layer = -1;
    // ---- STRATA_CHUNK_CPU: the arena experts of few tokens (and with _PAGEABLE, the unpinned ones) to the CPU pool
    const int ccpu_k = chunk_cpu_env().k;
    const bool ccpu_pg = chunk_cpu_env().pg;
    const int ccpu_maxn = chunk_cpu_env().maxn;
    static const int ccpu_big = std::getenv("STRATA_CHUNK_CPU_BIG") ? std::max(0, std::atoi(std::getenv("STRATA_CHUNK_CPU_BIG"))) : ccpu_k;
    static const int ccpu_big_n = std::getenv("STRATA_CHUNK_CPU_BIG_N") ? std::atoi(std::getenv("STRATA_CHUNK_CPU_BIG_N")) : 1024;
    const int ccpu_now = ccpu_k > 0 && n > ccpu_big_n ? ccpu_big : ccpu_k;   // STRATA_CHUNK_CPU=0 is off at every size (ds41_local.py sets it under 170 GB)
    static bool ccpu_said = false;
    if (first_pass) g_ccpu.off = 0;   // the last layer's rows were consumed before its final sync
    std::thread ccpu_th;
    int64_t ccpu_rows = 0, ccpu_r0 = 0;
    double ccpu_ms = 0;
    if ((ccpu_now > 0 || ccpu_pg) && n <= ccpu_maxn && im.pool && x_host && !im.cfg.saliency && !arena_e.empty()) {
        std::vector<int32_t> keep, ce;
        int ccls = -1;
        for (int32_t e : arena_e) {
            bool c = cnt[(size_t) e] <= ccpu_now || (ccpu_pg && !chunk_arena_pinned(gp.arena, layer, e));
            const int k = im.g.cls(layer, e);
            if (c && ccls >= 0 && k != ccls) c = false;   // one format (one activation) per pool batch
            if (c) { ccls = k; ce.push_back(e); ccpu_rows += cnt[(size_t) e]; }
            else keep.push_back(e);
        }
        if (!ce.empty() && chunk_cpu_reserve(ccpu_rows, NE, H)) {
            if (!ccpu_said) {
                ccpu_said = true;
                std::fprintf(stderr, "ds4_moe: STRATA_CHUNK_CPU=%d%s: batch experts of <= %d tokens (%d over 1,024)%s on the CPU pool (batches <= %d tokens)\n",
                             ccpu_k, ccpu_pg ? " +PAGEABLE" : "", ccpu_k, ccpu_big, ccpu_pg ? " and the arena's unpinned ones" : "", ccpu_maxn);
            }
            arena_e = std::move(keep);
            ccpu_r0 = g_ccpu.off;
            g_ccpu.off += ccpu_rows;
            const cpu::NativeFmt& fc = im.fl[(size_t) ccls];
            const bool q2 = cpu::q2_native_kernels(fc.gu_type);
            if (q2 && (int64_t) g_ccpu.aq.size() < n) g_ccpu.aq.resize((size_t) n);
            if (!q2 && (int64_t) g_ccpu.na.size() < (int64_t) n * (int64_t) cpu::kNativeActBytes)
                g_ccpu.na.resize((size_t) n * cpu::kNativeActBytes);
            std::vector<char> need((size_t) n, 0);
            g_ccpu.jobs.clear();
            int64_t r = ccpu_r0;
            for (int32_t e : ce) {
                const uint8_t* blob = gp.arena.ptr(layer, e);
                cpu::ExpertJobMulti* jb = nullptr;
                for (int32_t q = first[(size_t) e]; q < first[(size_t) e] + cnt[(size_t) e]; ++q, ++r) {
                    if (!jb || jb->nt == cpu::MAXT) {
                        g_ccpu.jobs.emplace_back();
                        jb = &g_ccpu.jobs.back();
                        jb->blob = blob;
                        jb->nt = 0;
                        jb->fmt = &fc;
                    }
                    const int32_t t = tok[(size_t) q];
                    need[(size_t) t] = 1;
                    if (q2) jb->act[jb->nt] = &g_ccpu.aq[(size_t) t];
                    else jb->nact[jb->nt] = g_ccpu.na.data() + (size_t) t * cpu::kNativeActBytes;
                    jb->out[jb->nt] = g_ccpu.h + (size_t) r * (size_t) H;
                    g_ccpu.hj[(size_t) r] = dst[(size_t) q];
                    ++jb->nt;
                }
            }
            ccpu_th = std::thread([&im, &fc, q2, need = std::move(need), x_host, H, n, r0 = ccpu_r0, rows = ccpu_rows, &ccpu_ms]() {
                const double c0 = now_ms();
                for (int t = 0; t < n; ++t) {
                    if (!need[(size_t) t]) continue;
                    if (q2) cpu::act_quant_any(x_host + (size_t) t * H, (int) H, g_ccpu.aq[(size_t) t]);
                    else cpu::native_quant_act(fc, x_host + (size_t) t * H, g_ccpu.na.data() + (size_t) t * cpu::kNativeActBytes);
                }
                std::memset(g_ccpu.h + (size_t) r0 * (size_t) H, 0, (size_t) rows * (size_t) H * 4);
                im.pool->run_split_multi_native(fc, g_ccpu.jobs.data(), (int) g_ccpu.jobs.size());
                ccpu_ms = now_ms() - c0;
            });
        } else {
            ccpu_rows = 0;
        }
    }
    std::vector<int32_t> stream_e(arena_e);
    stream_e.insert(stream_e.end(), order[2].begin(), order[2].end());
    for (int32_t e : stream_e) ent_str += cnt[(size_t) e];
    const size_t nA = arena_e.size(), nF = order[2].size();
    // ---- chunk_prefetch: layer l's file-tier experts may already sit in a pinned slab (read while layer l-1 ran).
    // The slab holds EVERY file-tier expert of the layer, so this pass's own file-tier set is a subset of it; if it
    // is not (a stale slab, or no slab), the on-demand wave reader below runs exactly as before.
    int64_t pf_slab = -1;
    if (im.cstage && nF && im.cstage->layer[im.cstage->cur] == layer) {
        const std::vector<int32_t>& si = im.cstage->idx[im.cstage->cur];
        bool covers = true;
        for (size_t k = 0; k < nF && covers; ++k) covers = si[(size_t) order[2][k]] >= 0;
        if (covers) pf_slab = im.cstage->cur;
    }
    if (im.cstage && nF) {
        g_pf.dmas += (int64_t) nF;
        if (pf_slab < 0) ++g_pf.off;
    }
    // ---- STRATA_BM_PREFILL_READAHEAD: some of this layer's file-tier experts may be guesses read into a slab while the
    // previous layer ran (ra_hint).  Those DMA from the slab; the wave reader below reads only the rest (`wv`, in file
    // order of k).  Entry layout, launch grouping and the bytes DMAed are unchanged: only the source pointer differs.
    // Without a read-ahead slab for this layer wv IS order[2] and every line below runs as before.
    int ra_s = -1;
    std::vector<int32_t> ra_q, ra_wv;   // per file blob k: its slab index or -1; the blobs left to the wave reader
    std::vector<size_t> ra_wpos;        // per file blob k: its position in ra_wv (unused for slab blobs)
    if (im.rstage && nF && pf_slab < 0) {
        RaStage& rs = *im.rstage;
        for (int i = 0; i < 2; ++i)
            if (rs.layer[i] == layer) ra_s = i;
        if (ra_s >= 0) {
            ra_q.assign(nF, -1);
            ra_wpos.assign(nF, 0);
            for (size_t k = 0; k < nF; ++k) {
                const int32_t q = rs.idx[ra_s][(size_t) order[2][k]];
                // dropped (state 3) by ra_retarget: never read - a miss like an unguessed one
                if (q >= 0 && rs.state[ra_s][(size_t) q].load(std::memory_order_acquire) != 3) {
                    ra_q[k] = q;
                    ++g_ra.hit;
                } else {
                    ra_wpos[k] = ra_wv.size();
                    ra_wv.push_back(order[2][k]);
                    ++g_ra.miss;
                }
            }
        }
    }
    const std::vector<int32_t>& wv = ra_s >= 0 ? ra_wv : order[2];
    const size_t nW = wv.size();
    bool ra_dma = false;   // a DMA was queued out of the read-ahead slab (its `used` event is recorded after the loop)
    const int64_t per_half = std::max<int64_t>(1, gp.c_half / SL);
    const size_t slots_half = (size_t) std::max<int64_t>(1, gp.c_bhalf / BL), cap = 2 * slots_half;
    auto slot_ptr = [&](size_t k) { return gp.c_bounce[(k % cap) / slots_half] + ((k % cap) % slots_half) * (size_t) BL; };
    std::vector<std::atomic<int>> ready(nF), pdone(nF);   // pdone: parts of a blob read (STRATA_WAVE_PARTS)
    for (auto& r : ready) r.store(0, std::memory_order_relaxed);
    for (auto& r : pdone) r.store(0, std::memory_order_relaxed);
    std::atomic<size_t> rnext{0}, rdone{0};
    std::atomic<double> t_rd_last{0};
    size_t wave_end = 0;   // reads issued for file blobs [0, wave_end)
    std::vector<std::thread> readers;
    double t_file = 0, t_rd0 = 0;
    struct WmSeg { uint64_t off, len; uint8_t* dst; size_t q; };   // STRATA_WAVE_MERGE: one file span -> blob q's slot
    struct WmPiece { uint64_t a, b; size_t s0, s1; };              // one read: file bytes [a, b) of the run wm_seg[s0, s1)
    std::vector<WmSeg> wm_seg;
    std::vector<WmPiece> wm_piece;
    std::vector<int64_t> wm_tot;   // per file blob: its bytes (published when pdone reaches them)
    auto start_wave = [&]() {   // the next `cap` file blobs (their slots must be free: the caller made sure)
        for (auto& t : readers) t.join();
        readers.clear();
        const size_t w0 = wave_end, w1 = std::min(nW, wave_end + cap);
        wave_end = w1;
        // STRATA_WAVE_THREADS (default 32, was 8): the on-demand reader's threads - small batch turns read only their
        // routed file-tier experts here, so this is their NVMe queue depth.  s11, +272-token turn at 512K: 8 / 16 / 32
        // threads -> batch 14.89 / 13.78 / 13.55 s (3.17 / 3.61 / 3.79 GB/s)
        static const int wave_threads = std::getenv("STRATA_WAVE_THREADS") ? std::max(1, std::min(64, std::atoi(std::getenv("STRATA_WAVE_THREADS")))) : 32;
        // STRATA_WAVE_PARTS (default 8): each blob split into parts read by different threads (read_part, as D3) -
        // a blob is 3 tensor spans, and one thread reading them in turn left the queue shallow.  1 = whole blobs.
        // s11, +272-token turn (32 threads): parts 1 / 4 / 8 -> 3.60 / 5.02 / 5.29 GB/s, batch 14.25 / 11.17 / 10.68 s,
        // tokens identical (exact routing)
        static const size_t P = (size_t) (std::getenv("STRATA_WAVE_PARTS") ? std::max(1, std::min(16, std::atoi(std::getenv("STRATA_WAVE_PARTS")))) : 8);
        // REVERTED 2026-10-15 21:10 (s13c): STRATA_READ_SORTED (issue a wave's parts in FILE-OFFSET order) was tried
        // and SEGFAULTED in the batch (exit 139) - see V41_START_HERE's 13c block.  Not worth re-attempting blind:
        // the source's own note puts the whole scattered-vs-dd gap at ~9% (4.65 vs 5.1 GB/s), and at PROMPT size the
        // two orderable knobs (STRATA_WAVE_PARTS 4 / 16) measured 0% (320.9 / 316.5 / 320.9 tok/s), i.e. inside the
        // 1.5-4.3% noise.  The prefill lever is the batch width (fewer whole-file-tier sweeps), not read order.
        // STRATA_WAVE_MERGE=G (after antirez-ds4 10-21; default 16, 0 = the parts reader above): the wave's reads in
        // FILE-OFFSET order with touching spans merged.  The ids ascend, so each tensor's spans already do - but a blob is
        // three spans in three tensors (gate | up | down), read as P parts each, so the queue hops between the tensors
        // and never reads across an expert boundary.  Here each group of G consecutive blobs has its spans sorted by
        // offset, every run of touching spans (neighbouring file-tier experts) is read as pieces of
        // STRATA_WAVE_MERGE_KB (default 2048) through one O_DIRECT bounce each, and the bytes are copied out to the
        // blobs' slots.  A blob is published when all its bytes are in; a group's blobs land together, so G bounds how
        // late the first does (the wave is ~a layer: whole-wave order would hold every blob until the down tensor).
        // Same bytes into the same slots: exact.  Measured (64 GB, arena 31): expert phase -18% on a ~330-token prompt
        // and -20% at 20.6K tokens (file tier 2.66 -> 3.71 GB/s of reader time); 4K md5 unchanged at arena 140 and 31.
        static const int wave_merge = std::getenv("STRATA_WAVE_MERGE") ? std::max(0, std::min(4096, std::atoi(std::getenv("STRATA_WAVE_MERGE")))) : 16;
        static const uint64_t piece = (uint64_t) (std::getenv("STRATA_WAVE_MERGE_KB") ? std::max(64, std::min(65536, std::atoi(std::getenv("STRATA_WAVE_MERGE_KB")))) : 2048) * 1024;
        if (wave_merge > 0) {
            wm_seg.clear();
            wm_piece.clear();
            if (wm_tot.size() < nF) wm_tot.assign(nF, 0);
            bool ok = true;
            for (size_t g0 = w0; g0 < w1 && ok; g0 += (size_t) wave_merge) {
                const size_t g1 = std::min(w1, g0 + (size_t) wave_merge), sb = wm_seg.size();
                for (size_t q = g0; q < g1 && ok; ++q) {
                    uint64_t off[3], by[3], at = 0;
                    ok = im.blobs->file_spans(layer, wv[q], off, by);
                    for (int r = 0; r < 3 && ok; ++r) {
                        if (by[r]) wm_seg.push_back({off[r], by[r], slot_ptr(q) + at, q});
                        at += by[r];
                    }
                    wm_tot[q] = (int64_t) at;
                }
                if (!ok) break;
                std::sort(wm_seg.begin() + (std::ptrdiff_t) sb, wm_seg.end(), [](const WmSeg& x, const WmSeg& y) { return x.off < y.off; });
                for (size_t i = sb; i < wm_seg.size();) {   // runs of touching spans, cut at 4 KiB-aligned piece ends
                    size_t j = i + 1;
                    uint64_t end = wm_seg[i].off + wm_seg[i].len;
                    while (j < wm_seg.size() && wm_seg[j].off == end) end += wm_seg[j++].len;
                    for (uint64_t a = wm_seg[i].off; a < end;) {
                        const uint64_t b = std::min(end, (a & ~(uint64_t) 4095) + piece);
                        wm_piece.push_back({a, b, i, j});
                        a = b;
                    }
                    i = j;
                }
            }
            if (ok) {
                const size_t np = wm_piece.size(), nb = (size_t) piece + 8192;
                const int nth = (int) std::min<size_t>((size_t) wave_threads, np);
                if (gp.wm_bytes != nb) {
                    for (uint8_t* p : gp.wm_buf) ds41_sys::aligned_free(p);
                    gp.wm_buf.clear();
                    gp.wm_bytes = nb;
                }
                while ((int) gp.wm_buf.size() < nth) gp.wm_buf.push_back((uint8_t*) ds41_sys::aligned_alloc(4096, nb));
                rnext.store(0);
                for (int k = 0; k < nth; ++k)
                    readers.emplace_back([&, np, k]() {
                        uint8_t* sc = gp.wm_buf[(size_t) k];
                        for (size_t x; (x = rnext.fetch_add(1)) < np;) {
                            const WmPiece& pc = wm_piece[x];
                            const uint8_t* src = im.blobs->read_span_direct(pc.a, (size_t) (pc.b - pc.a), sc, gp.wm_bytes);
                            if (!src) {
                                std::fprintf(stderr, "ds4_moe: merged wave read of %llu bytes refused\n", (unsigned long long) (pc.b - pc.a));
                                ds41_fatal_exit();
                            }
                            for (size_t s = pc.s0; s < pc.s1; ++s) {
                                const WmSeg& sg = wm_seg[s];
                                const uint64_t lo = std::max(pc.a, sg.off), hi = std::min(pc.b, sg.off + sg.len);
                                if (lo >= hi) continue;
                                std::memcpy(sg.dst + (lo - sg.off), src + (lo - pc.a), (size_t) (hi - lo));
                                if (pdone[sg.q].fetch_add((int) (hi - lo), std::memory_order_acq_rel) + (int64_t) (hi - lo) == wm_tot[sg.q]) {
                                    ready[sg.q].store(1, std::memory_order_release);
                                    ready[sg.q].notify_one();
                                    if (prof && rdone.fetch_add(1) + 1 == nW) t_rd_last.store(now_ms());
                                }
                            }
                        }
                    });
                return;
            }
            wm_seg.clear();   // a blob without a file layout: this wave reads in parts
            wm_piece.clear();
        }
        rnext.store(w0 * P);
        const int nth = (int) std::min<size_t>((size_t) wave_threads, (w1 - w0) * P);
        for (int k = 0; k < nth; ++k)
            readers.emplace_back([&, w1]() {
                for (size_t x; (x = rnext.fetch_add(1)) < w1 * P;) {
                    const size_t q = x / P;
                    if (P == 1) im.blobs->read(layer, wv[q], slot_ptr(q));
                    else im.blobs->read_part(layer, wv[q], (int) (x % P), (int) P, slot_ptr(q));
                    if (P == 1 || pdone[q].fetch_add(1, std::memory_order_acq_rel) + 1 == (int) P) {   // the blob's last part
                        ready[q].store(1, std::memory_order_release);
                        ready[q].notify_one();
                        if (prof && rdone.fetch_add(1) + 1 == nW) t_rd_last.store(now_ms());
                    }
                }
            });
    };
    if (nW && pf_slab < 0) {
        // the bounce slots are shared by every class pass: the previous pass returned (non-last passes do not
        // sync) with its DMAs out of them possibly still queued on s_cp - the readers must not overwrite them yet
        ck(cudaStreamSynchronize(gp.s_cp), "bounce free");
        t_rd0 = now_ms();
        start_wave();
    }
    int h_last = used_pre ? 1 - h0 : -1;
    for (size_t b0 = 0, bi = 0; b0 < stream_e.size(); b0 += (size_t) per_half, ++bi) {
        const size_t b1 = std::min(stream_e.size(), b0 + (size_t) per_half);
        const int h = (int) ((h0 + bi) & 1);
        h_last = h;
        // the half is free once the kernel that last read it is done
        ck(cudaStreamWaitEvent(gp.s_cp, gp.c_used[h], 0), "wait used");
        std::vector<int32_t> es;
        std::vector<unsigned long long> ps;
        for (size_t i = b0; i < b1; ++i) {
            const uint8_t* src;
            if (i < nA) {
                src = gp.arena.ptr(layer, stream_e[i]);   // (arena_e: not prestaged)
            } else if (pf_slab >= 0) {
                const size_t k = i - nA;
                const int32_t q = im.cstage->idx[pf_slab][(size_t) order[2][k]];
                src = im.cstage->slab[pf_slab] + im.cstage->off[pf_slab][(size_t) q];
                ++g_pf.used;
            } else if (ra_s >= 0 && ra_q[i - nA] >= 0) {   // STRATA_BM_PREFILL_READAHEAD: a guess read ahead
                RaStage& rs = *im.rstage;
                const int32_t q = ra_q[i - nA];
                std::atomic<int>& stq = rs.state[ra_s][(size_t) q];
                int v = stq.load(std::memory_order_acquire);
                if (v != 2) {   // queued or being read (never dropped: ra_retarget ran before this call)
                    const double tw = now_ms();
                    while (v != 2) {
                        stq.wait(v, std::memory_order_acquire);
                        v = stq.load(std::memory_order_acquire);
                    }
                    const double dw = now_ms() - tw;
                    g_ra.wait_ms += dw;
                    t_file += dw;
                }
                src = rs.slab[ra_s] + rs.off[ra_s][(size_t) q];
                ra_dma = true;
            } else {
                const size_t k = ra_s >= 0 ? ra_wpos[i - nA] : i - nA;   // the blob's wave position
                if (k >= wave_end) {   // a new wave reuses the slots: every DMA out of them must be done first
                    const double tw = now_ms();
                    ck(cudaStreamSynchronize(gp.s_cp), "wave");
                    if (prof) g_cprof.wait_copied += now_ms() - tw;
                    start_wave();
                }
                if (!ready[k].load(std::memory_order_acquire)) {
                    const double tw = now_ms();
                    ready[k].wait(0, std::memory_order_acquire);
                    t_file += now_ms() - tw;
                }
                src = slot_ptr(k);
            }
            uint8_t* d = (uint8_t*) gp.c_stage[h] + (i - b0) * (size_t) SL;
            ck(cudaMemcpyAsync(d, src, (size_t) BL, cudaMemcpyHostToDevice, gp.s_cp), "stream dma");
            es.push_back(stream_e[i]);
            ps.push_back((unsigned long long) d);
        }
        ck(cudaEventRecord(gp.c_copied[h], gp.s_cp), "copied");
        ck(cudaStreamWaitEvent(gp.s, gp.c_copied[h], 0), "wait copied");
        // one launch per adjacent run inside the batch (the arena / file boundary can split one)
        std::vector<int32_t> re;
        std::vector<unsigned long long> rp;
        for (size_t q = 0; q < es.size(); ++q) {
            if (!re.empty() && first[(size_t) re.back()] + cnt[(size_t) re.back()] != first[(size_t) es[q]]) {
                launch(re, rp);
                re.clear();
                rp.clear();
            }
            re.push_back(es[q]);
            rp.push_back(ps[q]);
        }
        launch(re, rp);
        ck(cudaEventRecord(gp.c_used[h], gp.s), "used");
    }
    if (ra_dma) {   // the read-ahead slab is reused (ra_hint) only once these DMAs are done
        ck(cudaEventRecord(im.rstage->used[ra_s], gp.s_cp), "read-ahead used");
        im.rstage->used_rec[ra_s] = true;
    }
    for (auto& t : readers) t.join();
    if (ccpu_th.joinable()) {   // STRATA_CHUNK_CPU: the pool's rows into their parts rows (stream order: before the sum)
        const double tj = now_ms();
        ccpu_th.join();
        if (prof) g_cprof.ccpu_wait += now_ms() - tj;
        if (prof) g_cprof.ccpu_ms += ccpu_ms;
        const size_t o = (size_t) ccpu_r0;
        ck(cudaMemcpyAsync(g_ccpu.d + o * (size_t) H, g_ccpu.h + o * (size_t) H, (size_t) ccpu_rows * (size_t) H * 4,
                           cudaMemcpyHostToDevice, gp.s), "ccpu rows");
        ck(cudaMemcpyAsync(g_ccpu.dj + o, g_ccpu.hj + o, (size_t) ccpu_rows * 4, cudaMemcpyHostToDevice, gp.s), "ccpu idx");
        strata::kernels::scatter_rows_f32(g_ccpu.d + o * (size_t) H, (float*) gp.c_parts, g_ccpu.dj + o, ccpu_rows, H, gp.s);
        st.cpu += ccpu_rows;
        st.cpu_ms += ccpu_ms;
    }
    if (mmvq_oom) {   // a wide call whose MMVQ buffers did not fit: its parts are incomplete (out_dev untouched)
        cudaStreamSynchronize(gp.s);
        (void) cudaGetLastError();
        gp.c_mmvq_oom = true;
        return false;
    }
    const int64_t n_file = (int64_t) nF;
    if (prof && nW && pf_slab < 0) {
        g_cprof.file_rd += now_ms() - t_rd0;
        g_cprof.rd_busy += t_rd_last.load() - t_rd0;
        g_cprof.file_gb += (double) nW * (double) BL / 1e9;
    }

    // ---- chunk_prestage: the next routed layer's arena experts stream in while this layer computes and the caller
    // runs the next dense half (the half this call did not use last; its kernels finish before the DMA starts) ----
    if (im.cfg.chunk_prestage && !im.cfg.arena_adapt && gp.arena.base && !im.g.per_expert()) {
        int64_t nl = layer;
        for (int64_t k = 0; k < im.g.n_layers; ++k) {
            nl = (nl + 1) % im.g.n_layers;
            if (im.g.routed(nl)) break;
        }
        chunk_prestage(im, nl, h_last >= 0 ? 1 - h_last : 0);
    }

    if (!last_pass) {   // the weighted sum waits for the last class pass
        st.hits = ent_hit;
        st.pcie = ent_str;
        st.file_tier = n_file;
        st.file_ms = t_file;
        st.wall_ms = now_ms() - t0;
        im.st.add(st);
        return true;
    }
    // ---- outputs: the top-k mix on the card, n rows back ----
    ck(cudaMemcpyAsync(gp.c_w, w, sizeof(float) * (size_t) NE, cudaMemcpyHostToDevice, gp.s), "c_w");
    // wide: the sums straight into out_dev (the same kernel, each element written once - no c_out, no d2d copy)
    strata::kernels::weighted_rows_sum((const float*) gp.c_parts, (const float*) gp.c_w, (int) K, H, n,
                                       wide ? (float*) out_dev : (float*) gp.c_out, gp.s);
    if (wide) {
        // already in out_dev: nothing to copy (c_out and c_hparts are not allocated for a wide call)
    } else if (out_dev)   // straight into the caller's device tensor (no host round trip)
        ck(cudaMemcpyAsync(out_dev, gp.c_out, (size_t) n * (size_t) H * 4, cudaMemcpyDeviceToDevice, gp.s), "out d2d");
    else
        ck(cudaMemcpyAsync(gp.c_hparts, gp.c_out, (size_t) n * (size_t) H * 4, cudaMemcpyDeviceToHost, gp.s), "out d2h");
    const double ts = now_ms();
    ck(cudaStreamSynchronize(gp.s), "chunk sync");
    if (!out_dev) std::memcpy(out, gp.c_hparts, (size_t) n * (size_t) H * 4);
    if (im.cfg.saliency) {   // REAP calibration: every entry's unweighted output row, back to the host
        im.sal_parts.resize((size_t) NE * (size_t) H);
        ck(cudaMemcpy(im.sal_parts.data(), gp.c_parts, sizeof(float) * im.sal_parts.size(), cudaMemcpyDeviceToHost), "sal d2h");
        const int64_t NX = im.g.n_experts;
        if (im.sal_sum.empty()) {
            im.sal_sum.assign((size_t) (im.g.n_layers * NX), 0.0);
            im.sal_cnt.assign((size_t) (im.g.n_layers * NX), 0);
        }
        std::vector<double> nrm((size_t) NE);
        std::vector<std::thread> th;
        for (int q = 0; q < 8; ++q)
            th.emplace_back([&, q]() {
                for (int64_t j = q; j < NE; j += 8) {
                    const float* r = im.sal_parts.data() + (size_t) j * (size_t) H;
                    double a2 = 0;
                    for (int64_t d = 0; d < H; ++d) a2 += (double) r[d] * r[d];
                    nrm[(size_t) j] = std::sqrt(a2);
                }
            });
        for (auto& t : th) t.join();
        for (int64_t j = 0; j < NE; ++j) {
            const size_t at = (size_t) (layer * NX + ids[j]);
            im.sal_sum[at] += (double) w[j] * nrm[(size_t) j];
            ++im.sal_cnt[at];
        }
    }
    if (prof) {
        g_cprof.sync += now_ms() - ts;
        for (size_t i = 0; i < kev.size(); ++i) {
            float ms = 0;
            cudaEventElapsedTime(&ms, kev[i].first, kev[i].second);
            g_cprof.kern += ms;
            if (kev_res[i]) g_cprof.resident_kern += ms;
            cudaEventDestroy(kev[i].first);
            cudaEventDestroy(kev[i].second);
        }
        for (auto& e : tcev) {
            float ms = 0;
            cudaEventElapsedTime(&ms, e.first, e.second);
            g_cprof.tc += ms;
            cudaEventDestroy(e.first);
            cudaEventDestroy(e.second);
        }
        g_cprof.tc_launches += (int64_t) tcev.size();
        g_cprof.launches += (int64_t) kev.size();
        g_cprof.calls += 1;
        g_cprof.file += t_file;
        g_cprof.wall += now_ms() - t0;
    }
    st.hits = ent_hit;
    st.pcie = ent_str;
    st.file_tier = n_file;
    st.file_ms = t_file;
    st.wall_ms = now_ms() - t0;
    im.st.add(st);
    return true;
}
#endif

#if defined(DS4_MOE_CUDA)
// a chunk over every format class present (one pass each; the sum after the last)
// the next routed layer after `layer` (wrapping: the next chunk's layer 0) gets the layer prestage
void chunk_pstage_next(Ds41MoeImpl& im, int64_t layer, int n) {
    // STRATA_PRESTAGE_MIN (rows, default 4096): a narrower call skips the next layer's prestage.  The prestage DMAs the
    // next layer's WHOLE arena share (~1.5 GiB) before its routing is known; a small serve turn routes ~60% of it and
    // its dense half queued behind those copies (s14 turnbench, +189 tokens: 9.83 -> 8.39 s with no prestage).  The
    // region is invalidated, never left holding an older layer the arena may have swapped since.
    int64_t nl = layer;
    for (int64_t k = 0; k < im.g.n_layers; ++k) {
        nl = (nl + 1) % im.g.n_layers;
        if (im.g.routed(nl)) break;
    }
    if (n < chunk_pstage_min()) {
        if (im.gpu) {
            im.gpu->p_layer = -1;
            // what chunk_pstage_issue would have filled (it returns early on these conditions, so then nothing)
            const Gpu& g = *im.gpu;
            im.gpu->p_lazy_layer = (!g.p_off && g.s_cp && g.arena.base && im.g.routed(nl)) ? (int) nl : -1;
        }
        return;
    }
    chunk_pstage_issue(im, nl);
}

bool chunk_classes(Ds41MoeImpl& im, int64_t layer, int n, const int32_t* ids, const float* w, const float* x, float* out,
                   void* out_dev, const float* x_dev = nullptr) {
    // chunk_prefetch: make this layer's file-tier experts available in a slab (and start the next layer's read), so
    // the passes below DMA out of pinned memory instead of reading NVMe on their critical path (a no-op when off).
    chunk_pf_prepare(im, layer, n);
    // STRATA_BM_PREFILL_READAHEAD: the real routing is known - unread guesses it does not route are dropped (a no-op
    // without a read-ahead slab for this layer)
    ra_retarget(im, layer, n, ids);
    if (!im.g.per_expert()) {
        if (!gpu_run_chunk(im, layer, n, ids, w, x, out, out_dev, -1, true, true, x_dev)) return false;
        chunk_pstage_next(im, layer, n);
        return true;
    }
    const int64_t NE = (int64_t) n * im.g.top_k;
    std::vector<int> cl;
    for (int64_t j = 0; j < NE; ++j) {
        const int c = im.g.cls(layer, ids[j]);
        if (std::find(cl.begin(), cl.end(), c) == cl.end()) cl.push_back(c);
    }
    std::sort(cl.begin(), cl.end());
    for (size_t i = 0; i < cl.size(); ++i)
        if (!gpu_run_chunk(im, layer, n, ids, w, x, out, out_dev, cl[i], i == 0, i + 1 == cl.size(), x_dev)) return false;
    chunk_pstage_next(im, layer, n);
    return true;
}

// run_chunk_xdev's call: chunk_classes, and when it failed only because its MMVQ buffers (c_xq + c_scratch, ~n * K
// scratch rows) did not fit - a PTQ1_0 class whose m_tc could not be had, VRAM-resident experts, a non-strided
// prestage run - the same rows again as two halves (recursively, down to one token), and every later wide call of
// this prompt cut to the widest piece that went through (c_mmvq_fit) so each layer does not fail first.  A piece is a
// contiguous token range: the same thing feed() does with STRATA_CHUNK_BUDGET_GB pieces, and nothing is written to
// out_dev by a failed call (the weighted sum is its last step), so a rerun is exact per piece.
bool chunk_xdev_split(Ds41MoeImpl& im, int64_t layer, int n, const int32_t* ids, const float* w, const float* x_host,
                      const float* x_dev, void* out_dev) {
    Gpu& gp = *im.gpu;
    const int64_t H = im.g.n_embd, K = im.g.top_k;
    auto sub = [&](int s, int m) {
        return chunk_xdev_split(im, layer, m, ids + (size_t) s * K, w + (size_t) s * K,
                                x_host ? x_host + (size_t) s * H : nullptr, x_dev + (size_t) s * H,
                                (float*) out_dev + (size_t) s * H);
    };
    const int fit = gp.c_mmvq_fit;
    if (fit > 0 && n > fit) {   // balanced pieces of at most `fit` tokens
        const int np = (n + fit - 1) / fit;
        const int p = (n + np - 1) / np;
        for (int s = 0; s < n; s += p)
            if (!sub(s, std::min(p, n - s))) return false;
        return true;
    }
    gp.c_mmvq_oom = false;
    if (chunk_classes(im, layer, n, ids, w, x_host, nullptr, out_dev, x_dev)) return true;
    if (!gp.c_mmvq_oom || n < 2) return false;
    gp.c_mmvq_oom = false;
    const int h = (n + 1) / 2;
    gp.c_mmvq_fit = fit > 0 ? std::min(fit, h) : h;
    std::fprintf(stderr, "ds4_moe: run_chunk (wide): layer %lld reruns as pieces of <= %d tokens (MMVQ buffers)\n",
                 (long long) layer, gp.c_mmvq_fit);
    return sub(0, h) && sub(h, n - h);
}
#endif

bool Ds41MoeTier::run(int64_t layer, const int32_t* ids6, const float* w6, const float* x, float* out) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !im_->pool) return false;
    if (!ids6 || !w6 || !x || !out) return false;
    rebal_count(*im_, layer, ids6, im_->g.top_k);
    if (!im_->g.routed(layer)) return false;
    if (im_->cfg.cpu_only) return cpu_run(*im_, layer, ids6, w6, x, out);
#if defined(DS4_MOE_CUDA)
    return gpu_run(*im_, layer, ids6, w6, x, nullptr, out);
#else
    return false;
#endif
}

bool Ds41MoeTier::gpu_tier_stats_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_GPU_TIER_STATS"); return v && v[0] == '1'; }();
    return on;
}

void Ds41MoeTier::gpu_tier_snap(int64_t layer, bool eligible) {
#if defined(DS4_MOE_CUDA)
    if (!gpu_tier_stats_on() || !im_ || !im_->inited || !im_->gpu || im_->cfg.cpu_only) return;
    Ds41MoeImpl& im = *im_;
    Gpu& gp = *im.gpu;
    if (!im.gts) {
        im.gts.reset(new GpuTierShadow);
        std::fprintf(stderr, "ds41_moe: STRATA_GPU_TIER_STATS=1: shadowing the device-side tier decision (measurement only)\n");
    }
    GpuTierShadow& S = *im.gts;
    const int64_t X = im.g.n_experts;
    S.snap.assign((size_t) X, 0ull);
    if (gp.cache && !im.cfg.no_cache && im.g.routed(layer))
        for (int64_t e = 0; e < X; ++e) {
            const int32_t sl = gp.cache->slot_of(layer, e);
            if (sl >= 0) S.snap[(size_t) e] = (unsigned long long) gp.cache->device_slot(sl);
        }
    S.snap_layer = layer;
    S.snap_ok = eligible;
#else
    (void) layer; (void) eligible;
#endif
}

void* Ds41MoeTier::take_sum_event() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->gpu || !im_->sum_take) return nullptr;
    im_->sum_take = false;
    return (void*) im_->gpu->ev_sum;
#else
    return nullptr;
#endif
}

bool Ds41MoeTier::run_to_dev(int64_t layer, const int32_t* ids6, const float* w6, const float* x, void* out_dev,
                             const void* x_dev) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !im_->pool) return false;
    if (!ids6 || !w6 || !x || !out_dev) return false;
    rebal_count(*im_, layer, ids6, im_->g.top_k);
    if (!im_->g.routed(layer) || im_->cfg.cpu_only) return false;
#if defined(DS4_MOE_CUDA)
    static const bool x_on_card = !(std::getenv("STRATA_X_DEV") && std::getenv("STRATA_X_DEV")[0] == '0');
    return gpu_run(*im_, layer, ids6, w6, x, x_on_card ? x_dev : nullptr, nullptr, out_dev);
#else
    return false;
#endif
}

bool Ds41MoeTier::run_multi(int64_t layer, int nt, const int32_t* ids, const float* w, const float* x, float* out) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !im_->pool) return false;
    if (!ids || !w || !x || !out || nt < 1 || nt > kMaxTok) return false;
    rebal_count(*im_, layer, ids, (int64_t) nt * im_->g.top_k);
    if (!im_->g.routed(layer)) return false;
    if (im_->cfg.cpu_only) {   // the CPU tier: token by token (no sharing; it is not the verify path)
        const int64_t K = im_->g.top_k, H = im_->g.n_embd;
        for (int t = 0; t < nt; ++t)
            if (!cpu_run(*im_, layer, ids + t * K, w + t * K, x + (size_t) t * H, out + (size_t) t * H)) return false;
        return true;
    }
#if defined(DS4_MOE_CUDA)
    if (im_->g.per_expert()) {   // D3: the batched per-class path; per-token only if it declines (a q2 class)
        if (im_->cfg.sum_on_card) {   // --gpus, a further card: the sum on the card, only the token rows come back
            Gpu& gp = *im_->gpu;
            const size_t cap = (size_t) kMaxTok * (size_t) im_->g.n_embd * 4;
            if (!gp.d_hsum && (cudaMalloc(&gp.d_hsum, cap) != cudaSuccess ||
                               cudaMallocHost((void**) &gp.h_hsum, cap) != cudaSuccess)) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "ds4_moe: no room for the card-side sum - the host sum instead\n");
                im_->cfg.sum_on_card = false;
            } else if (gpu_run_n_ex(*im_, layer, nt, ids, w, x, nullptr, gp.d_hsum)) {
                const size_t n = (size_t) nt * (size_t) im_->g.n_embd * 4;
                ck(cudaMemcpyAsync(gp.h_hsum, gp.d_hsum, n, cudaMemcpyDeviceToHost, gp.s), "card sum d2h");
                ck(cudaStreamSynchronize(gp.s), "card sum sync");
                im_->sum_take = false;   // (STRATA_PASS_NOSYNC's event is behind this sync: nothing to wait for)
                std::memcpy(out, gp.h_hsum, n);
                return true;
            }
        }
        if (!im_->cfg.sum_on_card && gpu_run_n_ex(*im_, layer, nt, ids, w, x, out, nullptr)) return true;
        const int64_t K = im_->g.top_k, H = im_->g.n_embd;
        for (int t = 0; t < nt; ++t)
            if (!gpu_run(*im_, layer, ids + t * K, w + t * K, x + (size_t) t * H, nullptr, out + (size_t) t * H)) return false;
        return true;
    }
    return gpu_run_n(*im_, layer, nt, ids, w, x, out);
#else
    return false;
#endif
}

void Ds41MoeTier::profiler(bool on) {
#if defined(DS4_MOE_CUDA)
    if (on) cudaProfilerStart(); else cudaProfilerStop();
#else
    (void) on;
#endif
}

bool Ds41MoeTier::run_multi_to_dev(int64_t layer, int nt, const int32_t* ids, const float* w, const float* x, void* out_dev) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !im_->pool) return false;
    if (!ids || !w || !x || !out_dev || nt < 1 || nt > kMaxTok) return false;
    rebal_count(*im_, layer, ids, (int64_t) nt * im_->g.top_k);
    if (!im_->g.routed(layer)) return false;
    if (ds41_dbg_x()) std::fprintf(stderr, "[dbg_x] ENTER run_multi_to_dev layer=%lld nt=%d\n", (long long) layer, nt);
#if defined(DS4_MOE_CUDA)
    take_early(*im_, layer);   // STRATA_D3_PF_EARLY: a layer that ran no prefetch_multi still uses what was sent ahead
    // STRATA_IDLE_PREFETCH: the demand window opens and the layer's bank becomes the call's prefetch staging; the guard
    // gives the staging back and closes the window on every return
    idle_take(*im_, layer, ids, nt * (int) im_->g.top_k);
    struct IpfAfter {
        Ds41MoeImpl& im;
        ~IpfAfter() { idle_after(im); }
    } ipf_after { *im_ };
    if (!im_->cfg.cpu_only) {
        const int64_t K = im_->g.top_k, H = im_->g.n_embd;
        if (im_->g.per_expert()) {
            const int64_t cpu0 = im_->st.cpu;   // STRATA_TIER_RECORD: the call's CPU-pool experts (their bits are not the GPU's)
            if (gpu_run_n_ex(*im_, layer, nt, ids, w, x, nullptr, out_dev)) {
                // STRATA_TIER_RECORD=<file> (the kernel replay bench, tier_replay below): the call's inputs and its
                // output.  'T' K H once, then per call 'c' layer nt, nt*K ids, nt*K w, nt*H x, nt*H out (floats).
                // The device sync and the readback make the recording run slower; its text is unchanged.
                static FILE* rec = [&]() -> FILE* {
                    const char* p = std::getenv("STRATA_TIER_RECORD");
                    FILE* f = p ? std::fopen(p, "wb") : nullptr;
                    if (f) { const int32_t h[3] = { 'T', (int32_t) K, (int32_t) H }; std::fwrite(h, 4, 3, f); }
                    return f;
                }();
                static const long rec_max = std::getenv("STRATA_TIER_RECORD_MAX") ? std::atol(std::getenv("STRATA_TIER_RECORD_MAX")) : 2000;
                static long rec_n = 0;
                if (rec && rec_n < rec_max) {
                    ck(cudaDeviceSynchronize(), "tier record sync");
                    std::vector<float> out((size_t) nt * (size_t) H);
                    ck(cudaMemcpy(out.data(), out_dev, out.size() * 4, cudaMemcpyDeviceToHost), "tier record d2h");
                    const int32_t h[4] = { 'c', (int32_t) layer, nt, (int32_t) (im_->st.cpu - cpu0) };
                    std::fwrite(h, 4, 4, rec);
                    std::fwrite(ids, 4, (size_t) nt * (size_t) K, rec);
                    std::fwrite(w, 4, (size_t) nt * (size_t) K, rec);
                    std::fwrite(x, 4, (size_t) nt * (size_t) H, rec);
                    std::fwrite(out.data(), 4, out.size(), rec);
                    if (++rec_n == rec_max) { std::fflush(rec); std::fprintf(stderr, "STRATA_TIER_RECORD: %ld calls recorded\n", rec_n); }
                }
                return true;
            }
            for (int t = 0; t < nt; ++t)   // per-expert fallback (a q2 class): per-token run_to_dev, NOT gpu_run_n
                if (!run_to_dev(layer, ids + t * K, w + t * K, x + (size_t) t * H,
                                (uint8_t*) out_dev + (size_t) t * (size_t) H * 4)) return false;
            return true;
        }
        std::vector<float> tmp((size_t) nt * H);
        if (!gpu_run_n(*im_, layer, nt, ids, w, x, tmp.data())) return false;
        ck(cudaMemcpyAsync(out_dev, tmp.data(), (size_t) nt * (size_t) H * 4, cudaMemcpyHostToDevice, im_->gpu->s), "multi h2d");
        ck(cudaStreamSynchronize(im_->gpu->s), "multi sync");
        return true;
    }
#else
    (void) layer; (void) nt; (void) ids; (void) w; (void) x; (void) out_dev;
#endif
    return false;
}

bool Ds41MoeTier::tier_replay(const std::string& path, int reps, std::string& err) {
#if defined(DS4_MOE_CUDA)
    if (!im_->inited || !im_->gpu || im_->cfg.cpu_only || !im_->g.per_expert()) { err = "needs the CUDA per-expert tier"; return false; }
    const int64_t K = im_->g.top_k, H = im_->g.n_embd;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    int32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, f) != 3 || hdr[0] != 'T') { std::fclose(f); err = "not a STRATA_TIER_RECORD file"; return false; }
    if (hdr[1] != K || hdr[2] != H) { std::fclose(f); err = "recorded for another geometry (top_k / n_embd differ)"; return false; }
    struct Rec { int32_t layer, nt, cpu; std::vector<int32_t> ids; std::vector<float> w, x, out; };
    std::vector<Rec> recs;
    for (;;) {
        int32_t h[4];
        if (std::fread(h, 4, 4, f) != 4) break;
        if (h[0] != 'c' || h[2] < 1 || h[2] > kMaxTok) { std::fclose(f); err = "bad record"; return false; }
        Rec r; r.layer = h[1]; r.nt = h[2]; r.cpu = h[3];
        r.ids.resize((size_t) r.nt * (size_t) K); r.w.resize(r.ids.size());
        r.x.resize((size_t) r.nt * (size_t) H); r.out.resize(r.x.size());
        if (std::fread(r.ids.data(), 4, r.ids.size(), f) != r.ids.size() || std::fread(r.w.data(), 4, r.w.size(), f) != r.w.size() ||
            std::fread(r.x.data(), 4, r.x.size(), f) != r.x.size() || std::fread(r.out.data(), 4, r.out.size(), f) != r.out.size()) {
            std::fclose(f); err = "truncated record"; return false;
        }
        recs.push_back(std::move(r));
    }
    std::fclose(f);
    if (recs.empty()) { err = "no calls in " + path; return false; }
    void* d_out = nullptr;
    ck(cudaMalloc(&d_out, (size_t) kMaxTok * (size_t) H * 4), "tier_replay out");
    std::vector<float> got((size_t) kMaxTok * (size_t) H);
    size_t rows = 0;
    for (const Rec& r : recs) rows += (size_t) r.nt;
    std::fprintf(stderr, "tier_replay: %zu calls, %zu rows from %s; %d rep(s), the last one compared (bitwise needs STRATA_BALANCE=0: "
                 "the CPU pool's experts are not the GPU's bits)\n", recs.size(), rows, path.c_str(), reps);
    for (int rep = 0; rep < std::max(1, reps); ++rep) {
        const bool last = rep == std::max(1, reps) - 1;
        const Ds41MoeStats s0 = stats();
        size_t same_calls = 0, same_floats = 0, floats = 0, gpu_calls = 0, cpu_rec = 0, cpu_rep = 0;
        double maxd = 0, maxrel = 0, t_calls = 0;
        const double t0 = now_ms();
        for (const Rec& r : recs) {
            const double tc = now_ms();
            const int64_t cpu_before = im_->st.cpu;
            if (!run_multi_to_dev(r.layer, r.nt, r.ids.data(), r.w.data(), r.x.data(), d_out)) { err = "run_multi_to_dev failed"; cudaFree(d_out); return false; }
            ck(cudaDeviceSynchronize(), "tier_replay sync");
            t_calls += now_ms() - tc;
            if (!last) continue;
            // the CPU pool's bits are not the GPU's, and which experts it takes is dynamic: a call that used the pool
            // in the recording or in this replay is not a kernel comparison - counted, not compared
            if (r.cpu > 0) ++cpu_rec;
            if (im_->st.cpu > cpu_before) ++cpu_rep;
            if (r.cpu > 0 || im_->st.cpu > cpu_before) continue;
            ++gpu_calls;
            const size_t n = (size_t) r.nt * (size_t) H;
            ck(cudaMemcpy(got.data(), d_out, n * 4, cudaMemcpyDeviceToHost), "tier_replay d2h");
            size_t eq = 0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &got[i], 4); std::memcpy(&b, &r.out[i], 4);
                if (a == b) { ++eq; continue; }
                const double d = std::fabs((double) got[i] - (double) r.out[i]);
                maxd = std::max(maxd, d);
                maxrel = std::max(maxrel, d / std::max(1e-12, std::fabs((double) r.out[i])));
            }
            same_floats += eq; floats += n;
            if (eq == n) ++same_calls;
        }
        const double ms = now_ms() - t0;
        const Ds41MoeStats s = stats();
        const double nc = (double) recs.size();
        std::fprintf(stderr, "tier_replay rep %d: %.1f ms total, %.3f ms/call (%.3f inside the calls); per call hit %.1f cpu %.1f pcie %.1f file %.1f "
                     "spec %.1f pf %.1f\n", rep + 1, ms, ms / nc, t_calls / nc, (double) (s.hits - s0.hits) / nc, (double) (s.cpu - s0.cpu) / nc,
                     (double) (s.pcie - s0.pcie) / nc, (double) (s.file_tier - s0.file_tier) / nc, (double) (s.spec_hits - s0.spec_hits) / nc,
                     (double) (s.prefetched_useful - s0.prefetched_useful) / nc);
        if (last)
            std::fprintf(stderr, "tier_replay exact: %zu of %zu GPU-only calls bitwise identical (%zu of %zu calls used the CPU pool in the "
                         "recording, %zu in this replay: not compared), %.4f%% of their floats; max |diff| %.3g (max rel %.3g)\n",
                         same_calls, gpu_calls, cpu_rec, recs.size(), cpu_rep,
                         100.0 * (double) same_floats / (double) std::max<size_t>(1, floats), maxd, maxrel);
    }
    cudaFree(d_out);
    return true;
#else
    (void) path; (void) reps;
    err = "the kernel replay bench needs the CUDA tier (compiled without DS4_MOE_CUDA)";
    return false;
#endif
}

bool Ds41MoeTier::build_arena_from_routes(const std::string& routes_bin, int batch_tokens, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (im_->cfg.cpu_only) return true;
    std::string e;
    const std::vector<std::pair<int32_t, int32_t>> ranked =
        rank_routes(routes_bin, im_->g.n_routed(), im_->g.model_top_k > 0 ? im_->g.model_top_k : im_->g.top_k, e, batch_tokens);
    if (ranked.empty()) {
        err = e.empty() ? "empty routing profile" : e;
        return false;
    }
    return build_arena(arena_order(*im_, drop_excluded(*im_, ranked)), err);
}

const std::vector<double>& Ds41MoeTier::saliency_sum() const { return im_->sal_sum; }
const std::vector<int64_t>& Ds41MoeTier::saliency_count() const { return im_->sal_cnt; }

void Ds41MoeTier::release_cache() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_->gpu || !im_->gpu->cache) return;
    sync_or_end("release_cache");   // no copy or kernel may still read a slot
    im_->shrunk.clear();
    im_->pseed_on = false;   // STRATA_PROMPT_SEED_VRAM: no regrow follows a release
    // warm_reseed (STRATA_WARM_RESEED=1 = on; OFF by default until it shows an effect): before the slots go, record
    // what held them and when it was last used.  The seed after this release puts those experts back first, so a
    // decode that follows a prompt turn starts from the set this conversation routes to instead of the global rank
    // (the batch path needs the VRAM, so the slots themselves cannot stay).  Measured 512K, 4 turns: inside the
    // bench's 1.5-4.3% run-to-run spread, and the seed reads MORE file-tier blobs (144 -> 192) - the LRU set at
    // release is largely the experts that just missed.
    im_->warm.clear();
    if (std::getenv("STRATA_WARM_RESEED") ? std::atoi(std::getenv("STRATA_WARM_RESEED")) != 0 : false) {
        const int64_t NX = im_->g.n_experts;
        std::vector<std::pair<int64_t, int64_t>> ord;   // (last use, layer * NX + expert)
        ord.reserve(2048);
        for (int64_t l = 0; l < im_->g.n_layers; ++l) {
            for (int64_t e = 0; e < NX; ++e) {
                if (im_->gpu->cache->slot_of(l, e) < 0) continue;
                const int64_t u = im_->vlast.size() ? im_->vlast[(size_t) (l * NX + e)] : -1;
                ord.emplace_back(u, l * NX + e);
            }
        }
        std::sort(ord.begin(), ord.end(), [](const std::pair<int64_t, int64_t>& a, const std::pair<int64_t, int64_t>& b) {
            return a.first > b.first;   // most recently used first (vlast = the tick of its last use)
        });
        im_->warm.reserve(ord.size());
        for (const auto& p : ord) im_->warm.emplace_back((int32_t) (p.second / NX), (int32_t) (p.second % NX));
    }
    im_->gpu->cache.reset();
    im_->admitted = 0;
    idle_reset(*im_);          // STRATA_IDLE_PREFETCH: its banks too
    im_->pf_n = 0;             // staged prefetches are keyed by expert, not slot - but they belong to the old decode
    im_->pf_next_n = 0;
    im_->pf_next_layer = -1;
    im_->vlast.clear();        // the LRU order restarts from the next seed (lru_seed_order)
#endif
}

bool Ds41MoeTier::keep_cache_mode() {
    static const bool on = std::getenv("STRATA_SERVE_KEEP_CACHE") && std::getenv("STRATA_SERVE_KEEP_CACHE")[0] == '1';
    return on;
}

int64_t Ds41MoeTier::shrink_cache_for(int64_t need_bytes, std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    // every refusal says why (s6: the first A/B never kept the cache and logged nothing)
    if (!im_->gpu || !im_->gpu->cache) { err = "no VRAM cache"; return -1; }
    if (!im_->gpu->cache->segmented()) { err = "the cache is not segmented"; return -1; }
    // STRATA_SERVE_KEEP_LRU=1 (upstream 1f656a5's idea): keep the cache with --vram-lru too.  The LRU moves experts
    // between slots, so the tail is not the coldest set - but the batch path never admits (gpu_run_chunk), the tail
    // is restored slot for slot (regrow_cache), and an expert re-admitted meanwhile leaves its old slot empty
    // (admit_at).  An evicted expert without an arena copy (an LRU demotion) is read from the file for the batch and
    // the regrow; batches read ~50-100 file-tier experts, so few are.
    static const bool keep_lru = std::getenv("STRATA_SERVE_KEEP_LRU") && std::getenv("STRATA_SERVE_KEEP_LRU")[0] == '1';
    if (im_->cfg.vram_lru && !keep_lru) { err = "--vram-lru (STRATA_SERVE_KEEP_LRU=1 allows it)"; return -1; }
    static const bool keep_lazy = std::getenv("STRATA_KEEP_LAZY") && std::atoi(std::getenv("STRATA_KEEP_LAZY")) > 0;   // a turn may start still shrunk
    if (!keep_lazy && !im_->shrunk.empty()) { err = "still shrunk from the last batch (regrow_cache did not run)"; return -1; }
    strata::core::ExpertCache& c = *im_->gpu->cache;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "shrink_cache_for: device failed"; return -1; }
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { err = "shrink_cache_for: cudaMemGetInfo failed"; return -1; }
    // measured: this reading's few-MB launch-to-launch jitter decided 509 vs 510 tail slots out - and the text.
    // Rounded down (STRATA_VRAM_QUANT_MIB): the deficit only grows, so at most ~N MiB of slots more go out for the batch.
    fr = ds41_vram_quant(fr, "serve: keep-cache tail");
    const int64_t deficit = need_bytes - (int64_t) fr;
    if (deficit <= 0) {
        ds41_vram_decision("serve: keep-cache tail", "need %.1f MiB, no deficit: 0 tail slots out", need_bytes / 1048576.0);
        return 0;
    }
    const int64_t keep_bytes = c.bytes() - deficit;
    if (keep_bytes <= 0) {   // the whole cache would go: release_cache is the same thing, done properly
        err = "the batch needs the whole cache (deficit " + std::to_string(deficit >> 20) + " MiB, cache " +
              std::to_string(c.bytes() >> 20) + " MiB)";
        return -1;
    }
    const int64_t keep = c.slots_within(keep_bytes);
    ds41_vram_decision("serve: keep-cache tail", "need %.1f MiB, deficit %.1f MiB -> keep %lld slots (cache %.1f MiB)",
                       need_bytes / 1048576.0, deficit / 1048576.0, (long long) keep, c.bytes() / 1048576.0);
    const int64_t NX = im_->g.n_experts;
    std::vector<std::array<int32_t, 3>> gone;
    for (int64_t l = 0; l < im_->g.n_layers; ++l)
        for (int64_t e = 0; e < NX; ++e) {
            const int32_t sl = c.slot_of(l, e);
            if (sl >= keep) gone.push_back({sl, (int32_t) l, (int32_t) e});
        }
    std::sort(gone.begin(), gone.end());
    const int64_t n = c.evict_from(keep);
    if (!c.shrink(c.bytes_of(keep), err)) return -1;
    im_->admitted = im_->admitted > n ? im_->admitted - n : 0;
    im_->pf_n = 0;   // staged prefetches may point at evicted experts' slots
    im_->pf_next_n = 0;
    im_->pf_next_layer = -1;
    gone.insert(gone.end(), im_->shrunk.begin(), im_->shrunk.end());   // regrow_cache walks them by slot
    std::sort(gone.begin(), gone.end());
    im_->shrunk = std::move(gone);
    if (d11_prompt_seed_on()) {   // STRATA_PROMPT_SEED_VRAM: count this batch's routing (rebal_count) until regrow_cache
        im_->pseed.assign((size_t) (im_->g.n_layers * im_->g.n_experts), 0);
        im_->pseed_on = true;
    }
    return n;
#else
    (void) need_bytes; (void) err;
    return -1;
#endif
}

#if defined(DS4_MOE_CUDA)
/// STRATA_PROMPT_SEED_VRAM=1: which experts refill a shrunk cache's freed tail.  Off, regrow_cache puts back
/// exactly the evicted experts (the seed's rank order).  On, the free slots go first to the experts the prompt batch
/// routed most (im.pseed, routed-token counts; ties: an evicted expert first, in slot order, then by index) that are
/// not already resident, then to the evicted experts, until the slots run out.  bloomery (one 3090) seeds its decode
/// set from the prompt's routing: hit share 18% -> 57-71%, 29.5 -> 43.9 tok/s; cachedMoE: 86.6% of decode picks were
/// routed in the prefill.  Placement only: every expert computes the same bytes from VRAM, RAM or file (the route
/// bias / file penalty, when set, does read residency - as every cache change does).
/// STRATA_PROMPT_SEED_VRAM_MIN=n (default 1): the fewest routed tokens that make an expert a prompt candidate.
/// A sized cache (per-class slot bytes) gives each candidate the smallest free slot it fits in.  A slot nothing fits
/// stays empty (the plain path's substitute rule has the same outcome when it finds no expert of the slot's size).
static void d11_prompt_seed_plan(Ds41MoeImpl& im, strata::core::ExpertCache& c) {
    const int64_t NX = im.g.n_experts, NL = im.g.n_layers, NT = NL * NX;
    if (im.pseed.size() != (size_t) NT || im.shrunk.empty()) return;
    static const int32_t min_cnt = ds41_env("STRATA_PROMPT_SEED_VRAM_MIN", "STRATA_D11_PROMPT_SEED_VRAM_MIN")
                                       ? std::max(1, std::atoi(ds41_env("STRATA_PROMPT_SEED_VRAM_MIN", "STRATA_D11_PROMPT_SEED_VRAM_MIN"))) : 1;
    // the free slots (shrunk is sorted by slot; a short grow leaves the tail out, as the plain path does)
    std::vector<int32_t> slots;
    std::vector<int64_t> cap;
    for (const auto& j : im.shrunk) {
        if (j[0] >= c.slots()) break;
        if (!slots.empty() && slots.back() == j[0]) continue;
        slots.push_back(j[0]);
        cap.push_back(c.bytes_of((int64_t) j[0] + 1) - c.bytes_of((int64_t) j[0]));
    }
    if (slots.empty()) return;
    // tie-break: an evicted expert keeps its slot order (the seed's rank), everything else after it by index
    std::vector<int64_t> tie((size_t) NT, INT64_MAX);
    for (size_t k = 0; k < im.shrunk.size(); ++k) {
        const auto& j = im.shrunk[k];
        if (j[1] < 0 || j[1] >= NL || j[2] < 0 || j[2] >= NX) continue;
        int64_t& t = tie[(size_t) ((int64_t) j[1] * NX + j[2])];
        if (t == INT64_MAX) t = (int64_t) k;
    }
    std::vector<int64_t> cand;   // layer * NX + expert, in fill order
    std::vector<char> seen((size_t) NT, 0);
    for (int64_t i = 0; i < NT; ++i) {
        if (im.pseed[(size_t) i] < min_cnt || !im.g.routed(i / NX) || c.slot_of(i / NX, i % NX) >= 0) continue;
        cand.push_back(i);
        seen[(size_t) i] = 1;
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) {
        if (im.pseed[(size_t) a] != im.pseed[(size_t) b]) return im.pseed[(size_t) a] > im.pseed[(size_t) b];
        return tie[(size_t) a] < tie[(size_t) b];
    });
    const size_t n_prompt = cand.size();
    for (const auto& j : im.shrunk) {   // then the evicted experts, in slot order
        if (j[1] < 0 || j[1] >= NL || j[2] < 0 || j[2] >= NX) continue;
        const int64_t i = (int64_t) j[1] * NX + j[2];
        if (seen[(size_t) i] || !im.g.routed(j[1]) || c.slot_of(j[1], j[2]) >= 0) continue;
        seen[(size_t) i] = 1;
        cand.push_back(i);
    }
    std::vector<char> used(slots.size(), 0);
    std::vector<std::array<int32_t, 3>> plan;
    plan.reserve(slots.size());
    int64_t n_new = 0, n_back = 0, cnt_sum = 0;
    for (size_t q = 0; q < cand.size() && plan.size() < slots.size(); ++q) {
        const int32_t l = (int32_t) (cand[q] / NX), e = (int32_t) (cand[q] % NX);
        const int64_t b = im.bl[(size_t) im.g.cls(l, e)];
        int best = -1;
        for (size_t s = 0; s < slots.size(); ++s) {
            if (used[s] || cap[s] < b) continue;
            if (best < 0 || cap[s] < cap[(size_t) best]) best = (int) s;
            if (cap[s] == b) break;
        }
        if (best < 0) continue;
        used[(size_t) best] = 1;
        plan.push_back({slots[(size_t) best], l, e});
        if (tie[(size_t) cand[q]] != INT64_MAX) {
            ++n_back;
        } else {
            ++n_new;
            // vram_lru: a newly placed expert counts as just used, or the LRU would take its slot first
            if (im.vlast.size() == (size_t) NT) im.vlast[(size_t) cand[q]] = im.tick - 1;
        }
        if (q < n_prompt) cnt_sum += im.pseed[(size_t) cand[q]];
    }
    std::sort(plan.begin(), plan.end());
    std::fprintf(stderr, "serve: prompt seed: %zu free slots, %zu prompt candidates; %lld new experts + %lld evicted back "
                 "(%lld routed tokens covered), %zu slots left empty\n",
                 slots.size(), n_prompt, (long long) n_new, (long long) n_back, (long long) cnt_sum, slots.size() - plan.size());
    im.shrunk = std::move(plan);
}
#endif

int64_t Ds41MoeTier::regrow_cache(std::string& err) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    const bool pseed = im_->pseed_on;   // STRATA_PROMPT_SEED_VRAM: counts taken since the shrink
    im_->pseed_on = false;
    if (im_->shrunk.empty() || !im_->gpu || !im_->gpu->cache) { im_->shrunk.clear(); return 0; }
    strata::core::ExpertCache& c = *im_->gpu->cache;
    const double t0 = now_ms();
    std::string ge;
    if (!c.grow(c.full_bytes(), ge)) { err = "regrow_cache: grow: " + ge; im_->shrunk.clear(); return -1; }
    if (pseed) d11_prompt_seed_plan(*im_, c);   // rewrites im_->shrunk: the prompt's most-routed experts first
    std::vector<std::array<int64_t, 3>> fjobs;   // slot, layer, expert (not in the arena: read from the file)
    int64_t added = 0, others = 0;
    for (auto& j : im_->shrunk) {
        if (j[0] >= c.slots()) break;   // a short grow (VRAM taken meanwhile): the rest stay out
        if (c.admit_at(j[1], j[2], j[0]) < 0) {
            // re-admitted elsewhere meanwhile (STRATA_KEEP_LAZY: the turn wrote on a shrunk cache).  lru_victim only takes
            // occupied slots, so an empty one stays empty for good: one measured run lost a quarter of the cache this way, 512
            // slots refilled down to 249 in 12 requests.  The layer's latest used expert of this size that the card lacks
            // takes the slot; that is usually the victim the re-admission pushed out.
            if (im_->vlast.empty()) continue;
            const int ci = im_->g.cls(j[1], j[2]);
            const int64_t NX = im_->g.n_experts;
            int32_t best = -1;
            int64_t bu = -1;
            for (int64_t e = 0; e < NX; ++e) {
                if (c.slot_of(j[1], e) >= 0 || im_->g.cls(j[1], e) != ci) continue;
                const int64_t u = im_->vlast[(size_t) (j[1] * NX + e)];
                if (u > bu) { bu = u; best = (int32_t) e; }
            }
            if (best < 0 || c.admit_at(j[1], best, j[0]) < 0) continue;
            j[2] = best;
            ++others;
        }
        const int64_t BL = im_->bl[(size_t) im_->g.cls(j[1], j[2])];
        if (const uint8_t* p = im_->gpu->arena.ptr(j[1], j[2])) {
            if (!c.fill_slot_queued(j[0], p, err, BL)) { im_->shrunk.clear(); return -1; }
        } else {
            fjobs.push_back({j[0], j[1], j[2]});
        }
        ++added;
    }
    // the file-tier part read by up to 8 threads (upstream 1f656a5: one blob at a time was 1.3 s for 57 experts), each
    // with its own pinned buffer; the fills are serialised (the cache's counters), the reads overlap - as the seed does
    {
        std::atomic<size_t> nx{0};
        std::atomic<bool> bad{false};
        std::mutex mu;
        std::string terr;
        std::vector<std::thread> th;
        const int nth = (int) std::min<size_t>(8, fjobs.size());
        for (int k = 0; k < nth; ++k)
            th.emplace_back([&]() {
                uint8_t* buf = nullptr;
                if (cudaMallocHost((void**) &buf, (size_t) im_->blob) != cudaSuccess) {
                    std::lock_guard<std::mutex> lk(mu);
                    terr = "regrow_cache: pinned buffer";
                    bad = true;
                    return;
                }
                for (size_t q; !bad && (q = nx.fetch_add(1)) < fjobs.size();) {
                    const auto& j = fjobs[q];
                    im_->blobs->read(j[1], j[2], buf);
                    std::lock_guard<std::mutex> lk(mu);
                    std::string e;
                    if (!c.fill_slot_blocking((int32_t) j[0], buf, e, im_->bl[(size_t) im_->g.cls(j[1], j[2])])) {
                        terr = e;
                        bad = true;
                    }
                }
                cudaFreeHost(buf);
            });
        for (auto& t : th) t.join();
        if (bad) { err = terr; im_->shrunk.clear(); return -1; }
    }
    if (cudaStreamSynchronize((cudaStream_t) 0) != cudaSuccess) { err = "regrow_cache: queued fills failed"; im_->shrunk.clear(); return -1; }
    static const bool check = std::getenv("DS41_CHECK_ARENA") != nullptr;
    if (check) {   // every refilled slot against the file, byte for byte
        std::vector<uint8_t> ref((size_t) im_->blob), got((size_t) im_->blob);
        int64_t bad = 0, n = 0;
        for (const auto& j : im_->shrunk) {
            if (c.slot_of(j[1], j[2]) != j[0]) continue;
            const size_t len = (size_t) im_->bl[(size_t) im_->g.cls(j[1], j[2])];
            im_->blobs->read(j[1], j[2], ref.data());
            cudaMemcpy(got.data(), c.device_slot(j[0]), len, cudaMemcpyDeviceToHost);
            ++n; bad += std::memcmp(got.data(), ref.data(), len) != 0;
        }
        std::fprintf(stderr, "[keep-chk] %lld refilled slots checked, %lld bad\n", (long long) n, (long long) bad);
    }
    im_->admitted += added;
    std::fprintf(stderr, "serve: cache regrown: %lld experts back (%zu from the file) in %.0f ms, %lld in re-admitted experts' slots\n",
                 (long long) added, fjobs.size(), now_ms() - t0, (long long) others);
    im_->shrunk.clear();
    return added;
#else
    (void) err;
    return 0;
#endif
}

bool Ds41MoeTier::release_prestage() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_->gpu || !im_->gpu->p_buf) return false;
    Gpu& gp = *im_->gpu;
    sync_or_end("release_prestage");   // no DMA into it and no expert kernel reading from it is still in flight
    cudaFree(gp.p_buf);
    if (gp.p_copied) cudaEventDestroy(gp.p_copied);
    if (gp.p_used) cudaEventDestroy(gp.p_used);
    gp.p_buf = nullptr;
    gp.p_copied = gp.p_used = nullptr;
    gp.p_cap = 0;
    gp.p_layer = -1;
    gp.p_lazy_layer = -1;
    gp.p_used_rec = false;
    gp.p_off = true;           // no prestage for the rest of this prompt (release_chunk re-arms it)
    return true;
#else
    return false;
#endif
}

void Ds41MoeTier::release_chunk() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_->gpu) return;
    if (chunk_prof() && g_cprof.calls) {
        const ChunkProf& c = g_cprof;
        std::fprintf(stderr, "chunk prof: %lld calls, %lld launches: wall %.0f ms = waits on reads %.0f + wave/copy waits "
                             "%.0f + final sync %.0f + other host %.0f; reader wall %.0f ms; GPU grouped kernels %.0f ms "
                             "(resident %.0f); file tier %.1f GB read in %.0f ms of reader time = %.2f GB/s\n",
                     (long long) c.calls, (long long) c.launches, c.wall, c.file, c.wait_copied, c.sync,
                     c.wall - c.file - c.wait_copied - c.sync, c.file_rd, c.kern, c.resident_kern, c.file_gb, c.rd_busy,
                     c.rd_busy > 0 ? c.file_gb / (c.rd_busy / 1000.0) : 0.0);
        std::fprintf(stderr, "chunk prof MMQ: %lld sub-runs; PTQ1_0 -> Q2_0 transcode %.0f ms GPU (inside the grouped "
                             "kernels) over %lld sub-runs, %.1f GB of ternary read = %.0f GB/s\n",
                     (long long) c.mmq_subruns, c.tc, (long long) c.tc_launches, c.tc_gb, c.tc > 0 ? c.tc_gb / (c.tc / 1000.0) : 0.0);
        if (c.ccpu_ms > 0)
            std::fprintf(stderr, "chunk prof CPU (STRATA_CHUNK_CPU): pool %.0f ms, the stream loop waited %.0f ms for it\n", c.ccpu_ms, c.ccpu_wait);
        g_cprof = ChunkProf{};
    }
    if (chunk_prof() && (g_pf.blobs || g_pf.used)) {
        const ChunkPfProf& p = g_pf;
        std::fprintf(stderr, "chunk prefetch: %lld layers, %lld blobs, %.1f GB read in %.0f ms of reader time = %.2f GB/s; "
                             "%lld of %lld file-tier DMAs served from a slab (%lld passes not covered)\n",
                     (long long) p.layers, (long long) p.blobs, p.gb, p.ms, p.ms > 0 ? p.gb / (p.ms / 1000.0) : 0.0,
                     (long long) p.used, (long long) p.dmas, (long long) p.off);
        if (p.checked)
            std::fprintf(stderr, "chunk prefetch CHECK: %lld staged blobs re-read with read(), %lld differ\n",
                         (long long) p.checked, (long long) p.bad);
        g_pf = ChunkPfProf{};
    }
    if (im_->rstage) {   // STRATA_BM_PREFILL_READAHEAD: the prompt is over - stop its readers, then one line per prompt
        ra_quiesce(*im_);
        const RaProf& r = g_ra;
        if (r.hints)
            std::fprintf(stderr, "prefill read-ahead: %lld layers guessed, %lld experts queued: %lld read (%.1f GB, %.0f ms of "
                                 "reader time), %lld dropped unread, %lld read but not routed; routed file-tier DMAs %lld from "
                                 "a slab / %lld missed; run_chunk waited %.0f ms on guesses\n",
                         (long long) r.hints, (long long) r.guessed, (long long) r.read, r.gb, r.ms, (long long) r.dropped,
                         (long long) r.wasted, (long long) r.hit, (long long) r.miss, r.wait_ms);
        g_ra = RaProf{};
    }
    Gpu& gp = *im_->gpu;
    if (gp.s) cudaStreamSynchronize(gp.s);
    if (gp.s_cp) cudaStreamSynchronize(gp.s_cp);
    // The DEVICE buffers go back (the deferred VRAM seed wants the memory).  The PINNED landing pads (c_bounce,
    // c_hparts) and the chunk_prefetch slabs stay: cudaMallocHost was 13 calls / 3.4 s per prompt (nsys), and a
    // pinned slab's pages must not be churned.  Only close() (or a manual release) frees them.
    for (void* p : {gp.c_x, gp.c_xq, gp.c_parts, gp.c_scratch, gp.c_ptr, gp.c_start, gp.c_ng, gp.c_dst, gp.c_tokv,
                    gp.c_stage[0], gp.c_stage[1], gp.c_w, gp.c_out})
        if (p) cudaFree(p);
    gp.free_mmq();   // MMQ scratch + the PTQ1_0 transcode copies (GBs): the deferred VRAM seed wants them back
    chunk_cpu_release();   // STRATA_CHUNK_CPU's row buffers
    for (int i = 0; i < 2; ++i) {
        if (gp.c_copied[i]) cudaEventDestroy(gp.c_copied[i]);
        if (gp.c_used[i]) cudaEventDestroy(gp.c_used[i]);
    }
    if (gp.s_cp) cudaStreamDestroy(gp.s_cp);
    gp.c_x = gp.c_xq = gp.c_parts = gp.c_scratch = gp.c_ptr = gp.c_start = gp.c_ng = gp.c_dst = gp.c_tokv = nullptr;
    gp.c_w = gp.c_out = nullptr;
    gp.c_xq_ok = false;
    gp.c_mmvq_tok = 0;
    gp.c_mmvq_oom = false;
    gp.c_mmvq_fit = 0;   // the next prompt tries full-width calls again
    gp.c_stage[0] = gp.c_stage[1] = nullptr;
    for (int i = 0; i < 2; ++i) gp.c_copied[i] = gp.c_used[i] = nullptr;
    gp.s_cp = nullptr;
    gp.c_tok = gp.c_half = 0;
    gp.c_ready = false;
    gp.c_pre_layer = gp.c_pre_half = -1;
    gp.c_pre_e.clear();
    if (gp.p_buf) cudaFree(gp.p_buf);
    if (gp.p_copied) cudaEventDestroy(gp.p_copied);
    if (gp.p_used) cudaEventDestroy(gp.p_used);
    gp.p_buf = nullptr;
    gp.p_copied = gp.p_used = nullptr;
    gp.p_cap = 0;
    gp.p_layer = -1;
    gp.p_lazy_layer = -1;
    gp.p_off = gp.p_used_rec = false;
    gp.free_mmq();
#endif
}

bool Ds41MoeTier::run_chunk(int64_t layer, int n, const int32_t* ids, const float* w, const float* x, float* out) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !ids || !w || !x || !out || n < 1) return false;
    if (!im_->g.routed(layer)) return false;
#if defined(DS4_MOE_CUDA)
    if (im_->gpu && !im_->cfg.cpu_only) return chunk_classes(*im_, layer, n, ids, w, x, out, nullptr);
#endif
    // CPU tier: token by token
    const int64_t K = im_->g.top_k, H = im_->g.n_embd;
    for (int t = 0; t < n; ++t)
        if (!run(layer, ids + t * K, w + t * K, x + (size_t) t * H, out + (size_t) t * H)) return false;
    return true;
}

bool Ds41MoeTier::prefill_readahead_on() {
#if defined(DS4_MOE_CUDA)
    return ra_env_on();
#else
    return false;
#endif
}

int Ds41MoeTier::prefill_readahead_min_rows() {
#if defined(DS4_MOE_CUDA)
    return ra_min_rows();
#else
    return 1 << 30;
#endif
}

void Ds41MoeTier::prefill_readahead(int64_t layer, const int32_t* ids, int n, int k) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!ra_env_on() || !im_ || !im_->inited || !im_->gpu || im_->cfg.cpu_only || !ids || n < ra_min_rows() || k < 1) return;
    if (layer < 0 || layer >= im_->g.n_layers || !im_->g.routed(layer)) return;
    ra_hint(*im_, layer, ids, n, k);
#else
    (void) layer; (void) ids; (void) n; (void) k;
#endif
}

bool Ds41MoeTier::run_chunk_dev(int64_t layer, int n, const int32_t* ids, const float* w, const float* x, void* out_dev) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !ids || !w || !x || !out_dev || n < 1) return false;
    if (!im_->g.routed(layer)) return false;
#if defined(DS4_MOE_CUDA)
    if (im_->gpu && !im_->cfg.cpu_only) return chunk_classes(*im_, layer, n, ids, w, x, nullptr, out_dev);
#endif
    return false;
}

bool Ds41MoeTier::run_chunk_xdev(int64_t layer, int n, const int32_t* ids, const float* w, const float* x_host,
                                 const float* x_dev, void* out_dev) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited || !ids || !w || !x_dev || !out_dev || n < 1) return false;
    if (!im_->g.routed(layer) || !chunk_xdev_ok()) return false;
#if defined(DS4_MOE_CUDA)
    return chunk_xdev_split(*im_, layer, n, ids, w, x_host, x_dev, out_dev);
#else
    (void) x_host;
    return false;
#endif
}

bool Ds41MoeTier::chunk_xdev_ok() const {
#if defined(DS4_MOE_CUDA)
    return im_ && im_->inited && im_->gpu && !im_->cfg.cpu_only;
#else
    return false;
#endif
}

bool Ds41MoeTier::chunk_all_mmq() const {
#if defined(DS4_MOE_CUDA) && defined(DS4_MOE_MMQ)
    if (!chunk_xdev_ok() || !im_->cfg.chunk_mmq || !strata::prefill::mmq::built()) return false;
    const Gpu& gp = *im_->gpu;
    if (gp.gll.empty() || im_->bl.size() < gp.gll.size()) return false;
    for (size_t c = 0; c < gp.gll.size(); ++c)
        if (!mmq_plan(gp.gll[c], im_->bl[c]).ok) return false;
    return true;
#else
    return false;
#endif
}

// STRATA_PROMPT_SWEEP_FIT's counts: the sizes gpu_run_chunk's cudaMalloc calls use for a wide call (x_dev + out_dev),
// written out from that code - keep in step with it (the "(re)allocate the DEVICE buffers", stage and MMQ blocks).
size_t Ds41MoeTier::chunk_wide_bytes(int n) const {
#if defined(DS4_MOE_CUDA)
    if (!chunk_xdev_ok() || n <= 0) return 0;
    const int64_t ne = (int64_t) n * im_->g.top_k, H = im_->g.n_embd, ids_slack = 128;
    return (size_t) ne * (size_t) H * 4                      // c_parts
           + 2 * sizeof(int32_t) * (size_t) (ne + ids_slack)  // c_dst, c_tokv
           + sizeof(float) * (size_t) ne;                     // c_w
#else
    (void) n;
    return 0;
#endif
}

size_t Ds41MoeTier::chunk_mmq_bytes(int n) const {
#if defined(DS4_MOE_CUDA) && defined(DS4_MOE_MMQ)
    if (!chunk_xdev_ok() || !im_->cfg.chunk_mmq || !strata::prefill::mmq::built()) return 0;
    namespace mmq = strata::prefill::mmq;
    const int64_t rows = std::max<int64_t>(16384, ((int64_t) n + 1) / 2), H = im_->g.n_embd;
    int64_t FF = im_->g.n_ff;
    for (const auto& L : im_->gpu->gll) FF = std::max<int64_t>(FF, L.n_ff);
    return (size_t) rows * (size_t) (2 * FF) * 4                       // m_gu
           + (size_t) rows * (size_t) FF * 4                           // m_h
           + 2 * mmq::q8_bytes(rows, H)                                // m_xg, m_xu
           + mmq::q8_bytes(rows, FF)                                   // m_xd
           + sizeof(int32_t) * (size_t) (im_->g.n_experts + 1)         // m_bnd
           + sizeof(int32_t) * (size_t) (rows + 128);                  // m_iota
#else
    (void) n;
    return 0;
#endif
}

size_t Ds41MoeTier::chunk_stage_bytes() const {
#if defined(DS4_MOE_CUDA)
    if (!chunk_xdev_ok()) return 0;
    const char* mib = std::getenv("MIMO_CHUNK_STAGE_MIB");
    int64_t half = (int64_t) (mib ? std::atoll(mib) : 1024) * 1048576;
    half = std::max<int64_t>(half, im_->blob);
    if (im_->cfg.chunk_prestage) half = std::max<int64_t>(half, im_->g.n_experts * (im_->blob + 1048576));
    const int64_t ng = im_->g.n_experts;
    return 2 * ((size_t) half + 1048576)                                         // c_stage[0], c_stage[1]
           + sizeof(unsigned long long) * (size_t) ng + sizeof(int32_t) * (size_t) (ng + 2);   // c_ptr, c_start, c_ng
#else
    return 0;
#endif
}

size_t Ds41MoeTier::chunk_keep_bytes(int n) const {
#if defined(DS4_MOE_CUDA)
    if (!chunk_xdev_ok() || n <= 0) return 0;
    const Gpu& gp = *im_->gpu;
    const double GiB = 1073741824.0;
    double add = 0, keep = 0;
#if defined(DS4_MOE_MMQ)
    // gpu_run_chunk's m_tc (PTQ1_0 classes on MMQ): allocated only while more than 2 GiB stays free, at most
    // STRATA_MMQ_TC_GIB (1); allocated before the prestage region (in the layer's passes, the region after them)
    if (im_->cfg.chunk_mmq && strata::prefill::mmq::built() && im_->bl.size() >= gp.gll.size()) {
        bool tc = false;
        for (size_t c = 0; c < gp.gll.size() && !tc; ++c) {
            const MmqPlan P = mmq_plan(gp.gll[c], im_->bl[c]);
            tc = P.ok && P.SL2 > 0;
        }
        if (tc) {
            const char* tce = std::getenv("STRATA_MMQ_TC_GIB");
            add += std::max(0.0, tce ? std::atof(tce) : 1.0) * GiB;
            keep = 2.0 * GiB;
        }
    }
#endif
    // chunk_pstage_alloc's region (calls of >= STRATA_PRESTAGE_MIN rows with an arena): STRATA_PRESTAGE_GIB (3) in
    // full only while more than STRATA_PRESTAGE_KEEP_GIB (3) stays free besides it
    if (gp.arena.base && n >= chunk_pstage_min()) {
        const char* env = std::getenv("STRATA_PRESTAGE_GIB");
        const double gib = env ? std::atof(env) : 3.0;
        if (gib > 0) {
            const char* kenv = std::getenv("STRATA_PRESTAGE_KEEP_GIB");
            add += gib * GiB;
            keep = std::max(keep, (kenv ? std::atof(kenv) : 3.0) * GiB);
        }
    }
    return (size_t) std::max(0.0, add + keep);
#else
    (void) n;
    return 0;
#endif
}

bool Ds41MoeTier::vram_probe(const std::vector<size_t>& sizes, std::string& err) const {
#if defined(DS4_MOE_CUDA)
    if (!chunk_xdev_ok()) return true;
    DevGuard dev_guard(im_->cfg.device);
    std::vector<void*> got;
    bool ok = true;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] == 0) continue;
        void* p = nullptr;
        if (cudaMalloc(&p, sizes[i]) != cudaSuccess) {
            (void) cudaGetLastError();   // a failed cudaMalloc is not sticky, but clear it for the next check
            char b[96];
            std::snprintf(b, sizeof b, "block %zu of %.2f GiB did not fit", i, (double) sizes[i] / 1073741824.0);
            err = b;
            ok = false;
            break;
        }
        got.push_back(p);
    }
    for (void* p : got) cudaFree(p);
    return ok;
#else
    (void) sizes;
    (void) err;
    return true;
#endif
}

bool Ds41MoeTier::chunk_cpu_wants(int n) const {
#if defined(DS4_MOE_CUDA)
    const ChunkCpuEnv& e = chunk_cpu_env();
    return chunk_xdev_ok() && im_->pool && !im_->cfg.saliency && (e.k > 0 || e.pg) && n <= e.maxn;
#else
    (void) n;
    return false;
#endif
}

bool Ds41MoeTier::run_dev(int64_t layer, const int32_t* ids6, const float* w6, const void* x_dev, float* out) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (!im_->inited) return false;
    if (!ids6 || !w6 || !x_dev || !out) return false;
    rebal_count(*im_, layer, ids6, im_->g.top_k);
    if (!im_->g.routed(layer)) return false;
    if (im_->cfg.cpu_only) return false;   // there is no device input without a device tier
#if defined(DS4_MOE_CUDA)
    return gpu_run(*im_, layer, ids6, w6, nullptr, x_dev, out);
#else
    return false;
#endif
}

bool ds41_moe_cpu_expert(const cpu::NativeFmt& f, int64_t n_embd, int64_t n_ff, const uint8_t* blob,
                        const float* x, float* out, cpu::ExpertPool& pool) {
    (void) n_ff;
    std::vector<uint8_t> nact(cpu::kNativeActBytes);
    std::vector<float> parts((size_t) n_embd);
    cpu::ExpertJobMulti job;
    job.blob = blob;
    job.nt = 1;
    for (int t = 0; t < cpu::MAXT; ++t) {
        job.nact[t] = nullptr;
        job.out[t] = nullptr;
    }
    std::unique_ptr<cpu::ActQ> aq(new cpu::ActQ());
    if (cpu::q2_native_kernels(f.gu_type)) cpu::act_quant_any(x, (int) n_embd, *aq);
    else cpu::native_quant_act(f, x, nact.data());
    job.nact[0] = nact.data();
    job.act[0] = aq.get();
    job.out[0] = parts.data();
    pool.run_split_multi_native(f, &job, 1);
    std::memcpy(out, parts.data(), (size_t) n_embd * sizeof(float));
    return true;
}

// ================================ the conversation-adaptive arena (STRATA_ARENA_REBAL) ================================
//
// A serve turn's exact prompt routes most of the model: a +189-token turn on top of 4K routed ~7,000 distinct experts,
// ~2,600 of them only on NVMe (24 GB at 5.2 GB/s - the turn's floor).  Turns of one conversation reuse 97-99% of the
// file-tier experts earlier turns read, but the conversation's union is ~67 GB, so no cache holds it; what DOES help is
// FREQUENCY - replaying the s14 route trace, an arena holding the conversation's most-used experts (decayed routed-token
// counts) cuts a small turn's file-tier experts by ~35-45%.  LRU admission made it worse (the long first turn evicts
// the ranked arena).  So: count, plan after each prompt, and swap in the idle NVMe time between requests (s6: reads
// during decode too cost decode 5-19 %, STRATA_ARENA_REBAL_DECODE=1).
//
// Safety - only the ENGINE thread ever reads or writes arena.slot_of:
//   retire (engine, after cudaDeviceSynchronize: no copy or kernel in flight): the victim's slot_of = -1, so nothing
//     maps to the slot and no later DMA / demotion / arena_adapt swap can touch it;
//   read (the background thread): the candidate's blob from the file straight into the retired slot;
//   publish (engine, once the read is done): the candidate's slot_of = the slot.  If decode's own arena_adapt brought
//     the candidate in meanwhile, the slot goes to `free_slots` and the next swap uses it without retiring anyone.
// Reads pause during prompt turns (they would compete with the prompt's own NVMe reads).  The prompt's routing is
// exact, so its logits do not depend on where a blob is served from; decode's selection bias (route bias / file
// penalty) does depend on residency, as it already does under arena_adapt.
// STRATA_ROUTE_COUNTS=<file> (off by default): the tokens routed to each (layer, expert) over every pass - prompt,
// decode, verify - added to the file's counts when it holds this model's, written back every 10 s.
// tools/v41/rank_from_routes.py turns it into a --rank file.  Layout: int32 {'R','C', layers, experts}, then
// layers x experts uint64 counts.
struct RouteCounts {
    std::mutex mu;
    std::string path;
    int64_t L = 0, X = 0;
    std::vector<uint64_t> n;
    std::chrono::steady_clock::time_point last;
    bool dirty = false;
};
static RouteCounts* route_counts(int64_t L, int64_t X) {
    static RouteCounts* const rc = [L, X]() -> RouteCounts* {
        const char* p = std::getenv("STRATA_ROUTE_COUNTS");
        if (!p || !*p || L <= 0 || X <= 0) return nullptr;
        auto* r = new RouteCounts;
        r->path = p;
        r->L = L;
        r->X = X;
        r->n.assign((size_t) (L * X), 0);
        r->last = std::chrono::steady_clock::now();
        if (FILE* f = std::fopen(p, "rb")) {
            int32_t h[4] = {};
            const bool ok = std::fread(h, 4, 4, f) == 4 && h[0] == 'R' && h[1] == 'C' && h[2] == L && h[3] == X &&
                            std::fread(r->n.data(), 8, r->n.size(), f) == r->n.size();
            std::fclose(f);
            if (!ok) {   // another model's counts (or a damaged file): left alone
                std::fprintf(stderr, "ds4_moe: STRATA_ROUTE_COUNTS: %s is not a %lld x %lld count file - not counting\n",
                             p, (long long) L, (long long) X);
                delete r;
                return nullptr;
            }
        }
        std::fprintf(stderr, "ds4_moe: STRATA_ROUTE_COUNTS: counting routed experts into %s\n", p);
        return r;
    }();
    return rc;
}
static void route_counts_write(RouteCounts& r) {
    const std::string tmp = r.path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    const int32_t h[4] = { 'R', 'C', (int32_t) r.L, (int32_t) r.X };
    const bool ok = std::fwrite(h, 4, 4, f) == 4 && std::fwrite(r.n.data(), 8, r.n.size(), f) == r.n.size();
    if (std::fclose(f) != 0 || !ok) return;
    std::error_code ec;
    std::filesystem::rename(tmp, r.path, ec);
    if (!ec) r.dirty = false;
}
static void route_counts_add(int64_t L, int64_t X, int64_t layer, const int32_t* ids, int64_t n) {
    RouteCounts* r = route_counts(L, X);
    if (!r || r->L != L || r->X != X || layer < 0 || layer >= L) return;
    std::lock_guard<std::mutex> lk(r->mu);
    uint64_t* c = r->n.data() + (size_t) (layer * X);
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < X) ++c[ids[i]];
    r->dirty = true;
    const auto now = std::chrono::steady_clock::now();
    if (now - r->last >= std::chrono::seconds(10)) {
        r->last = now;
        route_counts_write(*r);
    }
}
static void route_counts_flush(int64_t L, int64_t X) {
    RouteCounts* r = route_counts(L, X);
    if (!r) return;
    std::lock_guard<std::mutex> lk(r->mu);
    if (!r->dirty) return;
    r->last = std::chrono::steady_clock::now();
    route_counts_write(*r);
}

struct Rebal {
    std::vector<float> score;   ///< (layer, expert) routed tokens (prompt + decode), decayed by `decay` per plan
    struct Pair { int32_t layer, cand, victim; float gain; };
    std::vector<Pair> queue;
    size_t qpos = 0;
    struct Job { int32_t layer, e, slot, victim = -1; std::atomic<int> done{0}; };   ///< victim -1 = a free slot
    std::vector<std::unique_ptr<Job>> inflight;   ///< engine thread's list (retired, not yet published)
    std::deque<Job*> todo;                        ///< the reader's queue (under mu)
    std::vector<int32_t> free_slots;              ///< slots nobody maps (see publish)
    std::mutex mu;
    std::condition_variable cv;
    bool pause = false, stop = false;
    std::thread th;
    int64_t passes = 0, retired = 0, published = 0, wasted = 0, cancelled = 0;
    int64_t skip[5] = {};   ///< retire rejections: cand already in, victim gone, victim VRAM-resident, victim recently used, slot too small
    float decay = 0.9f, margin = 1.0f, min_score = 2.0f;
    int per_tick = 64, every = 4, max_plan = 6000, max_inflight = 4096, end_batch = 2048;
    bool decode_reads = false;  ///< reads only between requests (s6: reads during decode cost it 5-19 %); STRATA_ARENA_REBAL_DECODE=1 = also during decode
};

void rebal_count(Ds41MoeImpl& im, int64_t layer, const int32_t* ids, int64_t n) {
    route_counts_add(im.g.n_layers, im.g.n_experts, layer, ids, n);
    if (im.pseed_on && layer >= 0 && layer < im.g.n_layers &&
        im.pseed.size() == (size_t) (im.g.n_layers * im.g.n_experts)) {   // STRATA_PROMPT_SEED_VRAM
        const int64_t PX = im.g.n_experts;
        int32_t* pc = im.pseed.data() + (size_t) (layer * PX);
        for (int64_t i = 0; i < n; ++i)
            if (ids[i] >= 0 && ids[i] < PX) ++pc[ids[i]];
    }
    if (!im.rebal || layer < 0 || layer >= im.g.n_layers) return;
    const int64_t NX = im.g.n_experts;
    float* sc = im.rebal->score.data() + (size_t) (layer * NX);
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < NX) sc[ids[i]] += 1.0f;
}

/// the experts this conversation routes to (the decayed prompt + decode counts above, >= 1 routed token), most-used
/// first; empty without the rebalance
std::vector<std::pair<int32_t, int32_t>> rebal_ranked(const Ds41MoeImpl& im) {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (!im.rebal) return out;
    const std::vector<float>& sc = im.rebal->score;
    const int64_t NX = im.g.n_experts;
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < (int64_t) sc.size(); ++i)
        if (sc[(size_t) i] >= 1.0f && im.g.routed(i / NX)) idx.push_back(i);
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) { return sc[(size_t) a] > sc[(size_t) b]; });
    out.reserve(idx.size());
    for (int64_t i : idx) out.emplace_back((int32_t) (i / NX), (int32_t) (i % NX));
    return out;
}

#if defined(DS4_MOE_CUDA)
static void rebal_publish(Ds41MoeImpl& im) {
    Rebal& r = *im.rebal;
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    size_t k = 0;
    for (size_t i = 0; i < r.inflight.size(); ++i) {
        Rebal::Job& j = *r.inflight[i];
        if (!j.done.load(std::memory_order_acquire)) { r.inflight[k++] = std::move(r.inflight[i]); continue; }
        int32_t& so = gp.arena.slot_of[(size_t) (j.layer * NX + j.e)];
        static const bool check = std::getenv("DS41_CHECK_ARENA") != nullptr;
        if (check) {   // the slot's bytes against the file, byte for byte, before anything can use them
            static int64_t n_chk = 0, n_bad = 0;
            const size_t len = (size_t) im.bl[(size_t) im.g.cls(j.layer, j.e)];
            std::vector<uint8_t> ref((size_t) im.blob);
            im.blobs->read(j.layer, j.e, ref.data());
            const bool good = std::memcmp((const uint8_t*) gp.arena.base + gp.arena.off[(size_t) j.slot], ref.data(), len) == 0;
            ++n_chk; n_bad += !good;
            if (!good) std::fprintf(stderr, "[rebal-chk] L%d e%d slot %d BAD\n", j.layer, j.e, j.slot);
            if (n_chk % 500 == 0) std::fprintf(stderr, "[rebal-chk] %lld published swaps checked, %lld bad\n", (long long) n_chk, (long long) n_bad);
        }
        if (so < 0) { so = j.slot; ++r.published; }
        else { r.free_slots.push_back(j.slot); ++r.wasted; }   // arena_adapt brought it in first: keep the slot for later
    }
    r.inflight.resize(k);
}

/// Retire up to `max_n` planned swaps (the caller just synchronized the device) and hand them to the reader.
static void rebal_retire(Ds41MoeImpl& im, int max_n) {
    Rebal& r = *im.rebal;
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    const bool cache = gp.cache && !im.cfg.no_cache;
    int n = 0;
    std::vector<Rebal::Job*> add;
    while (n < max_n && r.qpos < r.queue.size() && (int) r.inflight.size() < r.max_inflight) {
        const Rebal::Pair p = r.queue[r.qpos++];
        int32_t& sc = gp.arena.slot_of[(size_t) (p.layer * NX + p.cand)];
        if (sc >= 0) { ++r.skip[0]; continue; }                           // already in (arena_adapt)
        const uint64_t need = (uint64_t) im.bl[(size_t) im.g.cls(p.layer, p.cand)];
        int32_t slot = -1, victim = -1;
        for (size_t f = 0; f < r.free_slots.size(); ++f)                  // a slot nobody maps first
            if (gp.arena.off[(size_t) r.free_slots[f] + 1] - gp.arena.off[(size_t) r.free_slots[f]] >= need) {
                slot = r.free_slots[f];
                r.free_slots.erase(r.free_slots.begin() + (long) f);
                break;
            }
        if (slot < 0) {
            int32_t& sv = gp.arena.slot_of[(size_t) (p.layer * NX + p.victim)];
            if (sv < 0) { ++r.skip[1]; continue; }                        // the victim left already
            if (cache && gp.cache->slot_of(p.layer, p.victim) >= 0) { ++r.skip[2]; continue; }   // VRAM-resident now
            if (!im.last_use.empty() && im.last_use[(size_t) (p.layer * NX + p.victim)] > im.tick - 4 * im.g.n_layers)
                { ++r.skip[3]; continue; }                                // decode used it in the last few tokens
            if (gp.arena.off[(size_t) sv + 1] - gp.arena.off[(size_t) sv] < need) { ++r.skip[4]; continue; }
            slot = sv;
            victim = p.victim;
            sv = -1;                                                      // retired: nothing maps to `slot` now
        }
        auto j = std::make_unique<Rebal::Job>();
        j->layer = p.layer; j->e = p.cand; j->slot = slot; j->victim = victim;
        add.push_back(j.get());
        r.inflight.push_back(std::move(j));
        ++r.retired;
        ++n;
    }
    if (add.empty()) return;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (Rebal::Job* j : add) r.todo.push_back(j);
    }
    r.cv.notify_all();
}

/// A prompt is starting: take back every retired swap the reader has not started, so the prompt finds no holes in the
/// arena (s6: with back-to-back requests, request_end's batch of retired-but-unread slots stayed empty through the whole
/// next prompt - neither the victim nor the candidate in the arena - and a 16.5K prompt read 42 % more blobs from NVMe,
/// decode after it ran 30 % slower).  A queued job's slot still holds its victim's bytes (nothing writes a retired slot
/// but the reader), so the victim simply gets its slot back; a free-slot job returns its slot to free_slots.  The one
/// read that may be in progress is waited for, then published.  Called with r.pause already set (no new pops).
static void rebal_cancel(Ds41MoeImpl& im) {
    Rebal& r = *im.rebal;
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    std::deque<Rebal::Job*> undo;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        undo.swap(r.todo);
    }
    if (!undo.empty()) {
        for (Rebal::Job* j : undo) {
            if (j->victim >= 0) {
                int32_t& sv = gp.arena.slot_of[(size_t) (j->layer * NX + j->victim)];
                if (sv < 0) sv = j->slot;                      // the victim is back, bytes untouched
                else r.free_slots.push_back(j->slot);          // arena_adapt re-admitted it elsewhere meanwhile
                static const bool check = std::getenv("DS41_CHECK_ARENA") != nullptr;
                if (check && sv == j->slot) {                  // the restored slot against the victim's file blob
                    static int64_t n_chk = 0, n_bad = 0;
                    const size_t len = (size_t) im.bl[(size_t) im.g.cls(j->layer, j->victim)];
                    std::vector<uint8_t> ref((size_t) im.blob);
                    im.blobs->read(j->layer, j->victim, ref.data());
                    const bool good = std::memcmp((const uint8_t*) gp.arena.base + gp.arena.off[(size_t) j->slot], ref.data(), len) == 0;
                    ++n_chk; n_bad += !good;
                    if (!good) std::fprintf(stderr, "[rebal-chk] restore L%d e%d slot %d BAD\n", j->layer, j->victim, j->slot);
                    if (n_chk % 500 == 0) std::fprintf(stderr, "[rebal-chk] %lld restored victims checked, %lld bad\n", (long long) n_chk, (long long) n_bad);
                }
            } else {
                r.free_slots.push_back(j->slot);
            }
            j->done.store(2, std::memory_order_relaxed);       // 2 = cancelled: dropped from inflight below
        }
        size_t k = 0;
        for (size_t i = 0; i < r.inflight.size(); ++i)
            if (r.inflight[i]->done.load(std::memory_order_relaxed) != 2) r.inflight[k++] = std::move(r.inflight[i]);
        r.inflight.resize(k);
        r.retired -= (int64_t) undo.size();
        r.cancelled += (int64_t) undo.size();
    }
    for (int spin = 0; spin < 20000; ++spin) {   // the reader holds at most one job: wait for it (one blob read)
        bool busy = false;
        for (const auto& j : r.inflight) busy |= j->done.load(std::memory_order_acquire) == 0;
        if (!busy) break;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
#endif

void Ds41MoeTier::set_prompt_pass(bool on) {
    if (im_) im_->prompt_pass = on;
}

void Ds41MoeTier::rebalance_begin_prompt() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->gpu || !im_->gpu->arena.base || im_->cfg.cpu_only) return;
    if (!im_->rebal) {   // on by default (s5: -10% small-turn prefill, e2e 21/21 10/10 3/3); STRATA_ARENA_REBAL=0 turns it off
        static const bool on = !(std::getenv("STRATA_ARENA_REBAL") && std::getenv("STRATA_ARENA_REBAL")[0] == '0');
        if (!on) return;
        im_->rebal = std::make_unique<Rebal>();
        Rebal& r0 = *im_->rebal;
        r0.score.assign((size_t) (im_->g.n_layers * im_->g.n_experts), 0.0f);
        if (const char* d = std::getenv("STRATA_ARENA_REBAL_DECODE")) r0.decode_reads = d[0] == '1';
        Ds41MoeImpl* imp = im_.get();
        r0.th = std::thread([imp] {   // the reader: retired slots <- the candidate's blob, outside stream order
            Rebal& r = *imp->rebal;
            Gpu& gp = *imp->gpu;
            for (;;) {
                Rebal::Job* j = nullptr;
                {
                    std::unique_lock<std::mutex> lk(r.mu);
                    r.cv.wait(lk, [&] { return r.stop || (!r.pause && !r.todo.empty()); });
                    if (r.stop) return;
                    j = r.todo.front();
                    r.todo.pop_front();
                }
                imp->blobs->read(j->layer, j->e, (uint8_t*) gp.arena.base + gp.arena.off[(size_t) j->slot]);
                j->done.store(1, std::memory_order_release);
            }
        });
        std::fprintf(stderr, "arena rebalance: on (conversation-adaptive arena, reads in the idle NVMe time)\n");
    }
    Rebal& r = *im_->rebal;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.pause = true;
    }
    rebal_cancel(*im_);
    rebal_publish(*im_);
#endif
}

void Ds41MoeTier::rebalance_plan() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->rebal || !im_->gpu || !im_->gpu->arena.base) return;
    Ds41MoeImpl& im = *im_;
    Rebal& r = *im.rebal;
    Gpu& gp = *im.gpu;
    const int64_t NX = im.g.n_experts;
    const bool cache = gp.cache && !im.cfg.no_cache;
    r.queue.clear();
    r.qpos = 0;
    std::vector<int32_t> cand, vict;
    for (int64_t l = 0; l < im.g.n_layers; ++l) {
        if (!im.g.routed(l)) continue;
        const float* sc = r.score.data() + (size_t) (l * NX);
        cand.clear();
        vict.clear();
        for (int64_t e = 0; e < NX; ++e) {
            if (!im.cfg.exclude.empty() && im.cfg.exclude[(size_t) (l * NX + e)]) continue;
            if (gp.arena.slot_of[(size_t) (l * NX + e)] < 0) { if (sc[e] >= r.min_score) cand.push_back((int32_t) e); }
            else if (!cache || gp.cache->slot_of(l, e) < 0) vict.push_back((int32_t) e);
        }
        std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) { return sc[a] > sc[b]; });
        std::sort(vict.begin(), vict.end(), [&](int32_t a, int32_t b) { return sc[a] < sc[b]; });
        // each candidate takes the least-used victim whose SLOT holds its blob: the arena packs every slot at its
        // seeded expert's own blob size and DS4's 9 format classes differ, so index-order pairing was rejected at
        // retire time for nearly every pair ("slot small", s14: 3,178 of 3,178 rejections)
        std::vector<char> taken(vict.size(), 0);
        size_t lo = 0;   // victims before lo are all taken
        for (int32_t c : cand) {
            const uint64_t need = (uint64_t) im.bl[(size_t) im.g.cls(l, c)];
            while (lo < vict.size() && taken[lo]) ++lo;
            if (lo >= vict.size() || sc[c] - sc[vict[lo]] <= r.margin) break;   // no victim left worth evicting
            for (size_t j = lo; j < vict.size(); ++j) {
                if (taken[j]) continue;
                if (sc[c] - sc[vict[j]] <= r.margin) break;   // victims are sorted: the rest gain even less
                const int32_t sv = gp.arena.slot_of[(size_t) (l * NX + vict[j])];
                if (gp.arena.off[(size_t) sv + 1] - gp.arena.off[(size_t) sv] < need) continue;
                taken[j] = 1;
                r.queue.push_back({ (int32_t) l, c, vict[j], sc[c] - sc[vict[j]] });
                break;
            }
        }
    }
    std::sort(r.queue.begin(), r.queue.end(), [](const Rebal::Pair& a, const Rebal::Pair& b) { return a.gain > b.gain; });
    if ((int) r.queue.size() > r.max_plan) r.queue.resize((size_t) r.max_plan);
    for (float& v : r.score) v *= r.decay;
    std::fprintf(stderr, "arena rebalance: %zu swaps planned (so far %lld retired, %lld published, %lld slots re-used, "
                 "%lld cancelled; skipped: cand in %lld, victim gone %lld, victim in VRAM %lld, victim recent %lld, slot small %lld)\n",
                 r.queue.size(), (long long) r.retired, (long long) r.published, (long long) r.wasted, (long long) r.cancelled,
                 (long long) r.skip[0],
                 (long long) r.skip[1], (long long) r.skip[2], (long long) r.skip[3], (long long) r.skip[4]);
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.pause = false;
    }
    r.cv.notify_all();
#endif
}

void Ds41MoeTier::rebalance_tick(bool request_end) {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (request_end && im_) route_counts_flush(im_->g.n_layers, im_->g.n_experts);   // STRATA_ROUTE_COUNTS
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->rebal || !im_->gpu) return;
    Rebal& r = *im_->rebal;
    rebal_publish(*im_);
    if (r.qpos >= r.queue.size()) return;
    if (!request_end && (!r.decode_reads || (++r.passes % r.every) != 0)) return;
    if ((int) r.inflight.size() >= r.max_inflight) return;
    sync_or_end("rebalance retire");   // no copy or kernel may still touch a slot we retire
    rebal_retire(*im_, request_end ? r.end_batch : r.per_tick);
#else
    (void) request_end;
#endif
}

void Ds41MoeTier::close() {
    DevGuard dev_guard(im_ ? im_->cfg.device : -1);
    if (im_ && im_->rebal) {   // the reader first: it writes arena memory
        Rebal& r = *im_->rebal;
        {
            std::lock_guard<std::mutex> lk(r.mu);
            r.stop = true;
        }
        r.cv.notify_all();
        if (r.th.joinable()) r.th.join();
        im_->rebal.reset();
    }
    if (im_ && im_->trace) { std::fclose(im_->trace); im_->trace = nullptr; }
#if defined(DS4_MOE_CUDA)
    if (g_prof_n > 0) {
        double tot = 0;
        for (double v : g_prof) tot += v;
        std::fprintf(stderr, "tier profile (%lld layer calls, %.3f ms/call):", (long long) g_prof_n, tot / g_prof_n);
        for (int i = 0; i < 9; ++i) std::fprintf(stderr, " %s %.3f", g_prof_name[i], g_prof[i] / g_prof_n);
        std::fprintf(stderr, "\n");
    }
#endif
    if (!im_) return;
#if defined(DS4_MOE_CUDA)
    idle_close(*im_);          // STRATA_IDLE_PREFETCH: join the feeder, free the banks
    chunk_stage_close(*im_);   // join the prefetch readers, free the pinned slabs
    ra_close(*im_);            // STRATA_BM_PREFILL_READAHEAD's readers and slabs
#endif
    if (im_->gpu) im_->gpu->close();
    im_->gpu.reset();
    im_->pool.reset();
    im_->owned_blobs.reset();
    im_->blobs = nullptr;
    im_->inited = false;
    im_->pf_n = 0;
    im_->pf_next_n = 0;
    im_->pf_next_layer = -1;
}

const Ds41MoeStats& Ds41MoeTier::stats() const { return im_->st; }
bool ds41_dma_trace_on() {
    static const bool on = std::getenv("STRATA_DMA_TRACE") && std::getenv("STRATA_DMA_TRACE")[0] == '1';
    return on;
}
bool Ds41MoeTier::dma_trace_take(Ds41DmaTrace& out) {
    if (!ds41_dma_trace_on() || !im_) return false;
    out = im_->dtr;
    im_->dtr = Ds41DmaTrace();
    return true;
}
void Ds41MoeTier::reset_stats() { im_->st = Ds41MoeStats(); }
void Ds41MoeTier::add_stats(const Ds41MoeStats& s) { im_->st.add(s); }
const Ds41MoeGeom& Ds41MoeTier::geom() const { return im_->g; }
const cpu::NativeFmt& Ds41MoeTier::fmt() const { return im_->f; }
const Ds41MoeConfig& Ds41MoeTier::config() const { return im_->cfg; }
cpu::ExpertPool& Ds41MoeTier::pool() { return *im_->pool; }
std::shared_ptr<cpu::ExpertPool> Ds41MoeTier::shared_pool() const { return im_->pool; }

const char* Ds41MoeTier::mode() const {
    if (!im_->inited) return "uninitialised";
    if (im_->cfg.cpu_only) return "cpu-only";
    return "gpu";
}

int64_t Ds41MoeTier::resident() const { return im_->admitted; }
int64_t Ds41MoeTier::blob_bytes(int64_t layer) const {
    if (layer < 0 || layer >= (int64_t) im_->bl.size()) return 0;
    return im_->bl[(size_t) layer];
}

int64_t Ds41MoeTier::file_tier() const {
#if defined(DS4_MOE_CUDA)
    return im_->gpu ? im_->gpu->arena.file_tier : 0;
#else
    return 0;
#endif
}

int64_t Ds41MoeTier::arena_experts() const {
#if defined(DS4_MOE_CUDA)
    return im_->gpu ? im_->gpu->arena.used : 0;
#else
    return 0;
#endif
}

bool Ds41MoeTier::in_arena(int64_t layer, int64_t expert) const {
#if defined(DS4_MOE_CUDA)
    if (im_ && im_->gpu) return im_->gpu->arena.ptr(layer, expert) != nullptr;
#endif
    (void) layer;
    (void) expert;
    return false;
}

bool Ds41MoeTier::resident(int64_t layer, int64_t expert) const {
#if defined(DS4_MOE_CUDA)
    if (im_ && im_->gpu && im_->gpu->cache) return im_->gpu->cache->slot_of(layer, expert) >= 0;
#endif
    (void) layer;
    (void) expert;
    return false;
}

bool Ds41MoeTier::vram_hit_now(int64_t layer, int64_t expert, bool multi) const {
#if defined(DS4_MOE_CUDA)
    if (!im_ || !im_->gpu || im_->cfg.cpu_only) return false;
    const Ds41MoeImpl& im = *im_;
    if (im.gpu->cache && !im.cfg.no_cache && im.gpu->cache->slot_of(layer, expert) >= 0) return true;
    if (multi && im.pf_next_layer == layer) {   // take_early has not run yet: the call adopts this staging before it classifies
        for (int j = 0; j < im.pf_next_n; ++j)
            if (im.pf_next_e[j] == (int32_t) expert) return true;
        return false;   // (take_early replaces pf_e with it)
    }
    for (int j = 0; j < im.pf_n; ++j)
        if (im.pf_e[j] == (int32_t) expert) return true;
#endif
    (void) layer;
    (void) expert;
    (void) multi;
    return false;
}

double Ds41MoeTier::arena_gib() const {
#if defined(DS4_MOE_CUDA)
    return im_->gpu ? (double) im_->gpu->arena.bytes / 1073741824.0 : 0.0;
#else
    return 0.0;
#endif
}

Ds41ReadFallbacks ds41_read_fallbacks() {
    Ds41ReadFallbacks f;
    f.direct_to_buffered = g_fb_direct.load(std::memory_order_relaxed);
    f.pread_to_mmap = g_fb_mmap.load(std::memory_order_relaxed);
    f.pinned_to_pageable = g_fb_pageable.load(std::memory_order_relaxed);
    return f;
}

void Ds41MoeStats::add(const Ds41MoeStats& o) {
    hits += o.hits;
    prefetched_useful += o.prefetched_useful;
    prefetch_issued += o.prefetch_issued;
    prefetch_dummy += o.prefetch_dummy;
    advised += o.advised;
    cpu += o.cpu;
    pcie += o.pcie;
    file_tier += o.file_tier;
    file_ms += o.file_ms;
    arena_swaps += o.arena_swaps;
    vram_swaps += o.vram_swaps;
    vram_demotes += o.vram_demotes;
    skipped += o.skipped;
    remote += o.remote;
    gap_ms += o.gap_ms;
    hit_ms += o.hit_ms;
    pcie_ms += o.pcie_ms;
    cpu_ms += o.cpu_ms;
    wall_ms += o.wall_ms;
}

// ================================ DeepSeek-V4.1 blob source ================================

Ds41FileBlobs::Ds41FileBlobs(std::string gguf) : path_(std::move(gguf)) {}
Ds41FileBlobs::~Ds41FileBlobs() {
    for (int f : sfd_) if (f >= 0) ds41_sys::close(f);   // (fd_ / dfd_ are shard 0's)
    for (int f : sdfd_) if (f >= 0) ds41_sys::close(f);
    if (mfd_ >= 0) ds41_sys::close(mfd_);
    for (uint8_t* p : ball_) ds41_sys::aligned_free(p);
}

uint8_t* Ds41FileBlobs::take_bounce() const {
    std::lock_guard<std::mutex> lk(bmu_);
    if (!bfree_.empty()) {
        uint8_t* p = bfree_.back();
        bfree_.pop_back();
        return p;
    }
    uint8_t* p = (uint8_t*) ds41_sys::aligned_alloc(4096, (scratch_ + 4095) & ~(size_t) 4095);
    if (p) ball_.push_back(p);
    return p;
}

void Ds41FileBlobs::give_bounce(uint8_t* p) const {
    std::lock_guard<std::mutex> lk(bmu_);
    bfree_.push_back(p);
}

bool Ds41FileBlobs::open(std::string& err) {
    if (fd_ >= 0 || unbuffered_) return true;
    std::unique_ptr<GgufModel> m;
    try { m = std::make_unique<GgufModel>(GgufModel::open(path_)); }
    catch (const std::exception& e) { err = e.what(); return false; }
    if (m->size() > ((size_t) 1 << (64 - kShardShift))) { err = "Ds41FileBlobs: too many shards"; return false; }
    Ds41Geometry G;
    if (!(err = ds41_read_geometry(*m, G)).empty()) return false;
    const std::vector<int64_t> layers = ds41_file_layers(*m, G);
    if (!(err = ds41_check_tensors(*m, G, layers)).empty()) return false;
    const int64_t NL = (int64_t) layers.size(), NE = G.n_expert, D = G.n_embd, FF = G.n_ff;
    g_ = Ds41MoeGeom();
    g_.n_embd = D;
    g_.n_ff = FF;
    g_.n_layers = NL;
    g_.n_experts = NE;
    g_.top_k = G.n_used;                // STRATA_EXPERTS_USED's k when set (ds41_read_geometry)
    g_.model_top_k = G.n_used_model;    // the file's (a routing profile's stride)
    g_.swiglu_limit = G.swiglu_limit > 0 ? (float) G.swiglu_limit : std::numeric_limits<float>::infinity();
    g_.eclass.assign((size_t) (NL * NE), 0);
    std::map<std::pair<int, int>, int> cid;
    for (int64_t l = 0; l < NL; ++l)
        for (int64_t e = 0; e < NE; ++e) {
            const std::pair<int, int> k{G.experts[(size_t) l].gu_type[(size_t) e], G.experts[(size_t) l].d_type[(size_t) e]};
            auto it = cid.find(k);
            if (it == cid.end()) {
                it = cid.emplace(k, (int) g_.cls_gu.size()).first;
                g_.cls_gu.push_back(k.first);
                g_.cls_d.push_back(k.second);
            }
            g_.eclass[(size_t) (l * NE + e)] = (int16_t) it->second;
        }
    g_.gu_type = g_.cls_gu[0];
    g_.d_type = g_.cls_d[0];
    // tensor name -> its shard's file + the tag its offsets carry (a split GGUF; one shard = tag 0)
    auto locate = [&](const std::string& n, const TensorInfo*& t) -> uint64_t {
        size_t si = 0;
        t = m->find(n, &si);
        return t ? ((uint64_t) si << kShardShift) + m->shard(si).data_start() : 0;
    };
    auto rb = [](int t, int64_t n) {
        int be = 0, bb = 0;
        block_geometry((uint32_t) t, be, bb);
        return (uint64_t) (n / be) * (uint64_t) bb;
    };
    for (size_t c = 0; c < g_.cls_gu.size(); ++c) {
        gu_rb_.push_back((uint32_t) rb(g_.cls_gu[c], D));
        d_rb_.push_back((uint32_t) rb(g_.cls_d[c], FF));
    }
    gate_off_.assign((size_t) (NL * NE), 0);
    up_off_.assign((size_t) (NL * NE), 0);
    down_off_.assign((size_t) (NL * NE), 0);
    for (int64_t l = 0; l < NL; ++l) {
        const Ds41ExpertMap& X = G.experts[(size_t) l];
        for (int64_t e = 0; e < NE; ++e) {
            const int gt = X.gu_type[(size_t) e], dt = X.d_type[(size_t) e];
            const TensorInfo *tg = nullptr, *tu = nullptr, *td = nullptr;
            const uint64_t bg = locate(X.gate_t.at(gt), tg), bu = locate(X.up_t.at(gt), tu), bd = locate(X.down_t.at(dt), td);
            if (!tg || !tu || !td) { err = "Ds41FileBlobs: an expert tensor of layer " + std::to_string(l) + " is missing"; return false; }
            const uint64_t gb = rb(gt, D) * (uint64_t) FF, db = rb(dt, FF) * (uint64_t) D;
            const size_t i = (size_t) (l * NE + e);
            gate_off_[i] = bg + tg->offset + (uint64_t) X.gu_slot[(size_t) e] * gb;
            up_off_[i] = bu + tu->offset + (uint64_t) X.gu_slot[(size_t) e] * gb;
            down_off_[i] = bd + td->offset + (uint64_t) X.d_slot[(size_t) e] * db;
        }
    }
    std::vector<std::string> files;   // the expert spans' files, in tag order
    for (size_t s = 0; s < m->size(); ++s) files.push_back(s == 0 ? path_ : m->shard(s).path());
    if (exl3() && !open_exl3_spans(layers, files, err)) return false;   // Delta: the experts from an EXL3 checkpoint instead
    for (int64_t c = 0; c < g_.n_classes(); ++c)
        if (g_.per_expert() || g_.routed(c)) max_ = std::max<size_t>(max_, (size_t) (2 * gu_span((int) c) + d_span((int) c)));
    // The chunk-prefetch reader pool's O_DIRECT twin (measured 2.25 -> 4.65 GB/s on the scattered expert pattern).
    // STRATA_BLOB_DIRECT=0 keeps the buffered path; a filesystem that refuses O_DIRECT just leaves dfd_ = -1.
    const char* dv = std::getenv("STRATA_BLOB_DIRECT");
    direct_ok_ = !(dv && dv[0] == '0');
    for (size_t s = 0; s < files.size(); ++s) {   // every shard (a single-file GGUF: just the file; EXL3: its shards)
        const std::string& sp = files[s];
        const int f = ds41_sys::open(sp.c_str(), O_RDONLY);
        if (f < 0) { err = "cannot open " + sp; return false; }
        ds41_sys::posix_fadvise(f, 0, 0, POSIX_FADV_RANDOM);
        sfd_.push_back(f);
        sdfd_.push_back(direct_ok_ ? ds41_sys::open(sp.c_str(), O_RDONLY | O_DIRECT) : -1);
        direct_ok_ = direct_ok_ && sdfd_.back() >= 0;
    }
    fd_ = sfd_[0];
    dfd_ = direct_ok_ ? sdfd_[0] : -1;
    spath_ = files;   // (drop_buffered: the one-off fallback handle and the unbuffered touch)
    if (exl3() && !check_exl3_mul1(err)) return false;
    // decode misses (read_part) through it too: random 6.75 MB blobs 1.43 vs 1.99 ms cold (rdbench, SSD NVME), and no
    // page-cache churn inside the 84 GiB cgroup that also holds the pinned arena
    const char* pd = std::getenv("STRATA_DECODE_DIRECT");
    part_direct_ = !(pd && pd[0] == '0');
    uint64_t smax = 0;
    for (int64_t c = 0; c < g_.n_classes(); ++c) {
        if (!g_.per_expert() && !g_.routed(c)) continue;
        smax = std::max<uint64_t>(smax, gu_span((int) c));
        smax = std::max<uint64_t>(smax, d_span((int) c));
    }
    scratch_ = (size_t) smax + 8192;   // the largest role span + the 4096-rounding a pread adds on both ends
    const char* mp = std::getenv("STRATA_BLOB_MIRROR");
    if (mp && mp[0] && exl3()) {
        std::fprintf(stderr, "blob mirror: NOT used (EXL3 experts)\n");
    } else if (mp && mp[0] && sfd_.size() > 1) {
        std::fprintf(stderr, "blob mirror: NOT used (a split GGUF; the mirror is single-file only)\n");
    } else if (mp && mp[0] && part_direct_ && dfd_ >= 0) {
        std::string merr;
        if (!open_mirror(mp, merr)) std::fprintf(stderr, "blob mirror: NOT used (%s)\n", merr.c_str());
    }
    return true;
}

// ---- EXL3 experts (Delta): a DeepSeek-V4.1 EXL3 checkpoint (LibertAIDAI, bertholomus) as the expert source ----------
// Every routed expert projection there is four tensors stored back to back in one shard - suh (F16 [k]), svh (F16 [n]),
// mul1 (I32 scalar, the codebook marker) and trellis (I16 [k/16, n/16, 8 K2]), in that order or (bertholomus' 2.5 bpw)
// as mul1 | suh | svh | trellis (native_expert.hpp: kExl3Mul1First) - and an expert's three projections
// follow each other, so a blob is three verbatim spans [w1 | w3 | w2] = [gate | up | down] (exl3_native.cpp's layout).
// Only the shard headers are read here (~0.5 MB each); every span's layout is checked before it is used.
namespace {

std::string x3_slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f ? std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()) : std::string();
}

// the string value of the first `"key": "value"` in js (or "")
std::string x3_json_str(const std::string& js, const std::string& key) {
    size_t p = js.find("\"" + key + "\"");
    if (p == std::string::npos) return {};
    p = js.find(':', p);
    if (p == std::string::npos) return {};
    p = js.find_first_not_of(" \t\r\n", p + 1);
    if (p == std::string::npos || js[p] != '"') return {};
    const size_t q = js.find('"', p + 1);
    return q == std::string::npos ? std::string() : js.substr(p + 1, q - p - 1);
}

struct X3Tensor { int shard = -1; uint64_t off = 0, bytes = 0; std::string dtype; std::vector<int64_t> shape; };

// one safetensors header, scanned once: name -> dtype / shape / absolute offset, for the tensors `want` accepts
template <class Want>
bool x3_header(const std::string& path, int shard, const Want& want, std::map<std::string, X3Tensor>& out, std::string& err) {
    const int fd = ds41_sys::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "exl3: cannot open " + path; return false; }
    uint64_t hl = 0;
    std::string h;
    bool ok = ds41_sys::pread(fd, &hl, 8, 0) == 8 && hl > 2 && hl < (1ull << 30);
    if (ok) {
        h.resize((size_t) hl);
        ok = ds41_sys::pread(fd, h.data(), (size_t) hl, 8) == (ssize_t) hl;
    }
    ds41_sys::close(fd);
    if (!ok) { err = "exl3: cannot read the safetensors header of " + path; return false; }
    size_t p = 0;
    for (;;) {
        // a top-level entry: "name": { ... }  (the values hold no nested braces)
        const size_t k0 = h.find('"', p);
        if (k0 == std::string::npos) break;
        const size_t k1 = h.find('"', k0 + 1);
        if (k1 == std::string::npos) break;
        const size_t ob = h.find('{', k1);
        const size_t cb = ob == std::string::npos ? std::string::npos : h.find('}', ob);
        if (cb == std::string::npos) break;
        const std::string name = h.substr(k0 + 1, k1 - k0 - 1);
        p = cb + 1;
        if (name == "__metadata__" || !want(name)) continue;
        const std::string ent = h.substr(ob, cb - ob + 1);
        X3Tensor t;
        t.shard = shard;
        t.dtype = x3_json_str(ent, "dtype");
        const size_t sp = ent.find("\"shape\""), dp = ent.find("\"data_offsets\"");
        if (sp == std::string::npos || dp == std::string::npos) { err = "exl3: malformed header entry " + name; return false; }
        for (size_t i = ent.find('[', sp) + 1; i < ent.size() && ent[i] != ']';) {
            char* end = nullptr;
            const long long v = std::strtoll(ent.c_str() + i, &end, 10);
            if (end == ent.c_str() + i) { ++i; continue; }
            t.shape.push_back(v);
            i = (size_t) (end - ent.c_str());
        }
        char* end = nullptr;
        const uint64_t a0 = std::strtoull(ent.c_str() + ent.find('[', dp) + 1, &end, 10);
        const uint64_t a1 = std::strtoull(std::strchr(end, ',') + 1, nullptr, 10);
        t.off = 8 + hl + a0;
        t.bytes = a1 - a0;
        out[name] = t;
    }
    return true;
}

}  // namespace

bool Ds41FileBlobs::open_exl3_spans(const std::vector<int64_t>& layer_ids, std::vector<std::string>& files, std::string& err) {
    const std::string& dir = exl3_dir_;
    const std::string cfg = x3_slurp(dir + "/config.json");
    if (cfg.empty()) { err = "exl3: no config.json in " + dir; return false; }
    if (x3_json_str(cfg, "quant_method") != "exl3") { err = "exl3: " + dir + "/config.json is not an EXL3 checkpoint (quant_method)"; return false; }
    if (x3_json_str(cfg, "codebook") != "mul1") { err = "exl3: only the mul1 codebook is supported (config.json codebook)"; return false; }
    const std::string idx = x3_slurp(dir + "/model.safetensors.index.json");
    if (idx.empty()) { err = "exl3: no model.safetensors.index.json in " + dir; return false; }
    // the shards the index names, in name order
    std::vector<std::string> shards;
    for (size_t p = idx.find("\"model-"); p != std::string::npos; p = idx.find("\"model-", p + 1)) {
        const size_t q = idx.find('"', p + 1);
        const std::string f = idx.substr(p + 1, q - p - 1);
        if (f.size() > 12 && f.compare(f.size() - 12, 12, ".safetensors") == 0 &&
            std::find(shards.begin(), shards.end(), f) == shards.end())
            shards.push_back(f);
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) { err = "exl3: the index names no shard"; return false; }
    if (shards.size() > ((size_t) 1 << (64 - kShardShift))) { err = "exl3: too many shards"; return false; }
    const int64_t NL = g_.n_layers, NE = g_.n_experts, D = g_.n_embd, FF = g_.n_ff;
    std::vector<char> wanted_layer;
    for (int64_t l : layer_ids) {
        if ((size_t) l >= wanted_layer.size()) wanted_layer.resize((size_t) l + 1, 0);
        wanted_layer[(size_t) l] = 1;
    }
    auto want = [&](const std::string& n) {   // layers.L.ffn.experts.E.wX.* of a routed layer (not mtp.*)
        if (n.compare(0, 7, "layers.") != 0 || n.find(".ffn.experts.") == std::string::npos) return false;
        const long l = std::strtol(n.c_str() + 7, nullptr, 10);
        return l >= 0 && (size_t) l < wanted_layer.size() && wanted_layer[(size_t) l];
    };
    std::map<std::string, X3Tensor> T;
    for (size_t s = 0; s < shards.size(); ++s)
        if (!x3_header(dir + "/" + shards[s], (int) s, want, T, err)) return false;
    // per-EXPERT classes, one per K (as the GGUF's mixed tiers): the tier then runs a verify pass through gpu_run_n_ex,
    // whose --vram-lru admission keeps the VRAM set following the conversation.  Per-layer classes took gpu_run_n,
    // which admits only into a free slot - the set froze at the seed (measured: 67% hits vs the default's 86%).
    g_.eclass.assign((size_t) (NL * NE), 0);
    g_.cls_gu.clear();
    g_.cls_d.clear();
    g_.gate_types.clear();
    g_.up_types.clear();
    g_.down_types.clear();
    x3_part_.clear();
    x3_mul1_.clear();
    uint64_t sum = 0;
    // per layer: its K2 and every expert's three spans, checked
    for (int64_t l = 0; l < NL; ++l) {
        int k2 = 0;
        for (int64_t e = 0; e < NE; ++e)
            for (int w = 1; w <= 3; ++w) {
                const std::string b = "layers." + std::to_string(layer_ids[(size_t) l]) + ".ffn.experts." + std::to_string(e) +
                                      ".w" + std::to_string(w) + ".";
                auto f = [&](const char* x) -> const X3Tensor* { auto it = T.find(b + x); return it == T.end() ? nullptr : &it->second; };
                const X3Tensor *su = f("suh"), *sv = f("svh"), *mu = f("mul1"), *tr = f("trellis");
                if (!su || !sv || !mu || !tr) { err = "exl3: " + b + "* is missing"; return false; }
                const int64_t k = w == 2 ? FF : D, n = w == 2 ? D : FF;   // w1 gate / w3 up: D -> FF; w2 down: FF -> D
                if (tr->dtype != "I16" || tr->shape.size() != 3 || tr->shape[0] != k / 16 || tr->shape[1] != n / 16 ||
                    tr->shape[2] % 8) {
                    err = "exl3: " + b + "trellis has an unexpected dtype/shape (not " + std::to_string(k) + " -> " + std::to_string(n) + ")";
                    return false;
                }
                const int kk = (int) (tr->shape[2] / 8);
                if (k2 == 0) k2 = kk;
                if (kk != k2) { err = "exl3: layer " + std::to_string(layer_ids[(size_t) l]) + " mixes bitrates (one K per layer is supported)"; return false; }
                const bool types = su->shard == tr->shard && sv->shard == tr->shard && mu->shard == tr->shard &&
                                   su->dtype == "F16" && su->bytes == (uint64_t) (2 * k) && sv->dtype == "F16" &&
                                   sv->bytes == (uint64_t) (2 * n) && mu->dtype == "I32" && mu->bytes == 4;
                // suh | svh | mul1 | trellis (LibertAIDAI) or mul1 | suh | svh | trellis (bertholomus: name order)
                const bool ord_a = sv->off == su->off + su->bytes && mu->off == sv->off + sv->bytes && tr->off == mu->off + 4;
                const bool ord_b = su->off == mu->off + 4 && sv->off == su->off + su->bytes && tr->off == sv->off + sv->bytes;
                if (!types || !(ord_a || ord_b)) { err = "exl3: " + b + "{suh,svh,mul1,trellis} are not stored back to back"; return false; }
                if (x3_order_ == 0) x3_order_ = ord_a ? 1 : 2;
                if (x3_order_ != (ord_a ? 1 : 2)) { err = "exl3: " + b + "* stored in another order than the first expert's"; return false; }
                const uint64_t start = ord_a ? su->off : mu->off;
                const uint64_t part = tr->off + tr->bytes - start;
                if (part != (uint64_t) cpu::exl3_native_part_bytes(k, n, k2)) { err = "exl3: " + b + "* span size"; return false; }
                const size_t i = (size_t) (l * NE + e);
                (w == 1 ? gate_off_ : w == 3 ? up_off_ : down_off_)[i] = ((uint64_t) su->shard << kShardShift) + start;
                if (e == 0) x3_mul1_.push_back(((uint64_t) mu->shard << kShardShift) + mu->off);
            }
        std::string ferr;
        cpu::NativeFmt nf;
        const int xt = cpu::exl3_type(k2, x3_order_ == 2);
        if (!cpu::exl3_native_fmt(xt, xt, xt, D, FF, nf, ferr)) {
            err = "exl3: layer " + std::to_string(layer_ids[(size_t) l]) + ": " + ferr;
            return false;
        }
        int c = 0;
        while (c < (int) g_.cls_gu.size() && g_.cls_gu[(size_t) c] != xt) ++c;
        if (c == (int) g_.cls_gu.size()) {
            g_.cls_gu.push_back(xt);
            g_.cls_d.push_back(xt);
            x3_part_.push_back(cpu::exl3_native_part_bytes(D, FF, k2));
        }
        for (int64_t e = 0; e < NE; ++e) g_.eclass[(size_t) (l * NE + e)] = (int16_t) c;
        sum += 3 * x3_part_[(size_t) c] * (uint64_t) NE;
    }
    gu_rb_.assign(g_.cls_gu.size(), 0);   // unused: gu_span / d_span read x3_part_
    d_rb_.assign(g_.cls_gu.size(), 0);
    g_.gu_type = g_.cls_gu[0];
    g_.d_type = g_.cls_d[0];
    files.clear();
    for (const std::string& s : shards) files.push_back(dir + "/" + s);
    std::fprintf(stderr, "exl3 experts: %s, %zu shards, %lld layers x %lld experts, %.1f GiB\n", dir.c_str(), shards.size(),
                 (long long) NL, (long long) NE, sum / 1073741824.0);
    return true;
}

// the codebook marker of every layer's expert 0 (gate, down, up) must be mul1's 0x83DCD12D (open(), once the shards are open)
bool Ds41FileBlobs::check_exl3_mul1(std::string& err) const {
    for (uint64_t at : x3_mul1_) {
        uint32_t v = 0;
        if (ds41_sys::pread(sfd(at), &v, 4, (int64_t) sloc(at)) != 4 || v != 0x83DCD12Du) {
            err = "exl3: a mul1 marker is not the mul1 codebook's (0x83DCD12D)";
            return false;
        }
    }
    return true;
}

// The mirror file: a 4096-byte-aligned header, then the blobs, each [gate | up | down] padded to 4096.
//   header: "S41MIRR1", u64 source file size, u64 n, u64 data start; then n x {i32 layer, i32 expert, u64 offset}
namespace {
struct MirrorHead { char magic[8]; uint64_t src_size, n, data; };
struct MirrorEnt { int32_t l, e; uint64_t off; };
}

bool Ds41FileBlobs::open_mirror(const char* path, std::string& err) {
    const int fd = ds41_sys::open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { err = std::string("cannot open ") + path + " O_DIRECT"; return false; }
    auto fail = [&](const std::string& m) { ds41_sys::close(fd); err = m; return false; };
    ds41_sys::Stat st{}, ss{};
    if (ds41_sys::fstat(fd, &st) != 0 || ds41_sys::fstat(fd_, &ss) != 0) return fail("fstat");
    uint8_t* h = (uint8_t*) ds41_sys::aligned_alloc(4096, 4096);
    std::unique_ptr<uint8_t, void (*)(void*)> hg(h, ds41_sys::aligned_free);
    if (ds41_sys::pread(fd, h, 4096, 0) != 4096) return fail("short header");
    MirrorHead H;
    std::memcpy(&H, h, sizeof H);
    if (std::memcmp(H.magic, "S41MIRR1", 8) != 0) return fail("bad magic");
    if (H.src_size != (uint64_t) ss.st_size) return fail("built from a different model file (size)");
    const uint64_t NE = (uint64_t) (g_.n_layers * g_.n_experts);
    if (H.n == 0 || H.n > NE || H.data < sizeof H + H.n * sizeof(MirrorEnt) || (H.data & 4095)) return fail("bad header");
    const size_t tb = (size_t) H.data;
    uint8_t* t = (uint8_t*) ds41_sys::aligned_alloc(4096, tb);
    std::unique_ptr<uint8_t, void (*)(void*)> tg(t, ds41_sys::aligned_free);
    for (size_t got = 0; got < tb;) {
        const ssize_t k = ds41_sys::pread(fd, t + got, tb - got, (int64_t) got);
        if (k <= 0) return fail("short index");
        got += (size_t) k;
    }
    std::vector<uint64_t> mo(NE, ~0ull);
    uint64_t end = H.data;
    for (uint64_t i = 0; i < H.n; ++i) {
        MirrorEnt x;
        std::memcpy(&x, t + sizeof H + i * sizeof x, sizeof x);
        if (x.l < 0 || x.l >= g_.n_layers || x.e < 0 || x.e >= g_.n_experts || (x.off & 4095) || x.off < H.data)
            return fail("bad index entry");
        mo[(size_t) (x.l * g_.n_experts + x.e)] = x.off;
        end = std::max<uint64_t>(end, x.off + ((expert_bytes(x.l, x.e) + 4095) & ~(uint64_t) 4095));
    }
    if (end > (uint64_t) st.st_size) return fail("truncated (" + std::to_string(st.st_size) + " of " + std::to_string(end) + " bytes)");
    // spot check: 8 blobs spread over the index (STRATA_BLOB_MIRROR_CHECK=N: N, 0 = all), whole, against the model file
    const char* ck = std::getenv("STRATA_BLOB_MIRROR_CHECK");
    uint64_t nchk = ck ? (uint64_t) std::max(0, std::atoi(ck)) : 8;
    if (nchk == 0 || nchk > H.n) nchk = H.n;
    std::vector<uint8_t> a(max_);
    for (uint64_t k = 0; k < nchk; ++k) {
        MirrorEnt x;
        std::memcpy(&x, t + sizeof H + (nchk > 1 ? k * (H.n - 1) / (nchk - 1) : 0) * sizeof x, sizeof x);
        const size_t n = expert_bytes(x.l, x.e);
        read(x.l, x.e, a.data());
        const size_t span = (n + 4095) & ~(size_t) 4095;
        uint8_t* m = (uint8_t*) ds41_sys::aligned_alloc(4096, span);
        std::unique_ptr<uint8_t, void (*)(void*)> mg(m, ds41_sys::aligned_free);
        size_t got = 0;
        while (got < span) {
            const ssize_t r = ds41_sys::pread(fd, m + got, span - got, (int64_t) (x.off + got));
            if (r <= 0) break;
            got += (size_t) r;
        }
        if (got < n || std::memcmp(a.data(), m, n) != 0)
            return fail("blob (" + std::to_string(x.l) + ", " + std::to_string(x.e) + ") differs from the model file");
    }
    const char* sh = std::getenv("STRATA_BLOB_MIRROR_SHARE");
    if (sh && sh[0]) mshare_ = std::max(0, std::min(1000, (int) std::lround(std::atof(sh) * 1000.0)));
    moff_.swap(mo);
    mirrored_ = (int64_t) H.n;
    mfd_ = fd;
    std::fprintf(stderr, "blob mirror: %s - %lld experts (%.1f GiB), share %.3f of each mirrored blob's parts\n", path,
                 (long long) H.n, (double) (end - H.data) / 1073741824.0, mshare_ / 1000.0);
    return true;
}

bool Ds41FileBlobs::build_mirror(const std::string& out, const std::vector<std::pair<int32_t, int32_t>>& order,
                                 uint64_t budget, std::string& err) const {
    if (fd_ < 0) { err = "source not open"; return false; }
    if (sfd_.size() > 1) { err = "the mirror is single-file only (this GGUF is split)"; return false; }
    ds41_sys::Stat ss{};
    ds41_sys::fstat(fd_, &ss);
    std::vector<MirrorEnt> ent;
    std::vector<uint8_t> seen((size_t) (g_.n_layers * g_.n_experts), 0);
    uint64_t bytes = 0;
    for (const auto& le : order) {
        if (le.first < 0 || le.first >= g_.n_layers || le.second < 0 || le.second >= g_.n_experts) continue;
        uint8_t& sn = seen[(size_t) (le.first * g_.n_experts + le.second)];
        if (sn) continue;
        sn = 1;
        const uint64_t b = (expert_bytes(le.first, le.second) + 4095) & ~(uint64_t) 4095;
        if (bytes + b > budget) break;
        ent.push_back({le.first, le.second, 0});
        bytes += b;
    }
    const uint64_t data = (sizeof(MirrorHead) + ent.size() * sizeof(MirrorEnt) + 4095) & ~(uint64_t) 4095;
    uint64_t at = data;
    for (MirrorEnt& x : ent) {
        x.off = at;
        at += (expert_bytes(x.l, x.e) + 4095) & ~(uint64_t) 4095;
    }
    const int fd = ds41_sys::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) { err = "cannot create " + out + " (O_DIRECT)"; return false; }
    auto wr = [&](const uint8_t* p, uint64_t n, uint64_t off) {
        while (n) {
            const ssize_t k = ds41_sys::pwrite(fd, p, (size_t) std::min<uint64_t>(n, 1u << 30), (int64_t) off);
            if (k <= 0) return false;
            p += k;
            off += (uint64_t) k;
            n -= (uint64_t) k;
        }
        return true;
    };
    {   // header + index
        uint8_t* h = (uint8_t*) ds41_sys::aligned_alloc(4096, (size_t) data);
        std::memset(h, 0, (size_t) data);
        MirrorHead H;
        std::memcpy(H.magic, "S41MIRR1", 8);
        H.src_size = (uint64_t) ss.st_size;
        H.n = ent.size();
        H.data = data;
        std::memcpy(h, &H, sizeof H);
        std::memcpy(h + sizeof H, ent.data(), ent.size() * sizeof(MirrorEnt));
        const bool ok = wr(h, data, 0);
        ds41_sys::aligned_free(h);
        if (!ok) { ds41_sys::close(fd); err = "header write failed"; return false; }
    }
    // batches of kB blobs: 16 threads read the next batch (read_part, O_DIRECT) while this thread writes the last
    constexpr size_t kB = 48;
    const size_t stride = (max_ + 4095) & ~(size_t) 4095;
    uint8_t* buf[2] = {(uint8_t*) ds41_sys::aligned_alloc(4096, kB * stride), (uint8_t*) ds41_sys::aligned_alloc(4096, kB * stride)};
    auto fill = [&](size_t b0, uint8_t* dst) {
        const size_t n = std::min(kB, ent.size() - b0);
        constexpr int P = 8;
        std::atomic<size_t> nx{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 16; ++t)
            th.emplace_back([&]() {
                for (size_t q; (q = nx.fetch_add(1)) < n * P;) {
                    const MirrorEnt& x = ent[b0 + q / P];
                    uint8_t* d = dst + (q / P) * stride;
                    if (q % P == 0) std::memset(d + expert_bytes(x.l, x.e), 0, stride - expert_bytes(x.l, x.e));
                    read_part(x.l, x.e, (int) (q % P), P, d);
                }
            });
        for (auto& t : th) t.join();
    };
    const double t0 = now_ms();
    bool ok = true;
    if (!ent.empty()) fill(0, buf[0]);
    for (size_t b0 = 0, k = 0; b0 < ent.size() && ok; b0 += kB, ++k) {
        std::thread next;
        if (b0 + kB < ent.size()) next = std::thread(fill, b0 + kB, buf[(k + 1) & 1]);
        const size_t n = std::min(kB, ent.size() - b0);
        for (size_t i = 0; i < n && ok; ++i) {   // blobs are consecutive in the file: one write per run
            const MirrorEnt& x = ent[b0 + i];
            ok = wr(buf[k & 1] + i * stride, (expert_bytes(x.l, x.e) + 4095) & ~(uint64_t) 4095, x.off);
        }
        if (next.joinable()) next.join();
        if ((k % 40) == 0)
            std::fprintf(stderr, "\rbuild-mirror: %zu / %zu experts, %.1f GB/s   ", b0 + n, ent.size(),
                         (double) (ent[b0 + n - 1].off + expert_bytes(ent[b0 + n - 1].l, ent[b0 + n - 1].e) - data) /
                             ((now_ms() - t0) * 1e6));
    }
    ds41_sys::aligned_free(buf[0]);
    ds41_sys::aligned_free(buf[1]);
    if (ok) ok = ds41_sys::fsync(fd) == 0;
    ds41_sys::close(fd);
    if (!ok) { err = "write failed (disk full?)"; return false; }
    std::fprintf(stderr, "\nbuild-mirror: %s - %zu experts, %.2f GiB in %.1f s\n", out.c_str(), ent.size(),
                 (double) (at - data) / 1073741824.0, (now_ms() - t0) / 1000.0);
    return true;
}

bool Ds41FileBlobs::read_direct(uint64_t off, size_t n, uint8_t* dst, uint8_t* scratch, size_t scratch_bytes, int fd) const {
    if (fd < 0) {   // the model file: the shard the tag names (an explicit fd = the mirror, plain offsets)
        if (!direct_ok_) return false;
        fd = sdfd(off);
        off = sloc(off);
    }
    if (fd < 0 || !scratch || !n) return false;
    constexpr uint64_t A = 4096;
    const uint64_t a0 = off & ~(A - 1), a1 = (off + n + A - 1) & ~(A - 1);
    const size_t span = (size_t) (a1 - a0);
    if (span > scratch_bytes) return false;
    size_t got = 0;
    while (got < span) {
        const ssize_t k = ds41_sys::pread(fd, scratch + got, span - got, (int64_t) (a0 + got));
        if (k <= 0) return false;
        got += (size_t) k;
    }
    std::memcpy(dst, scratch + (off - a0), n);
    return true;
}

void Ds41FileBlobs::read_staged(int64_t layer, int64_t expert, uint8_t* dst, uint8_t* scratch, size_t scratch_bytes) const {
    if (!direct_ok_ || scratch_bytes < scratch_) {
        read(layer, expert, dst);
        return;
    }
    Span s[3];
    spans(layer, expert, s);
    uint64_t at = 0;
    for (const Span& x : s) {
        if (!read_direct(x.off, (size_t) x.bytes, dst + at, scratch, scratch_bytes)) {
            g_fb_direct.fetch_add(1, std::memory_order_relaxed);   // B1: counted (ds41_read_fallbacks)
            read(layer, expert, dst);   // one short/refused span: fall back to the buffered whole-blob read
            return;
        }
        at += x.bytes;
    }
}

void Ds41FileBlobs::advise(int64_t layer, int64_t expert) const {
    if (fd_ < 0) return;
    Span s[3];
    spans(layer, expert, s);
    for (const Span& x : s)
        if (x.bytes) ds41_sys::posix_fadvise(sfd(x.off), (int64_t) sloc(x.off), (int64_t) x.bytes, POSIX_FADV_WILLNEED);
}

size_t Ds41FileBlobs::expert_bytes(int64_t l, int64_t e) const {
    const int c = g_.cls(l, e);
    return (size_t) (2 * gu_span(c) + d_span(c));
}

size_t Ds41FileBlobs::blob_bytes(int64_t l) const {
    size_t m = 0;
    for (int64_t e = 0; e < g_.n_experts; ++e) m = std::max(m, expert_bytes(l, e));
    return m;
}

void Ds41FileBlobs::spans(int64_t l, int64_t e, Span s[3]) const {
    const size_t i = (size_t) (l * g_.n_experts + e);
    const int c = g_.cls(l, e);
    const uint64_t gb = gu_span(c), db = d_span(c);
    s[0] = {gate_off_[i], gb};
    s[1] = {up_off_[i], gb};
    s[2] = {down_off_[i], db};
}

// bytes [lo, hi) of the blob [gate | up | down] into dst + lo
static void pread_all(int fd, uint8_t* dst, uint64_t off, uint64_t n) {
    while (n) {
        const ssize_t r = ds41_sys::pread(fd, dst, (size_t) std::min<uint64_t>(n, 1u << 30), (int64_t) off);
        if (r <= 0) {
            std::fprintf(stderr, "Ds41FileBlobs: pread failed at %llu\n", (unsigned long long) off);
            ds41_fatal_exit();
        }
        dst += r;
        off += (uint64_t) r;
        n -= (uint64_t) r;
    }
}

// pread_all on the shard's buffered fd; after drop_buffered (STRATA_FILE_TIER_UNMAP) that handle is closed, and this fallback
// (an unbuffered read that failed - not expected) opens a buffered handle for the one read and closes it again
void Ds41FileBlobs::pread_any(uint64_t off, uint8_t* dst, uint64_t n) const {
    if (!unbuffered_) {
        pread_all(sfd(off), dst, sloc(off), n);
        return;
    }
    static std::atomic<int64_t> fallbacks{0};
    if (fallbacks.fetch_add(1) == 0)
        std::fprintf(stderr, "unmap: an unbuffered read failed - read through a one-off buffered handle (same bytes)\n");
    const std::string& p = spath_[(size_t) (off >> kShardShift)];
    const int fd = ds41_sys::open(p.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "Ds41FileBlobs: cannot open %s\n", p.c_str());
        std::abort();
    }
    pread_all(fd, dst, sloc(off), n);
    ds41_sys::close(fd);
}

bool Ds41FileBlobs::drop_buffered(std::string& why) {
    if (unbuffered_) {
        why = "already done";
        return true;
    }
    if (!direct_ok_ || !part_direct_ || sfd_.empty()) {
        why = !direct_ok_ ? "a shard has no O_DIRECT handle (STRATA_BLOB_DIRECT=0, or the filesystem refused it)"
                          : sfd_.empty() ? "not open" : "STRATA_DECODE_DIRECT=0 reads buffered";
        return false;
    }
    for (int& f : sfd_) {
        if (f >= 0) ds41_sys::close(f);
        f = -1;
    }
    fd_ = -1;   // (advise() returns on it; open() checks unbuffered_)
    unbuffered_ = true;
    const int n = ds41_unbuffered_touch(spath_);
    why = std::to_string(sfd_.size()) + " buffered shard handle(s) closed, " + std::to_string(n) + " of " +
          std::to_string(spath_.size()) + " shard(s) touched unbuffered";
    return true;
}

void Ds41FileBlobs::touch_unbuffered() const {
    if (unbuffered_) (void) ds41_unbuffered_touch(spath_);
}

void Ds41FileBlobs::read(int64_t layer, int64_t expert, uint8_t* dst) const {
    Span s[3];
    spans(layer, expert, s);
    if (unbuffered_) {   // STRATA_FILE_TIER_UNMAP: through the O_DIRECT twins and a pooled bounce (read_part's), the same bytes
        uint8_t* bb = take_bounce();
        uint64_t a = 0;
        for (const Span& x : s) {
            if (x.bytes && !(bb && read_direct(x.off, (size_t) x.bytes, dst + a, bb, scratch_))) pread_any(x.off, dst + a, x.bytes);
            a += x.bytes;
        }
        if (bb) give_bounce(bb);
        return;
    }
    uint64_t at = 0;
    for (const Span& x : s) {
        pread_all(sfd(x.off), dst + at, sloc(x.off), x.bytes);
        at += x.bytes;
    }
}

bool Ds41FileBlobs::file_spans(int64_t layer, int64_t expert, uint64_t off[3], uint64_t bytes[3]) const {
    if (!direct_ok_ || mfd_ >= 0) return false;   // the merged reader reads O_DIRECT, and only the model file
    Span s[3];
    spans(layer, expert, s);
    for (int r = 0; r < 3; ++r) {
        off[r] = s[r].off;
        bytes[r] = s[r].bytes;
    }
    return true;
}

const uint8_t* Ds41FileBlobs::read_span_direct(uint64_t off, size_t n, uint8_t* scratch, size_t scratch_bytes) const {
    if (!direct_ok_ || !scratch || !n) return nullptr;
    const int fd = sdfd(off);
    const uint64_t at = sloc(off);
    constexpr uint64_t A = 4096;
    const uint64_t a0 = at & ~(A - 1), a1 = (at + n + A - 1) & ~(A - 1);
    const size_t span = (size_t) (a1 - a0);
    if (fd < 0 || span > scratch_bytes) return nullptr;
    size_t got = 0;
    while (got < span) {
        const ssize_t k = ds41_sys::pread(fd, scratch + got, span - got, (int64_t) (a0 + got));
        if (k <= 0) break;
        got += (size_t) k;
    }
    if (got < (size_t) (at + n - a0)) {   // short of the bytes asked for (the file's tail page may be short: fine)
        std::fprintf(stderr, "Ds41FileBlobs: O_DIRECT read failed at %llu\n", (unsigned long long) at);
        ds41_fatal_exit();
    }
    return scratch + (at - a0);
}

bool Ds41FileBlobs::part_range(int64_t layer, int64_t expert, int part, int nparts, uint64_t& lo, uint64_t& hi) const {
    const uint64_t total = (uint64_t) expert_bytes(layer, expert);
    lo = total * (uint64_t) part / (uint64_t) nparts;
    hi = total * (uint64_t) (part + 1) / (uint64_t) nparts;
    lo &= ~(uint64_t) 4095;
    if (part + 1 < nparts) hi &= ~(uint64_t) 4095;
    else hi = total;
    return true;
}

void Ds41FileBlobs::read_part(int64_t layer, int64_t expert, int part, int nparts, uint8_t* dst) const {
    Span s[3];
    spans(layer, expert, s);
    uint64_t lo = 0, hi = 0;
    part_range(layer, expert, part, nparts, lo, hi);
    uint64_t at = 0;
    uint8_t* bb = part_direct_ && direct_ok_ ? take_bounce() : nullptr;
    // the mirror's share of the parts: part p goes there when floor((p+1)*share) > floor(p*share) - spread evenly,
    // and a 1-part read stays on the model file.  The mirror blob is contiguous: [lo, hi) is one aligned span there.
    if (mfd_ >= 0 && bb && nparts > 1 && ((part + 1) * mshare_) / 1000 != (part * mshare_) / 1000) {
        const uint64_t mo = moff_[(size_t) (layer * g_.n_experts + expert)];
        if (mo != ~0ull) {
            const uint64_t step = (uint64_t) (scratch_ - 8192) & ~(uint64_t) 4095;
            bool ok = true;
            for (uint64_t a = lo; a < hi && ok; a += step)
                ok = read_direct(mo + a, (size_t) std::min<uint64_t>(step, hi - a), dst + a, bb, scratch_, mfd_);
            if (ok) {
                give_bounce(bb);
                return;
            }
        }
    }
    for (const Span& x : s) {
        const uint64_t a = std::max(lo, at), b = std::min(hi, at + x.bytes);
        if (a < b && !(bb && read_direct(x.off + (a - at), (size_t) (b - a), dst + a, bb, scratch_)))
            pread_any(x.off + (a - at), dst + a, b - a);
        at += x.bytes;
    }
    if (bb) give_bounce(bb);
}

std::vector<std::pair<int32_t, int32_t>> ds41_read_ranked(const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    std::vector<std::pair<int32_t, int32_t>> r;
    if (!in) { err = "cannot open " + path; return r; }
    const int64_t bytes = (int64_t) in.tellg();
    in.seekg(0);
    std::vector<int32_t> v((size_t) (bytes / 4));
    in.read((char*) v.data(), (std::streamsize) (v.size() * 4));
    for (size_t i = 0; i + 1 < v.size(); i += 2) r.push_back({v[i], v[i + 1]});
    return r;
}

void ds41_cuda_event_spin(void* ev) {
#if defined(DS4_MOE_CUDA)
    // busy-poll instead of cudaEventSynchronize: the first query also makes WDDM submit everything queued so far
    if (!ev) return;
    while (cudaEventQuery((cudaEvent_t) ev) == cudaErrorNotReady) {
#if defined(_MSC_VER)
        _mm_pause();
#endif
    }
    if (cudaPeekAtLastError() == cudaErrorNotReady) (void) cudaGetLastError();
#else
    (void) ev;
#endif
}

void ds41_cuda_schedule_from_env(int device) {
#if defined(DS4_MOE_CUDA)
    DevGuard dev_guard(device);
    // Decode is a long chain of short GPU waits (several stream/event syncs per layer); a spinning host wakes the
    // moment the GPU is done, where a yielding or blocking one pays the scheduler's wake-up on every wait.
    if (const char* sp = std::getenv("STRATA_CUDA_SPIN"); sp && sp[0] == '1') {
        const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        std::fprintf(stderr, "cuda: device schedule spin %s\n", e == cudaSuccess ? "set" : cudaGetErrorString(e));
    }
#endif
}

// ---- STRATA_VRAM_TRACE / _RECORD / _REPLAY (ds41_moe.hpp says what each does)
size_t ds41_vram_quant_mib() {
    static const size_t q = [] {
        const char* e = std::getenv("STRATA_VRAM_QUANT_MIB");
        const long long v = e ? std::atoll(e) : 128;
        return v > 0 ? (size_t) v : (size_t) 0;
    }();
    return q;
}

namespace {
struct VramPin {
    std::mutex mu;
    bool init = false;
    bool trace = false;
    FILE* rec = nullptr;
    bool replay = false;
    size_t slack = (size_t) 64 << 20;
    uint64_t seq = 0;
    std::map<std::string, std::vector<size_t>> rep;      // site -> the recorded readings, in call order
    std::map<std::string, size_t> n_call;                // site -> calls so far
    std::map<std::string, uint64_t> last_seq;            // site -> its latest call's #seq (ds41_vram_decision)
    std::map<std::string, int> n_diff, n_clamp;
    std::set<std::string> said, said_out;
};
VramPin& vram_pin() {
    static VramPin p;
    return p;
}
void vram_pin_init(VramPin& p, size_t q) {
    p.init = true;
    const char* t = std::getenv("STRATA_VRAM_TRACE");
    p.trace = t && *t && t[0] != '0';
    if (const char* e = std::getenv("STRATA_VRAM_REPLAY_SLACK_MIB")) p.slack = (size_t) std::max(0LL, std::atoll(e)) << 20;
    if (const char* rp = std::getenv("STRATA_VRAM_REPLAY"); rp && *rp) {
        std::ifstream in(rp);
        if (!in) {
            std::fprintf(stderr, "vram replay: cannot read %s - live readings\n", rp);
        } else {
            std::string ln;
            size_t n = 0;
            long long rq = -1;
            while (std::getline(in, ln)) {
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();
                if (ln.rfind("#", 0) == 0) {
                    const size_t at = ln.find("quant_mib=");
                    if (at != std::string::npos) rq = std::atoll(ln.c_str() + at + 10);
                    continue;
                }
                const size_t t1 = ln.find('\t');
                if (t1 == std::string::npos) continue;
                const size_t t2 = ln.find('\t', t1 + 1), t3 = t2 == std::string::npos ? t2 : ln.find('\t', t2 + 1);
                if (t3 == std::string::npos) continue;
                const std::string site = ln.substr(0, t1);
                const size_t k = (size_t) std::atoll(ln.c_str() + t1 + 1);
                std::vector<size_t>& v = p.rep[site];
                if (k != v.size()) {   // a gap or a repeat: keep only the readings that line up
                    std::fprintf(stderr, "vram replay: %s: record #%zu out of order (have %zu) - the site's tail is ignored\n",
                                 site.c_str(), k, v.size());
                    continue;
                }
                v.push_back((size_t) std::strtoull(ln.c_str() + t3 + 1, nullptr, 10));
                ++n;
            }
            p.replay = true;
            std::fprintf(stderr, "vram replay: %s: %zu readings over %zu sites (slack %zu MiB)\n", rp, n, p.rep.size(), p.slack >> 20);
            if (rq >= 0 && (size_t) rq != q)
                std::fprintf(stderr, "vram replay: WARNING: recorded with STRATA_VRAM_QUANT_MIB=%lld, this run %zu\n", rq, q);
        }
    }
    if (const char* rf = std::getenv("STRATA_VRAM_RECORD"); rf && *rf) {
        p.rec = std::fopen(rf, "wb");
        if (!p.rec) std::fprintf(stderr, "vram record: cannot write %s - not recording\n", rf);
        else {
            std::fprintf(p.rec, "# strata vram record v1 quant_mib=%zu (site, call, raw bytes, used bytes)\n", q);
            std::fflush(p.rec);
            std::fprintf(stderr, "vram record: %s\n", rf);
        }
    }
}
}  // namespace

size_t ds41_vram_quant(size_t free_bytes, const char* site) {
    const size_t q = ds41_vram_quant_mib();
    const size_t g = q << 20;
    const size_t live = g ? free_bytes / g * g : free_bytes;
    VramPin& p = vram_pin();
    std::lock_guard<std::mutex> lk(p.mu);
    if (!p.init) vram_pin_init(p, q);
    const std::string key = site;
    const size_t k = p.n_call[key]++;
    const uint64_t seq = ++p.seq;
    p.last_seq[key] = seq;
    size_t out = live;
    const char* how = "live";
    if (p.replay) {
        const auto it = p.rep.find(key);
        if (it != p.rep.end() && k < it->second.size()) {
            const size_t r = it->second[k];
            if (r <= free_bytes + p.slack) {
                out = r;
                how = "replay";
                if (r != live && (p.trace || p.n_diff[key]++ < 20))
                    std::fprintf(stderr, "vram replay: %s #%zu: live %.1f MiB (raw %.1f) -> recorded %.1f MiB\n", site, k,
                                 live / 1048576.0, free_bytes / 1048576.0, r / 1048576.0);
            } else {
                how = "clamp";
                if (p.n_clamp[key]++ < 50)
                    std::fprintf(stderr, "vram replay: CLAMP %s #%zu: recorded %.1f MiB > raw %.1f MiB + slack %zu MiB - the live "
                                         "%.1f MiB is used (placement may differ from the recorded run)\n",
                                 site, k, r / 1048576.0, free_bytes / 1048576.0, p.slack >> 20, live / 1048576.0);
            }
        } else if (p.said_out.insert(key).second) {
            std::fprintf(stderr, "vram replay: %s has no recorded reading #%zu (%zu recorded) - live readings from here\n", site, k,
                         it == p.rep.end() ? (size_t) 0 : it->second.size());
        }
    }
    if (p.said.insert(key).second)
        std::fprintf(stderr, "vram quant: %s: free %.1f MiB -> %.1f MiB (STRATA_VRAM_QUANT_MIB=%zu%s)\n", site,
                     free_bytes / 1048576.0, live / 1048576.0, q, q ? "" : ": off, raw readings");
    if (p.trace)
        std::fprintf(stderr, "vram trace: #%llu %s call %zu: raw %.1f MiB -> rounded %.1f MiB -> used %.1f MiB (%s)\n",
                     (unsigned long long) seq, site, k, free_bytes / 1048576.0, live / 1048576.0, out / 1048576.0, how);
    if (p.rec) {
        std::fprintf(p.rec, "%s\t%zu\t%zu\t%zu\n", site, k, free_bytes, out);
        std::fflush(p.rec);
    }
    return out;
}

void ds41_vram_decision(const char* site, const char* fmt, ...) {
    VramPin& p = vram_pin();
    std::lock_guard<std::mutex> lk(p.mu);
    if (!p.init || !p.trace) return;
    const auto it = p.last_seq.find(site);
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "vram trace: #%llu %s -> %s\n", it == p.last_seq.end() ? 0ULL : (unsigned long long) it->second, site, buf);
}

// A fault inside a kernel (an illegal address, ...) leaves the CUDA context returning that error from every later call.
// The expert code's ck() ends the engine on it, but the dense half only reports it (ERR, graph compute failed) and the
// engine stayed up, so every later request failed until a restart by hand (Maya #688 saw it 335K tokens into an agent
// session).  Asked between requests, it covers every path, and the server already starts a fresh engine for the next
// request after one that ended.  STRATA_TEST_GPU_FAULT=<file>: while that file exists, the next check deletes it and causes a real fault.
void ds41_end_if_gpu_fault() {
#if defined(DS4_MOE_CUDA)
    static const char* const test_file = std::getenv("STRATA_TEST_GPU_FAULT");
    if (test_file && std::remove(test_file) == 0) {
        strata::kernels::scatter_rows_f32((float*) 64, (float*) 64, (int32_t*) 64, 1, 16, 0);
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
    }
    const cudaError_t e = cudaStreamQuery(0);
    (void) cudaGetLastError();           // (a query's own result, not an error to carry into the next call)
    if (e == cudaSuccess || e == cudaErrorNotReady || e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver) return;
    std::fprintf(stderr, "ds41_generate: the GPU is in a fault (%s) - the engine ends and the next request starts a fresh one\n",
                 cudaGetErrorString(e));
    std::fflush(stderr);
    std::fflush(stdout);
    std::_Exit(3);                       // (not abort(): a dump of the pinned arena takes minutes)
#endif
}

bool ds41_cuda_device_info(int device, std::string& name, size_t& free_bytes, size_t& total_bytes) {
#if defined(DS4_MOE_CUDA)
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || device < 0 || device >= n) { (void) cudaGetLastError(); return false; }
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    name = p.name;
    DevGuard dev_guard(device);
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
#else
    (void) device; (void) name; (void) free_bytes; (void) total_bytes;
    return false;
#endif
}

int ds41_cuda_can_peer(int a, int b) {
#if defined(DS4_MOE_CUDA)
    int ok = 0;
    if (cudaDeviceCanAccessPeer(&ok, a, b) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
    return ok ? 1 : 0;
#else
    (void) a; (void) b;
    return -1;
#endif
}

}  // namespace strata::v41
