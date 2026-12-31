// tools/ds4/ds4_moe.hpp - the DeepSeek-V4 routed-expert TIER as a reusable library (slice ds4-moe).
//
// WHAT THIS IS.  `tools/ds4/moe_replay.cpp` proved the expert half of a DeepSeek-V4 decode on this machine
// (FINDINGS s10-s12): a VRAM cache of 6.75 MiB expert slots seeded from a routing profile, the CPU ExpertPool on
// the misses, a PCIe share of the misses computed on the GPU in parallel, a pinned host arena holding every
// expert, and predicted expert prefetch on a second stream under the dense work - measured 20.57 tok/s at 2150
// slots, pf-b 1.43, pcie 0.25 dithered.  That file is a HARNESS: it drives the pieces itself, per token, with a
// synthetic stand-in for the dense half and recorded routes instead of a router.
//
// `Ds41MoeTier` is the same machinery as one object, used once per layer by the real engine:
//
//     tier.init(gguf, cfg, err);                     // once, at startup
//     tier.seed_from_routes(routes_bin, err);        // the static profile, once
//     for each layer l of each token:
//         tier.prefetch(l, top16);                   // right after predict(l), before attention(l)
//         tier.run(l, ids6, w6, x, out);             // after router(l); out = sum_k w_k * expert_k(x)
//
// `run` is synchronous: the engine calls it per layer and needs `out` before the next one.  `prefetch` is not:
// it issues its DMAs on a second stream and returns immediately, so they overlap the dense work the caller is
// about to do between `prefetch` and `run`.
//
// TWO MODES.  `cfg.cpu_only` runs the whole expert half on the CPU pool: no ExpertCache, no PCIe share, no CUDA
// call of any kind, so the tier can be linked into a binary that must never touch the driver (this slice's gate,
// and machines without a GPU).  Otherwise the three tiers of the plan run concurrently and the weighted sum is
// assembled from all of them.
//
// THE INVARIANT, and the one thing to read before changing anything here:
//
//     for any (layer, ids, weights, x), run()'s output equals the weighted sum of the dequantised experts
//     computed in F32 - the only permitted difference being the expert kernels' own 8-bit activation rounding.
//
// It is tested by `tools/ds4/test_ds4_moe.cpp` against a dequant+F32 reference (weights through ggml's
// `to_float`), CPU-only, at rel < 1e-3 per layer and per expert.
//
// THE SWIGLU CLAMP.  DeepSeek-V4's graph clamps the expert pre-activations before the SwiGLU - gate -> min(gate, L),
// up -> clamp(up, -L, L), L = `swiglu_clamp_exp` = 10.0 (`tools/ds4/ds4_ref.cpp`, mirroring llama.cpp's DEEPSEEK4
// branch).  The native expert kernels apply it through `NativeFmt::swiglu_limit` (CPU: `native_gu_rows` and the
// AVX2/AVX-512 multi-token kernels) and `NativeExpertLayout::swiglu_limit` (CUDA: the grouped kernels' SwiGLU
// passes); `ds41_moe_geom_from_gguf` reads L into `Ds41MoeGeom::swiglu_limit` and the tier passes it to both.  Every
// other model leaves the limit at +inf, which is the unclamped arithmetic bit for bit.  On real activations L
// binds rarely (FINDINGS s13), so `test_ds4_moe` also reruns its real arms with L forced to 1.0 to check the path.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include "ds41_late.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <limits>
#include <string>
#include <utility>
#include <mutex>
#include <vector>

namespace ds41_second { class Copies; }   // ds41_second_drive.hpp

namespace strata::v41 {

namespace cpu = strata::kernels::cpu;

// ================================ geometry ================================

/// The routed-expert half of one DeepSeek-V4-Flash layer.  The defaults are the real model's
/// (docs/ds4/GGUF_INVENTORY.txt): 43 layers x 256 experts, top-6, gate/up IQ2_XXS, down Q2_K, n_embd 4096,
/// n_ff 2048.  `ds41_moe_geom_from_gguf` reads them from metadata instead of trusting the defaults.
struct Ds41MoeGeom {
    int64_t n_embd = 4096;      ///< n_embd
    int64_t n_ff = 2048;        ///< n_ff of one routed expert
    int64_t n_layers = 43;      ///< layers that route
    int64_t n_experts = 256;    ///< experts per layer
    int64_t top_k = 6;          ///< experts routed per token (STRATA_EXPERTS_USED's k when set)
    /// the model's own experts per token (the GGUF's expert_used_count; 0 = top_k): the stride of a recorded routing
    /// profile (ds4routes.bin), which STRATA_EXPERTS_USED does not change
    int64_t model_top_k = 0;
    int gu_type = 16;           ///< GGML_TYPE_IQ2_XXS (gate and up)
    int d_type = 10;            ///< GGML_TYPE_Q2_K (down)
    /// `deepseek4.swiglu_clamp_exp` (10.0 on every layer of the 0731 GGUF; one value - the tier has one format):
    /// gate -> min(gate, lim), up -> clamp(up, -lim, lim) before the SwiGLU.  +inf = no clamp.
    float swiglu_limit = std::numeric_limits<float>::infinity();
    /// PER-LAYER FORMATS (MiMo-V2.6-Flash GSQ-RCO picks a format per tensor: gate, up and down independently).
    /// Empty = every layer is `gu_type`/`gu_type`/`d_type` (DeepSeek-V4: the uniform path, unchanged).  Otherwise
    /// `n_layers` entries each, indexed by the MODEL's layer number; -1 = that layer has no routed experts (MiMo's
    /// dense layer 0).  `gu_type`/`d_type` then hold the first routed layer's types (reports only).
    std::vector<int> gate_types, up_types, down_types;

    /// PER-EXPERT FORMAT CLASSES (DeepSeek-V4.1 GSQ mixed tiers): eclass[l * n_experts + e] is expert e's class; class
    /// c has gate = up = cls_gu[c] and down = cls_d[c] (at most 9: Q2_0 / Q3_K / PTQ1_0 squared).  Empty = an
    /// expert's class is its LAYER (the per-layer / uniform geometry, exactly as before).  Every format, blob size and
    /// GPU layout below is per class; the VRAM LRU swaps only within a (layer, class).
    std::vector<int16_t> eclass;
    std::vector<int> cls_gu, cls_d;
    bool per_expert() const { return !eclass.empty(); }
    int64_t n_classes() const { return per_expert() ? (int64_t) cls_gu.size() : n_layers; }
    int cls(int64_t l, int64_t e) const { return per_expert() ? (int) eclass[(size_t) (l * n_experts + e)] : (int) l; }
    bool per_layer() const { return !gate_types.empty(); }
    bool routed(int64_t l) const { return l >= 0 && l < n_layers && (!per_layer() || gate_types[(size_t) l] >= 0); }
    int gate_type(int64_t l) const { return per_layer() ? gate_types[(size_t) l] : gu_type; }
    int up_type(int64_t l) const { return per_layer() ? up_types[(size_t) l] : gu_type; }
    int down_type(int64_t l) const { return per_layer() ? down_types[(size_t) l] : d_type; }
    /// Layers that route (n_layers for a uniform geometry).
    int64_t n_routed() const {
        if (!per_layer()) return n_layers;
        int64_t n = 0;
        for (int64_t l = 0; l < n_layers; ++l) n += routed(l);
        return n;
    }
};

/// Reads `n_embd / n_ff / n_layers / n_experts / top_k` from the GGUF's `<arch>.*` metadata (`general.architecture`:
/// deepseek4, mimo2, ...) and the expert quant types of every layer's `blk.L.ffn_{gate,up,down}_exps.weight`.  All
/// layers present and alike -> the uniform geometry (per-layer vectors empty), exactly as before; otherwise the
/// per-layer vectors.  Only the header region of the file is read; no tensor data is touched.
bool ds41_moe_geom_from_gguf(const std::string& gguf, Ds41MoeGeom& g, std::string& err);

/// The native blob layout for `g` (the three role slices back to back) and its byte size.  False with `err` when
/// ggml-cpu has no dot product for the pair at this geometry, i.e. when the CPU tier could not run at all.  For a
/// per-layer geometry this is the LARGEST routed layer's layout (what buffers are sized by).
bool ds41_moe_blob_layout(const Ds41MoeGeom& g, cpu::NativeFmt& f, std::string& err);
/// Class `c`'s layout (= ds41_moe_layer_layout(g, c) unless the geometry is per-expert).
bool ds41_moe_class_layout(const Ds41MoeGeom& g, int64_t c, cpu::NativeFmt& f, std::string& err);
/// Layer `l`'s own layout (any geometry).  False for a layer without routed experts.
bool ds41_moe_layer_layout(const Ds41MoeGeom& g, int64_t l, cpu::NativeFmt& f, std::string& err);

// ================================ blob sources ================================

/// Where one expert's bytes come from.  `read` is synchronous and const: the tier reads under a lock-free
/// per-thread split, and a source that is not reentrant is the caller's problem (both shipped ones are).
class Ds41BlobSource {
public:
    virtual ~Ds41BlobSource() = default;
    /// A short label for the startup report ("gguf mmap", "memory").
    virtual const char* kind() const = 0;
    /// Validates the source against the geometry (the roles exist, their types and strides are right).
    virtual bool open(std::string& err) = 0;
    /// Bytes of one expert blob: [gate rows | up rows | down rows].  The LARGEST layer's for a per-layer geometry.
    virtual size_t blob_bytes() const = 0;
    /// Bytes of one expert blob of layer `l` (`blob_bytes()` unless the formats differ per layer).
    virtual size_t blob_bytes(int64_t l) const { (void) l; return blob_bytes(); }
    /// Writes one expert's blob into `dst` (blob_bytes() large).
    virtual void read(int64_t layer, int64_t expert, uint8_t* dst) const = 0;
    /// Part `part` of `nparts` of the same blob: bytes [p0, p1) of it into dst + p0 (p0 = blob * part / nparts, 4 KiB
    /// rounded; the parts tile the blob), so several threads can read ONE blob.  Default: part 0 reads it all.
    virtual void read_part(int64_t layer, int64_t expert, int part, int nparts, uint8_t* dst) const {
        if (part == 0) read(layer, expert, dst);
        (void) nparts;
    }
    /// The bytes [lo, hi) of the blob that `read_part(layer, expert, part, nparts, ...)` writes - so a caller can use a
    /// part as soon as its read returns.  False when the source does not say (use the blob only after every part).
    virtual bool part_range(int64_t layer, int64_t expert, int part, int nparts, uint64_t& lo, uint64_t& hi) const {
        (void) layer; (void) expert; (void) part; (void) nparts; (void) lo; (void) hi;
        return false;
    }
    /// The blob's three file spans [gate | up | down] as (offset, bytes) - adjacent bytes of the file have adjacent
    /// offsets, so a reader can merge neighbouring experts' spans into one read (read_span_direct).  False when the
    /// source has no such layout (or reads it some other way: a mirror, no O_DIRECT).
    virtual bool file_spans(int64_t layer, int64_t expert, uint64_t off[3], uint64_t bytes[3]) const {
        (void) layer; (void) expert; (void) off; (void) bytes;
        return false;
    }
    /// One aligned O_DIRECT read covering file bytes [off, off + n) (offsets from file_spans; [off, off + n) within one
    /// file) into `scratch`; returns where byte `off` landed in it.  Null: the span does not fit `scratch_bytes`.
    virtual const uint8_t* read_span_direct(uint64_t off, size_t n, uint8_t* scratch, size_t scratch_bytes) const {
        (void) off; (void) n; (void) scratch; (void) scratch_bytes;
        return nullptr;
    }
    /// The chunk-prefetch reader pool's read: the same bytes as `read`, through the fastest path the source has.  A
    /// source with a raw file layout overrides this to pread through an `O_DIRECT` twin fd via the aligned `scratch`
    /// bounce (`read_staged_scratch()` bytes per thread, 4096-aligned).  Measured on the V41-GSQ GGUF: the scattered
    /// 3 MiB expert pattern runs 2.25 GB/s buffered and 4.65 GB/s through O_DIRECT at 16 threads (buffered copies
    /// through the page cache; `dd` on the same file: 2.7 GB/s one stream, 5.1 GB/s at 16).  Default: `read`.
    virtual void read_staged(int64_t layer, int64_t expert, uint8_t* dst, uint8_t* scratch, size_t scratch_bytes) const {
        (void) scratch;
        (void) scratch_bytes;
        read(layer, expert, dst);
    }
    /// Hint that `expert` of `layer` will be read soon (asynchronous kernel readahead into the page cache).  Default: no-op.
    virtual void advise(int64_t layer, int64_t expert) const { (void) layer; (void) expert; }
    /// Bytes one `read_staged` scratch bounce must have.  0 = `read_staged` ignores it.
    virtual size_t read_staged_scratch() const { return 0; }
};

/// The production source: the three per-role tensors of a `deepseek4` GGUF, mmap'd in place, so assembling one
/// blob is three memcpys of pages the OS already has.  Reading `N` experts touches `N * 6.75 MiB` of the file,
/// not the model.
class Ds41GgufBlobs : public Ds41BlobSource {
public:
    Ds41GgufBlobs(Ds41MoeGeom g, std::string gguf);
    ~Ds41GgufBlobs() override;
    Ds41GgufBlobs(const Ds41GgufBlobs&) = delete;
    Ds41GgufBlobs& operator=(const Ds41GgufBlobs&) = delete;

    const char* kind() const override { return "gguf mmap"; }
    bool open(std::string& err) override;
    size_t blob_bytes() const override { return blob_; }
    size_t blob_bytes(int64_t l) const override;
    void read(int64_t layer, int64_t expert, uint8_t* dst) const override;
    void read_part(int64_t layer, int64_t expert, int part, int nparts, uint8_t* dst) const override;

private:
    /// Bytes [lo, hi) of role r's slice of (layer, expert) into dst (O_DIRECT, pread, then the mmap as fallbacks).
    void read_span(int r, int64_t layer, int64_t expert, size_t lo, size_t hi, uint8_t* dst) const;
    struct Impl;
    std::unique_ptr<Impl> im_;
    Ds41MoeGeom g_;
    std::string path_;
    size_t blob_ = 0;
};

/// An in-memory source: the gate's synthetic arms and anything that builds expert bytes itself.  `set` copies, so
/// the caller may free its buffer.  Sparse by (layer, expert) - a test materializes a handful of experts of an
/// 11,008-slot model, so the storage must not be sized for the whole table.  A pair never set reads as zeros;
/// `has()` is what a test asserts with, so reaching that fallback is a visible mistake rather than a silent one.
class Ds41MemoryBlobs : public Ds41BlobSource {
public:
    Ds41MemoryBlobs(Ds41MoeGeom g, size_t blob_bytes) : g_(g), blob_(blob_bytes) {}
    const char* kind() const override { return "memory"; }
    bool open(std::string& err) override;
    size_t blob_bytes() const override { return blob_; }
    void read(int64_t layer, int64_t expert, uint8_t* dst) const override;
    void set(int64_t layer, int64_t expert, const uint8_t* blob);
    bool has(int64_t layer, int64_t expert) const;
    int64_t count() const { return (int64_t) blobs_.size(); }

private:
    Ds41MoeGeom g_;
    size_t blob_ = 0;
    std::map<std::pair<int64_t, int64_t>, std::vector<uint8_t>> blobs_;
};

/// DeepSeek-V4.1 (`deepseek41`, tools/v41/v41_gguf.py): each expert's gate/up/down rows live in the stacked tensor of
/// its type (slot = its rank among that type's experts).  A blob is assembled from the three spans with preads (page
/// cache; no mmap of the 150 GiB file).  `geom()` is the per-expert-class geometry for the tier.
class Ds41FileBlobs : public Ds41BlobSource {
public:
    explicit Ds41FileBlobs(std::string gguf);
    /// EXL3 experts (Delta): the routed experts come from an EXL3 checkpoint folder (LibertAIDAI's DeepSeek-V4.1 EXL3,
    /// exllamav3's format; its config.json must say quant_method "exl3", codebook "mul1") instead of the GGUF, whose
    /// geometry they must match.  Call before open().  Every layer's type is then exl3_type(K2), blobs are the
    /// checkpoint's own [w1 | w3 | w2] parts (native_expert.hpp, exl3_native.cpp), and no mirror is used.
    void set_exl3(std::string dir) { exl3_dir_ = std::move(dir); }
    bool exl3() const { return !exl3_dir_.empty(); }
    ~Ds41FileBlobs() override;
    const char* kind() const override { return "deepseek41 gguf"; }
    bool open(std::string& err) override;
    size_t blob_bytes() const override { return max_; }
    size_t blob_bytes(int64_t l) const override;
    void read(int64_t layer, int64_t expert, uint8_t* dst) const override;
    void read_part(int64_t layer, int64_t expert, int part, int nparts, uint8_t* dst) const override;
    bool part_range(int64_t layer, int64_t expert, int part, int nparts, uint64_t& lo, uint64_t& hi) const override;
    bool file_spans(int64_t layer, int64_t expert, uint64_t off[3], uint64_t bytes[3]) const override;
    const uint8_t* read_span_direct(uint64_t off, size_t n, uint8_t* scratch, size_t scratch_bytes) const override;
    void read_staged(int64_t layer, int64_t expert, uint8_t* dst, uint8_t* scratch, size_t scratch_bytes) const override;
    size_t read_staged_scratch() const override { return scratch_; }
    void advise(int64_t layer, int64_t expert) const override;
    const Ds41MoeGeom& geom() const { return g_; }
    /// bytes of expert e of layer l (its class's blob)
    size_t expert_bytes(int64_t l, int64_t e) const;
    /// The mirror (STRATA_BLOB_MIRROR=<file>, written by `ds41_generate --build-mirror`): packed copies of the coldest
    /// experts on a SECOND drive.  read_part then reads a share of each mirrored blob's parts from it
    /// (STRATA_BLOB_MIRROR_SHARE, default 0.28), so both drives serve one blob at once.  Experts mirrored, 0 = none.
    /// 0.28 = 2 of 8 parts: the rb2 microbench (6.75 MiB blobs, 8 parts, 32 threads) gives the model drive 6.22 GB/s,
    /// the mirror 3.26, and the pair 8.29 at 2/8 vs 7.95 at 3/8 - the mirror's own ceiling, so a larger share only
    /// unloads the faster drive (8.13 at 1/4 with independent offsets; 3/8's 2% is inside the engine's noise).
    int64_t mirrored() const { return mirrored_; }
    /// Writes the mirror: `order` coldest first, until `budget` bytes.  Returns false with `err` on failure.
    bool build_mirror(const std::string& out, const std::vector<std::pair<int32_t, int32_t>>& order, uint64_t budget,
                      std::string& err) const;
    /// STRATA_FILE_TIER_UNMAP (ds41_unmap.hpp): closes every shard's buffered handle - read() and read_part's fallback then
    /// read through the O_DIRECT twins and a pooled bounce (the same bytes; an unbuffered read that still fails takes a
    /// one-off buffered handle) - and touches each shard unbuffered (ds41_unbuffered_touch).  Call once the arena is
    /// filled, while no reader runs.  False (why says it) when a shard has no O_DIRECT twin or reads are buffered
    /// (STRATA_BLOB_DIRECT=0 / STRATA_DECODE_DIRECT=0); nothing changes then.
    bool drop_buffered(std::string& why);
    /// ds41_unbuffered_touch over the shards again (after a later load mapped them: each Ds41DSpark init).  No-op
    /// unless drop_buffered succeeded.
    void touch_unbuffered() const;
    bool unbuffered() const { return unbuffered_; }

private:
    struct Span { uint64_t off = 0, bytes = 0; };
    bool unbuffered_ = false;             ///< drop_buffered done: sfd_ closed (-1), every read goes O_DIRECT
    std::vector<std::string> spath_;      ///< each shard's file, in tag order (sfd_ / sdfd_'s)
    /// [off, off + n) (a tagged offset) through the buffered fd, or - after drop_buffered - a one-off buffered handle
    void pread_any(uint64_t off, uint8_t* dst, uint64_t n) const;
    void spans(int64_t l, int64_t e, Span s[3]) const;
    /// One 4096-aligned `pread` of [off, off+n) through the O_DIRECT twin fd, sliced out of `scratch`.  False when
    /// there is no twin fd or the bounce is too small (the caller then falls back to the buffered `read`).
    /// `item`: the read's place in its row for STRATA_SECOND_DRIVE (kPlace: by its offset).
    static constexpr uint64_t kPlace = ~0ull;
    bool read_direct(uint64_t off, size_t n, uint8_t* dst, uint8_t* scratch, size_t scratch_bytes, int fd = -1, uint64_t item = kPlace) const;
    std::unique_ptr<ds41_second::Copies> second_;   ///< STRATA_SECOND_DRIVE: copies of the shards on another drive (null = none)
    bool open_mirror(const char* path, std::string& err);
    int mfd_ = -1;                        ///< the mirror (O_DIRECT), -1 = none
    std::vector<uint64_t> moff_;          ///< per (layer, expert): the blob's offset in the mirror, ~0 = not mirrored
    int64_t mirrored_ = 0;
    int mshare_ = 280;                    ///< per mille of a mirrored blob's parts read from the mirror
    /// read_part's aligned bounces (one per concurrent part, kept for the next call)
    uint8_t* take_bounce() const;
    void give_bounce(uint8_t* p) const;
    mutable std::mutex bmu_;
    mutable std::vector<uint8_t*> bfree_, ball_;
    bool part_direct_ = true;    ///< read_part through the O_DIRECT twin (STRATA_DECODE_DIRECT=0: buffered)
    std::string path_;
    int fd_ = -1;
    int dfd_ = -1;               ///< O_DIRECT twin of fd_ (-1 where the filesystem refused it)
    /// A split GGUF (`-0000k-of-0000N`, ISTA-DASLab's 4 shards): every offset below carries its shard in the top bits
    /// (off >> kShardShift; 0 = the first file, so a single-file GGUF's offsets are the plain file offsets) and
    /// sfd_ / sdfd_ hold each shard's fds (fd_ / dfd_ = shard 0's).  A blob's three spans each lie in one tensor, so in
    /// one shard; a span's sub-range (read_part) keeps its tag.
    static constexpr int kShardShift = 44;
    std::vector<int> sfd_, sdfd_;
    bool direct_ok_ = false;     ///< every shard has its O_DIRECT twin
    int sfd(uint64_t off) const { return sfd_[(size_t) (off >> kShardShift)]; }
    int sdfd(uint64_t off) const { return sdfd_[(size_t) (off >> kShardShift)]; }
    static uint64_t sloc(uint64_t off) { return off & ((1ull << kShardShift) - 1); }
    size_t scratch_ = 0;         ///< the aligned bounce one read_direct span needs
    Ds41MoeGeom g_;
    size_t max_ = 0;
    std::vector<uint64_t> base_;          ///< [layer * 3 * n_types...] see .cpp
    std::vector<int32_t> slot_gu_, slot_d_;
    std::vector<uint64_t> gate_off_, up_off_, down_off_;   ///< per (layer, expert): absolute file offsets
    std::vector<uint32_t> gu_rb_, d_rb_;                   ///< per class: row bytes of gate/up and of down
    std::string exl3_dir_;                                 ///< EXL3 experts' folder (empty = the GGUF's experts)
    int x3_order_ = 0;                                     ///< EXL3 part order: 1 suh|svh|mul1|trellis, 2 mul1|suh|svh|trellis
    std::vector<uint64_t> x3_part_;                        ///< EXL3, per class (one per K): bytes of one projection part
    std::vector<uint64_t> x3_mul1_;                        ///< EXL3: every layer's expert-0 mul1 markers (checked at open)
    bool check_exl3_mul1(std::string& err) const;
    uint64_t gu_span(int c) const { return exl3() ? x3_part_[(size_t) c] : (uint64_t) gu_rb_[(size_t) c] * (uint64_t) g_.n_ff; }
    uint64_t d_span(int c) const { return exl3() ? x3_part_[(size_t) c] : (uint64_t) d_rb_[(size_t) c] * (uint64_t) g_.n_embd; }
    /// open(): the EXL3 geometry, offsets and shard list (files: replaced by the checkpoint's shards, in tag order).
    bool open_exl3_spans(const std::vector<int64_t>& layer_ids, std::vector<std::string>& files, std::string& err);
};

/// Experts ranked by calibration routing counts (tools/v41/engine/v41_rank.py writes int32 (layer, expert) pairs).
std::vector<std::pair<int32_t, int32_t>> ds41_read_ranked(const std::string& path, std::string& err);
/// STRATA_CUDA_SPIN=1: cudaDeviceScheduleSpin on `device` (-1 = the current one), before its context exists.
void ds41_cuda_schedule_from_env(int device = -1);
/// --gpus: a CUDA device's name and free / total memory (makes its context).  False without CUDA or a bad index.
bool ds41_cuda_device_info(int device, std::string& name, size_t& free_bytes, size_t& total_bytes);
/// STRATA_VRAM_QUANT_MIB=N (default 128; 0 = the raw reading, the behaviour up to 0.94): every free-VRAM reading that
/// decides an expert-slot count, a prompt-batch width or a staging size is rounded DOWN to N MiB before it is used.
/// Measured (14 launches of the real launcher, same model, settings and seeded requests): the text came in exactly
/// two variants, predicted by the warmup batch's "cache kept ... (509 | 510 tail slots out)" - cudaMemGetInfo moves by a
/// few MB from launch to launch, one VRAM slot more or less moves an expert between the GPU and the CPU / PCIe paths
/// (a different float summation order) and so the text.  Rounding down only ever uses less VRAM than the raw reading
/// (the margins keep their meaning); the cost is under N MiB per decision (128 MiB = ~10 slots of ~12 MiB).  A reading
/// that sits on a bin edge can still flip between launches (odds ~ jitter / N).  The first reading of each `site` is
/// logged, raw and rounded.
size_t ds41_vram_quant_mib();
/// The reading `site` uses (above).  Measurement aids, all off by default (no env = the rounded live reading, as before):
///   STRATA_VRAM_TRACE=1        every call logs "vram trace: #seq site call k: raw .. MiB -> rounded .. MiB -> used .. MiB
///                              (live | replay | clamp)", and the caller's ds41_vram_decision line what it decided from it.
///   STRATA_VRAM_RECORD=<file>  appends "site<TAB>k<TAB>raw<TAB>used" (bytes) per call, flushed at once (a crash keeps it).
///   STRATA_VRAM_REPLAY=<file>  the k-th call of a site uses the k-th reading a RECORD run logged for that site, so two runs
///                              (A/B arms: an exact switch moving the engine's own VRAM by a few MiB, or plain launch
///                              jitter across a 128 MiB bin edge) size the cache, its keep-cache tail and the prompt batch
///                              identically - the same expert placement.  OOM guard: a recorded reading above this run's
///                              raw one by more than STRATA_VRAM_REPLAY_SLACK_MIB (default 64; every site's own margin is
///                              >= 768 MiB) is not used - the live rounded reading is ("vram replay: CLAMP ..." each time:
///                              that run's placement may differ, void it).  A site with no k-th record uses live readings
///                              from there on (said once).  Lower recorded readings are used as they are (less VRAM: safe).
size_t ds41_vram_quant(size_t free_bytes, const char* site);
/// STRATA_VRAM_TRACE=1: "vram trace: #seq site -> <decision>" for `site`'s latest ds41_vram_quant reading.  No-op otherwise.
void ds41_vram_decision(const char* site, const char* fmt, ...);
/// Between requests: a GPU fault leaves the context failing every later call, so end the engine (exit 3) and the server
/// starts a fresh one for the next request.  Returns when the GPU is fine.
void ds41_end_if_gpu_fault();
/// --gpus: cudaDeviceCanAccessPeer(a, b) - 1 yes, 0 no, -1 unknown (no CUDA, a bad index).  Reported only: the cards
/// exchange through the host either way (a peer copy can report success and move nothing on some bridges).
int ds41_cuda_can_peer(int a, int b);
/// Busy-poll a cudaEvent_t (as void*) until it completes (no-op on CPU builds or a null event).
void ds41_cuda_event_spin(void* ev);

// ================================ configuration ================================

/// The measured best arm of FINDINGS s12 as the defaults: 2150 slots (the 24 GiB card's real expert budget),
/// pcie 0.25 dithered, pf-b 1.43 experts/layer, and a host arena budgeted for every expert of the real model
/// (72.6 GiB).  `arena_gib` is a budget, not a promise: the arena fills in profile order up to it and everything
/// past it is read from the blob source on demand (the file tier).
struct Ds41MoeConfig {
    int64_t slots = 2150;         ///< VRAM expert slots (6.75 MiB each); 0 or `no_cache` = none
    double pcie_frac = 0.25;      ///< share of the (non-prefetched) misses computed on the GPU - single-token decode only
    /// The same share for the batched path (gpu_run_n_ex): prompt passes AND every DSpark/serve decode or verify call.
    /// < 0 = STRATA_TIER_BATCH_PCIE, else 1.0 (every arena miss over PCIe; measured best on 8-core dual-channel DDR4).
    /// Many-core / many-channel hosts want it low: 0.0 = +60% serve decode on a 24-core Threadripper (GitHub #3).
    double tier_batch_pcie = -1.0;
    int threads = 0;              ///< CPU pool workers; 0 = every physical core but the first
    bool pin = true;              ///< register the host arena with CUDA so the PCIe share DMAs out of it
    double arena_gib = 72.6;      ///< host arena budget; the file tier takes the rest
    double pf_b = 1.43;           ///< predicted prefetch budget, experts per layer
    bool dither = true;           ///< error-diffused rounding for both the PCIe share and the prefetch budget
    bool cpu_only = false;        ///< no CUDA at all: the pool computes every expert
    bool no_cache = false;        ///< GPU tier without a VRAM cache (every miss is CPU or PCIe)
    /// Uniform blobs (DS4): open the VRAM cache at the seed instead of at init, so prompt chunks (run_chunk) can use
    /// that VRAM first (build_arena_from_routes -> chunks -> release_chunk -> seed_from_routes).
    bool defer_cache = false;
    double mem_floor_gib = 3.0;   ///< refuse an arena that would leave less than this much MemAvailable
    double max_arena_gib = 60.0;  ///< hard ceiling on the arena, whatever `arena_gib` says
    /// VRAM budget for the expert cache in GiB, for geometries whose blob size varies per layer (MiMo): the seed
    /// takes the ranked profile's head until `slots` experts OR this many bytes, sizing each slot to its expert.
    /// 0 = `slots` x the largest blob.  Ignored for uniform geometries (DS4: `slots` alone, as before).
    double slot_gib = 0.0;
    /// Leave the experts the VRAM seed takes OUT of the host arena: a cache that never evicts never reads their arena
    /// copies again, so the bytes go to the next-ranked experts (fewer file-tier reads); with `vram_lru` an evicted
    /// expert is demoted into the arena slot its replacement vacates.  Off = the arena holds the ranking's head.
    bool arena_skip_resident = false;
    /// Decode: a file-tier expert that `run` had to read replaces the least-recently-used arena expert of its layer
    /// (same blob size), so the experts a conversation uses stay in RAM after their first use.  Off = static arena.
    bool arena_adapt = false;
    /// Prompt chunks (`run_chunk`): the streamed experts' products through llama.cpp's MMQ (int8 tensor cores; the
    /// activations rounded to MMQ's q8_1) instead of the grouped MMVQ kernel, on the layers whose gate/up/down types
    /// MMQ covers and that have no SwiGLU clamp.  Needs a build with the prompt MMQ path (`strata_mmq`, with
    /// STRATA_MMQ_KQUANTS for K-quants / MXFP4); otherwise, and for VRAM-resident experts, the MMVQ kernel runs.
    bool chunk_mmq = false;
    /// Prompt chunks: while layer l's experts compute (and the caller runs layer l+1's dense half), DMA layer l+1's
    /// arena experts into the other device half, which is then sized to a whole layer.  Off with arena_adapt.
    bool chunk_prestage = false;
    /// Prompt chunks: while layer l computes, a background reader pool fills a pinned host slab with layer l+1's
    /// FILE-TIER experts (neither VRAM-resident nor in the RAM arena), so run_chunk(l+1) DMAs straight out of the slab
    /// instead of reading on its own critical path.  Two slabs ping-pong; a layer that fits neither falls back to
    /// run_chunk's on-demand reader.  `chunk_prefetch_gib` caps the PAIR (0 = auto: the largest routed layer's file
    /// tier, capped by the host RAM MemAvailable can spare above `mem_floor_gib`).  Measured: the 4096-token prompt's
    /// 52.9 s file wait is what this moves off the critical path.
    bool chunk_prefetch = true;
    double chunk_prefetch_gib = 0.0;
    /// REAP saliency (calibration only): every prompt chunk reads its experts' outputs back and accumulates, per
    /// (layer, expert), sum of routing weight x ||expert output||_2 and the token count (saliency_sum / saliency_count).
    bool saliency = false;
    /// REAP pruning: [n_layers * n_experts], nonzero = the expert is never routed (the dense side's selection bias
    /// masks it), so it takes no VRAM slot and no arena space - every ranking the tier seeds from skips it.  Empty = none.
    std::vector<char> exclude;
    /// --gpus (the expert layer split): the CUDA device this tier lives on - every public call runs with it current
    /// (and restores the caller's device after).  -1 = the caller's current device, untouched (one card: as before).
    int device = -1;
    /// --gpus: a CPU pool shared with the other cards' tiers (they run one layer at a time, so one set of workers
    /// serves all of them).  Null = the tier creates its own (as before).
    std::shared_ptr<cpu::ExpertPool> shared_pool;
    /// --gpus: cap on this tier's arena CUDA registration in GiB (PinnedArena's max_pinned_bytes): Windows takes only
    /// ~45-50 GiB of pinned RAM in all once a second card is open.  0 = no cap of the tier's own (STRATA_ARENA_PIN_GIB).
    double pin_cap_gib = 0.0;
    /// --gpus, a further card: run_multi sums the card's expert rows ON the card (the run_multi_to_dev sum, bit for bit
    /// the host loop) and copies back only the token rows, instead of every expert row - the card's link carries
    /// ~6x less per layer.  Off: the host sum, as on one card's host path.
    bool sum_on_card = false;
    /// Decode (run): a routed expert that is a VRAM miss and weighs less than `skip_miss` x the token's weight sum is
    /// dropped (not fetched, contributes 0).  Hits are never dropped.  0 = off.  A quality trade: measure ppl.
    float skip_miss = 0.0f;
    /// Decode (run): the same rule for the FILE TIER only (experts neither in VRAM nor in the RAM arena: an NVMe read
    /// each, ~2 ms).  0 = off.  A quality trade: measure ppl.
    float skip_file = 0.0f;
    /// Decode (MiMo and DS4): a PCIe-share miss (and a prefetched expert the routing used) takes
    /// the least-recently-used VRAM slot of its layer instead of a staging buffer, so the cache follows the
    /// conversation (route_probe sim, 1800 slots: static 40.5% held-out hit, LRU 61.6%; FINDINGS s16).  Same math per
    /// expert; only where the blob sits changes.  Off = the static seed, as before.
    bool vram_lru = false;
    uint64_t seed = 20261005;     ///< the synthetic arm's generator (unused by the tier itself)

    static constexpr int kPredW = 16;   ///< ranked predictions the caller passes to `prefetch`
    static constexpr int kMaxPf = 6;    ///< prefetch staging slots (the DMA window of one layer)
};

/// Per-token counters, split exactly as FINDINGS s12 reports them.  `hits` includes the prefetched misses that
/// the caller then routed to (they are computed from the staged blob on the GPU, like a resident slot).
struct Ds41MoeStats {
    int64_t hits = 0;               ///< served from a resident VRAM slot
    int64_t prefetched_useful = 0;  ///< routed misses whose blob the prefetch had already staged
    int64_t prefetch_issued = 0;    ///< DMAs the prefetch started (useful or not)
    int64_t prefetch_dummy = 0;     ///< guesses outside the arena (the DMA happens; the bytes are zeros)
    int64_t advised = 0;            ///< file-tier experts hinted for readahead (advise_file)
    int64_t spec_issued = 0;        ///< speculative file-tier reads started (spec_read)
    int64_t spec_reused = 0;        ///< STRATA_D3_SPEC_LEARN: guesses served by a blob an earlier guess left (no read)
    int64_t spec_hits = 0;          ///< file-tier misses served from a speculative read
    int64_t spec_dropped = 0;       ///< STRATA_D3_SPEC_YIELD: of spec_issued, given up unread or half read
    int64_t cpu = 0;                ///< computed by the CPU pool
    int64_t pcie = 0;               ///< misses DMA'd to the GPU and computed there
    int64_t file_tier = 0;          ///< reads served by the blob source instead of the arena
    int64_t pageable_staged = 0;    ///< STRATA_PAGEABLE_STAGE: misses copied from the unpinned arena into h_fstage (counted in file_tier too)
    double gap_ms = 0, hit_ms = 0, pcie_ms = 0, cpu_ms = 0, wall_ms = 0;
    double file_ms = 0;             ///< time spent reading file-tier blobs (inside run / prefetch)
    int64_t arena_swaps = 0;        ///< arena_adapt: file-tier experts moved into the arena
    int64_t vram_swaps = 0;         ///< vram_lru: misses / prefetches moved into a VRAM slot
    int64_t vram_demotes = 0;       ///< ...of which the victim went back to the arena (it had no arena copy)
    int64_t skipped = 0;            ///< skip_miss: low-weight misses dropped
    int64_t remote = 0;             ///< computed by the STRATA_DS41_REMOTE helper process's GPU

    void add(const Ds41MoeStats& o);
    int64_t lookups() const { return hits + cpu + pcie + skipped + remote; }
};

/// STRATA_DMA_TRACE=1 (measurement only, default off): the batched tier calls' (gpu_run_n_ex: every DSpark / verify /
/// decode pass) expert-DMA picture, summed since the last Ds41MoeTier::dma_trace_take().  Distinct experts per call.
/// The GPU waits come from timing-event pairs: the ms the tier stream sat at a cudaStreamWaitEvent before the copies it
/// waited for were home (prefetch: ev_pf; demand: the s_dn waves and tail).  Counts and timing only - no work changes.
struct Ds41DmaTrace {
    int64_t calls = 0;               ///< tier calls (one per routed layer per pass)
    int64_t hits = 0;                ///< VRAM hits, prefetch-served ones included
    int64_t pcie = 0;                ///< arena misses DMA'd (PCIE class)
    int64_t file = 0;                ///< file-tier misses read and DMA'd (FILEG)
    int64_t cpu = 0;                 ///< misses the CPU pool computed
    int64_t pf_issued = 0;           ///< prefetch DMAs started (prefetch_multi + prefetch_next)
    int64_t pf_ahead = 0;            ///< ... of them prefetch_next's (STRATA_PF_AHEAD, STRATA_D3_PF_EARLY)
    int64_t pf_used = 0;             ///< ... whose expert the call then routed (served from the prefetch slot)
    double demand_bytes = 0;         ///< H2D bytes of the demand copies (PCIE + FILEG; LRU straight-to-slot included)
    double pf_bytes = 0;             ///< H2D bytes of the prefetch copies
    double wait_pf_ms = 0;           ///< GPU: tier stream stalled on the prefetch DMA
    double wait_dn_ms = 0;           ///< GPU: tier stream stalled on the demand DMAs
    double issue_ms = 0;             ///< host: call entry -> the demand copies flushed to the card
    double call_ms = 0;              ///< host: wall of the tier calls
    int64_t waits = 0;               ///< event pairs measured
    int64_t waits_lost = 0;          ///< ... dropped (the pair pool was full)
    int64_t early = 0;               ///< calls that took STRATA_D3_DMA_EARLY's planned path
    double router_gap_ms = 0;        ///< GPU clock: the router's graph done (dma_trace_router_event, recorded by the
                                     ///< caller on the dense stream) -> the tier call's first submission (x / meta H2D):
                                     ///< the readback + host wake + rank / classify / plan round trip
    int64_t router_gaps = 0;         ///< ... pairs measured
};
/// STRATA_DMA_TRACE=1 (read once).
bool ds41_dma_trace_on();

/// Process-wide counts of the silent fallbacks - an O_DIRECT expert read refused or short (then
/// the buffered read or the mapping), a buffered pread short (then the mapping), a staging buffer pinned mid-request
/// refused (then pageable memory).  Each keeps the bytes the same and only costs speed; a non-zero count names a sick
/// drive, a refused O_DIRECT or a full pinned budget.
struct Ds41ReadFallbacks {
    int64_t direct_to_buffered = 0;
    int64_t pread_to_mmap = 0;
    int64_t pinned_to_pageable = 0;
    int64_t total() const { return direct_to_buffered + pread_to_mmap + pinned_to_pageable; }
};
Ds41ReadFallbacks ds41_read_fallbacks();

/// The tier's private state, defined in ds4_moe.cpp.  It carries the CUDA members in a CUDA build and none in a
/// CPU-only one, which is what keeps this header - and every binary linking it - free of a CUDA dependency.
struct Ds41MoeImpl;

/// The tier.  One instance serves every layer of a model (its cache is `n_layers x n_experts`), so the engine
/// holds one and calls `run` 43 times per token.
class Ds41MoeTier {
public:
    /// The most tokens one run_multi / run_multi_to_dev call takes (a depth-4 verify pass is 5-6 tokens; a lookup
    /// verify and the DSpark prompt tail are 16 - ONE call per layer at 16, so the experts the two halves share cross
    /// PCIe once instead of twice).  The pool's per-job cap (cpu::MAXT) stays 8: a CPU expert routed by more tokens
    /// is split into several jobs (kJobSplit in ds41_moe.cpp).
    static constexpr int kMaxMulti = 16;

    Ds41MoeTier();
    ~Ds41MoeTier();
    Ds41MoeTier(const Ds41MoeTier&) = delete;
    Ds41MoeTier& operator=(const Ds41MoeTier&) = delete;

    /// `gguf` convenience: builds a `Ds41GgufBlobs` over the file and takes ownership of it.
    bool init(const std::string& gguf, const Ds41MoeConfig& cfg, std::string& err);
    /// The general form.  `blobs` must outlive the tier.  In CUDA mode this allocates the device buffers and the
    /// VRAM cache; in `cpu_only` it allocates nothing but the CPU pool.  It does NOT build the host arena (52-73
    /// GiB of the real model): that is `build_arena`, which `seed_from_routes`/`seed_from_ranked` call, because
    /// the arena is ORDERED and building it twice would read the file twice.  Seed before the first `run`, or the
    /// tier runs the file tier for every expert (correct, slower).
    bool init(const Ds41MoeGeom& geom, Ds41BlobSource* blobs, const Ds41MoeConfig& cfg, std::string& err);

    /// STRATA_EXPERTS_USED_DECODE: the experts per token the NEXT calls route (the ids / weights stride every run*
    /// call reads), clamped to 1..the geometry's top_k at init (every buffer is sized for that).  ds41_generate sets
    /// it to the decode k before a decode / verify pass and back to top_k before a prompt.  Never called = top_k.
    void set_active_top_k(int64_t k);
    int64_t active_top_k() const;

    /// Builds the host arena, in `ranked` order, up to the configured budget.  Called by the seed functions with
    /// the routing profile, or with every (layer, expert) in index order by a caller that has none; public so a
    /// test can force it.  The first build wins: a second call with a ranking after a ranked build is a no-op
    /// (the same rule the cache follows, where the first seed takes the free slots), so a re-seed re-fills the
    /// cache and never re-reads the arena.
    bool build_arena(const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);
    /// The RAM arena alone, in the order seed_from_ranked gives it (that seed then only opens + fills the VRAM cache)
    bool build_arena_ranked(const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);
    /// VRAM slot budget for a cache not opened yet (deferred seed: measured after the prompt freed its buffers)
    void set_slot_gib(double gib);
    /// Turn the VRAM expert cache on/off for the NEXT seed (off: the arena + file tier serve every miss - slower
    /// decode, no VRAM).  An ALREADY OPEN cache is not dropped by this; release_cache() does that.
    void set_cache_enabled(bool on);

    /// Ranks every (layer, expert) by routing frequency over the TRAIN half of a `ds4routes.bin` file
    /// (alternating 512-token blocks - the split `tools/ds4/route_skew.py` scores with), builds the host arena
    /// from it and fills the VRAM cache with the top `slots` of it.  The format is `moe_replay.cpp`'s:
    /// [512-token ubatch][layer][token][6] u16.
    bool seed_from_routes(const std::string& routes_bin, std::string& err);
    /// The same for route files with `batch_tokens`-token ubatches (tools/mimo/route_probe writes 2048) and only the
    /// routed layers in them (`Ds41MoeGeom::n_routed()` per token).
    bool seed_from_routes(const std::string& routes_bin, int batch_tokens, std::string& err);
    /// The same fill from an already-ranked list (the arena and the gate both have one to hand).
    bool seed_from_ranked(const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

    /// Issues, asynchronously, the DMAs for up to `pf_b` of `top16`'s experts that are not resident, into this
    /// layer's staging slots.  Call it after the router prediction for `layer` and BEFORE the layer's dense GPU
    /// work; `run(layer, ...)` consumes what it staged and clears the staging.  No-op in `cpu_only` and when
    /// `pf_b <= 0`.  `n` may be smaller than the caller's list; never larger than kPredW.
    void prefetch(int64_t layer, const int32_t* top16, int n = Ds41MoeConfig::kPredW);
    /// The multi-token verify pass's prefetch (call before attn_router(layer), so the DMAs run under its attention):
    /// `ids` = ranked candidate experts (best first, may repeat), the first `max_slots` (<= kMaxPf) that are neither
    /// VRAM-resident nor outside the arena are DMA'd into the prefetch slots on the prefetch stream; run_multi_to_dev
    /// computes a routed one from its slot (a hit).  Independent of pf_b.  A hint only: results do not depend on it.
    void prefetch_multi(int64_t layer, const int32_t* ids, int n, int max_slots);
    /// STRATA_D3_PF_EARLY: the same for the NEXT layer, issued after this layer's tier call has queued its own demand
    /// copies (so it never delays them): the first `max_slots` candidates go into a second staging that becomes `layer`'s
    /// when it begins (prefetch_multi / run_multi_to_dev); prefetch_multi(layer) then appends to it.  A hint only.
    void prefetch_next(int64_t layer, const int32_t* ids, int n, int max_slots);
    /// STRATA_PF_AHEAD: `fn` (which calls prefetch_next) runs once inside the next run_multi_to_dev, after that layer's own
    /// copies and kernels are launched and before the processor's part, if `ev` (a cudaEvent_t) is done by then.  Forgotten
    /// when that call returns: the caller checks whether it ran.
    void set_ahead(void* ev, std::function<void()> fn);
    /// STRATA_PF_EARLY=1: the next layer's guess, made where it costs this layer nothing: inside the next run_multi_to_dev,
    /// only if experts are missing and while the layer still waits for them, `launch` queues the prediction (returning its
    /// cudaEvent_t, null = none) after all of that layer's own copies and kernels, and `send` (which calls prefetch_next)
    /// follows once that event is done.  The host never waits longer than the layer itself does; a prediction that is not
    /// home by then is dropped.  Forgotten when that call returns.
    bool early_on() const;               ///< the switch is on and has what it needs
    int  early_for(int64_t layer) const; ///< copies already sent ahead for this layer
    void set_early(std::function<void*()> launch, std::function<void()> send);
    /// STRATA_IDLE_PREFETCH=1 (ds41_moe.cpp struct IdlePf): chunked prefetch, issued by a feeder thread
    /// only while no demand copy is pending.  idle_pf_on: it opened (VRAM banks, feeder).  idle_pf_ahead: the
    /// look-ahead its plans target (STRATA_IDLE_PF_AHEAD, 0 when off).  idle_pass(true / false) arms it for one verify
    /// pass / drops the pass's plans (and prints the "idlepf:" line every STRATA_IDLE_PF_EVERY passes).  idle_plan:
    /// `ids` = the ranked prediction for `layer` (later layer: the D3 spec prediction; the layer itself:
    /// prefetch_multi calls it).  run_multi_to_dev serves the layer's complete prefetches as prefetch slots.  A hint.
    bool idle_pf_on() const;
    int idle_pf_ahead() const;
    void idle_pass(bool begin);
    void idle_plan(int64_t layer, const int32_t* ids, int n);
    /// STRATA_D3_L3WARM: after prefetch_multi(layer), the first `k` of `ids` that are neither VRAM-resident nor in a
    /// prefetch slot but in the RAM arena are read into the CPU's last-level cache by background threads while the
    /// layer's attention runs, so the tier's pool finds them there.  Stopped by the tier before its pool runs.  A hint.
    void warm_multi(int64_t layer, const int32_t* ids, int n, int k);
    /// Decode file-tier readahead: for the predicted experts of `layer` that are neither VRAM-resident nor in the RAM
    /// arena, ask the kernel to read their bytes into the page cache now (posix_fadvise WILLNEED), so the tier's
    /// buffered read later is a page-cache copy.  The SSD is otherwise idle in decode, so a wrong guess costs ~nothing.
    void advise_file(int64_t layer, const int32_t* ids, int n);
    /// Decode speculative reads: start O_DIRECT reads of `ids` (a later layer's predicted experts) that are neither
    /// VRAM-resident nor in the arena into a pinned stash; that layer's run takes them from there.  A hint only.
    /// keep: a blob still in the stash from an earlier pass is used again (STRATA_D3_SPEC_LEARN).  pass_start: no layer of this
    /// pass has run yet, and every layer's call is this tier's
    void spec_read(int64_t layer, const int32_t* ids, int n, bool d3 = false, bool keep = false, bool pass_start = false);

    /// out[i] = sum_k w6[k] * expert_{ids6[k]}(x)[i], with `x` on the host.  Synchronous.
    bool run(int64_t layer, const int32_t* ids6, const float* w6, const float* x, float* out);
    /// `run` with the weighted sum computed on the card and written to the device row `out_dev` (n_embd floats, e.g.
    /// the dense half's routed tensor): the same bits as `run`'s host sum, without its parts readback and upload.
    /// GPU tier only (false in cpu_only).
    /// x_dev (optional): the same activation already on the card (the dense half's output tensor) - quantized there
    /// instead of uploaded again (STRATA_X_DEV=0: the upload path).  It must stay unchanged until this call returns.
    bool run_to_dev(int64_t layer, const int32_t* ids6, const float* w6, const float* x, void* out_dev,
                    const void* x_dev = nullptr);
    /// STRATA_SUM_NOSYNC: the cudaEvent_t (as void*) that marks the last run_to_dev's sum as written, once; null if
    /// none is pending.  The caller makes the stream that reads out_dev wait on it (Ds41Dense::wait_event).
    void* take_sum_event();
    /// The same with `x` already on the device (the engine's attention output).  CUDA modes only.
    bool run_dev(int64_t layer, const int32_t* ids6, const float* w6, const void* x_dev, float* out);

    void close();

    const Ds41MoeStats& stats() const;
    /// STRATA_DMA_TRACE: the counters since the last take (then zeroed).  False when the trace is off.
    bool dma_trace_take(Ds41DmaTrace& out);
    /// STRATA_SPLIT_LIVE: one line on stderr since the last call (speeds, share per layer); nothing when it is off.
    void split_report();
    /// STRATA_DMA_TRACE: a timing cudaEvent_t (as void*) for the caller to record on the dense stream right after the
    /// layer's attention + router graph; the next gpu_run_n_ex pairs it with its first submission (router_gap_ms).
    /// Null when the trace is off or there is no GPU tier.
    void* dma_trace_router_event();
    /// STRATA_GPU_TIER_STATS=1 (measurement only - no work, order
    /// or result changes): the shadow of a device-side tier decision.  Call it for each layer at the point a device
    /// plan kernel would be queued behind the layer's router (before its attention + router graph is launched);
    /// `eligible` = the caller allows the device path for this layer (one tier call, top_k experts per row, this
    /// card).  It snapshots each expert's VRAM slot address (what the plan kernel would read); the layer's
    /// run_multi_to_dev call then counts whether the plan would have taken the whole call and whether that matches the
    /// host's own classification, slot address for slot address.  One "gputier:" line every 1280 calls.
    void gpu_tier_snap(int64_t layer, bool eligible);
    static bool gpu_tier_stats_on();
    void reset_stats();
    void add_stats(const Ds41MoeStats& s);

    const Ds41MoeGeom& geom() const;
    const cpu::NativeFmt& fmt() const;
    const Ds41MoeConfig& config() const;
    const char* mode() const;          ///< "cpu-only" | "gpu" | "uninitialised"
    int64_t resident() const;          ///< experts admitted to the VRAM cache
    int64_t arena_experts() const;     ///< blobs the host arena holds
    int64_t file_tier() const;         ///< blobs the arena could not take
    double arena_gib() const;
    int64_t blob_bytes(int64_t layer) const;   ///< one expert's gate+up+down bytes in `layer` (0 if not routed)
    /// Whether `expert` of `layer` is resident in a VRAM slot right now (false in CPU-only mode).
    bool resident(int64_t layer, int64_t expert) const;
    /// Whether `expert` of `layer` is in the host arena (false in CPU-only mode and for the file tier).
    bool in_arena(int64_t layer, int64_t expert) const;
    /// Both for a whole layer without a call per expert (the per-pass route bias): `vram[e] >= 0` is resident(layer, e),
    /// `arena[e] >= 0` is in_arena(layer, e); null = false for every expert.  Valid until the tier is next touched.
    void residency_rows(int64_t layer, const int32_t*& vram, const int32_t*& arena) const;
    /// STRATA_EXPERTS_DROP_MISS: whether the next run / run_to_dev / run_multi / run_multi_to_dev call of `layer` would
    /// serve `expert` from VRAM - its VRAM cache slot, this layer's prefetch staging (prefetch / prefetch_multi), or the
    /// early staging prefetch_next sent ahead for this layer (`multi`: run_multi / run_multi_to_dev take it over first;
    /// run / run_to_dev do not) - the same lookup the call classifies its experts with (slot_of, then pf_e).  False in
    /// CPU-only mode.
    bool vram_hit_now(int64_t layer, int64_t expert, bool multi = true) const;
    /// The expert has a place in the VRAM cache (copies guessed for this pass do not count).
    bool vram_held(int64_t layer, int64_t expert) const;
    /// prefetch_multi could copy the expert now: no place in the VRAM cache, and in RAM where the card can fetch it.
    bool can_guess(int64_t layer, int64_t expert) const;
    /// STRATA_LATE (ds41_late.hpp): experts of a layer's call that the caller left out of it, worked out one layer late.
    /// late_hold, before the layer's own call: that call may read experts from the drive, and must not take these ones' RAM.
    /// late_begin, after the layer's own call: the processor starts on them (every one in RAM) and the call returns.  late_add,
    /// after the NEXT layer's call and before the dense half's finish: waits for them and adds them to that layer's `hap` on the
    /// card (post / comb: Ds41Dense::late_state's, all written behind ready_ev); take_sum_event() then covers it.  late_drop: a
    /// pass begins or ended early, whatever is out is waited for and forgotten.  Single-card tiers only.
    struct LateEntry { int row; int32_t expert; float w; };
    void late_hold(int64_t layer, const LateEntry* it, int n);
    bool late_begin(int64_t layer, int nt, const LateEntry* it, int n, const float* x);
    bool late_pending() const;
    bool late_add(int64_t layer, int nt, void* ready_ev, const float* post, const float* comb, float* hap, int hc);
    void late_drop();
    ds41_late::Stats late_stats() const;
    /// STRATA_SCORE_ARMS: while on, no expert takes a place in the VRAM cache, nor in RAM one that --score-cases' steps read from the drive, so that settings can be compared on the same experts.
    void hold_cache(bool on);
    /// `nt` (1..4) tokens of one layer at once - draft verification: `ids`/`w` are nt*top_k (token-major), `x` and
    /// `out` nt*n_embd.  Each distinct expert is read/fetched once and applied to every token that routed to it.
    bool run_multi(int64_t layer, int nt, const int32_t* ids, const float* w, const float* x, float* out);
    /// run_multi writing the nt * n_embd sums to device memory `out_dev` instead of the host (D3: the verify pass's
    /// per-token routed rows, one call per layer).  nt*top_k token-major ids/w, x nt*n_embd.  GPU tier only.
    bool run_multi_to_dev(int64_t layer, int nt, const int32_t* ids, const float* w, const float* x, void* out_dev);
    /// STRATA_XQ_EARLY=1 (default off): called while the host still waits for `layer`'s routing: the q8_1 rows of its nt
    /// activations are made from `x_dev`, the dense half's own copy on the card, behind `ready_ev` (a cudaEvent_t recorded
    /// after the graph that writes them).  The next run_multi_to_dev of this layer and nt then neither uploads x nor
    /// quantizes it: the same bytes (its host x is the readback of x_dev).  x_dev must stay unchanged until that call.
    static bool xq_early_on();
    void xq_early(int64_t layer, int nt, const float* x_dev, void* ready_ev);
    void xq_drop();   ///< forget it: a pass that ended between xq_early and its tier call
    /// The kernel replay bench.  STRATA_TIER_RECORD=<file> [STRATA_TIER_RECORD_MAX=N calls, default 2000]
    /// makes run_multi_to_dev append each call's {layer, nt, ids, w, x, out} (out read back after the call: the
    /// recording run is slower, its text unchanged).  `tier_replay` runs such a file through this tier `reps` times:
    /// the last rep compares every output with the recorded one (bitwise and max |diff|) and reports ms per call and
    /// the tier counters.  Record with the build before a kernel change, replay with the build after it.
    bool tier_replay(const std::string& path, int reps, std::string& err);
    /// Measurement only (session 13): open a binary routing trace.  Writes a header snapshot (per (layer, expert):
    /// class, VRAM-resident, in arena), then one record per run_multi_to_dev call (the verify path): its distinct
    /// experts with the first pass row routing each and the class the call served it as.  `trace_mark` appends a
    /// caller record (the pass's acceptance).  Replayed by tools/v41/sim/route_sim.py.
    /// The offline placement simulator (tools/v41/sim/place_sim.py): `trace_snapshot` writes an 'S'
    /// record shaped like the header (the server re-seeds per request); `trace_rec` a generic {tag, n, n ints}
    /// record - 'V' per pass (the pass's timing and tier counters, ds41_generate's pass_v) and 'R' per predicted
    /// layer (the ranked prediction the prefetch / read-ahead would act on).  `tracing`: a trace is open.
    void trace_open(const std::string& path);
    void trace_snapshot();
    void trace_mark(const float* v, int n);
    void trace_rec(int32_t tag, const int32_t* v, int n);
    bool tracing() const;
    /// cudaProfilerStart / Stop (nsys --capture-range=cudaProfilerApi); a no-op without CUDA.
    static void profiler(bool on);
    /// A prompt chunk: `n` tokens (any count) of one layer, `ids`/`w` n*top_k token-major, `x`/`out` n*n_embd.  GPU
    /// tier: every expert on the card - resident from its slot, the rest streamed once per chunk (MiMo prefill;
    /// MIMO_CHUNK_STAGE_MIB sizes the two streaming halves, default 1024).  CPU tier: token by token.
    bool run_chunk(int64_t layer, int n, const int32_t* ids, const float* w, const float* x, float* out);
    /// run_chunk writing the n * n_embd sums to device memory `out_dev` (same device, e.g. the dense half's chunk
    /// tensor) instead of the host.  GPU tier only.
    bool run_chunk_dev(int64_t layer, int n, const int32_t* ids, const float* w, const float* x, void* out_dev);
    /// STRATA_WIDE_PROMPT: run_chunk_dev with the n input rows on the card too (`x_dev`, the dense half's MoE-input
    /// rows): no c_x / c_out / pinned landing pad, and the MMVQ activations + scratch only if a launch needs them.
    /// `x_host` (may be null) is read only by the STRATA_CHUNK_CPU pool; null keeps the pool out of the call.
    bool run_chunk_xdev(int64_t layer, int n, const int32_t* ids, const float* w, const float* x_host,
                        const float* x_dev, void* out_dev);
    /// Before a request: the RAM buffer the drive's experts are read into for the card exists (made here the first time), or
    /// a smaller one.  False: not even one expert fits (err: for the user).  True at once when every expert is in RAM.
    bool file_stage_ready(std::string& err);
    /// Why the last run_chunk* returned false when the card had no room for its buffers (empty = another reason).
    std::string chunk_error() const;
    /// run_chunk_xdev can run: an initialized GPU tier (not --cpu-only).
    bool chunk_xdev_ok() const;
    /// Every format class of the model runs its prompt calls on MMQ (so a wide call with no VRAM-resident expert
    /// never allocates the MMVQ scratch, ~0.16 MiB a column).
    bool chunk_all_mmq() const;
    /// The wide prompt budget (STRATA_PROMPT_SWEEP_FIT, ds41_generate.cpp), counted from the sizes gpu_run_chunk allocates
    /// (nothing is allocated; 0 without a GPU tier):
    ///   chunk_wide_bytes(n)  a wide call's per-token device buffers for n tokens (c_parts n*K rows, c_dst / c_tokv /
    ///                        c_w);
    ///   chunk_mmq_bytes(n)   the MMQ scratch a wide call of n tokens holds (m_gu / m_h / m_xg / m_xu / m_xd at
    ///                        max(16384, (n + 1) / 2) rows: 16384 is its floor, a run of more rows grows it);
    ///   chunk_stage_bytes()  the two streaming halves at their requested size (MIMO_CHUNK_STAGE_MIB, + 1 MiB each)
    ///                        and their small tables - the size a wave runs at when the VRAM is there.
    size_t chunk_wide_bytes(int n) const;
    size_t chunk_mmq_bytes(int n) const;
    size_t chunk_stage_bytes() const;
    /// STRATA_RAM_LEDGER: the tier's host memory in GiB, as text (the arena and the prompt path's buffers that exist now)
    std::string host_ram_parts() const;
    ///   chunk_keep_bytes(n)  the free VRAM a wide call of n tokens must leave for the buffers it allocates only when
    ///                        there is room (STRATA_PROMPT_SWEEP_PRESTAGE): the PTQ1_0 transcode copies (STRATA_MMQ_TC_GIB
    ///                        over a 2 GiB keep) and the layer prestage region (STRATA_PRESTAGE_GIB over
    ///                        STRATA_PRESTAGE_KEEP_GIB); 0 when neither applies.
    size_t chunk_keep_bytes(int n) const;
    ///   chunk_cpu_bytes(n)   STRATA_CHUNK_CPU's row buffers on the card at their largest in a prompt read in batches of up
    ///                        to n tokens (a call the pool takes has at most STRATA_CHUNK_CPU_MAXN); 0 with the pool off.
    size_t chunk_cpu_bytes(int n) const;
    /// Try to cudaMalloc every size in `sizes` (in order, each its own allocation) on the tier's card and free them
    /// all again: whether a batch whose buffers have these sizes would fit right now.  false names the first that
    /// did not in `err`.  No-op true without a GPU tier.
    bool vram_probe(const std::vector<size_t>& sizes, std::string& err) const;
    /// A prompt call of n tokens may send experts to the CPU pool (STRATA_CHUNK_CPU / _PAGEABLE, n <= _MAXN): it then
    /// needs the input rows on the host.
    bool chunk_cpu_wants(int n) const;
    /// STRATA_BM_PREFILL_READAHEAD=1 (default off; exact): a GUESS of `layer`'s routing for the next run_chunk of it
    /// (`ids` n * k, e.g. Ds41Dense::guess_route on the previous layer's input).  Its most-picked FILE-TIER experts start
    /// reading into a pinned slab now, so they read while the current layer computes; run_chunk(layer) then DMAs the
    /// routed ones from the slab, drops the unread guesses it does not route and reads the misses as before.  A no-op
    /// when the switch is off, below STRATA_BM_PREFILL_READAHEAD_MIN rows (STRATA_PREFILL_READAHEAD_NARROW lowers that),
    /// or in a CPU tier.
    void prefill_readahead(int64_t layer, const int32_t* ids, int n, int k);
    /// Whether prefill_readahead is switched on (STRATA_BM_PREFILL_READAHEAD) and the minimum rows it acts on.
    static bool prefill_readahead_on();
    static int prefill_readahead_min_rows();
    /// The arena alone from a routing profile (the order `seed_from_routes` would give it, incl. arena_skip_resident),
    /// WITHOUT opening the VRAM cache - so prompt chunks can run first and `release_chunk` can give their buffers back
    /// before the cache takes the VRAM.  A later `seed_from_routes` keeps this arena and only seeds the cache.
    bool build_arena_from_routes(const std::string& routes_bin, int batch_tokens, std::string& err);
    /// STRATA_PRESTAGE_NEXT: how many rows the next layer will run (-1, the default: as many as this one).  At the enc-skip
    /// cut they are fewer, or none.  Only the staged amount depends on it.  release_chunk resets it.
    void chunk_next_rows(int rows);
    /// STRATA_STAGE_AHEAD=1 (default off; exact): called when the calls of the layer before are done and `layer` will run
    /// `rows` rows after `spans` attention graphs: part of its experts starts to the card.  stage_ahead_feed, called right
    /// after each of those graphs was launched, sends the next few; stage_ahead_open = there are some left to send.
    void stage_ahead_begin(int64_t layer, int rows, int spans);
    void stage_ahead_feed();
    bool stage_ahead_open() const;
    /// The batch's layers are done: gives the extra region back (the next batch makes its own).
    void stage_ahead_end();
    /// Gives it back for a buffer that does not fit; false = there was none.  It is not made again in this prompt.
    bool stage_ahead_drop();
    /// STRATA_LAST_LAYER_SKIP: the next layer runs the experts of only `rows` rows (-1, the default: of as many as this one),
    /// so the layer prestage must not copy its whole share of the arena.  release_chunk resets it.
    void prestage_next_rows(int rows);
    /// Rows a prompt layer routed without running their experts (STRATA_LAST_LAYER_SKIP), into the use counts run_chunk
    /// keeps: the adaptive arena's and STRATA_PROMPT_SEED_VRAM's.  Before the layer's run_chunk call: rows in order.
    void count_prompt_rows(int64_t layer, int n, const int32_t* ids);
    /// Frees run_chunk's device and pinned buffers (the next run_chunk allocates them again).
    void release_chunk();
    /// The conversation-adaptive arena (on by default; STRATA_ARENA_REBAL=0 turns it off) - routed-token counts per expert, a swap
    /// plan after each prompt (frequent file-tier experts in, rarely used arena experts out), executed by a reader thread
    /// in the idle NVMe time.  begin_prompt: before a prompt (pauses the reads, takes back every retired swap the reader
    /// has not started - the victim gets its slot back - and publishes finished ones); plan: after it (plans, resumes);
    /// tick with request_end at the end of a request (a large batch, so the gap until the next request is used), and
    /// every decode pass only with STRATA_ARENA_REBAL_DECODE=1 (s6: reads during decode cost it 5-19 %).  The prompt's
    /// logits do not depend on it (routing is exact).
    void rebalance_begin_prompt();
    /// STRATA_PASS_SPLIT_FIXED=1: the caller marks its short-prompt passes (feed_steps) - those
    /// run_multi / run_multi_to_dev calls then split the experts GPU / CPU by routing only (gpu_run_n_ex).
    void set_prompt_pass(bool on);
    void rebalance_plan();
    void rebalance_tick(bool request_end = false);
    /// Gives the layer-prestage region back (VRAM for the dense half when its pass buffer would not fit); prestage
    /// stays off until release_chunk.  False when there was none.
    bool release_prestage();
    /// Closes the VRAM expert cache and gives its device memory back (--serve: a multi-token prompt needs that VRAM
    /// for its pass / chunk buffers, as the one-shot deferred seed).  Every expert is then an arena / file-tier
    /// expert until the next seed_from_ranked, which reopens the cache (sized by set_slot_gib) and refills it; the
    /// arena is kept (an LRU-demoted expert stays in the arena slot it took).  No-op without a cache.
    void release_cache();
    /// STRATA_CACHE_PARK=1 (default off): release_cache keeps the cache's VRAM with this process, still filled, and
    /// park_trim_for then gives back what the prompt needs: parked segments go until `need_bytes` are free (all of them
    /// when that is not enough).  The next seed_from_ranked maps the rest again and copies only the experts whose bytes
    /// are not there.  park_bytes: how much is parked - a free-VRAM reading does not count it.
    /// park_trim_for returns the bytes free after it that `need_bytes` still lacks beside what stays (0, or up to
    /// STRATA_CACHE_PARK_MORE_GIB): the rule that sizes the batch must count them as free, or it cuts the batch in two.
    int64_t park_bytes() const;
    double park_trim_for(double need_bytes);
    /// Gives all of it back.  False when nothing was parked.
    bool park_drop();
    /// Xolotl s6 (STRATA_SERVE_KEEP_CACHE=1; the cache opens segmented then): give back only the VRAM a small batch
    /// prompt needs instead of the whole cache.  Evicts the cache's TAIL slots (the lowest-ranked seeds) until
    /// `need_bytes` are free, remembering slot -> expert; returns the number evicted (0: it already fits), or -1 when
    /// the cache is not segmented (the caller then falls back to release_cache).
    /// `more`: again for the same batch, before regrow_cache - the slots add up, and 0 (nothing changed) instead of -1 when
    /// the whole cache would have to go.
    int64_t shrink_cache_for(int64_t need_bytes, std::string& err, bool more = false);
    /// After that prompt: map the tail back and refill exactly the evicted experts into exactly their slots (from the
    /// RAM arena, else the file).  Returns the number refilled, or -1 with `err`.
    int64_t regrow_cache(std::string& err);
    /// What the last seed_from_ranked / regrow_cache spent on the cache's VRAM (allocating it) and on the experts' copies
    /// (ms; a seed's arena build is not in it).  For the MIMO_CHUNK_PROF line between a prompt and its reply.
    void refill_ms(double& open, double& fill) const;
    static bool keep_cache_mode();
    /// REAP accumulators (Ds41MoeConfig::saliency), [layer * n_experts + expert]; empty when off.
    const std::vector<double>& saliency_sum() const;
    const std::vector<int64_t>& saliency_count() const;
    cpu::ExpertPool& pool();           ///< the CPU tier's worker pool (the gate's single-expert check uses it)
    /// The CPU pool as a shared handle: --gpus hands it to the other cards' tiers (Ds41MoeConfig::shared_pool).
    std::shared_ptr<cpu::ExpertPool> shared_pool() const;

private:
    std::unique_ptr<Ds41MoeImpl> im_;
};

/// One expert through the CPU pool, in native format: `out` (n_embd floats) from `x`, using the tier's own
/// kernels.  Exposed because the gate needs the single-expert number as well as the weighted sum, and because it
/// is the only part of the CPU path that is worth testing on its own.
///
/// The SwiGLU is clamped per `f.swiglu_limit` (see the file header).
bool ds41_moe_cpu_expert(const cpu::NativeFmt& f, int64_t n_embd, int64_t n_ff, const uint8_t* blob,
                        const float* x, float* out, cpu::ExpertPool& pool);

}  // namespace strata::v41
