// tools/v41/engine/ds41_engram.hpp - DeepSeek-V4.1 Engram: the n-gram hash (model.py / engram.py NgramHashState)
// and the row reader.  The tables are NOT copied anywhere: rows are read straight from the HF safetensors shards
// (layers.{1,14}.engram.embed.weight F8_E4M3 [rows, 256] + .scale F8_E8M0 [rows, 8]), two small preads per row,
// in parallel - or from a GGUF that carries them inline (blk.{1,14}.engram_embd.weight, I8 [264, rows]: each row the
// same 256 weight bytes then the 8 scale bytes, one pread per row; nazeshinjite's ds4 GGUF is byte-identical), or
// re-quantized to IQ4_NL (144-byte rows, dequantized at read): ISTA-DASLab's Engram GGUF (blk.{1,14}.engram_embd.weight
// IQ4_NL [256, rows]) and llama.cpp mainline's GGUFs (Unsloth's: per_layer_token_embd.weight, both tables in one
// tensor, layer after layer; IQ4_NL, MXFP8, or Q5_K in UD-IQ2_XXS / UD-Q2_K_XL - 176-byte rows, upstream PR #84; with
// STRATA_ENGRAM_Q6Q8=1 also Q6_K, 210-byte rows, and Q8_0, 272-byte rows).  The hot
// set holds FP8 rows: it is not used with the GGUF-quantized tables.  A row dequantizes to 256 floats = fp8 * 2^(e8m0 - 127) per 32 (model.py ParallelEngramEmbedding;
// exactly representable in bf16, so model.py's bf16 cast is a no-op on them).
//
// rows()/start() are the fast batch reader: hashes are deduped and sorted by row id, so per row the two preads come out
// ascending and the unique rows whose bytes share a 4 KiB page are one pread - which on the exFAT volume the tables live
// on is the difference between a random walk the driver serializes (~23K reads/s) and a sorted one it does not (~135K/s).
// rows_reference() keeps the original per-row random reader so the bench can diff the two byte for byte.
#pragma once

#include "ds41_geometry.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::v41 {

class Ds41Engram {
public:
    struct RawMap;   ///< a fragmented table file read straight from its block device (see ds41_engram.cpp)
    ~Ds41Engram();
    /// dirs: where the shards are (the index json is looked up in each, the shard files too), or a .gguf file with the
    /// tables inline (the model file itself; a split GGUF: any of its files - every shard is searched).  Loads the hot set too when one is given (set_hot_path, else
    /// STRATA_ENGRAM_HOT); a hot set that fails its checks is skipped with a warning.
    bool open(const Ds41Geometry & g, const std::vector<std::string> & dirs, int threads, std::string & err);
    /// The hash state only (no tables, no threads): enough for hash() - used by the offline hot-set tool.
    void setup_hash(const Ds41Geometry & g);
    /// Hot-set pack to load at open() (overrides STRATA_ENGRAM_HOT; "" = env / none).
    void set_hot_path(const std::string & p) { hot_path_ = p; }
    /// Raw bytes of one row (FP8: dim weight bytes then dim/32 scale bytes; IQ4_NL: its 144 bytes) from the tables:
    /// raw_row_bytes() of them.
    bool read_raw(int e, uint32_t row, uint8_t * dst) const;
    int64_t raw_row_bytes() const { return wrow_ + srow_; }
    /// The tables are DeepSeek's FP8 rows (weight bytes, then scale bytes), the only ones a hot set can hold.
    bool fp8_rows() const { return qtype_ < 0; }
    /// Fingerprint of the hash geometry (rows, primes, multipliers, token map): a hot set is only valid for the same one.
    uint64_t geometry_fingerprint() const;
    bool enabled() const { return !tables_.empty(); }
    /// STRATA_ENGRAM_EARLY=1 (read at open(); off by default).  Here: the tables of a GGUF nothing maps are read unbuffered
    /// (on NTFS more than twice the small reads a second), a blocked batch is sorted on a few threads, and rows go
    /// into the row cache a chunk at a time.  The same rows in the same slots: exact.  Ds41Dense::engram_early is the rest.
    static bool early_env();
    /// STRATA_ENGRAM_EARLY, once a prompt with no reads under way: unbuffered again if an earlier prompt's reads went buffered.
    void direct_again();
    int64_t n_cols() const { return cols_; }                    ///< hash columns per token per layer (24)
    int64_t row_dim() const { return dim_; }                    ///< 256
    /// Record token `tid` at position `pos` (history for the hashes; positions may be rewritten).
    void set_token(int64_t pos, int tid);
    /// Record position `pos` as a DEAD token (an image span): it takes no part in any n-gram and stops the look-back,
    /// so a text n-gram never spans an image (model.py NgramHashState.DEAD).
    void set_dead(int64_t pos);
    /// Hash ids of the n-grams ending at `pos` for Engram slot `e` (0 = layer 1, 1 = layer 14): out[cols].
    void hash(int64_t pos, int e, int64_t * out) const;
    /// Rows for tokens at positions pos0..pos0+n-1, every Engram slot: out[e] = n * cols * dim floats (token-major).
    bool rows(int64_t pos0, int n, std::vector<std::vector<float>> & out, std::string & err);
    /// The pre-batch reference reader: one pread pair per row, no dedup / sort / coalescing.  Kept so the byte-identity
    /// gate can diff it against the fast path over real tokens; not used by the engine.
    bool rows_reference(int64_t pos0, int n, std::vector<std::vector<float>> & out, std::string & err);
    /// Async batch.  start() hashes, sorts and kicks the reads into `out` (the caller's storage, re-sized in place so a
    /// reused buffer costs no allocation) and returns at once without waiting on disk; wait() blocks until the reads
    /// finish and reports errors.  `out` must stay alive and untouched until wait() returns - it is the destination, not
    /// a copy.  Lets a caller overlap a pass's reads with unrelated work (the dense half knows all hashes at begin()).
    struct Batch;
    /// blk > 0 (STRATA_ENGRAM_READAHEAD, Abyss 77d4541's row store): the batch is deduped / sorted / coalesced per block of
    /// `blk` tokens and per table, and the reads are queued table 0's blocks first, in token order, then table 1's - so
    /// wait_cols() can hand a layer's first columns over while the rest is still being read.  The same rows land in the same
    /// slots of `out` (exact); only the read order and the cross-block dedup differ.  blk = 0: one segment a table (as before).
    std::shared_ptr<Batch> start(int64_t pos0, int n, std::vector<std::vector<float>> & out, std::string & err, int blk = 0,
                                 const std::vector<int64_t> * at = nullptr);
    /// (start's `at`, STRATA_READ_TOGETHER: the position of each of the n tokens, instead of pos0, pos0 + 1, ...)
    bool wait(const std::shared_ptr<Batch> & b, std::string & err);
    /// Wait for table `e`'s rows of the batch only (its slot of `out` is complete on return; the other tables may still
    /// be reading).  wait() is still due before the batch is dropped.
    bool wait_table(const std::shared_ptr<Batch> & b, int e, std::string & err);
    /// Wait for table `e`'s rows of tokens [t0, t1) of the batch only (a blk > 0 batch: the blocks covering them; blk = 0:
    /// the whole table, as wait_table).  wait() is still due before the batch is dropped.
    bool wait_cols(const std::shared_ptr<Batch> & b, int e, int64_t t0, int64_t t1, std::string & err);
    /// Skip the batch's reads not yet started (a read-ahead nobody will take); wait() is still due, and `out` is then
    /// partly unwritten - for a batch that is dropped.
    static void cancel(const std::shared_ptr<Batch> & b);
    /// Drop this module's tables from the page cache (posix_fadvise DONTNEED on our own fds; not a global drop).
    void drop_cache();
    /// bytes read so far (stats)
    uint64_t bytes_read() const { return bytes_; }
    /// row reads (pread syscalls) issued by the fast path (stats)
    uint64_t row_reads() const { return reads_; }
    uint64_t cache_hits() const { return cache_hits_; }   ///< unique rows served from the row cache
    uint64_t cache_misses() const { return cache_miss_; }
    uint64_t hot_hits() const { return hot_hits_; }       ///< unique rows served from the hot set
    size_t hot_rows() const { return hot_keys_.size(); }

private:
    // Row r's weight bytes are at off_w + r * wst, its scale bytes at off_s + r * sst.  Safetensors: two arrays (wst =
    // dim, sst = dim/32).  GGUF (packed): one array of whole rows (wst = sst = dim + dim/32, off_s = off_w + dim), so a
    // read group is one pread; fd_s is a second handle on the same file.
    struct Table { int fd_w = -1, fd_s = -1; uint64_t off_w = 0, off_s = 0, wst = 0, sst = 0; int64_t rows = 0;
                   bool packed = false;   // FP8 rows with their scales inline (a GGUF); IQ4_NL tables: no scale span
                   std::shared_ptr<RawMap> rm_w, rm_s;
                   int dfd_w = -1, dfd_s = -1;      // STRATA_ENGRAM_DIRECT: unbuffered handles for the row reads
                   std::string path_w, path_s; };   // STRATA_ENGRAM_EARLY opens the buffered handles again by name
    bool open_gguf(const std::string & path, std::string & err);
    // Row format: wrow_ weight bytes + srow_ scale bytes.  qtype_ < 0: DeepSeek's FP8 - 256 + 8 (F8_E4M3 + F8_E8M0 per
    // 32).  qtype_ = 20 (IQ4_NL): 144 + 0 (8 blocks of fp16 d + 16 bytes of 4-bit indices); 43 (MXFP8): 264 + 0; 13 (Q5_K):
    // 176 + 0 (one block: fp16 d, dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes); 14 (Q6_K): 210 + 0; 8 (Q8_0):
    // 272 + 0 (8 blocks of fp16 d + 32 int8).  The row cache keeps raw rows.
    int qtype_ = -1;
    int64_t wrow_ = 0, srow_ = 0;
    void deq_row(const uint8_t * w, const uint8_t * s, float * out) const;   ///< one raw row -> dim_ floats
    struct ReadGroup;               // one coalesced pread (defined in the .cpp)
    const Ds41Geometry * g_ = nullptr;
    std::vector<Table> tables_;
    // Row cache: raw rows (dim weight bytes + dim/32 scale bytes) already read, keyed (layer slot << 32 | row).  Filled
    // by every read until `cache_cap_` rows (STRATA_ENGRAM_CACHE_ROWS, default 2M ~ 0.6 GB; 0 = off), never evicted:
    // a prompt's rows are all cached as it is read, so decode n-grams that repeat the context skip the disk (the Engram
    // table sits on exFAT here: ~13K random reads/s - a decode token's ~48 reads cost ~10 ms cold).
    std::unordered_map<uint64_t, uint32_t> cache_idx_;
    std::vector<uint8_t> cache_pool_;
    size_t cache_cap_ = 0, cache_used_ = 0;
    uint64_t cache_hits_ = 0, cache_miss_ = 0;
    std::shared_mutex cache_mu_;    // shared: lookups; unique: rows going in
    bool early_ = false;            // STRATA_ENGRAM_EARLY
    // The unbuffered reads' own check: a mapping of the file nobody knew of makes them ~10x slower than buffered ones.  1024
    // reads in a row at under 20,000 a second (kDirectSlowUs times the readers each, on average) turn them off until the next
    // prompt (direct_again).  A drive that is no faster than that reads as fast buffered (17,000 a second either way, measured).
    // The buffered handles are open only while they are in use: an idle one keeps the pages Windows cached of the file while
    // the drafter's start had it mapped, and those halve the unbuffered reads (9,000 against 17,000 a second).
    static constexpr int64_t kDirectSlowUs = 50;
    std::atomic<bool> direct_off_ { false };
    std::atomic<int64_t> direct_us_ { 0 }, direct_n_ { 0 };
    std::mutex direct_mu_;
    void direct_took(int64_t us);
    bool open_buffered();
    void close_buffered();
    // Hot set: rows that many documents use (ranked offline over a corpus by tools/v41/engine/ds41_engram_hot.cpp),
    // pinned in RAM for the process lifetime.  hot_keys_ is sorted (slot << 32 | row) and immutable after open(), so the
    // lookup is lock-free; hot_pool_ holds the raw rows in key order.  See ds41_engram.cpp (load_hot) for the file format.
    std::string hot_path_;
    std::vector<uint64_t> hot_keys_;
    std::vector<uint8_t> hot_pool_;
    std::vector<size_t> hot_begin_;   // [slot + 1]: slot e's keys are hot_keys_[hot_begin_[e] .. hot_begin_[e + 1])
    uint64_t hot_hits_ = 0;
    double wait_ms_ = 0;      // wait(): the caller's time blocked on reads (printed at exit)
    uint64_t waits_ = 0;
    bool load_hot(const std::string & path, std::string & err);
    std::vector<int64_t> hist_;      // compressed ids by position
    std::vector<int64_t> offsets_;   // [slot * cols + col] bucket range start
    int64_t cols_ = 0, dim_ = 0;
    uint64_t bytes_ = 0, reads_ = 0;

    // A fixed I/O pool with a FIFO job queue.  The row reads are latency-bound, so the pool is the disk's queue depth:
    // a batch fires one job per worker and the jobs steal chunks of the batch's read list.  Backs both rows()/start()
    // and the reference reader's fork-join `parallel`.
    struct Task {
        std::function<void(int64_t, int64_t)> fn;
        int64_t n = 0, parts = 1;                 // [0, n) split into `parts` chunks
        std::atomic<int64_t> next { 0 };
        std::atomic<int> pending { 0 };
        std::mutex mu;
        std::condition_variable cv;
        void wait() { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return pending.load() == 0; }); }
        void done() { std::lock_guard<std::mutex> lk(mu); if (--pending == 0) cv.notify_all(); }
    };
    void pump();
    void task_run(const std::shared_ptr<Task> & t);
    void fire(const std::shared_ptr<Task> & t, int64_t parts);
    void run_sync(const std::shared_ptr<Task> & t, int64_t parts);
    void parallel(int64_t n, const std::function<void(int64_t, int64_t)> & fn);
    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> queue_;
    std::mutex mu_;
    std::condition_variable cv_;
    int64_t nthreads_ = 1;
    bool stop_ = false;
};

}  // namespace strata::v41
