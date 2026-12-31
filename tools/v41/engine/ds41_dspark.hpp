// tools/v41/engine/ds41_dspark.hpp - DeepSeek-V4.1's DSpark draft stack (the checkpoint's mtp.0-2) on ggml.
//
// Convention (docs/ds4/V41_DSPARK_AUDIT.md, verified against SGLang / vLLM / DeepSeek's model.py):
//   main_hidden(p) = the HC-mean (mean over the hc streams) of the trunk residual ENTERING layers 37 / 38 / 39 at
//                    position p, concatenated 37|38|39 -> [3 * n_embd]
//   main_x         = main_norm(main_proj(main_hidden))                          (block 0's weights, shared by all)
//   window         = each block's OWN kv_norm(wkv(main_x)), RoPE'd at its position, FP8-rounded, for the last 128
//                    ACCEPTED positions (a ring per block)
//   draft at p     = block [bonus token (the trunk's token for p+1), 4 x noise id] at positions p+1..p+5; three
//                    Blocks (hc mixing, window attention over the ring + all 5 slots - non-causal, sinks -, a
//                    128-expert top-3 MoE + shared expert); head = trunk output.weight on hc_pre -> norm; then the
//                    Markov head adds, left to right, a logit bias from the token picked at the previous slot (slot 0:
//                    the bonus); confidence = proj(cat(pre-norm hidden, markov embed)) (a logit, not a probability)
// Output: 5 draft ids for positions p+2..p+6 and their 5 confidences.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ds41_penalty { struct DraftPlan; }   // ds41_penalty.hpp

/// STRATA_DSPARK_RING: a small ring of PINNED host chunks for the weights' upload (ds41_upload_ring.hpp).  It is made once at
/// server start - the pinned budget is often used up later - and outlives the stack, which is freed and loaded again around
/// long prompts.
class Ds41UploadRing {
public:
    /// nullptr (`why` says what failed) when the backend has no host buffer type or the memory did not come back pinned:
    /// ggml-cuda's host type answers a refused cudaMallocHost with an ordinary pageable buffer and no error, so the
    /// buffer's own type is checked.
    static std::shared_ptr<Ds41UploadRing> create(ggml_backend_t be, int workers, std::string & why);
    ~Ds41UploadRing();
    size_t bytes() const;
    struct Impl;
    std::unique_ptr<Impl> p_;
private:
    Ds41UploadRing();
};

struct Ds41DSparkConfig {
    ggml_backend_t backend = nullptr;   ///< the backend to run on (the engine's); required
    std::string sidecar;                ///< V41-MTP-Vision.gguf (mtp.0-2.*)
    std::string main_gguf;              ///< the trunk GGUF (geometry, output.weight, token_embd)
    int n_used = 3;                     ///< DSpark experts per token (config dspark_n_activated_experts)
    int noise_id = 128799;              ///< config dspark_noise_token_id
    int block = 5;                      ///< config dspark_block_size
    int max_append = 8;                 ///< main_hidden rows one draft call may append to the window (k <= this)
    /// The trunk's output.weight already on `backend` (Ds41Dense::weight): shared instead of a second copy (-0.7 GB).
    /// Any type (a requantized dense head only moves acceptance - drafts are verified).  nullptr = load from main_gguf.
    ggml_tensor * shared_head = nullptr;
    /// STRATA_DSPARK_HEAD_ROWS (after Basalt d83cb5de9): the draft slots the head's Markov chain runs over -
    /// the first head_rows of the block (the caller's depth: the rows a verify window can take); 0 = all `block`.
    /// The block's body and the trunk-head product still run over every row (the attention is non-causal, and the
    /// product's kernel stays the one it was), so each computed slot gets the same bytes as before.  A slot past
    /// head_rows comes back as id -1, confidence -inf ("no draft", as the bounds guard marks one) and no cdf row.
    int head_rows = 0;
    /// The pinned ring the weights are uploaded through; nullptr = straight from the mapped file.  Same bytes either way.
    std::shared_ptr<Ds41UploadRing> ring;
};

class Ds41DSpark {
public:
    struct Impl;
    Ds41DSpark();
    ~Ds41DSpark();
    bool init(const Ds41DSparkConfig & cfg, std::string & err);
    /// STRATA_DSPARK_BG: the host-only head of init(), safe on a thread while the engine runs a prompt batch - open (map)
    /// the SIDECAR (never the trunk: a mapped trunk shard slows the file tier's unbuffered reads, ds41_unmap.hpp) and page
    /// the bytes init() will read into RAM (STRATA_DSPARK_KEEP's experts only), `chunk` bytes at a time, each chunk only after may_read() returns true (it
    /// may block; false = stop, err "cancelled").  A later init() with the same sidecar path reuses this mapping instead
    /// of opening the file again: the same bytes reach the same buffers in the same order at the same point, so the
    /// stack and the free VRAM after it are exactly a fresh init()'s.  `paged` / `io_ms` (optional): bytes paged in and
    /// the time spent paging (not waiting on may_read).  Call it on a new object only, before init().
    bool preload(const std::string & sidecar, const std::function<bool()> & may_read, size_t chunk, size_t * paged,
                 double * io_ms, std::string & err);
    /// The last init()'s wall split: "open x s, weights y s, state z s" (weights = allocation + upload of the stack)
    const std::string & init_profile() const;
    int64_t main_dim() const;           ///< 3 * n_embd
    /// Append k main_hidden rows (k * main_dim floats, positions pos[0..k)) to every block's window, then - when
    /// `bonus` >= 0 - draft the block after the LAST appended position: ids[0..block) = tokens for pos+2.., conf
    /// likewise.  `bonus` < 0: append only (seeding the window from a prompt).  Positions must be increasing and each
    /// appended position is "accepted" (it stays in the window until 128 later positions push it out).
    /// `pen` (STRATA_DSPARK_PEN, can_penalize(); null = none): the request's penalties go onto every drafted row first.
    bool step(const float * main_hidden, const int * pos, int k, int bonus, int * ids, float * conf,
              const ds41_penalty::DraftPlan * pen = nullptr);
    /// STRATA_DSPARK_PEN=1 at init: step() and step_sampled() take a `pen`
    bool can_penalize() const;
    /// As step(), but each draft is SAMPLED from softmax(logits * inv_temp) (the Markov head's logits, the slot's own
    /// distribution given the drafts before it) instead of taken by argmax: u[0..block) are uniforms in [0, 1), the
    /// draft at slot i is the first token whose cumulative probability exceeds u[i] (inverse CDF on the device), and
    /// cdf[i * vocab() ..] receives that slot's cumulative distribution - the proposal q the verifier needs for an
    /// exact speculative-sampling accept (q(x) = cdf[x] - cdf[x - 1]).  Needs bonus >= 0.
    /// With `pen` the cdf rows are the penalised ones: the q the drafts were drawn from.
    bool step_sampled(const float * main_hidden, const int * pos, int k, int bonus, int * ids, float * conf,
                      const float * u, float inv_temp, float * cdf, const ds41_penalty::DraftPlan * pen = nullptr);
    int64_t vocab() const;              ///< the head's vocabulary (the cdf row length)
    /// STRATA_PINNED_STAGE (default on): the last sampled step's cdf rows in the pinned step staging (block x vocab()
    /// floats), valid until the next sampled step; nullptr = not staged (pass step_sampled a cdf buffer).  When it is
    /// non-null, step_sampled accepts cdf = nullptr and leaves the rows there (no 2.6 MB copy).
    const float * staged_cdf() const;
    /// Forget the window (a new conversation / a rewind past it).
    void reset();
    /// The window as it stands (its rows and which position each slot holds), to host memory and back: a paused answer's
    /// drafts go on as they were (serve, hold=<id>).  False: parked / not loaded, or a window of another size.
    struct Window { std::vector<float> rows; std::vector<int> filled; };
    bool get_window(Window & w) const;
    bool set_window(const Window & w);
    /// STRATA_DSPARK_PARK (A7): free every device buffer the stack holds (weights, state, graph buffer - what the
    /// destructor frees on the card) but keep the weight bytes in host RAM (`pinned`: the backend's pinned host buffer
    /// type, else pageable), so unpark() restores the stack with one H2D copy instead of a GGUF re-parse + upload.  The
    /// first park copies the weights to the host (one D2H) and keeps that copy for the object's lifetime (the weights
    /// never change), so later parks only free (`pinned` matters only then).  That first park is refused (false, err
    /// says why, nothing freed) when the OS reports less than weight_bytes() + min_free_bytes of available RAM, the
    /// allocation fails, or `pinned` and the backend has no host buffer type.
    bool park(bool pinned, size_t min_free_bytes, std::string & err);
    /// Re-create the device buffers in init()'s order, upload the kept bytes and re-zero the state exactly as init()
    /// leaves it (window empty).  False: the object is unusable (err) - destroy it and init() a new one.
    bool unpark(std::string & err);
    bool parked() const;
    size_t host_bytes() const;          ///< host bytes of the parked copy (0 before the first park)
    bool host_pinned() const;           ///< the copy is pinned (false: ggml fell back to pageable RAM - slower upload)
    /// STRATA_SERVE_DSPARK_KEEP: the stack stays on the card for a prompt batch, but its graph buffer goes back (the next step
    /// makes a new one) and the window is empty - what a freed and reloaded stack holds, so the expert cache that is sized
    /// afterwards sees the same free VRAM.
    void release_graph();
    size_t device_bytes() const;        ///< VRAM the stack holds: weights + state + graph buffer
    double last_ms() const;             ///< wall time of the last step's graph
    size_t weight_bytes() const;        ///< device bytes of the stack's weights
    const std::string & last_error() const;
private:
    std::unique_ptr<Impl> p_;
};
