// tools/v41/engine/ds41_dense.hpp - DeepSeek-V4.1-Flash (`deepseek41`): the dense (non-routed-expert) half.
//
// Math = DeepSeek's inference/model.py (tools/v41/engine/ds41_golden.py runs it on the GGUF's own weights; that is
// this file's gate).  The structure follows tools/ds4/ds4_dense (ggml graphs, CPU or CUDA backend, per-layer graphs
// built once and reused), but V4.1 differs enough that it is its own class:
//
//   - one PASS = n consecutive tokens at positions pos0..pos0+n-1 (n = 1: decode; n = a prompt chunk: prefill);
//     every graph is the same code for both (state rings are read as [ring | the pass's rows] and written back)
//   - hyper-connections single pass: a sublayer's hc_mixes give the NEXT sublayer's pre-mix (pre_state carries the
//     attention pre-mix from layer l's FFN to layer l+1)
//   - no per-head q norm; window K/V ring of 128; compressed KV (ratio 2 / 1) only on kv source layers, read by the
//     later layers of the same ratio; indexers on index source layers, their top-k reused by the layers after them;
//     layer `cand_layer` (20) picks 2048 candidate blocks of 8 that the later indexers rank inside
//   - attention = each query's own key set (its window + its top-k compressed rows) gathered and attended in one
//     flash-attn with the query as the batch axis (sinks added)
//   - Engram at layers 1 / 14: n-gram hash ids (host, from the token history) -> rows read from the HF shards
//     (Ds41Engram) -> wkv -> per-hc gated add, before the block
//
// Per layer per pass:  attn_router(l) -> [routed experts on fn] -> finish(l).  Then logits(...).
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include "ds41_geometry.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ds41pd { struct RowView; struct Row; }   // ds41_prompt_disk.hpp

struct Ds41DenseConfig {
    ggml_backend_t backend = nullptr;   ///< NULL = create and own a CPU backend
    int     n_threads = 8;
    int64_t ctx_max = 65536;            ///< positions the caches hold (compressed rows = ctx_max / ratio)
    int     max_pass = 1;               ///< tokens a pass may carry (>= 1; prefill chunk size = the sub-batch size S)
    /// Layer-major prompt batch (0 = off): the state tensors hold this many token columns and a prompt of up to
    /// `prompt_batch` tokens is walked layer by layer, one dense sub-batch of `max_pass` tokens at a time, with the
    /// experts run ONCE per layer over the whole batch (begin_batch / attn_router_span / finish_span).
    int     prompt_batch = 0;
    bool    skip_routed_experts = true; ///< do not load the routed experts (the tier owns them)
    /// Directories holding the HF shards with the Engram tables (model.safetensors.index.json in the first).
    /// Empty = no Engram (its add is skipped: a debugging mode, the model is then not the model).
    std::vector<std::string> engram_dirs;
    std::string engram_hot;             ///< hot-set pack (ds41_engram_hot pack); "" = STRATA_ENGRAM_HOT / none
    int     engram_threads = 32;        ///< parallel row reads (the disk's queue depth; cold peaks at 32-64)
    /// KV caches (window ring, compressed rows, indexer keys) element type: GGML_TYPE_F32 / BF16, or -1 = auto: BF16
    /// with act_quant (every cached value is then an FP8/FP4 grid point times a power-of-two / E4M3 scale: <= 7
    /// significant bits, exact in BF16 - half the VRAM of F32 at 512K), F32 without.
    int     kv_type = -1;
    /// model.py's activation rounding (ds41_ops.hpp): window K FP8, compressed KV FP4/E4M3, indexer q/k FP4.
    bool    act_quant = true;
    /// --kv-fp4 (needs act_quant, CUDA): the compressed KV as NVFP4 and the indexer keys as MXFP4 - their fake-quant
    /// grids exactly (e2m1 x E4M3 per 16 / x 2^k per 32), packed bit for bit by the vendored ggml-cuda's set_rows
    /// (cpy-utils.cuh *_ds41_block): 4.5 / 4.25 bits a value instead of BF16's 16 - ~3.5x less KV VRAM at long ctx.
    bool    kv_fp4 = false;
    /// --serve: start with max_pass (S) state columns and let set_columns() grow them for a layer-major batch and give
    /// them back after it (the prompt_batch columns are ~2.6 GiB at 8192 - expert slots while decoding).
    bool    elastic_cols = false;
    bool    win_floor = false;         ///< STRATA_ENC_BOUND: allocate the second window mask (set_window_floor)
    bool    vision = false;            ///< opt-in image embeddings, VL routing and Engram masking
    /// STRATA_SNAP_TAIL (serve; 0 = off): window rows kept per snapshot past the ring's spare 16, so a request that
    /// shares a prefix ending up to this far before a snapshot resumes there (snap_tail_resume) instead of re-reading.
    int     snap_tail = 0;
    /// STRATA_KV_START (ds41_kvgrow.hpp): > 0 = the compressed KV and the indexer keys are backed for this many positions at
    /// first; kv_grow backs more.  0 = all of ctx_max from the start.
    int64_t kv_start = 0;
    /// STRATA_FOCUS (ds41_focus.hpp): per layer the vector added to its attention output; empty (the default) = nothing is
    /// allocated and every graph is built as without it.  Starts at strength 0: set_focus().
    std::vector<std::vector<float>> focus;
    /// STRATA_FOCUS2: the vector subtracted there (its own strength); empty (the default) = none.
    std::vector<std::vector<float>> focus2;
    std::vector<float> projection;
    float projection_scale = 0.0f;
    /// --focus-capture (ds41_focus_capture.hpp): the layers whose attention output a batch hands to set_capture's function;
    /// empty (the default) = nothing is allocated and every graph is built as without it.
    std::vector<int> capture;
    /// STRATA_LAYER_SCAN (ds41_layerscan.hpp; the scorer only): each layer's attention output and routed-expert sum get a factor,
    /// set_layer_gate.  False (the default) = nothing is allocated and every graph is built as without it.
    bool    layer_gate = false;
};

class Ds41Dense {
public:
    struct Impl;
    Ds41Dense();
    ~Ds41Dense();
    Ds41Dense(const Ds41Dense &) = delete;
    Ds41Dense & operator=(const Ds41Dense &) = delete;

    bool init(const std::string & gguf, const Ds41DenseConfig & cfg, std::string & err);
    const strata::v41::Ds41Geometry & geom() const;
    /// The window ring's spare slots (RAW - SWA = 16): a live rewind to rs is exact only if rs >= (highest position
    /// written into the live rings) - ring_spare() (D11 ring fix B, AUDITS_AND_PORTS.md "Audit ring-tags").
    int64_t ring_spare() const;
    /// Rows of the ratio-2 compressor's state ring (ds41_state_ring.hpp): 2, or 32 with STRATA_STATE_RING=1 - a verify
    /// pass after rejected drafts then never needs the last accepted token run again.
    int64_t state_rows() const;
    /// Vision was enabled at init and the model carries the per-layer VL routing biases.
    bool vision() const;
    /// This request's image span rows: `rows` is n_rows * n_embd floats, `pos` the n_rows absolute prompt positions
    /// (ascending) they overwrite.  They replace the token embeddings there, select the VL routing bias and mark the
    /// positions DEAD for Engram.  Call before the pass(es) / batch that feed those positions; clear with
    /// clear_vision() (a decode step after an image prompt carries no positions and needs no clearing, but a request
    /// with a different image does).  rows/pos must stay alive until those positions have been fed.
    void set_vision(const float * rows, const int64_t * pos, int n_rows);
    void clear_vision();
    /// Blocks present in the file (all 40 for the real model; a prefix for a partial test file).
    int64_t n_layer() const;
    ggml_backend_t backend() const;

    /// Start a pass: tokens tids[0..n) at positions pos0.., n <= max_pass.  Embeddings + Engram rows (the hash
    /// needs the 3 tokens before pos0: the history is kept by position, so a re-decoded position overwrites it).
    bool begin(const int * tids, int n, int pos0);
    /// Layer-major prompt batch (cfg.prompt_batch > 0): the whole batch's inputs are prepared once - embeddings,
    /// positions, window / compressed / indexer index maps, Engram rows and the initial x/pre state - into the state
    /// tensors' columns 0..B-1; then attn_router_span / finish_span walk layer il's sub-batches in order.  B <=
    /// cfg.prompt_batch (the state columns) and B <= ctx_max - pos0.  Every cross-layer dependency of the sequential
    /// chunk path (the per-layer KV ring / compressed rows / indexer state advances in sub-batch order; layer l's
    /// residual and pre-mix are the columns the sub-batch used) is preserved, so the outputs match --prefill-chunk.
    bool begin_batch(const int * tids, int B, int pos0);
    /// Dense half of layer il for the batch's sub-batch starting at column col0 (n tokens, col0 % max_pass == 0):
    /// attention, hc, router, shared expert + the Engram add.  ids / wts / fn land in the batch buffers (batch_ids /
    /// batch_wts / batch_fn) at column col0.  Uses (and advances) layer il's own KV state in sub-batch order.
    bool attn_router_span(int il, int col0, int n);
    /// Encoder-only skip (enc-skip): build and run ONLY the persistent-KV half of layer il for the batch's sub-batch
    /// at column col0 - hc_pre / attn_norm, the raw window K/V ring write and, on a kv source layer, the compressed-KV
    /// row + indexer-key row + ratio-2 compressor state (all the state a LATER query can read across positions).  No
    /// attention output, no router, no shared expert, no hc_post / finish, no indexer selection / candidates: nothing
    /// that only ever flows into this layer's own output columns.  For prompt tokens whose layers past the replay
    /// window are never read (the model's cross-position reach is the 128-token window per layer, so the last
    /// `enc_replay` tokens are all that matters).  Writes no host ids/wts/fn, so batch_ids()/batch_wts()/batch_fn()
    /// are left untouched at these columns.
    bool attn_router_span_kv(int il, int col0, int n);
    /// STRATA_ENC_BOUND: rows at or past position `floor` read nothing before it in the layers past the last kv source
    /// (-1 = no limit; rows before the floor keep the plain window).  Kept for later passes and saved with the state:
    /// snapshot() / park() / save_conv() record it, restore() / unpark() / load_conv() bring it back.  n > 0 also
    /// rewrites the current batch's n columns, which start at position pos0.
    void set_window_floor(int64_t floor, int n = 0, int pos0 = 0);
    /// The batch's host buffers filled by attn_router_span: ids / wts are n_used * B (token-major), fn is n_embd * B.
    const int32_t * batch_ids() const;
    const float * batch_wts() const;
    const float * batch_fn() const;
    /// The MoE-input rows on the card (o_fn, [n_embd, columns]; null on the CPU backend) - a wide prompt batch's tier
    /// call reads them there (Ds41MoeTier::run_chunk_xdev, STRATA_WIDE_PROMPT).
    const float * batch_fn_dev() const;
    /// Whether attn_router_span copies fn to the host (batch_fn); default on.  Off: batch_fn() keeps stale rows.
    void set_batch_fn_host(bool on);
    int batch_size() const;
    /// finish for the batch's sub-batch at column col0: x_state[.., col0+n) = hc_post(shexp + routed, hap, post_f,
    /// comb_f).  `routed_host` is n_embd * B (token-major); call once per layer, before the sub-batches' finishes.
    bool upload_routed(const float * routed_host, int B);
    /// The routed-sum input tensor's device memory (columns of n_embd floats; null on the CPU backend): the tier can
    /// write a layer-major batch's routed sums straight into it (run_chunk_dev) instead of upload_routed's host trip.
    float * routed_dev();
    /// STRATA_BM_PREFILL_READAHEAD (the tier's prompt read-ahead; a GUESS, the routing is never taken from it): layer
    /// next_il's router applied to layer il's routed-expert input (the batch's o_fn columns [col0, col0 + n), written by
    /// attn_router_span(il)), rescaled from il's ffn_norm to next_il's; ids gets each column's top k experts by the
    /// selection score (n * k, token-major).  Call after layer il's spans, before its tier.  False = no guess.
    bool guess_route(int il, int next_il, int col0, int n, int k, int32_t * ids);
    /// The dense stream waits (on the card, no host sync) for a CUDA event recorded elsewhere (cudaEvent_t as void*).
    bool wait_event(void * cuda_event);
    /// Records a CUDA event (cudaEvent_t as void*) on the dense stream - measurement only (STRATA_DMA_TRACE).
    bool record_event(void * cuda_event);
    bool finish_span(int il, int col0, int n);
    /// STRATA_DENSE_PROF=1: print + reset the batch dense split (build / alloc / compute / Engram / readback) - diagnostic
    void prof_report(const char * tag);
    /// Give the prompt passes' compute buffer back to the device (rebuilt by the next multi-token pass): the deferred
    /// VRAM expert cache opens into it after the prompt.
    void release_pass();
    /// Called when a graph's buffer cannot be allocated; return true if it freed device memory (the allocation is
    /// then retried once).  E.g. the expert tier's prestage region.
    void set_oom_hook(std::function<bool()> hook);
    /// Called right after each graph is launched, before the host waits for it (STRATA_STAGE_AHEAD); empty = off.
    void set_launch_hook(std::function<void()> hook);
    /// The pass-graph buffer (bytes) the widest span graph of a layer-major batch needs when its sub-batch of n columns
    /// ends at position pos_end: every layer kind's attention graph planned by a throwaway allocator (nothing is
    /// allocated), memoized on the visible compressed rows.  It grows with the context (the indexer's rows x queries).
    size_t span_graph_bytes(int pos_end, int n);
    /// The positions the KV is backed for (ctx_max unless Ds41DenseConfig::kv_start).
    int64_t kv_positions() const;
    /// Card bytes that kv_grow(positions) takes; 0: they fit already.
    size_t kv_missing(int64_t positions) const;
    /// Backs the KV for at least `positions`.  Between passes; what it holds stays, nothing moves.  False (last_error): the
    /// card has no room, and everything is as it was.
    bool kv_grow(int64_t positions);
    /// Forget a narrowed span width: after a sub-batch's graph did not fit, attn_router_span keeps running narrower
    /// spans for the rest of the prompt; release_pass() or this resets it (the serve loop calls it per prompt).
    void reset_span_width();
    /// STRATA_ATTN_HEADS (ds41_attn_heads.hpp): the prompt whose batches follow ends before position `pos`; its last tokens keep the
    /// 8-head attention kernel.  Never told (-1): every span keeps it.
    void set_prompt_end(int64_t pos);
    /// Selection-only routing bias for layer il (n_expert floats): added to the top-k score, not to the mixing weights.
    /// Soft pruning (-penalty on cold experts) / cache-aware routing (+bonus on VRAM-resident ones).  Default 0.
    /// first (STRATA_SINK_GUARD_PROMPT; null = none): the bias of the row at position 0, in a pass that has one.
    void set_route_bias(int il, const float * bias, const float * first = nullptr);
    /// STRATA_ROUTE_BIAS_ROWS: the NEXT begin() of n (<= 16) rows gives the experts on the card (those set_route_bias gave more
    /// than 0) b[row] instead of that; the penalties stay.  Any other pass, one with a picture position and one at position 0
    /// route with set_route_bias' vector, through graphs that do not read these.  False: not used.
    bool set_route_rows(const float * b, int n);
    /// STRATA_LATE: whether small passes keep what late_state gives.  late_state, after a layer's routing was collected and before
    /// its finish: the state the tier adds the layer before's late experts to (hap [rows][HC][n_embd], on the card) and the two
    /// mixes that carry them there; returns the event (a cudaEvent_t) behind which all three are written, null = last_error().
    bool late_on() const;
    void * late_state(const float *& post, const float *& comb, float *& hap);
    int route_rows() const;   ///< rows of the current pass that route with their own bias (0: none)
    /// STRATA_ROUTE_TRACE_W=2: the small pass's router scores + the model's own bias, [n][n_expert], after a layer's routing was
    /// collected and before the next layer's is launched.  False: not recorded.
    bool route_scores(std::vector<float> & v);
    const float * route_model_bias(int il, std::vector<float> & v) const;
    /// STRATA_JOIN_COPIES=1: the set_route_bias calls between these two reach the card as one copy, at the end.  No graph may be
    /// launched between them.  Without the switch both do nothing.
    void route_bias_begin();
    void route_bias_end();
    /// STRATA_FOCUS (added), STRATA_FOCUS2 (subtracted): the strengths of the loaded vectors from the next pass on (0 = none; without vectors: nothing happens).
    /// The rows already in the state keep the strength they were computed with: the caller keeps such states apart.
    void set_abl1214(bool on);
    void set_focus(float strength, float strength2 = 0.0f);
    /// Ds41DenseConfig::layer_gate: from the next pass on layer il counts with its attention / its routed experts, or without
    /// (all start with).  Its keys and values are written, and its shared expert added, either way.  False: not built in.
    bool set_layer_gate(int il, bool attention, bool experts);
    /// --focus-capture: called per span of a layer-major batch, for the layers of Ds41DenseConfig::capture, with the rows'
    /// attention output (before a steering vector): layer, position of the first row, rows, [rows][n_embd] (valid in the call).
    void set_capture(std::function<void(int, int64_t, int, const float *)> fn);
    /// Smart router ranks (built when STRATA_RB_SMART=1 or STRATA_RB_PROTECT / STRATA_RB_POOL is set): the exact
    /// top-`protect` experts are always kept, and the bias only moves selections inside the exact top-`pool` (colibri's
    /// CACHE_ROUTE window).  0 = off; both 0 = the flat bias.  False when this engine has no smart router.
    bool set_route_select(int protect, int pool);
    /// Route meter (smart router only): since the last reset, the routed slots, how many of them differ from exact
    /// routing, and the share of the exact top-k's router weight the chosen experts kept (mean over tokens).
    struct RouteMeter { long long slots = 0, swaps = 0; double weight_kept = 1.0; bool on = false; };
    RouteMeter route_meter(bool reset);
    /// Layer il of the current pass: Engram (layers 1/14), attention, hc, ffn_norm, router, shared expert.
    /// ids / wts: n * n_used (token-major); *fn_host: n * n_embd floats (the routed experts' input, valid until the
    /// next call).  `fn_dev` (optional): the same activations on the backend.
    bool attn_router(int il, int * ids, float * wts, const float ** fn_host, ggml_tensor ** fn_dev = nullptr,
                     bool defer_shexp = false);
    /// STRATA_SHEXP_SPLIT=1: launch this layer's shared expert (its own graph, from o_fn) - call after attn_router, before
    /// the routed tier; a no-op without the switch or for n > 1 (the attention graph then computes it itself).
    bool shexp_launch(int il);
    /// STRATA_ENGRAM_AHEAD: the next prompt chunk (tokens tids[0..n) at pos0), given right after this chunk's begin_batch(): its Engram
    /// reads start once this chunk's rows are on the card and become that chunk's batch if it is exactly (pos0, n), else they are drained.
    void engram_next(const int * tids, int n, int pos0);
    /// STRATA_ENGRAM_EARLY=1: the first batch's reads start here, before the caller makes room on the card for it.  tids[0, n) from
    /// pos0 are the prompt's next tokens, at least as many as that batch takes; it uses the rows if it starts with them, else
    /// they are dropped.  History below pos0 must be set.  Nothing without the switch, or for a request with pictures.
    void engram_early(const int * tids, int n, int pos0);
    /// Prefetch hint for layer il of a one-token pass (call before attn_router(il)): the layer's router applied to
    /// rms_norm(hc_pre(state, pre)) * ffn_norm.weight, + the selection bias, ranked; top_ids gets n_top (<= 16).
    /// A hint only: the result does not depend on it.
    bool predict(int il, int * top_ids, int n_top);
    /// predict() for EVERY column of the current pass (call before attn_router(il)): top_ids[t * 16 + i] = token t's
    /// i-th predicted expert of layer il (16 per token).  For the multi-token verify pass's expert prefetch; a hint only.
    bool predict_multi(int il, int * top_ids);
    /// predict_multi for layers il AND il + 1 from the same state, in ONE graph and one sync (STRATA_D3_PF_EARLY: the
    /// next layer's prefetch starts a layer early).  next_ids: 16 per pass column, like top_ids.
    bool predict_multi2(int il, int * top_ids, int * next_ids);
    /// routed_sum: n * n_embd floats, the routed experts' weighted sum (host).
    bool finish(int il, const float * routed_sum);
    /// Decode (n == 1) fusion: finish(il) and predict(next_il) in ONE cached graph - the router prediction for the next
    /// layer reads the state finish just wrote, so the result is identical to finish() then predict(), with one graph
    /// launch / sync / readback less per layer.  top_ids gets the next layer's top n_top (<= 16) predicted experts.
    bool finish_predict(int il, const float * routed_sum, int next_il, int * top_ids, int n_top);
    /// STRATA_PF_OVERLAP: finish_predict split in two - launch (the graph, the prediction's readback into pinned memory
    /// behind an event; no host wait) and predict_wait.  attn_router split the same way: launch (the cached graph) and
    /// collect (the three readbacks and the sync).  The same graphs and results as finish_predict / attn_router; only the
    /// host order changes, so the next layer's attention is already running while the host waits for the prediction.
    bool finish_predict_launch(int il, const float * routed_sum, int next_il);
    bool predict_wait(int * top_ids, int n_top);
    void * predict_event();                             ///< the pending prediction's cudaEvent_t (null: none)
    bool predict_take(int * top_ids, int n_top);        ///< predict_wait without the wait (the caller polled the event)
    bool attn_router_launch(int il);   ///< n == 1, or a multi-row pass with STRATA_PASS_GRAPHS (its cached graph)
    bool attn_router_collect(int il, int * ids, float * wts, const float ** fn_host, ggml_tensor ** fn_dev = nullptr);
    /// STRATA_D3_PF_ASYNC: predict_multi split in two - launch (the graph, its readback into pinned memory behind an
    /// event, no host wait) and wait (that event only; unpack each row's 16).  Between them the caller launches the
    /// layer's attention (attn_router_launch), so the prefetch the prediction drives overlaps it.
    bool predict_multi_launch(int il);
    bool predict_multi_wait(int * top_ids);
    /// STRATA_X3B=1 (opt-in): attn_router_collect split in two - issue (the readbacks, an event
    /// behind them, the late shared expert: the same stream order as collect) and wait (that event, NOT a stream sync,
    /// so work queued behind it does not hold the host).  Between them x3b_prelaunch(il) queues finish(il) +
    /// predict_multi_launch(il + 1) + attn_router_launch(il + 1) behind a device-side gate that x3b_release opens once
    /// the tier's routed sum for il has landed.  The same graphs in the same stream order; only the host launches move.
    bool x3b_on() const;
    bool attn_router_collect_issue(int il);
    void * routing_event() const;   ///< after attn_router_collect_issue: its event (a cudaEvent_t; behind the routing, ahead of the shared expert)
    bool attn_router_collect_wait(int il, int * ids, float * wts, const float ** fn_host, ggml_tensor ** fn_dev = nullptr);
    /// 1: gated and launched (the caller then skips finish(il) and layer il + 1's two launches, and opens the gate with
    /// x3b_release); 0: declined, nothing queued (a graph not warm yet, an Engram layer next, ...); -1: error (last_error).
    /// spec_il >= 0: layer il + 1's iteration starts with the D3 spec prediction predict_multi(spec_il) (STRATA_D3_SPEC,
    /// file tier) - it is queued too, in its place after finish(il); 2 = launched with it (the caller collects its rows
    /// with x3b_spec_wait instead of calling predict_multi(spec_il))
    int x3b_prelaunch(int il, int spec_il = -1);
    bool x3b_spec_wait(int * top_ids);   ///< the pre-launched spec prediction's rows (waits for its readback only)
    /// STRATA_PF_AHEAD: layer il's routing (16 a row) predicted while layer il - 1's experts still run, from the state that
    /// layer leaves without them.  After its attn_router_collect, before finish.  No host wait: ahead_event() is done when
    /// the ids are home, x3b_spec_wait takes them.  Not together with STRATA_X3B (the same buffer).
    bool ahead_launch(int il);
    void * ahead_event();                ///< the pending one's cudaEvent_t (null: none)
    /// open layer il's gate behind the tier's sum event (null: the tier already synced its sum on the host); false if il
    /// is not the armed layer (the invariant: one arm, one release, same layer)
    bool x3b_release(void * sum_event, int il);
    void x3b_abort();   ///< error paths: open an armed gate at once (the pass is failing anyway)
    bool x3b_check();   ///< false (last_error) if a gate timed out (watchdog / spin) or a host sync hit an armed gate
    bool x3b_armed() const;   ///< a gate is armed and not yet released (the caller's end-of-layer invariant)
    /// the decode thread's host phase while a gate is armed (strata::v41::X3B_PH_*: 2 router readback wait, 3 tier
    /// call, 4 release call, 5 past the release) - the watchdog and a timeout's description name it
    void x3b_note(int il, int phase);
    /// STRATA_X3B_STATS=1 (X3B on or off; measurement only): GPU idle gap from layer il's routed sum to the dense
    /// stream's next start, and host ms launching (pre-launched vs while the card waits); one "x3b:" line every
    /// STRATA_X3_STATS_EVERY passes
    bool x3b_stats_on() const;
    void x3b_mark_sum(int il, void * sum_event);   ///< the sum landed (a timing event behind it)
    void x3b_mark_go(int il);                       ///< the dense stream's next start (recorded just before its next launch)
    void x3b_stats_pass(int rows, int layers_pre, double host_pre_ms, double host_blocked_ms);   ///< after the head
    /// finish_predict + the routing predictions of the `ahead` layers after next_il, from the same state, in the same
    /// graph: ahead_ids[a * 16 ..] = layer next_il + 1 + a's top 16 (-1 past the last layer).  For speculative
    /// file-tier reads; a hint only.
    bool finish_predict_ahead(int il, const float * routed_sum, int next_il, int * top_ids, int n_top, int ahead,
                              int * ahead_ids);
    /// Logits of rows row0..row0+nrows-1 of the pass after the last layer's finish: nrows * n_vocab floats.
    bool logits(int row0, int nrows, float * out);
    /// STRATA_PINNED_STAGE (default on): a pinned host buffer of at least n floats for logits(), owned by this object
    /// and allocated at init (16 rows); nullptr = none that size (use a pageable buffer).  One buffer: the next call's
    /// logits overwrite the last.
    float * logits_host(size_t n);
    /// Attention-sink watch (STRATA_SINK_TRACE=1 or STRATA_SINK_REJECT=<threshold> > 0; off = no extra work anywhere):
    /// every logits() call also reads back column STRATA_SINK_COL (default 2455) of the four hc residual streams of
    /// its rows (the state after the last layer's hc_post, before the head's hc_pre / output_norm - spark-ds41f's tap),
    /// up to kSinkRows rows: one 4-byte async copy per (row, stream) into pinned memory, then one stream sync.
    /// With STRATA_SINK_TRACE the same column is also read at the entry of layer STRATA_SINK_LAYER + 1 (default 20:
    /// the state after block 20) on the single-pass paths (attn_router / attn_router_launch), with no added sync.
    static constexpr int kSinkRows = 32;
    bool sink_watch() const;
    int sink_layer() const;              ///< the tap layer of the trace (STRATA_SINK_LAYER, default 20)
    int sink_rows() const;               ///< rows the last logits() call captured (0 = watch off / none)
    long sink_seq() const;               ///< logits() calls captured so far (tells a fresh capture from a stale one)
    /// max over the hc streams of |x[col]| for row r of the last logits() call; mid = at the tap layer (-1 = not
    /// captured in this pass); a NaN reads as 0 (spark-ds41f's nan_to_num)
    float sink_value(int r, bool mid) const;
    /// Conversation reuse: every cache is position-indexed except the window ring and the ratio-2 compressor state
    /// ring, so a snapshot is those rings (~11 MB) + its position; restore() rewinds to it (decoding continues at
    /// snapshot_pos()).  Positions past a rewind point are overwritten when decoded again (rows past a query's
    /// visible count are never attended).
    struct SavedConv;
    /// ring_top: the highest position written into the live window ring when that lies past pos - 1 (rejected drafts, the
    /// rows of a longer history rewound since), else -1.  Kept with the snapshot like the floor: the copy lacks the rows
    /// such writes evicted, so a resume at rs < pos from it needs rs >= snap_top() - ring_spare() (ds41_ring.hpp).
    bool snapshot(int pos, int64_t ring_top = -1);
    /// The highest position the snapshot's / the parked / a saved window ring holds (its position - 1 or more; -1 = none).
    int64_t snap_top() const;
    int64_t parked_top() const;
    int64_t saved_top(const SavedConv & s) const;
    /// VRAM held by this half, by owner (weights on the device, KV state, columns, inputs, both graph allocators):
    /// one line for STRATA_VRAM_TRACE.
    std::string vram_ledger() const;
    bool restore();
    int snapshot_pos() const;
    /// Serve: keep a conversation through an UNRELATED request.  An unrelated request writes its own positions from 0, so
    /// it overwrites the start of every position-indexed cache (compressed KV, indexer keys) and the snapshot rings.
    /// park(n) copies the snapshot rings + the first n positions' rows of those caches (and their spare rows) to host
    /// memory; unpark() writes them back and re-arms the snapshot, so restore() resumes the parked conversation.  Valid
    /// only while no request has written past position n since park (the caller checks).
    bool park(int64_t positions);
    bool unpark();
    void drop_park();
    bool parked() const;
    /// Serve, STRATA_SERVE_CACHE_SLOTS: a WHOLE conversation's state - the snapshot rings + rows [0, positions] of the
    /// position-indexed caches - in host memory (save_conv), written back by load_conv (which re-arms the snapshot at
    /// the saved position, so restore() resumes it).  Unlike park() (ONE conversation, only the rows the next request
    /// would overwrite) any number can be held, each independent of what runs in between.  ~16 KB per position.
    /// positions 0 = the snapshot rings alone (+ its window tail with STRATA_SNAP_TAIL, the larger part): an earlier snapshot of the SAME conversation, whose position rows
    /// are still in place (STRATA_SERVE_SNAP_STACK).
    std::shared_ptr<SavedConv> save_conv(int64_t positions);
    bool load_conv(const SavedConv & s);
    /// The LIVE state after `pos` fed tokens (an answer in the middle of its decode; between passes), as a SavedConv:
    /// load_conv() + restore() bring exactly these bytes back.  The snapshot, its position and its tail stay as they are.
    /// ring_top as snapshot().
    std::shared_ptr<SavedConv> save_state(int pos, int64_t ring_top = -1);
    /// STRATA_READ_TOGETHER (ds41_together.hpp): the new tokens of 2 to 4 prompts as one layer-major batch, in place of
    /// begin_batch / attn_router_span.  Every prompt resumes at its own kept start (`base`, a SavedConv at position `from`); the
    /// first one's is the live state (load_conv + restore).  ids: the whole prompt.  cut: how many of its new tokens stop after the
    /// last kv source; floor: its window floor; kernel_end: as set_prompt_end.  Text only.
    /// together_begin: the columns and their inputs.  False: nothing has run and the live state is untouched.
    struct TogetherPrompt { const std::vector<int> * ids; int64_t from; int cut; int64_t floor, kernel_end; std::shared_ptr<SavedConv> base; };
    bool together_begin(const std::vector<TogetherPrompt> & ps);
    /// Layer il's attention + router for all its columns, one prompt after the other, each on its own rings and rows.
    bool together_layer(int il);
    /// After the last layer: out[i] = prompt i's state at its end (i >= 1; out[0] is null), and the first one's is the live state.
    bool together_finish(std::vector<std::shared_ptr<SavedConv>> & out);
    /// Leaves the mode (also after a read that stopped: the live state is then no prompt's).  A no-op outside it.
    void together_drop();
    static size_t saved_bytes(const SavedConv & s);
    /// Two states of ONE conversation (a save_state() and an earlier snapshot's save_conv(0)) as the earlier one, whole:
    /// `rows` with the rings, position, floor and tail of `rings`.  Rows past that position stay in it; none is read.
    static std::shared_ptr<SavedConv> with_rings(std::shared_ptr<SavedConv> rows, const SavedConv & rings);
    /// The window tail a state shares with others taken from the same snapshot (null: none) and its bytes, which
    /// saved_bytes() counts for each of them.
    static const void * saved_tail(const SavedConv & s, size_t & bytes);
    /// STRATA_PROMPT_DISK (serve, opt-in): a SavedConv as rows named by (layer, role) instead of tensor pointers, for a
    /// file, and back.  saved_rows: views into `s` (keep it alive); false for a state with a snapshot tail, which the
    /// shared-prefix pool's states never have.  saved_tensor_bytes: the size of a role's tensor (0 = no such tensor) -
    /// every row given to saved_from_rows must lie inside it (checked again there: null).  Host memory only: load_conv()
    /// writes the result to the card.  layout_digest(): a hash of those tensors' types and shapes.
    bool saved_rows(const SavedConv & s, std::vector<ds41pd::RowView> & out) const;
    uint64_t saved_tensor_bytes(uint32_t layer, uint32_t role) const;
    std::shared_ptr<SavedConv> saved_from_rows(int pos, int64_t floor, std::vector<ds41pd::Row> && rows) const;
    static int64_t saved_floor(const SavedConv & s);
    uint64_t layout_digest() const;
    /// STRATA_SNAP_TAIL (Ds41DenseConfig::snap_tail > 0): every snapshot also keeps, in host memory, the window rows of
    /// up to RAW + snap_tail positions below it (a tail ring written beside the window ring), shared by its park /
    /// SavedConv.  A resume at an EVEN position rs below the snapshot is then exact when those rows cover
    /// [rs - SWA + 1, rs): restore() first, then snap_tail_resume(rs) writes them into the window ring and the request
    /// re-feeds from rs (every other cache is position-indexed; an even rs starts a fresh ratio-2 compressor group).
    /// *_tail_from(): the lowest such rs (-1 = none).  tail_rows(): the tail ring's rows (0 = off).
    struct SnapTail;
    int64_t tail_rows() const;
    int64_t snap_tail_from() const;
    int64_t parked_tail_from() const;
    int64_t saved_tail_from(const SavedConv & s) const;
    int64_t snap_tail_kept() const;   ///< positions the current snapshot's tail covers (0 = none)
    /// The layers past the last kv source hold exact rows only where a read ran them (enc-skip): the caller resumes
    /// at a point that re-runs what a full read would (ds41_generate.cpp tail_point).
    bool snap_tail_resume(int64_t rs);
    /// STRATA_SERVE_ROLLBACK_TAIL: the same from the LIVE tail ring, for a rewind inside the answer decoded since the last
    /// snapshot, further back than the window ring's spare rows.  False (and nothing written) unless rs is even and the
    /// tail ring's tags say it holds every row of [rs - SWA + 1, rs).
    bool live_tail_resume(int64_t rs);
    /// STRATA_SHARED_PREFIX (serve): a restore point at the end of a prompt's leading system + tools block that
    /// other conversations starting with the same tokens resume from.  arm_prefix_capture(pos) (pos > 0; -1 disarms and
    /// drops the capture) makes the read copy every layer's rings to host memory at the end of the layer-major span that
    /// ends at position pos (a sub-batch boundary); after the read, take_prefix_capture(pos) returns a SavedConv of that
    /// position - those rings + rows [0, pos] of the position-indexed caches, which the read leaves in place - for
    /// load_conv() + restore().  null (and disarmed either way) when pos is odd or a needed layer was not captured (no span
    /// ended at pos): every layer up to the last kv source, and with need_all (no enc-skip) every layer.  The state has
    /// no window floor and no tail: the resuming request sets the floor a full read of ITS prompt uses (tail_point).
    /// STRATA_SHARED_PREFIX_FINE: pos2 > 0 = a second position in the same read; both may lie inside a sub-batch (the
    /// layers up to the last kv source then run it as two spans), and each is taken by its own take_prefix_capture().
    /// STRATA_SHARED_PREFIX_TOP: top > 0 = a third one, where the layers past the last kv source end a span too: a point with
    /// every layer's rows, taken by take_top_capture() (which may be at the same position as one of the others).
    void arm_prefix_capture(int64_t pos, int64_t pos2 = -1, int64_t top = -1);
    /// The point armed as `top`, or null: a layer's rows are missing, or the read's window floor was not `floor` (disarmed either way).
    std::shared_ptr<SavedConv> take_top_capture(int64_t pos, int64_t floor, int64_t ring_top = -1);
    /// ring_top as snapshot().
    std::shared_ptr<SavedConv> take_prefix_capture(int64_t pos, bool need_all, int64_t ring_top = -1);
    /// Engram's token history for positions pos0..pos0+n-1: a restored conversation's n-grams look back over positions
    /// that another conversation may have written since (begin() only records the tokens a pass feeds).
    void set_history(const int * ids, int64_t n, int64_t pos0 = 0);
    /// Debug / gate taps: the hc state after the last finish (n * hc * n_embd floats, token-major) and the pre mix.
    bool read_state(std::vector<float> & x, std::vector<float> & pre);
    /// STRATA_TAP_ASYNC=1 (off by default): queue the same state's copy into pinned slot 0..2 without waiting for it, so
    /// the pass goes on.  Null = off, or not possible for this pass (use read_state).  Valid after tap_wait().
    const float * read_state_async(int slot);
    void tap_wait();
    /// The hc state of state columns [c0, c0 + n) (token-major, n * hc * n_embd floats) - a layer-major batch's columns
    /// after finish_span (the serve DSpark seed reads its main_hidden there instead of re-running the tail as passes).
    bool read_state_cols(int c0, int n, std::vector<float> & x);
    /// Resize the state columns to max(S, min(nc, prompt_batch)) between passes (drops every cached graph); columns()
    /// is the current count.  A no-op when unchanged.  hap_in_state (STRATA_WIDE_PROMPT, a wide prompt batch's
    /// columns only): the FFN's hc state (hap) is a view of x_state instead of its own tensor (-64 KiB a column,
    /// exact); a change of it alone reallocates the columns too.  Every other caller keeps the default (hap its own).
    bool set_columns(int nc, bool hap_in_state = false);
    /// Whether the current columns keep hap in x_state (set_columns' hap_in_state; after init: fixed columns with
    /// STRATA_WIDE_PROMPT set, else false).
    bool hap_in_state() const;
    int columns() const;
    /// The device bytes set_columns(nc, hap_in_state) would allocate for the state columns (nc raised to at least the
    /// sub-batch S; NOT capped at the prompt batch, so a caller can take differences between widths): the sum of the
    /// column tensors' sizes, counted from the geometry, nothing allocated.  The wide prompt
    /// budget (STRATA_PROMPT_SWEEP_FIT, ds41_generate.cpp) sizes the batch width from it.
    size_t state_bytes(int nc, bool hap_in_state) const;
    /// Gate tap: an index source layer's top-k rows of the current pass (n * K ints, token-major; K = min(cap, top-k))
    /// and their visibility mask; empty for other layers.
    bool read_sel(int il, std::vector<int> & sel, std::vector<float> & mask, int * K);
    /// The x state after begin (+ the Engram add of the layer `il`, when il is an Engram layer) - gate tap.
    const std::string & last_error() const;
    /// A loaded weight on the backend (nullptr if absent) - for sharing the trunk head with the DSpark draft stack.
    ggml_tensor * weight(const std::string & name) const;

private:
    std::unique_ptr<Impl> p_;
};
