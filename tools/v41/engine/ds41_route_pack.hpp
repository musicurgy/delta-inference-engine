// tools/v41/engine/ds41_route_pack.hpp - STRATA_ROUTE_PACK / STRATA_ROUTE_ZC: a small pass's routing readback in ONE piece.
//
// After every layer's attention graph the host reads the FFN input (fn, [D, n]), the routing (ids, wts, [NU, n]) and, with
// the route meter, the exact picks (xids, xwts).  As separate copies the second and later ones wait behind any upload that
// is still crossing the bus.  Here a pass of n <= kRows rows writes ids / wts / xids / xwts right behind its n fn rows, into
// column n of the same device tensor (o_fn: per-pass scratch, no pass reads a column it did not write), so
//     [ n * D floats of fn | ids | wts | xids | xwts ]        each routing section NU * n words, padded to 128 bytes
// is one contiguous block, read back by one copy (STRATA_ROUTE_PACK) - or written to pinned host memory by the graph's last
// kernel, without the copy engine (STRATA_ROUTE_ZC).  No device memory is added and fn stays where it was.
//
// The zero-copy variant follows the idea of STRATA_RB_HOOK (Keisawaakira/Xolotl, MIT): the graph itself writes the decode
// readbacks into a pinned packet.  That one queues its own kernel through a new ggml op and the host spins on a flag; this
// one uses a stock ggml_cpy and the stream sync / event the engine already waits on.
//
// Plain ggml, no CUDA types: test_ds41_route_pack.cpp runs the same code on the CPU backend.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

namespace strata {
namespace v41 {

struct RoutePack {
    static constexpr int64_t kRows = 16;      // the widest pass (Ds41MoeTier::kMaxMulti)
    enum Sec { IDS = 0, WTS = 1, XIDS = 2, XWTS = 3 };
    int64_t D = 0, NU = 0;

    static size_t up128(size_t b) { return (b + 127) & ~(size_t) 127; }
    size_t sec_bytes(int64_t n) const { return up128((size_t) (NU * n) * 4); }
    size_t off(Sec s, int64_t n) const { return (size_t) (D * n) * 4 + (size_t) s * sec_bytes(n); }
    size_t bytes(int64_t n, bool meter) const { return off(meter ? XWTS : WTS, n) + (size_t) (NU * n) * 4; }   // one copy
    size_t host_bytes() const { return (size_t) (D * (kRows + 1)) * 4; }
    /// the routing of kRows rows fits in one fn column
    bool fits() const { return D > 0 && NU > 0 && 4 * sec_bytes(kRows) <= (size_t) D * 4; }
    /// ... and in the 2 extra chunks push() writes; whole 128-byte groups of 32 words per kernel block
    bool fits_push() const { return fits() && D % 512 == 0 && 4 * sec_bytes(kRows) <= (size_t) (D / 8) * 4; }

    /// section s of an n-row pass, as a [NU, n] view behind the fn rows of o_fn
    ggml_tensor * view(ggml_context * gc, ggml_tensor * o_fn, Sec s, int64_t n) const {
        ggml_tensor * t = ggml_view_2d(gc, o_fn, NU, n, (size_t) NU * 4, off(s, n));
        if (s == IDS || s == XIDS) t->type = GGML_TYPE_I32;   // the same 4-byte words, held as I32
        return t;
    }

    /// the block, copied word for word from o_fn into host (an F32 tensor of host_bytes() in pinned memory).  Two
    /// contiguous F32 tensors would make ggml-cuda issue a memcpy, i.e. use the copy engine; seen as [D/16, C, 2] with
    /// the last two dimensions swapped (the same swap on both sides, so every word keeps its place) neither side is
    /// contiguous and it runs its plain F32 -> F32 kernel, 32 neighbouring words per block.
    ggml_tensor * push(ggml_context * gc, ggml_tensor * o_fn, ggml_tensor * host, int64_t n) const {
        const int64_t A = D / 16, C = 8 * n + 1;   // 16 n + 2 chunks: the fn rows and D/8 words behind them
        auto swapped = [&](ggml_tensor * t) { return ggml_view_3d(gc, t, A, C, 2, (size_t) (2 * A) * 4, (size_t) A * 4, 0); };
        return ggml_cpy(gc, swapped(o_fn), swapped(host));
    }
};

}  // namespace v41
}  // namespace strata
