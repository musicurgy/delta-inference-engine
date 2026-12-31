// A ring of host chunks between a scattered source (a memory-mapped file) and a device: worker threads copy the next
// chunks from the source while the device reads the ones before.  With pinned chunks the device copy runs at the link's
// speed; a copy straight from pageable memory goes through the driver's own small staging buffer, one thread at a time.
// Pure data movement: every segment's bytes reach (target, off) exactly once.
// No tensors and no CUDA here: the caller passes submit() and the marks.  Shared with test_ds41_upload_ring.cpp.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace ds41_upload_ring {

struct Seg { int target; size_t off; const uint8_t * src; size_t n; };   ///< n bytes of src go to `target` at off

struct Piece { int target; size_t off; const uint8_t * src; size_t n; size_t at; };   ///< at = its place in the chunk
using Chunk = std::vector<Piece>;

/// The segments cut into chunks of at most `chunk` bytes, in order.  A piece that continues the one before it on the
/// device follows it directly in the chunk (one device copy for both); any other starts on a 256-byte boundary.
inline std::vector<Chunk> plan(const std::vector<Seg> & segs, size_t chunk) {
    std::vector<Chunk> out;
    if (chunk == 0) return out;
    size_t fill = chunk;   // "full": the first piece opens a chunk
    for (const Seg & s : segs) {
        for (size_t done = 0; done < s.n; ) {
            const size_t off = s.off + done;
            if (fill < chunk && !out.empty()) {
                const Piece & p = out.back().back();
                if (!(p.target == s.target && p.off + p.n == off)) fill = std::min(chunk, (fill + 255) / 256 * 256);
            }
            if (fill >= chunk) { out.emplace_back(); fill = 0; }
            const size_t n = std::min(s.n - done, chunk - fill);
            out.back().push_back({ s.target, off, s.src + done, n, fill });
            fill += n;
            done += n;
        }
    }
    return out;
}

struct Stats { size_t bytes = 0, chunks = 0; int workers = 0; double fill_wait_ms = 0, device_wait_ms = 0; };

/// Run the ring.  `base` holds slots * chunk bytes.  On the calling thread only:
///   submit(target, off, ptr, n)  queue a copy of n host bytes at ptr to the target's bytes [off, off + n)
///   mark(slot)                   everything submitted so far belongs to this slot's chunk
///   wait(slot)                   return once the copies up to the slot's last mark are done
/// A slot is refilled only after wait(); at most two chunks are queued on the device, the others are being filled.  When
/// run() returns, every copy is done.
template <class Submit, class Mark, class Wait>
Stats run(const std::vector<Seg> & segs, uint8_t * base, size_t chunk, int slots, int workers, Submit submit, Mark mark, Wait wait) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    Stats st;
    const std::vector<Chunk> ch = plan(segs, chunk);
    const size_t N = ch.size(), S = (size_t) std::max(1, slots), depth = std::min<size_t>(2, S);
    st.chunks = N;
    auto fill = [&](size_t c) { for (const Piece & p : ch[c]) std::memcpy(base + (c % S) * chunk + p.at, p.src, p.n); };

    std::mutex mu;
    std::condition_variable cv_fill, cv_done;
    size_t next = 0, released = 0;          // the next chunk to fill; chunks the device is done with (in order)
    std::vector<char> filled(N, 0);
    bool stop = false;
    std::vector<std::thread> th;
    struct Join {
        std::mutex & mu; std::condition_variable & cv; bool & stop; std::vector<std::thread> & th;
        ~Join() {
            { std::lock_guard<std::mutex> lk(mu); stop = true; }
            cv.notify_all();
            for (auto & t : th) if (t.joinable()) t.join();
        }
    } join { mu, cv_fill, stop, th };
    const size_t want = std::min(std::min((size_t) std::max(0, workers), S), N);
    th.reserve(want);
    for (size_t i = 0; i < want; ++i) {
        try {
            th.emplace_back([&]() {
                for (;;) {
                    size_t c;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_fill.wait(lk, [&] { return stop || next >= N || next < released + S; });
                        if (stop || next >= N) return;
                        c = next++;
                    }
                    fill(c);
                    { std::lock_guard<std::mutex> lk(mu); filled[c] = 1; }
                    cv_done.notify_one();
                }
            });
        } catch (const std::system_error &) { break; }   // fewer workers; none: this thread fills
    }
    st.workers = (int) th.size();
    auto release = [&](size_t c) {
        const auto t = clk::now();
        wait((int) (c % S));
        st.device_wait_ms += ms(t);
        { std::lock_guard<std::mutex> lk(mu); released = c + 1; }
        cv_fill.notify_all();
    };
    for (size_t c = 0; c < N; ++c) {
        const auto t = clk::now();
        if (th.empty()) fill(c);
        else {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return filled[c] != 0; });
        }
        st.fill_wait_ms += ms(t);
        const uint8_t * b = base + (c % S) * chunk;
        for (size_t i = 0; i < ch[c].size(); ) {   // pieces that touch on both sides go as one copy
            const Piece & p = ch[c][i];
            size_t n = p.n, j = i + 1;
            while (j < ch[c].size() && ch[c][j].target == p.target && ch[c][j].off == p.off + n && ch[c][j].at == p.at + n) n += ch[c][j++].n;
            submit(p.target, p.off, b + p.at, n);
            st.bytes += n;
            i = j;
        }
        mark((int) (c % S));
        if (c + 1 >= depth) release(c + 1 - depth);
    }
    for (size_t c = N + 1 > depth ? N + 1 - depth : 0; c < N; ++c) release(c);
    return st;
}

}  // namespace ds41_upload_ring
