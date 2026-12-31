// The read-ahead queue (ds41_read_queue.hpp) on the CPU, no model: in order by itself; the wanted slot first, held, stale reads dropped,
// a needed blob nobody has begun given back to the layer - in single steps, then against reader threads.
#include "ds41_read_queue.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { if (bad++ < 10) std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
    using P = std::pair<int, int>;
    ds41_reads::Queue a;
    CHECK(!a.ready());
    auto fill = [&]() { a.q.clear(); for (int s = 0; s < 3; ++s) for (int p = 0; p < 2; ++p) a.q.emplace_back(s, p); };
    fill();
    for (int i = 0; i < 6; ++i) { CHECK(a.ready()); CHECK((a.pop() == P{ i / 2, i % 2 })); }   // first in, first out
    CHECK(!a.ready());
    fill();
    a.want = 1;
    CHECK((a.pop() == P{ 1, 0 }));
    CHECK((a.pop() == P{ 1, 1 }));
    CHECK((a.pop() == P{ 0, 0 }));   // none of slot 1 left: the first of the others
    a.want = -1;
    a.hold = true;
    CHECK(!a.ready());
    a.hold = false;
    CHECK(a.ready());
    std::vector<int> n(3, 0);
    fill();
    a.pop();
    a.drop([](int s) { return s != 1; }, [&](int s) { ++n[(size_t) s]; });
    CHECK((n == std::vector<int>{ 1, 0, 2 }));
    CHECK(a.q.size() == 2 && (a.pop() == P{ 1, 0 }) && (a.pop() == P{ 1, 1 }));
    // layer l queues X (slot 0) and Y (slot 1) for l + 2; l and l + 1 read experts of their own, so the queue is held; at l + 2
    // nothing of X has started: the layer takes it back and reads it itself
    constexpr int kParts = 4;
    a = ds41_reads::Queue();
    for (int s = 0; s < 2; ++s) for (int p = 0; p < kParts; ++p) a.q.emplace_back(s, p);
    for (int layer = 0; layer < 2; ++layer) {
        a.drop([](int) { return false; }, [](int) {});     // settle(): nothing stale yet
        a.hold = true;
        CHECK(!a.ready());
        a.hold = false;                                    // resume(), and the next layer comes before a reader wakes
    }
    CHECK(a.give_back(0, kParts));
    CHECK(a.q.size() == kParts && a.q.front() == (P{ 1, 0 }));   // Y is as it was
    CHECK(!a.give_back(0, kParts));                        // not there any more
    a.pop();                                               // a reader begins Y ...
    CHECK(!a.give_back(1, kParts) && a.q.size() == kParts - 1);   // ... so the layer waits for it, and it goes first
    a.q.emplace_front(2, 0);
    a.want = 1;
    CHECK((a.pop() == P{ 1, 1 }));
    // the same against readers that pick parts up at any moment: a blob is read whole, or not at all and given back
    int back = 0, read = 0;
    for (int round = 0; round < 3000; ++round) {
        ds41_reads::Queue b;
        std::mutex mu;
        std::condition_variable job, done;
        constexpr int kSlots = 6;
        int left[kSlots], got[kSlots] = {};
        bool stop = false;
        for (int s = 0; s < kSlots; ++s) { left[s] = kParts; for (int p = 0; p < kParts; ++p) b.q.emplace_back(s, p); }
        b.hold = true;
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t)
            th.emplace_back([&] {
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    job.wait(lk, [&] { return stop || b.ready(); });
                    if (stop) return;
                    const int s = b.pop().first;
                    lk.unlock();
                    std::this_thread::yield();
                    lk.lock();
                    ++got[s];
                    if (--left[s] == 0) done.notify_all();
                }
            });
        { std::lock_guard<std::mutex> lk(mu); b.hold = false; }
        job.notify_all();
        for (int y = 0; y < round % 7; ++y) std::this_thread::yield();
        for (int s = kSlots - 1; s >= 0; --s) {            // the layer needs every one, the last queued first
            std::unique_lock<std::mutex> lk(mu);
            if (b.give_back(s, kParts)) { CHECK(got[s] == 0 && left[s] == kParts); left[s] = -1; ++back; continue; }
            b.want = s;
            done.wait(lk, [&] { return left[s] == 0; });
            b.want = -1;
            CHECK(got[s] == kParts);
            ++read;
        }
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        job.notify_all();
        for (auto& t : th) t.join();
        CHECK(b.q.empty());
        for (int s = 0; s < kSlots; ++s) CHECK(got[s] == (left[s] < 0 ? 0 : kParts));
    }
    std::printf("%d blobs given back, %d read ahead\n", back, read);
    CHECK(back > 0 && read > 0);
    std::printf(bad ? "FAILED: %d checks\n" : "ds41_read_queue: all ok\n", bad);
    return bad != 0;
}
