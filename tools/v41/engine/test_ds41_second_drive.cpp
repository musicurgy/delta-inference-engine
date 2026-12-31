// STRATA_SECOND_DRIVE (ds41_second_drive.hpp) on the CPU with small files, no model: which copies are used, which reads go
// to them, and that a failed read ends their use.
#include "ds41_second_drive.hpp"

#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static void put(const fs::path & p, const std::vector<char> & v) {
    std::ofstream f(p, std::ios::binary);
    f.write(v.data(), (std::streamsize) v.size());
}

int main() {
    using namespace ds41_second;
    // the share: none, all, and evenly spread between
    for (int sh : { 0, 100, 280, 500, 667, 1000 }) {
        int n = 0, gap = 0, worst = 0;
        for (uint64_t i = 0; i < 1000; ++i) {
            if (takes(i, sh)) { ++n; gap = 0; } else worst = std::max(worst, ++gap);
        }
        CHECK(n == sh);
        if (sh >= 100) CHECK(worst <= 1000 / sh + 1);
    }
    CHECK(share_of(nullptr) == 500 && share_of("") == 500 && share_of("0.28") == 280 && share_of("1") == 1000 && share_of("0") == 0);
    CHECK(share_of("2") == 500 && share_of("-1") == 500 && share_of("x") == 500 && share_of("nan") == 500);
    // neighbouring reads alternate at half: pieces of 2 MiB (a prompt's) and of 256 KiB, wherever they start
    std::mt19937_64 rng(5);
    for (int t = 0; t < 200; ++t) {
        const uint64_t a = (rng() % (1ull << 36)) & ~4095ull;
        int big = 0, small_ = 0;
        for (uint64_t k = 0; k < 64; ++k) {
            big += takes(place(a + (k << 21)), 500);
            small_ += takes(place(a + (k << 18)), 500);
        }
        CHECK(big >= 28 && big <= 36);
        CHECK(small_ >= 28 && small_ <= 36);
    }

    const fs::path root = fs::temp_directory_path() / ("ds41_second_" + std::to_string(std::random_device{}()));
    const fs::path one = root / "one", two = root / "two";
    fs::create_directories(one);
    fs::create_directories(two);
    std::vector<char> v(300 * 4096 + 77);
    for (char & c : v) c = (char) rng();
    const char * names[] = { "a.gguf", "b.gguf", "c.gguf", "d.gguf", "e.gguf" };
    std::vector<std::string> files;
    std::vector<int> first;
    for (const char * n : names) {
        put(one / n, v);
        files.push_back((one / n).string());
        first.push_back(ds41_sys::open(files.back().c_str(), O_RDONLY | O_DIRECT));
        CHECK(first.back() >= 0);
    }
    put(two / "a.gguf", v);                                             // a good copy
    put(two / "b.gguf", std::vector<char>(v.begin(), v.end() - 1));     // cut short
    { std::vector<char> w = v; w.back() ^= 1; put(two / "c.gguf", w); } // the last byte differs
    put(two / "d.gguf", std::vector<char>(v.size(), 0));                // made at its full size, not filled
    {
        Copies c;
        std::string why;
        CHECK(!c.on() && c.pick(0, 1, 4096) == -1);
        CHECK(c.open(two.string(), files, first, 500, why) == 1);
        CHECK(why.find("b.gguf: another size") != std::string::npos);
        CHECK(why.find("c.gguf: other contents") != std::string::npos);
        CHECK(why.find("d.gguf: other contents") != std::string::npos);
        CHECK(why.find("a.gguf") == std::string::npos && why.find("e.gguf") == std::string::npos);
        int n = 0;
        for (uint64_t i = 0; i < 32; ++i) {
            const int f = c.pick(0, i, (i + 1) * 4096);
            n += f >= 0;
            for (size_t s = 1; s < 5; ++s) CHECK(c.pick(s, i, 4096) == -1);   // no good copy: the first drive
            if (f < 0) continue;
            uint8_t * m = (uint8_t *) ds41_sys::aligned_alloc(4096, 4096);
            CHECK(ds41_sys::pread(f, m, 4096, (int64_t) i * 4096) == 4096 && std::memcmp(m, v.data() + i * 4096, 4096) == 0);
            ds41_sys::aligned_free(m);
        }
        CHECK(n == 16 && c.on());
        CHECK(c.pick(0, 1, 300 * 4096) >= 0 && c.pick(0, 1, 300 * 4096 + 1) == -1 && c.pick(0, 1, v.size()) == -1);   // the last page
        c.failed();
        CHECK(!c.on() && c.pick(0, 1, 4096) == -1);
    }
    {
        Copies c;
        std::string why;
        CHECK(c.open(one.string(), files, first, 500, why) == 0 && why.find("the same file") != std::string::npos);
        why.clear();
        CHECK(c.open((root / "none").string(), files, first, 500, why) == 0 && why.empty() && !c.on());
    }
    for (int f : first) if (f >= 0) ds41_sys::close(f);
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf(bad ? "%d checks FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
