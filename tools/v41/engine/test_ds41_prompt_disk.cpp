// test_ds41_prompt_disk - CPU unit test of STRATA_PROMPT_DISK's files (ds41_prompt_disk.hpp): what is written is read back
// byte for byte by a later "engine", and nothing else is ever accepted: another identity, other tokens, every kind of
// damage (each byte of a small file changed, each length cut), a full disk, the size limit, removal.  A temporary folder,
// no model, no GPU.  Exit 0 = PASS.
#include "ds41_prompt_disk.hpp"

#include <cmath>
#include <fstream>
#include <iterator>
#include <random>

using namespace ds41pd;

namespace {

int fails = 0;
void check(const char * what, bool ok) {
    if (!ok) ++fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

// a small engine: 3 layers, roles 0 and 3 on all, 4 on layer 0
uint64_t tensor_bytes(uint32_t l, uint32_t r) {
    if (l >= 3) return 0;
    return r == 0 ? 256 : r == 3 ? 1000 : r == 4 && l == 0 ? 333 : 0;
}
struct Saved { std::vector<std::vector<uint8_t>> data; std::vector<RowView> rows; };
std::shared_ptr<Saved> make_state(uint32_t seed, size_t big = 0) {
    std::mt19937 rng(seed);
    auto s = std::make_shared<Saved>();
    s->data.reserve(16);
    auto row = [&](uint32_t l, uint32_t r, uint64_t off, size_t n) {
        std::vector<uint8_t> b(n);
        for (auto & x : b) x = (uint8_t) rng();
        s->data.push_back(std::move(b));
        s->rows.push_back({ l, r, off, s->data.back().data(), (uint64_t) n });
    };
    for (uint32_t l = 0; l < 3; ++l) { row(l, 0, 0, 256); row(l, 3, 0, 100); row(l, 3, 990, 10); }
    row(0, 4, 0, 0);   // an empty row
    if (big) row(0, 7, 0, big);
    return s;
}
std::vector<int> tokens(int n, int first) {
    std::vector<int> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = first + i * 7;
    return v;
}
bool same(const Saved & a, const State & b) {
    if (a.rows.size() != b.rows.size()) return false;
    for (size_t i = 0; i < a.rows.size(); ++i) {
        const auto & x = a.rows[i];
        const auto & y = b.rows[i];
        if (x.layer != y.layer || x.role != y.role || x.off != y.off || x.size != y.b.size() ||
            (x.size && std::memcmp(x.data, y.b.data(), (size_t) x.size) != 0)) return false;
    }
    return true;
}
std::vector<uint8_t> slurp(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}
void spit(const fs::path & p, const std::vector<uint8_t> & b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write((const char *) b.data(), (std::streamsize) b.size());
}
int count(const fs::path & d) {
    int n = 0;
    each_file(d, [&](const fs::directory_entry &) { ++n; });
    return n;
}

constexpr uint64_t ID = 0x1234, MAX = 1 << 30;

}  // namespace

int main() {
    std::random_device rd;
    const fs::path root = fs::temp_directory_path() / ("ds41pd-test-" + std::to_string(rd()));
    fs::create_directories(root);
    const auto ids = tokens(40, 5);
    const auto st = make_state(1);
    State got;
    std::string why;

    {   // write, then load with another Store (= after a restart); the folder is made
        const fs::path d = root / "a" / "b";
        {
            Store s;
            check("a new folder opens", s.open(d.string(), 1, 8, ID) && s.on() && s.files() == 0);
            check("no file: a quiet miss", !s.load(ids.data(), 40, MAX, tensor_bytes, got, why) && why.empty());
            s.save(ids, st->rows, 96, 4096, st);
            s.save(tokens(7, 1), st->rows, -1, 4096, st);   // under the minimum
        }   // the destructor finishes the write
        check("one file, no .part left", count(d) == 1);
        Store s;
        s.open(d.string(), 1, 8, ID);
        check("lengths", s.lengths() == std::vector<int64_t>{ 40 });
        auto longer = ids;
        longer.push_back(9);
        check("a longer prompt loads its prefix", s.load(longer.data(), 40, MAX, tensor_bytes, got, why) && why.empty());
        check("the same bytes, floor and batch", same(*st, got) && got.floor == 96 && got.prompt_batch == 4096);
        auto other = ids;
        other[39] ^= 1;
        check("one other token: a quiet miss", !s.load(other.data(), 40, MAX, tensor_bytes, got, why) && why.empty());
        check("a shorter prefix: a quiet miss", !s.load(ids.data(), 38, MAX, tensor_bytes, got, why) && why.empty());
        Store z;
        z.open(d.string(), 1, 8, ID + 1);
        check("another identity: a quiet miss, the file stays", !z.load(ids.data(), 40, MAX, tensor_bytes, got, why) && why.empty() && count(d) == 1);
        Store t;
        t.open(d.string(), 1, 8, ID);
        check("bigger than the pool: not loaded, the file stays", !t.load(ids.data(), 40, 100, tensor_bytes, got, why) && !why.empty() && count(d) == 1);

        // the same bytes under the name another identity / other tokens would have (a hash collision, a renamed file)
        const auto file = s.path(40, s.key(ids.data(), 40));
        fs::copy_file(file, z.path(40, z.key(ids.data(), 40)));
        check("a renamed file of another setup is refused", !z.load(ids.data(), 40, MAX, tensor_bytes, got, why) && !why.empty());
        fs::copy_file(file, s.path(40, s.key(other.data(), 40)));
        check("a renamed file of other tokens is refused", !s.load(other.data(), 40, MAX, tensor_bytes, got, why) && !why.empty());
        check("... and both were deleted", count(d) == 1);

        // rows that do not fit this engine's tensors, behind a valid checksum
        Store u;
        u.open(d.string(), 1, 8, ID);
        check("a row outside its tensor is refused", !u.load(ids.data(), 40, MAX, [](uint32_t, uint32_t) { return (uint64_t) 255; }, got, why) &&
              why.find("outside") != std::string::npos && got.rows.empty());
    }
    {   // damage: every byte changed, every length
        const fs::path d = root / "damage";
        Store w;
        w.open(d.string(), 1, 8, ID);
        w.save(ids, st->rows, 96, 4096, st);
        w.flush();
        const auto file = w.path(40, w.key(ids.data(), 40));
        const auto good = slurp(file);
        int accepted = 0, quiet = 0, kept = 0;
        auto attempt = [&](const std::vector<uint8_t> & b) {
            spit(file, b);
            Store s;
            s.open(d.string(), 1, 8, ID);
            if (s.load(ids.data(), 40, MAX, tensor_bytes, got, why)) ++accepted;
            if (why.empty()) ++quiet;
            if (fs::exists(file)) ++kept;
        };
        for (size_t i = 0; i < good.size(); i += i < 400 ? 1 : 13) {   // the header, tokens and first rows: all
            auto b = good;
            b[i] ^= 0x10;
            attempt(b);
        }
        for (size_t n = 0; n < good.size(); n += n < 400 ? 7 : 31) attempt({ good.begin(), good.begin() + (std::ptrdiff_t) n });
        auto more = good;
        more.push_back(0);
        attempt(more);
        check("no damaged or cut file is accepted", accepted == 0);
        check("each is reported and deleted", quiet == 0 && kept == 0);
        spit(file, good);
        Store s;
        s.open(d.string(), 1, 8, ID);
        check("the good bytes load again", s.load(ids.data(), 40, MAX, tensor_bytes, got, why) && same(*st, got));
        // damaged under a running engine: refused, then written anew and good
        auto b = good;
        b[b.size() - 5] ^= 1;
        spit(file, b);
        const bool refused = !s.load(ids.data(), 40, MAX, tensor_bytes, got, why) && !why.empty();
        s.save(ids, st->rows, 96, 4096, st);
        s.flush();
        check("a damaged file is replaced by the next read's", refused && s.load(ids.data(), 40, MAX, tensor_bytes, got, why) && same(*st, got));
        // a header that is damaged on disk does not count as "there already"
        b = good;
        b[60] ^= 1;
        spit(file, b);
        s.save(ids, st->rows, 96, 4096, st);
        s.flush();
        check("save replaces a file with a damaged header", slurp(file) == good);
    }
    {   // a full disk: a write that fails half way, and one that would leave too little free
        const fs::path d = root / "full";
        Store s;
        s.open(d.string(), 1, 8, ID);
        s.fail_after = 700;
        s.save(ids, st->rows, 96, 4096, st);
        s.flush();
        check("a failed write leaves nothing", count(d) == 0 && s.files() == 0);
        s.fail_after = UINT64_MAX;
        s.reserve_bytes = UINT64_MAX / 2;
        s.save(ids, st->rows, 96, 4096, st);
        s.flush();
        check("an almost full disk: not written", count(d) == 0);
        s.reserve_bytes = 0;
        s.save(ids, st->rows, 96, 4096, st);
        s.flush();
        check("space again: written", count(d) == 1);
        fs::remove_all(d);
        check("the folder deleted under the engine: a miss", !s.load(ids.data(), 40, MAX, tensor_bytes, got, why) && why.empty());
        s.save(ids, st->rows, 96, 4096, st);
        s.flush();
        check("... and a save that fails quietly", !fs::exists(d) || count(d) == 0);
    }
    {   // the size limit, least recently used out first; only our own files
        const fs::path d = root / "cap";
        const auto big = make_state(2, 300 * 1024);
        const double gib = 1024.0 * 1024 / 1073741824.0;   // 1 MiB: three files
        Store s;
        s.open(d.string(), gib, 8, ID);
        spit(d / "notes.txt", { 1, 2, 3 });
        spit(d / "12-xyz.spd", { 1, 2, 3 });
        const auto any = [](uint32_t, uint32_t) { return (uint64_t) 1 << 40; };
        std::vector<std::vector<int>> p;
        for (int i = 0; i < 4; ++i) p.push_back(tokens(40 + i, 1000 * (i + 1)));
        const auto now = fs::file_time_type::clock::now();
        for (int i = 0; i < 3; ++i) {
            s.save(p[(size_t) i], big->rows, -1, 1, big);
            s.flush();
            fs::last_write_time(s.path(40 + i, s.key(p[(size_t) i].data(), 40 + i)), now - std::chrono::hours(10 - i));
        }
        check("three files fit", s.files() == 3 && s.bytes() <= 1024 * 1024);
        check("the oldest is used (a load touches it)", s.load(p[0].data(), 40, MAX, any, got, why));
        s.save(p[3], big->rows, -1, 1, big);
        s.flush();
        check("the limit holds", s.files() == 3 && s.bytes() <= 1024 * 1024);
        check("the least recently used one is gone", !s.load(p[1].data(), 41, MAX, any, got, why) && s.load(p[0].data(), 40, MAX, any, got, why) &&
              s.load(p[2].data(), 42, MAX, any, got, why) && s.load(p[3].data(), 43, MAX, any, got, why));
        const auto huge = make_state(3, 2 * 1024 * 1024);
        s.save(tokens(50, 3), huge->rows, -1, 1, huge);
        s.flush();
        check("one file over the limit is not written, the others stay", s.files() == 3);
        Store t;
        t.open(d.string(), gib / 2, 8, ID);
        check("a smaller limit applies at start", t.files() == 1);
        // a write that never finished
        const fs::path old = d / "40-0123456789abcdef.spd.77.part", fresh = d / "41-0123456789abcdef.spd.78.part";
        spit(old, { 1 });
        spit(fresh, { 1 });
        fs::last_write_time(old, now - std::chrono::hours(2));
        Store v;
        v.open(d.string(), gib, 8, ID);
        check("an old .part is swept, a new one stays", !fs::exists(old) && fs::exists(fresh));
        Store z;
        check("limit 0: off", !z.open(d.string(), 0, 8, ID) && !z.on());
        z.save(ids, st->rows, 0, 1, st);
        z.flush();
        check("limit 0 deletes our files and nothing else", count(d) == 2 && fs::exists(d / "notes.txt") && fs::exists(d / "12-xyz.spd"));
    }
    {   // the engine ends while writes are queued: the running one is finished, no .part file stays, each file is whole
        const fs::path d = root / "end";
        auto big = make_state(9, (size_t) 32 << 20);
        Store s;
        check("end: on", s.open(d.string(), 1, 8, ID));
        std::vector<std::vector<int>> p;
        for (int i = 0; i < 4; ++i) p.push_back(tokens(60 + i, 1));
        for (const auto & x : p) s.save(x, big->rows, -1, 1, big);
        for (int i = 0; i < 5000 && count(d) == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));   // one has begun
        s.finish_running();
        size_t parts = 0;
        for (const auto & e : fs::directory_iterator(d)) if (part_name(name_of(e.path()))) ++parts;
        const size_t whole = (size_t) count(d);
        check("end: the running write is finished, no .part file stays", parts == 0 && whole >= 1);
        check("end: the queued writes are dropped", whole < p.size() && s.files() == whole);
        Store r;
        State end;
        check("end: the finished file loads", r.open(d.string(), 1, 8, ID) &&
              r.load(p[0].data(), 60, MAX, [&](uint32_t l, uint32_t q) { return l == 0 && q == 7 ? (uint64_t) 32 << 20 : tensor_bytes(l, q); }, end, why) &&
              same(*big, end));
        s.save(p[3], st->rows, 0, 1, st);
        s.finish_running();
        s.finish_running();
        check("end: nothing left to finish", s.on());
    }
    {   // a path that is a file
        spit(root / "file", { 1 });
        Store s;
        check("a folder that cannot be made: off", !s.open((root / "file").string(), 1, 8, ID) && !s.on());
        check("off: load and save do nothing", !s.load(ids.data(), 40, MAX, tensor_bytes, got, why));
        s.save(ids, st->rows, 0, 1, st);
    }
    {   // the settings as typed
        check("clean_dir", clean_dir(" \"D:\\a b\" ") == "D:\\a b" && clean_dir("  ").empty() && clean_dir(nullptr).empty());
        check("parse_gib", parse_gib("2.5", 8) == 2.5 && parse_gib("0", 8) == 0 && parse_gib(nullptr, 8) == 8 && parse_gib("", 8) == 8 &&
              parse_gib("4GB", 8) == 8 && parse_gib("off", 8) == 8 && parse_gib("-1", 8) == 8 && parse_gib("nan", 8) == 8);
        int64_t n = 0;
        check("spd_name", spd_name("40-0123456789abcdef.spd", &n) && n == 40 && !spd_name("40-0123456789abcdeg.spd", nullptr) &&
              !spd_name("-0123456789abcdef.spd", nullptr) && !spd_name("40-0123456789abcdef.spd.1.part", nullptr) && !spd_name("a-b.spd", nullptr));
    }
    {   // the identity
        const fs::path d = root / "m";
        fs::create_directories(d / "engram");
        std::vector<uint8_t> w(200000, 7);
        const fs::path m1 = d / "X-00001-of-00002.gguf", m2 = d / "X-00002-of-00002.gguf", mask = d / "mask.csv", hot = d / "hot.bin",
                       exe = d / "engine.exe", eg = d / "engram" / "model-1.safetensors";
        for (const auto & p : { m1, m2, mask, hot, exe, eg }) spit(p, w);
        IdentIn a;
        a.model = m1.string();
        a.exe = exe;
        a.build = "b1";
        a.args = { "-m", m1.string(), "--prune", mask.string(), "--ctx", "65536" };
        a.env = { "STRATA_ENC_BOUND=128", "STRATA_ENGRAM_HOT=" + hot.string(), "PATH=x", "STRATA_API_KEY=k" };
        a.engram = { (d / "engram").string() };
        a.layout = 1; a.ctx = 65536; a.sub_batch = 512; a.prompt_batch = 16384;
        std::string parts, p2;
        const uint64_t id = identity(a, parts);
        check("the same setup: the same identity", identity(a, p2) == id && p2 == parts);
        auto differs = [&](const IdentIn & b) { std::string q; return identity(b, q) != id; };
        IdentIn b = a;
        b.env = { "STRATA_API_KEY=other", "STRATA_PROMPT_DISK=D:\\x", "STRATA_PROMPT_DISK_GIB=3", "STRATA_SHARED_PREFIX=1", "STRATA_ARENA_PIN_GIB=50",
                  "PATH=y", "HOME=z", "STRATA_ENGRAM_HOT=" + hot.string(), "STRATA_ENC_BOUND=128" };
        check("order, keys, cache sizes and unrelated variables: the same", !differs(b));
        b = a; b.env[0] = "STRATA_ENC_BOUND=256"; check("a switch changed", differs(b));
        b = a; b.env.push_back("STRATA_SOMETHING_NEW=1"); check("a switch this list does not know", differs(b));
        b = a; b.args[5] = "131072"; check("an argument changed", differs(b));
        b = a; b.build = "b2"; check("another build", differs(b));
        b = a; b.layout = 2; check("another tensor layout", differs(b));
        b = a; b.ctx = 1; check("another context", differs(b));
        b = a; b.prompt_batch = 1; check("another prompt batch", differs(b));
        // a file replaced by one of the same size, its time put back: the model's shards are sampled
        auto w2 = w;
        w2[0] = 9;
        auto t = fs::last_write_time(m2);
        spit(m2, w2);
        fs::last_write_time(m2, t);
        check("a shard with other contents, same size and time", differs(a));
        spit(m2, w);
        fs::last_write_time(m2, t);
        check("... and back", !differs(a));
        for (const auto & p : { mask, hot, exe, eg }) {   // by time
            t = fs::last_write_time(p);
            fs::last_write_time(p, t + std::chrono::seconds(5));
            check(("a newer " + p.filename().string()).c_str(), differs(a));
            fs::last_write_time(p, t);
        }
        spit(d / "X-00003-of-00003.gguf", w);
        check("a file of another split is no shard of this one", !differs(a));
        check("the log line holds no values", parts.find("65536,") != std::string::npos && parts.find("hot") == std::string::npos);
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", fails ? "test_ds41_prompt_disk: FAIL" : "test_ds41_prompt_disk: PASS");
    return fails ? 1 : 0;
}
