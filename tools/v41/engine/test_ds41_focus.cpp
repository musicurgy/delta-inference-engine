// test_ds41_focus - which steering files STRATA_FOCUS takes (ds41_focus.hpp).  CPU only.  argv[1]: a folder to write in
// (default: the system's temporary one).
#include "ds41_focus.hpp"
#include "ds41_focus_capture.hpp"
#include "ds41_hold.hpp"

#include <limits>
#include <sstream>

using namespace ds41_focus;

static int bad = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

static std::string file(int ne, int nl, const std::vector<int> & on, float first = 0.5f) {
    std::string s = "STR1";
    auto i32 = [&](int32_t x) { s.append((const char *) &x, 4); };
    i32(ne);
    i32(nl);
    for (int l = 0; l < nl; ++l) {
        const bool o = std::find(on.begin(), on.end(), l) != on.end();
        i32(o ? 1 : 0);
        for (int i = 0; o && i < ne; ++i) { const float x = i ? (float) (l * 100 + i) : first; s.append((const char *) &x, 4); }
    }
    return s;
}

int main(int argc, char ** argv) {
    const std::filesystem::path dir = (argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::temp_directory_path()) / "test_ds41_focus";
    std::filesystem::create_directories(dir);
    auto put = [&](const char * name, const std::string & s) {
        std::ofstream(dir / name, std::ios::binary).write(s.data(), (std::streamsize) s.size());
        return (dir / name).string();
    };
    {
        // A synthetic rank-four basis. Each column picks a different coordinate.
        std::string raw = "ABL2";
        const int32_t dims[] = {5120, 4, 40};
        raw.append(reinterpret_cast<const char *>(dims), sizeof(dims));
        std::vector<float> rows(5120 * 4 + 81, 0.0f);
        for (int i = 0; i < 4; ++i) rows[4*i+i] = 1;
        std::fill(rows.end() - 81, rows.end(), 1.3f);
        raw.append(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(float));
        std::vector<float> q;
        float scale = 0;
        auto read = [&](const std::string & bytes, const char * model = "model-1214.gguf") {
            return load_projection(put("basis-1214.abl", bytes), model, q, scale);
        };
        CHECK(read(raw));
        CHECK(q.size() == 5120 * 4 && q[5121] == 1 && q[5120] == 0 && scale == 1.3f);
        CHECK(!read(raw, "model-1017.gguf"));
        CHECK(!read(raw.substr(0, raw.size() - 1)));
        CHECK(!read(raw + "x"));
        raw[16 + 3] = 0;
        CHECK(!read(raw));
        ds41_hold::Settings off, on;
        on.focus.abl1214 = true;
        CHECK(!(on == off));
    }
    File f;
    std::string err;
    auto no = [&](const std::string & p, const char * why, const char * ck = "1214") {
        err.clear();
        f.layers = 7;
        const bool ok = load(p, 8, 5, ck, f, err);
        if (ok || err.find(why) == std::string::npos || !f.v.empty() || f.layers != 0) { std::printf("FAILED: want '%s', got '%s'\n", why, err.c_str()); ++bad; }
    };
    const std::string good = file(8, 5, { 1, 3 });
    // a good file: the layers and their values
    CHECK(load(put("a-1214.str", good), 8, 5, "1214", f, err));
    CHECK(f.layers == 2 && f.v.size() == 5 && f.v[0].empty() && f.v[1].size() == 8 && f.v[1][0] == 0.5f && f.v[3][7] == 307.0f);
    CHECK(load(put("all-1214.str", file(8, 5, { 0, 1, 2, 3, 4 })), 8, 5, "1214", f, err) && f.layers == 5);
    CHECK(load(put("b-1017.str", good), 8, 5, "1017", f, err));
    // refused, each with its reason
    no((dir / "none-1214.str").string(), "cannot be read");
    no(put("c-1214.str", ""), "size");
    no(put("c-1214.str", good + std::string(200, 'x')), "size");
    no(put("c-1214.str", "XXXX" + good.substr(4)), "not a steering file");
    no(put("c-1214.str", file(8, 4, { 1 })), "4 layers");
    no(put("c-1214.str", file(6, 5, { 1 })), "of 6 values");
    no(put("c-1017.str", good), "made for checkpoint 1017");
    no(put("c.str", good), "does not say which checkpoint");
    no(put("c-1214.str", good), "not known", "");
    no(put("c-1214.str", file(8, 5, {})), "no layer");
    no(put("c-1214.str", file(8, 5, { 1 }, std::numeric_limits<float>::quiet_NaN())), "not numbers");
    no(put("c-1214.str", file(8, 5, { 1 }, std::numeric_limits<float>::infinity())), "not numbers");
    no(put("c-1214.str", good + "x"), "more in it");
    { std::string s = good; s[12] = 2; no(put("c-1214.str", s), "damaged"); }
    for (size_t n = 12; n < good.size(); ++n) no(put("c-1214.str", good.substr(0, n)), "ends inside");   // cut at every byte
    // names
    CHECK(checkpoint_in("ds41-1214-focus-strong.str") == "1214" && checkpoint_in("DeepSeek-V4.1-Flash-1017") == "1017");
    CHECK(checkpoint_in("x12140").empty() && checkpoint_in("91214").empty() && checkpoint_in("1017-to-1214").empty() && checkpoint_in("").empty());
    CHECK(model_checkpoint("1017", "Flash-1214", "a-1214.gguf") == "1017" && model_checkpoint(nullptr, "Flash-1214", "a-1017.gguf") == "1214");
    CHECK(model_checkpoint("", "Flash", "/m-1017/a-1214.gguf") == "1214" && model_checkpoint(nullptr, "", "/1214/a.gguf").empty());
    // strengths
    float x = 1.0f;
    CHECK(strength(nullptr, x) && x == 1.0f && strength("", x) && x == 1.0f && strength("0", x) && x == 0.0f && strength("0.5", x) && x == 0.5f);
    for (const char * e : { "-0.1", "2.1", "nan", "inf", "on", "0.5x" }) CHECK(!strength(e, x) && x == 0.5f);
    // two files: what a layer adds
    {
        const std::vector<float> p = { 1.0f, 2.0f, 0.1f }, m = { 0.5f, -1.0f, 3.0f }, no_v;
        std::vector<float> o(3, 9.0f);
        mix(p, no_v, { 0.3f, 1.0f }, o);
        CHECK(o[0] == 0.3f * 1.0f && o[1] == 0.3f * 2.0f && o[2] == 0.3f * 0.1f);    // to the bit as with one file
        mix(p, m, 2.0f, o);
        CHECK(o[0] == 2.0f && o[1] == 4.0f);                                           // the second at strength 0
        mix(p, m, { 1.0f, 2.0f }, o);
        CHECK(o[0] == 0.0f && o[1] == 4.0f);
        mix(no_v, m, { 1.0f, 1.0f }, o);
        CHECK(o[0] == -0.5f && o[1] == 1.0f && o[2] == -3.0f);
        mix(no_v, no_v, { 1.0f, 1.0f }, o);
        CHECK(o[0] == 0.0f && o[2] == 0.0f);
    }
    // a paused answer goes on only at the strength it was written with
    ds41_hold::Settings a, b;
    CHECK(a == b);
    b.focus = 1.0f;
    CHECK(!(a == b));
    a.focus = { 1.0f, 0.5f };
    CHECK(!(a == b));
    b.focus.b = 0.5f;
    CHECK(a == b);
    // --focus-capture: the cases
    CaptureCase cc;
    CHECK(capture_case("q1\t5,6,7,8,9\t3-4\t0-3\r", cc, err) && cc.name == "q1" && cc.ids.size() == 5 && cc.ids[4] == 9);
    CHECK(cc.ranges.size() == 2 && cc.ranges[0] == std::make_pair(3, 4) && cc.ranges[1] == std::make_pair(0, 3));
    for (const char * s : { "", "q", "q\t1,2,3", "\t1,2,3\t0-1", "q\t1,2,\t0-1", "q\t1,-2,3\t0-1", "q\t1,x\t0-1", "q\t1,2,3\t0-3", "q\t1,2,3\t1-1",
                            "q\t1,2,3\t1", "q\t1,2,3\t-1", "q\t1,2,3\t0-1,2", "q\t1,2,3\t0-1\t", "q\t1,2,99999999999\t0-1" }) CHECK(!capture_case(s, cc, err));
    std::vector<CaptureCase> cs;
    CHECK(capture_cases(put("c.txt", "a\t1,2,3\t0-2\r\n\r\nb\t4,5,6,7,8\t2-4\t0-2\n"), cs, err) && cs.size() == 2 && cs[1].name == "b");
    cs.clear();
    CHECK(!capture_cases(put("c.txt", "\n"), cs, err) && !capture_cases((dir / "none.txt").string(), cs, err));
    // the means, the rows coming in spans that cut through the ranges
    {
        Capture c;
        std::ostringstream o;
        c.open(o, 2, { 3, 5 });
        CHECK(o.str().size() == 4 + 4 * 4);
        CHECK(capture_case("b\t4,5,6,7,8,9\t3-5\t1-3", cc, err));
        auto run = [&](int w, int from) {   // attention row at p: { l, p }; its two streams: { p, 0 } and { 3p, 2l }
            c.begin(cc);
            for (int l : { 3, 4, 5 })
                for (int p = from; p < 6; p += w) {
                    const int n = std::min(w, 6 - p);
                    std::vector<float> a, s;
                    for (int t = p; t < p + n; ++t) {
                        for (int x : { l, t }) a.push_back((float) x);
                        for (int x : { t, 0, 3 * t, 2 * l }) s.push_back((float) x);
                    }
                    CHECK(c.wants(l, p, n) == (l != 4 && p < 5 && p + n > 1));
                    c.attn(l, p, n, a.data());
                    c.state(l, p, n, 2, s.data());
                }
            o.str("");
            return c.end(o, err);
        };
        for (int w = 1; w <= 6; ++w) {
            CHECK(run(w, 0));
            const std::string r = o.str();
            CHECK(r.size() == 4 + 1 + 4 + 2 * (8 + 2 * 2 * 2 * 4));
            std::vector<float> v(8);
            std::memcpy(v.data(), r.data() + 9 + 8, 32);
            CHECK((v == std::vector<float>{ 3, 3.5f, 7, 3, 5, 3.5f, 7, 5 }));    // 3-5: layer 3 attention, state; layer 5
            std::memcpy(v.data(), r.data() + 9 + 8 + 32 + 8, 32);
            CHECK((v == std::vector<float>{ 3, 1.5f, 3, 3, 5, 1.5f, 3, 5 }));    // 1-3
        }
        CHECK(!run(2, 2) && err.find("1 of the 2 tokens from 1 on") != std::string::npos && o.str().empty());   // a missing row
        CHECK(run(2, 0));
        const std::vector<float> two(4);
        c.attn(3, 1, 2, two.data());
        CHECK(!c.end(o, err));                                                                                  // one twice
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("%s\n", bad ? "test_ds41_focus: FAILED" : "test_ds41_focus: all checks passed");
    return bad ? 1 : 0;
}
