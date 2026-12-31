// STRATA_LAYER_SCAN's list of arms and its clock (ds41_layerscan.hpp) on the CPU, no model.
#include "ds41_layerscan.hpp"

#include <cstdio>

using namespace ds41_layerscan;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main() {
    std::string e;
    std::vector<Arm> a = parse("none,e,a12,e3+a5,b39,none", 40, e);
    CHECK(e.empty() && a.size() == 45);
    CHECK(a[0].parts.empty() && a[0].name == "none" && a[44].parts.empty());
    CHECK(a[1].name == "e0" && a[40].name == "e39" && a[40].parts.size() == 1 && a[40].parts[0].layer == 39);
    CHECK(a[1].parts[0].experts() && !a[1].parts[0].attention());
    CHECK(a[41].name == "a12" && !a[41].parts[0].experts() && a[41].parts[0].attention() && a[41].parts[0].layer == 12);
    CHECK(a[42].name == "e3+a5" && a[42].parts.size() == 2 && a[42].parts[1].kind == 'a' && a[42].parts[1].layer == 5);
    CHECK(a[43].parts[0].experts() && a[43].parts[0].attention());
    for (const char * w : { "", "none,", ",e1", "x", "e40", "e-1", "e1+", "+e1", "e1+none", "e1x", "e 1", "none+e1", "e00001" }) {
        std::string x;
        CHECK(parse(w, 40, x).empty() && !x.empty());
    }

    a = parse("none,e1,e2,e3,none", 40, e);
    CHECK(next(a, 0, 10, 10, 0) == 1 && next(a, 3, 1e9, 10, 0) == 4 && next(a, 4, 0, 0, 0) == -1);   // no limit
    CHECK(next(a, 0, 10, 10, 30) == 1);     // e1 and the last none fit exactly
    CHECK(next(a, 1, 20, 10, 30) == 4);     // e2 would not leave room for it
    CHECK(next(a, 3, 100, 10, 30) == 4);    // the check always runs
    CHECK(next(a, 4, 100, 10, 30) == -1);
    a = parse("none,e1,e2", 40, e);
    CHECK(next(a, 0, 10, 10, 20) == 1 && next(a, 0, 11, 10, 20) == -1);
    CHECK(next(a, 1, 20, 10, 30) == 2 && next(a, 1, 21, 10, 30) == -1);
    a = parse("e1", 40, e);
    CHECK(a.size() == 1 && next(a, 0, 1, 1, 0) == -1);
    std::printf("test_ds41_layerscan: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
