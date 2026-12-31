// STRATA_ARENA_EXCLUSIVE's slot ownership (ds41_arena_excl.hpp) on the CPU, no model: a made-up tier whose slots hold the id
// of the expert whose bytes are in them, driven as ds41_moe.cpp drives the real one - written tokens (hits, admissions with
// the demotion into the vacated slot, drive reads into a victim's slot), prompts that take part or all of the card, the
// refill, two chats in turn.  After every step: no slot with two owners, every mapped slot holds its owner's bytes, no slot
// lost.  And the copies held twice must go, which without the switch they do not.  A call that reads from the drive and evicts
// from the card must not drop the same expert from both, in either order: a pass picks the RAM slots first (gpu_run_n_ex), a
// single row evicts first (gpu_run).
#include "ds41_arena_excl.hpp"

#include <array>
#include <cstdio>
#include <random>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { if (bad++ < 10) std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

struct Tier {
    static constexpr int NX = 96, NR = 30, NV = 12;
    bool on, row;                                     // row: the single-row order
    int size[NX], cap[NR], vcap[NV];
    std::vector<int> ram, card, ram_of, card_of, shrunk_e, shrunk_s;   // slot -> bytes' owner id; expert -> slot
    std::vector<int64_t> last;
    int64_t tick = 0, reads = 0, lost = 0, both = 0;  // evicted without a RAM copy; evicted after giving their RAM slot away
    int nv = NV;
    explicit Tier(bool o, bool one = false) : on(o), row(one), ram(NR), card(NV, -1), ram_of(NX, -1), card_of(NX, -1), last(NX, -1) {
        for (int e = 0; e < NX; ++e) size[e] = e % 3 == 0 ? 8 : 7;   // two blob sizes
        for (int s = 0; s < NR; ++s) { ram[s] = s; ram_of[s] = s; cap[s] = size[s]; }   // the ranked head
        for (int s = 0; s < NV; ++s) vcap[s] = size[s];
        fill_card();
    }
    void fill_card() { for (int s = 0; s < NV; ++s) { card[s] = s; card_of[s] = s; } }
    int twice() const { int n = 0; for (int e = 0; e < NX; ++e) n += ram_of[e] >= 0 && card_of[e] >= 0; return n; }
    std::vector<int32_t> gave, left;                  // this call: gave their RAM slot to a drive read; evicted from the card
    std::vector<std::array<int, 3>> fg, sw;           // expert, victim, its RAM slot; card: new, old, RAM slot for the old or -1
    void token(const std::vector<int>& es) {
        ++tick;
        for (int e : es) last[e] = tick;
        gave.clear(); left.clear(); fg.clear(); sw.clear();
        std::vector<int> miss, file;
        for (int e : es) if (card_of[e] < 0) (ram_of[e] >= 0 ? miss : file).push_back(e);
        if (row) { admit(miss); read(file); } else { read(file); admit(miss); }
        // the maps change at the end of the call, as in the engine: the pass's card first, the single row's RAM slots first
        if (row) { publish(); replace(); } else { replace(); publish(); }
        for (int32_t v : left) { lost += ram_of[v] < 0; both += std::find(gave.begin(), gave.end(), v) != gave.end(); }
        check();
    }
    void read(const std::vector<int>& file) {
        for (int e : file) {
            ++reads;
            auto usable = [&](int32_t v) {
                if (ram_of[v] < 0 || cap[ram_of[v]] < size[e] || last[v] >= tick) return false;
                for (int32_t x : gave) if (x == v) return false;
                if (on) for (int32_t x : left) if (x == v) return false;
                return true;
            };
            int v = on ? ds41_excl::victim(NX, usable, [&](int32_t x) { return card_of[x] >= 0; }, [&](int32_t x) { return last[x]; }) : -1;
            if (v < 0)
                for (int x = 0; x < NX; ++x) if (usable(x) && (v < 0 || last[x] < last[v])) v = x;
            if (v < 0) continue;
            ram[ram_of[v]] = e;                       // the read lands in the slot while v still maps to it
            fg.push_back({ e, v, ram_of[v] });
            gave.push_back(v);
        }
    }
    void admit(const std::vector<int>& miss) {
        int adm = 0;
        for (int e : miss) {
            if (adm++ > 1) continue;                  // a RAM miss is admitted to the card
            int v = -1;
            for (int x = 0; x < NX; ++x)
                if (card_of[x] >= 0 && size[x] == size[e] && last[x] < tick && std::find(left.begin(), left.end(), x) == left.end() &&
                    (v < 0 || last[x] < last[v])) v = x;
            if (v < 0) continue;
            CHECK(ram[ram_of[e]] == e);
            const int cs = card_of[v];
            CHECK(card[cs] == v);
            card[cs] = e;
            const bool ram_copy = ds41_excl::slot_left(v, ram_of[v], gave.data(), on ? (int) gave.size() : 0) >= 0;
            if (!ram_copy) ram[ram_of[e]] = v;        // demoted into e's slot
            sw.push_back({ e, v, ram_copy ? -1 : ram_of[e] });
            left.push_back(v);
        }
    }
    void replace() {
        for (auto& w : sw) {
            card_of[w[0]] = card_of[w[1]]; card_of[w[1]] = -1;
            if (w[2] >= 0) { ram_of[w[0]] = -1; ram_of[w[1]] = w[2]; }
        }
    }
    void publish() {
        for (auto& f : fg) { if (ram_of[f[1]] == f[2]) ram_of[f[1]] = -1; ram_of[f[0]] = f[2]; }
    }
    void shrink(int keep) {                           // a prompt takes the card's slots from `keep` on
        std::vector<int32_t> going;
        for (int s = keep; s < nv; ++s) if (card[s] >= 0) going.push_back(card[s]);
        if (on) {
            auto mv = ds41_excl::write_back(NX, going, [&](int32_t e) { return ram_of[e]; },
                                            [&](int32_t e) { return card_of[e] >= 0 && card_of[e] < keep; },
                                            [&](int32_t e) { return last[e]; }, [&](int32_t e, int32_t s) { return size[e] <= cap[s]; });
            std::vector<char> used(NR, 0);
            for (auto& m : mv) {
                CHECK(!used[m.slot]); used[m.slot] = 1;
                CHECK(ram_of[m.victim] == m.slot && ram_of[m.e] < 0 && card_of[m.e] >= keep);
                for (int32_t g : going) CHECK(m.victim != g);
                ram[m.slot] = card[card_of[m.e]];
                ram_of[m.victim] = -1; ram_of[m.e] = m.slot;
            }
        }
        for (int32_t e : going) { shrunk_e.push_back(e); shrunk_s.push_back(card_of[e]); card[card_of[e]] = -1; card_of[e] = -1; }
        nv = keep;
        check();
    }
    int regrow() {
        int drive = 0;
        nv = NV;
        for (size_t i = 0; i < shrunk_e.size(); ++i) {
            const int e = shrunk_e[i], s = shrunk_s[i];
            CHECK(card_of[e] < 0 && card[s] < 0);
            drive += ram_of[e] < 0;
            card[s] = ram_of[e] >= 0 ? ram[ram_of[e]] : e;
            card_of[e] = s;
        }
        shrunk_e.clear(); shrunk_s.clear();
        check();
        return drive;
    }
    void check() {
        std::vector<int> own(NR, 0), vown(NV, 0);
        int n = 0;
        for (int e = 0; e < NX; ++e) {
            if (ram_of[e] >= 0) { CHECK(++own[ram_of[e]] == 1); CHECK(ram[ram_of[e]] == e); CHECK(size[e] <= cap[ram_of[e]]); ++n; }
            if (card_of[e] >= 0) { CHECK(++vown[card_of[e]] == 1); CHECK(card[card_of[e]] == e); CHECK(card_of[e] < nv); }
        }
        CHECK(n == NR);   // no RAM slot is ever lost
    }
};

/// One call reads x from the drive and admits m to the card; the only expert that can leave the card is v, held twice.
static void same_call(bool on, bool row) {
    Tier t(on, row);
    const int m = 13, x = 40;                         // m: in RAM only; x: on the drive; all of size 7
    std::vector<int> busy;
    for (int e = 0; e < Tier::NV; ++e) if (e != 1) busy.push_back(e);   // every card expert but v = 1
    if (on) for (int e = 0; e < Tier::NV; ++e) t.last[e] = e == 1 ? 0 : -1;
    std::vector<int> es = busy;
    es.push_back(m); es.push_back(x);
    CHECK(t.card_of[1] >= 0 && t.ram_of[1] >= 0 && t.card_of[m] < 0 && t.ram_of[m] >= 0 && t.card_of[x] < 0 && t.ram_of[x] < 0);
    t.token(es);
    CHECK(t.card_of[1] < 0 && t.card_of[m] >= 0 && t.ram_of[x] >= 0);
    if (on) CHECK(t.ram_of[1] >= 0);                  // v left the card and still has a RAM copy
    if (on && !row) CHECK(t.both == 1 && t.ram_of[m] < 0);   // it had given its slot to x, and took m's
}

int main() {
    for (int on = 0; on < 2; ++on) { same_call(on != 0, false); same_call(on != 0, true); }
    int64_t reads[2] = {}, back[2] = {};
    int64_t twice[2] = {}, both = 0;
    for (int on = 0; on < 2; ++on)
        for (int seed = 0; seed < 200; ++seed) {
            std::mt19937 rng(seed);
            Tier t(on != 0, (seed & 1) != 0);
            CHECK(t.twice() == Tier::NV);
            for (int turn = 0; turn < 12; ++turn) {
                const int chat = turn & 1;            // two chats in turn: other favourites
                for (int k = 0; k < 60; ++k) {
                    std::vector<int> es;
                    for (int i = 0; i < 6; ++i) {
                        const int r = (int) (std::min(rng() % 48, rng() % 48));
                        const int e = rng() % 4 ? (r * (chat ? 5 : 7)) % Tier::NX : r;
                        if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
                    }
                    t.token(es);
                }
                twice[on] += t.twice();
                t.shrink((int) (rng() % 3) * 4);      // all of the card, or all but 4 or 8
                if (rng() % 3 == 0 && t.nv > 0) t.shrink(t.nv / 2);   // the batch asked for more
                back[on] += t.regrow();
            }
            reads[on] += t.reads;
            if (on) { CHECK(t.lost == 0); both += t.both; }
        }
    std::printf("held twice after a turn %.1f -> %.1f, drive reads %lld -> %lld, refills from the drive %lld -> %lld\n", twice[0] / 2400.0,
                twice[1] / 2400.0, (long long) reads[0], (long long) reads[1], (long long) back[0], (long long) back[1]);
    CHECK(both > 0);                                  // it does happen
    CHECK(twice[1] * 4 < twice[0]);
    CHECK(reads[1] < reads[0]);
    CHECK(back[1] <= back[0]);
    std::printf(bad ? "%d checks FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
