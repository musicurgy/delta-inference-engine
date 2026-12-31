#pragma once
// Enforced structured output (GEN key grammar=<base64>): a reply is held to a JSON schema, and a strict tool's call to its
// parameters, while it is written.  CPU only, header only, no dependencies; test_ds41_grammar runs it without a model.
//
// The server (serve/json_grammar.py) compiles the schema into a flat table; this file holds
//   Program   that table, every index checked on the way in
//   Vocab     the tokens' bytes, a depth-first token trie with skip links, and bit sets for plain text inside a string
//   Matcher   a byte-level pushdown matcher: a State is a few threads (anyOf), each a small frame + its interned parents
//   Reply     what the serve loop calls: the state per position of a verify pass, the masks, thinking on / off
// Exactness with speculative drafting: the mask is written into the logits row (-inf) before anything samples from it, so
// the accept rule and the residual draw work on the masked target p'.  A draft that breaks the grammar cuts the pass in
// front of it (plan()), and its position is then resolved as a REJECTION of that draft on the last verified row - never
// as a fresh draw: the cut looked at the draft's own value.
// Schemas come from clients, so the work is bounded, counted in steps (not in ms: the same request then ends the same way
// on a busy PC).  A reply that would need more than kMaxThreads threads, kMaskSteps for one mask or kReplySteps beyond the
// usual (and kTokenSteps a token) goes on without its grammar (Reply::off, one log line), and the server's check of the finished reply decides.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace ds41_grammar {

constexpr int kMaxDepth = 64;          // open objects and arrays
constexpr int kMaxThreads = 64;        // anyOf branches alive at once
constexpr long kMaskSteps = 60000;     // one mask or one token
constexpr long kUsualSteps = 3000;     // ... of which this much is usual and not counted for the reply
constexpr long kReplySteps = 1200000;  // one reply, beyond the usual (a step is 10-25 ns)
constexpr long kTokenSteps = 12000;    // ... and what every written token gives back (0.1-0.3 ms): a long reply may cost more
constexpr size_t kMaxKept = 1 << 20;    // values and names a reply keeps (64 bytes each): none is dropped before its end
constexpr int kMaxProps = 128;
constexpr int kMaxKey = 512;           // characters of a key the schema does not name

struct Bits128 {
    uint64_t w[2] = { 0, 0 };
    bool get(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
    void set(int i) { w[i >> 6] |= 1ull << (i & 63); }
};
// is a bit of [lo, hi) clear in `used`?
inline bool any_clear(const uint64_t * used, int lo, int hi) {
    for (int i = lo; i < hi;) {
        const int wi = i >> 6, b = i & 63, n = std::min(64 - b, hi - i);
        const uint64_t m = (n == 64 ? ~0ull : ((1ull << n) - 1)) << b;
        if ((used[wi] & m) != m) return true;
        i += n;
    }
    return false;
}

inline int low_bit(uint64_t w) {
#ifdef _MSC_VER
    unsigned long i;
    _BitScanForward64(&i, w);
    return (int) i;
#else
    return __builtin_ctzll(w);
#endif
}
inline int bits_in(uint64_t w) {
    w -= (w >> 1) & 0x5555555555555555ull;
    w = (w & 0x3333333333333333ull) + ((w >> 2) & 0x3333333333333333ull);
    return (int) ((((w + (w >> 4)) & 0x0F0F0F0F0F0F0F0Full) * 0x0101010101010101ull) >> 56);
}

// ---- a trie of literal byte strings; each node covers the range [lo, hi) of the sorted strings below it
struct LitTrie {
    struct Node { int32_t child = -1, next = -1, term = -1, lo = 0, hi = 0; uint8_t byte = 0; };
    std::vector<Node> n;
    std::vector<int> order;            // sorted position -> the caller's index

    bool build(const std::vector<std::string> & s) {
        order.resize(s.size());
        for (size_t i = 0; i < s.size(); ++i) order[i] = (int) i;
        std::sort(order.begin(), order.end(), [&](int x, int y) { return s[(size_t) x] < s[(size_t) y]; });
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i].empty()) return false;
            if (i && s[(size_t) order[i - 1]] == s[(size_t) order[i]]) return false;
        }
        n.assign(1, Node());
        n[0].hi = (int) s.size();
        // breadth first (no recursion: a literal may be long)
        std::vector<std::pair<int, int>> todo { { 0, 0 } };   // node, depth
        for (size_t t = 0; t < todo.size(); ++t) {
            const int at = todo[t].first, d = todo[t].second;
            int lo = n[(size_t) at].lo;
            const int hi = n[(size_t) at].hi;
            if (lo < hi && (int) s[(size_t) order[(size_t) lo]].size() == d) n[(size_t) at].term = lo++;
            int last = -1;
            while (lo < hi) {
                const uint8_t b = (uint8_t) s[(size_t) order[(size_t) lo]][(size_t) d];
                int e = lo + 1;
                while (e < hi && (uint8_t) s[(size_t) order[(size_t) e]][(size_t) d] == b) ++e;
                Node c;
                c.byte = b; c.lo = lo; c.hi = e;
                const int id = (int) n.size();
                n.push_back(c);
                if (last < 0) n[(size_t) at].child = id; else n[(size_t) last].next = id;
                last = id;
                todo.push_back({ id, d + 1 });
                lo = e;
            }
        }
        return true;
    }
    int child(int at, uint8_t b) const {
        for (int c = n[(size_t) at].child; c >= 0; c = n[(size_t) c].next) if (n[(size_t) c].byte == b) return c;
        return -1;
    }
    bool leaf(int at) const { return n[(size_t) at].child < 0; }
    int term(int at) const { return n[(size_t) at].term; }
};

// ---- the compiled schema
struct Program {
    struct Str { int min = 0, max = -1; };
    struct Num { int kind = 0; int64_t ilo = 0, ihi = 0; double dlo = 0, dhi = 0; bool xlo = false, xhi = false; };
    // kinds: 0 any integer, 1 any number, 2 integer in [ilo, ihi], 3 number in [dlo, dhi]
    struct Val { int node = -1, raw = -1, json = -1; };
    struct Keys { LitTrie t; Bits128 req, forbid; std::vector<Val> val; };   // val: by sorted position
    struct Obj { Keys key, raw; Val more; int max_h = 0; };
    struct Arr { int min = 0, max = -1; std::vector<int> prefix; int items = -1; };
    struct Alt { char t = 0; int i = 0, h = 0; };
    struct Node { int h = 0; std::vector<Alt> alt; };
    struct Tool { std::string name; int node = -1; };

    std::vector<Str> strs;
    std::vector<Num> nums;
    std::vector<LitTrie> lits;
    std::vector<Obj> objs;
    std::vector<Arr> arrs;
    std::vector<Node> nodes;
    std::vector<std::vector<Alt>> raws;
    std::vector<Tool> tools;
    int root = -1;                     // the reply's JSON value, or -1
    bool calls = false, free = false;  // with root: text with a call may stand in its place; free: text, only tools are held
    std::string calls_open, invoke_open, param_close;
    LitTrie names, body, isstr, pclose;   // body: 0 a parameter's opening, 1 the call's end; isstr: 0 true, 1 false
    int commit = 0;                    // param_close: past this many bytes a raw text has ended
    std::vector<int> pend;             // code points of param_close[0, i)

    static bool unhex(const std::string & h, std::string & out) {
        auto v = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
        out.clear();
        if (h == "-") return true;     // an empty string
        if (h.size() % 2) return false;
        for (size_t i = 0; i < h.size(); i += 2) {
            const int a = v(h[i]), b = v(h[i + 1]);
            if (a < 0 || b < 0) return false;
            out.push_back((char) (a * 16 + b));
        }
        return true;
    }
    static bool unbase64(const std::string & s, std::string & out) {
        auto v = [](char c) {
            return c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52
                 : c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1;
        };
        out.clear();
        uint32_t acc = 0;
        int bits = 0;
        for (char c : s) {
            if (c == '=') break;
            const int x = v(c);
            if (x < 0) return false;
            acc = (acc << 6) | (uint32_t) x;
            if ((bits += 6) >= 8) { bits -= 8; out.push_back((char) ((acc >> bits) & 0xFF)); }
        }
        return true;
    }

    // the text form: whitespace-separated words, strings in hex; see serve/json_grammar.py (_emit)
    bool parse(const std::string & text, std::string & err) {
        size_t at = 0;
        bool ok = true;
        auto word = [&]() -> std::string {
            while (at < text.size() && (text[at] == ' ' || text[at] == '\n')) ++at;
            const size_t b = at;
            while (at < text.size() && text[at] != ' ' && text[at] != '\n') ++at;
            if (b == at) ok = false;
            return text.substr(b, at - b);
        };
        auto num = [&](int64_t lo, int64_t hi) -> int64_t {
            const std::string w = word();
            char * e = nullptr;
            const long long v = std::strtoll(w.c_str(), &e, 10);
            if (w.empty() || *e || v < lo || v > hi) { ok = false; return lo; }
            return v;
        };
        auto real = [&]() -> double {
            const std::string w = word();
            char * e = nullptr;
            const double v = std::strtod(w.c_str(), &e);
            if (w.empty() || *e || !std::isfinite(v)) { ok = false; return 0; }
            return v;
        };
        auto str = [&]() { std::string s; if (!unhex(word(), s)) ok = false; return s; };
        auto want = [&](const char * w) { if (word() != w) ok = false; return ok; };
        auto count = [&](int64_t hi) { return (size_t) num(0, hi); };
        constexpr int64_t kI = 1000000000;
        auto fail = [&](const char * what) { err = std::string("bad grammar table (") + what + ")"; return false; };

        if (!want("G1") || !want("strs")) return fail("head");
        strs.resize(count(1 << 16));
        for (auto & s : strs) { s.min = (int) num(0, kI); s.max = (int) num(-1, kI); if (s.max >= 0 && s.max < s.min) ok = false; if (!ok) return fail("strs"); }
        if (!want("nums")) return fail("nums");
        nums.resize(count(1 << 16));
        for (auto & x : nums) {
            x.kind = (int) num(0, 3);
            constexpr int64_t k18 = 999999999999999999ll;
            if (x.kind == 2) { x.ilo = num(-k18, k18); x.ihi = num(-k18, k18); if (x.ilo > x.ihi) ok = false; }
            if (x.kind == 3) { x.dlo = real(); x.dhi = real(); x.xlo = num(0, 1) != 0; x.xhi = num(0, 1) != 0; }
            if (!ok) return fail("nums");
        }
        if (!want("lits")) return fail("lits");
        lits.resize(count(1 << 16));
        for (auto & l : lits) {
            std::vector<std::string> v(count(1 << 16));
            for (auto & s : v) { s = str(); if (!ok) break; }
            if (!ok || v.empty() || !l.build(v)) return fail("lits");
        }
        auto val = [&]() { Val v; v.node = (int) num(-1, kI); v.raw = (int) num(-1, kI); v.json = (int) num(-1, kI); return v; };
        if (!want("objs")) return fail("objs");
        objs.resize(count(1 << 16));
        for (auto & o : objs) {
            const size_t np = count(kMaxProps);
            std::vector<std::string> kj(np), kr(np);
            std::vector<int> rq(np);
            std::vector<Val> vs(np);
            for (size_t i = 0; i < np && ok; ++i) { kj[i] = str(); kr[i] = str(); rq[i] = (int) num(0, 1); vs[i] = val(); }
            o.more = val();
            if (!ok) return fail("objs");
            auto keys = [&](Keys & k, std::vector<std::string> & names_, bool raw_) {
                // an empty key ("" is a legal one) cannot be a trie entry: its closing quote is part of every entry
                for (auto & s : names_) s.push_back('"');
                if (np && !k.t.build(names_)) return false;
                if (!np) { k.t.n.assign(1, LitTrie::Node()); }
                k.val.resize(np);
                for (size_t i = 0; i < np; ++i) {
                    const int src = k.t.order[i];
                    k.val[i] = vs[(size_t) src];
                    const bool none = raw_ ? k.val[i].raw < 0 && k.val[i].json < 0 : k.val[i].node < 0;
                    if (none) { k.forbid.set((int) i); if (rq[(size_t) src]) return false; }
                    if (rq[(size_t) src]) k.req.set((int) i);
                }
                return true;
            };
            if (!keys(o.key, kj, false)) return fail("objs");
            // a tool's parameters only: a plain object has no raw forms, its raw key set is then never entered
            bool any_raw = false;
            for (const Val & v : vs) any_raw |= v.raw >= 0 || v.json >= 0;
            any_raw |= o.more.raw >= 0 || o.more.json >= 0;
            if (any_raw && !keys(o.raw, kr, true)) return fail("objs");
            if (!any_raw) o.raw.t.n.assign(1, LitTrie::Node());
        }
        if (!want("arrs")) return fail("arrs");
        arrs.resize(count(1 << 16));
        for (auto & x : arrs) {
            x.min = (int) num(0, kI); x.max = (int) num(-1, kI);
            x.prefix.resize(count(4096));
            for (int & p : x.prefix) p = (int) num(0, kI);
            x.items = (int) num(-1, kI);
            if (!ok || (x.max >= 0 && x.max < x.min)) return fail("arrs");
        }
        auto alts = [&](std::vector<Alt> & v) {
            v.resize(count(1024));
            for (Alt & x : v) {
                const std::string t = word();
                x.t = t.size() == 1 ? t[0] : 0;
                x.i = (int) num(0, kI);
                x.h = (int) num(0, kMaxDepth);
                const size_t n = x.t == 'S' ? strs.size() : x.t == 'N' ? nums.size() : x.t == 'L' ? lits.size()
                               : x.t == 'O' ? objs.size() : x.t == 'A' ? arrs.size() : 0;
                if ((size_t) x.i >= n) ok = false;
                if (!ok) return;
            }
        };
        if (!want("nodes")) return fail("nodes");
        nodes.resize(count(1 << 16));
        for (auto & n : nodes) { n.h = (int) num(0, kMaxDepth); alts(n.alt); if (!ok || n.alt.empty()) return fail("nodes"); }
        if (!want("raws")) return fail("raws");
        raws.resize(count(1 << 16));
        for (auto & r : raws) {
            alts(r);
            for (const Alt & x : r) if (x.t != 'S' && x.t != 'L') ok = false;
            if (!ok || r.empty()) return fail("raws");
        }
        if (!want("root")) return fail("root");
        root = (int) num(-1, (int64_t) nodes.size() - 1);
        calls = num(0, 1) != 0;
        free = num(0, 1) != 0;
        if (!want("tools")) return fail("tools");
        tools.resize(count(4096));
        for (auto & t : tools) { t.name = str(); t.node = (int) num(-1, (int64_t) nodes.size() - 1); if (!ok) return fail("tools"); }
        if (!want("dsml")) return fail("dsml");
        std::string name_close, param_open, str_true, str_false, invoke_close;
        calls_open = str(); invoke_open = str(); name_close = str(); param_open = str(); str_true = str(); str_false = str();
        param_close = str(); invoke_close = str();
        commit = (int) num(0, 1024);
        if (!want("end")) return fail("dsml");
        if (root < 0 && !free) return fail("root");
        auto okn = [&](int i) { return i >= -1 && i < (int) nodes.size(); };
        auto okr = [&](int i) { return i >= -1 && i < (int) raws.size(); };
        for (auto & o : objs) {
            auto chk = [&](const Val & v) {
                if (!okn(v.node) || !okr(v.raw) || !okn(v.json)) return false;
                if (v.node >= 0) o.max_h = std::max(o.max_h, nodes[(size_t) v.node].h);
                if (v.json >= 0) o.max_h = std::max(o.max_h, nodes[(size_t) v.json].h);
                return true;
            };
            for (const Val & v : o.key.val) if (!chk(v)) return fail("objs");
            if (!chk(o.more)) return fail("objs");
        }
        for (auto & x : arrs) {
            for (int p : x.prefix) if (p < 0 || !okn(p)) return fail("arrs");
            if (!okn(x.items)) return fail("arrs");
        }
        if (calls || !tools.empty()) {
            if (calls_open.empty() || invoke_open.empty() || param_close.empty() || commit < 1 || commit >= (int) param_close.size())
                return fail("dsml");
            // the plain restart of a partial match (advance) needs a first byte that does not come again
            for (const std::string * s : { &invoke_open, &param_close })
                if (s->find((*s)[0], 1) != std::string::npos) return fail("dsml");
            std::vector<std::string> nm;
            for (const auto & t : tools) nm.push_back(t.name + name_close);
            if (!nm.empty() && !names.build(nm)) return fail("tools");
            if (!body.build({ param_open, invoke_close }) || !isstr.build({ str_true, str_false }) || !pclose.build({ param_close }))
                return fail("dsml");
            pend.assign(param_close.size() + 1, 0);
            for (size_t i = 0; i < param_close.size(); ++i) pend[i + 1] = pend[i] + (((uint8_t) param_close[i] & 0xC0) != 0x80);
        }
        return true;
    }
};

// ---- UTF-8, one byte at a time: 0 = between characters; -1 = not UTF-8 (overlong forms and surrogates included)
inline int utf8_next(int s, uint8_t b) {
    switch (s) {
        case 0:
            if (b < 0x80) return 0;
            if (b >= 0xC2 && b <= 0xDF) return 1;
            if (b == 0xE0) return 4;
            if (b == 0xED) return 5;
            if (b >= 0xE1 && b <= 0xEF) return 2;
            if (b == 0xF0) return 6;
            if (b >= 0xF1 && b <= 0xF3) return 3;
            if (b == 0xF4) return 7;
            return -1;
        case 1: return b >= 0x80 && b <= 0xBF ? 0 : -1;
        case 2: return b >= 0x80 && b <= 0xBF ? 1 : -1;
        case 3: return b >= 0x80 && b <= 0xBF ? 2 : -1;
        case 4: return b >= 0xA0 && b <= 0xBF ? 1 : -1;
        case 5: return b >= 0x80 && b <= 0x9F ? 1 : -1;
        case 6: return b >= 0x90 && b <= 0xBF ? 2 : -1;
        case 7: return b >= 0x80 && b <= 0x8F ? 2 : -1;
        default: return -1;
    }
}

using Bits = std::vector<uint64_t>;

// ---- the vocabulary
struct Vocab {
    enum Kind : uint8_t { TEXT = 0, MARKER = 1, CONTROL = 2 };
    // the token trie, depth first: a node whose byte the matcher refuses is left with one jump
    struct Trie {
        struct Node { uint8_t byte; uint16_t depth; int32_t end, tok; };   // end: the first node after this subtree
        std::vector<Node> n;
        std::vector<int> same;         // token -> the next token with the same bytes, -1 = none
        void build(const std::vector<std::string> & b, std::vector<int> ids, int nv) {
            std::sort(ids.begin(), ids.end(), [&](int x, int y) { return b[(size_t) x] < b[(size_t) y]; });
            same.assign((size_t) nv, -1);
            n.clear();
            std::vector<int> open;     // the nodes on the path
            const std::string * prev = nullptr;
            for (int id : ids) {
                const std::string & s = b[(size_t) id];
                size_t l = 0;
                if (prev) while (l < s.size() && l < prev->size() && s[l] == (*prev)[l]) ++l;
                while (open.size() > l) { n[(size_t) open.back()].end = (int) n.size(); open.pop_back(); }
                for (size_t d = l; d < s.size(); ++d) {
                    open.push_back((int) n.size());
                    n.push_back({ (uint8_t) s[d], (uint16_t) d, 0, -1 });
                }
                Node & last = n[(size_t) open.back()];
                same[(size_t) id] = last.tok;
                last.tok = id;
                prev = &s;
            }
            while (!open.empty()) { n[(size_t) open.back()].end = (int) n.size(); open.pop_back(); }
        }
    };
    // tokens that are plain text of a kind, by how many characters they add
    struct Plain {
        static constexpr int kCum = 32;
        Bits all, cum[kCum];
        std::vector<std::pair<int, int>> more;   // (characters, token) from kCum on
        int most = 0;
        void build(const std::vector<std::pair<int, int>> & v, size_t words) {
            all.assign(words, 0);
            for (auto & c : cum) c.assign(words, 0);
            for (const auto & p : v) {
                all[(size_t) p.second >> 6] |= 1ull << (p.second & 63);
                most = std::max(most, p.first);
                if (p.first >= kCum) more.push_back(p);
                for (int c = p.first; c < kCum; ++c) cum[c][(size_t) p.second >> 6] |= 1ull << (p.second & 63);
            }
        }
        void add(Bits & out, int left) const {   // left < 0: no limit
            const Bits & s = left < 0 || left >= most ? all : cum[std::min(left, kCum - 1)];
            for (size_t i = 0; i < out.size(); ++i) out[i] |= s[i];
            if (left >= kCum && left < most)
                for (const auto & p : more) if (p.first <= left) out[(size_t) p.second >> 6] |= 1ull << (p.second & 63);
        }
    };

    int nv = 0, marker = -1, longest = 0;   // longest: a text token's bytes
    std::vector<std::string> bytes;
    std::vector<uint8_t> kind;
    Trie all, quote, angle;            // every text token; those with a quote or a backslash; those with a tag's bytes
    Plain json, raw;                   // plain inside a JSON string; plain inside a raw text parameter
    Plain esc, hexd;                   // plain after its first byte, which ends an escape: one of / b f n r t; a hex digit
    Trie uni;                          // u and a hex digit, no quote: the tokens \uXXXX goes on with
    // a reply that may also be text with a call: the tokens of text after white space (by that white space), and the trie
    // of the others (white space alone, or { or ` first)
    std::vector<std::pair<std::string, std::vector<int>>> text_after;
    Bits text_at_once;
    Trie lead;
    Bits quote_set;
    size_t words() const { return ((size_t) nv + 63) / 64; }

    // a GPT-2 style vocabulary's spelling of the 256 bytes: code point -> byte
    static const std::unordered_map<uint32_t, uint8_t> & byte_map() {
        static const std::unordered_map<uint32_t, uint8_t> m = [] {
            std::unordered_map<uint32_t, uint8_t> r;
            uint32_t extra = 256;
            for (int b = 0; b < 256; ++b) {
                const bool same = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
                r[same ? (uint32_t) b : extra++] = (uint8_t) b;
            }
            return r;
        }();
        return m;
    }
    static bool unspell(const std::string & s, std::string & out) {
        out.clear();
        for (size_t i = 0; i < s.size();) {
            const uint8_t c = (uint8_t) s[i];
            const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
            if (i + (size_t) n > s.size()) return false;
            uint32_t cp = n == 1 ? c : c & (0xFF >> (n + 1));
            for (int k = 1; k < n; ++k) cp = (cp << 6) | ((uint8_t) s[i + (size_t) k] & 0x3F);
            const auto it = byte_map().find(cp);
            if (it == byte_map().end()) return false;
            out.push_back((char) it->second);
            i += (size_t) n;
        }
        return true;
    }

    // tokens as the GGUF spells them, with its token types (1 text, 6 a byte, others control / added tokens)
    void from_gguf(const std::vector<std::string> & toks, const std::vector<int> & type, int n_vocab, const std::string & dsml) {
        std::vector<std::string> b(toks.size());
        std::vector<uint8_t> k(toks.size(), CONTROL);
        for (size_t i = 0; i < toks.size(); ++i) {
            const int t = i < type.size() ? type[i] : 1;
            if (t == 6 && toks[i].size() == 6 && toks[i].compare(0, 3, "<0x") == 0) {
                b[i] = std::string(1, (char) std::strtol(toks[i].substr(3, 2).c_str(), nullptr, 16));
                k[i] = TEXT;
            } else if (t == 1 && unspell(toks[i], b[i])) k[i] = TEXT;
            else b[i] = toks[i];
            if (b[i].empty()) k[i] = CONTROL;
            if (!dsml.empty() && toks[i] == dsml) { k[i] = MARKER; b[i] = toks[i]; }
        }
        build(std::move(b), std::move(k), n_vocab);
    }
    void build(std::vector<std::string> b, std::vector<uint8_t> k, int n_vocab) {
        nv = n_vocab;
        bytes = std::move(b);
        kind = std::move(k);
        bytes.resize((size_t) nv);
        kind.resize((size_t) nv, CONTROL);
        marker = -1;
        longest = 0;
        quote_set.assign(words(), 0);
        std::vector<int> ia, iq, ig, iu, il;
        std::vector<std::pair<int, int>> pj, pr, pe, ph;
        text_after.clear();
        text_at_once.assign(words(), 0);
        std::unordered_map<std::string, size_t> after;
        auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
        for (int i = 0; i < nv; ++i) {
            const std::string & s = bytes[(size_t) i];
            if (kind[(size_t) i] == MARKER) marker = i;
            if (kind[(size_t) i] != TEXT || s.empty() || s.size() > 60000) continue;
            ia.push_back(i);
            longest = std::max(longest, (int) s.size());
            int u = 0, cps = 0;
            bool plain = true, q = false, plain_r = true, tag = false;
            for (char ch : s) {
                const uint8_t c = (uint8_t) ch;
                tag |= c == '<' || c == 0xEF;
                if (c < 0x20 && c != '\n' && c != '\t' && c != '\r') plain_r = false;
                if (plain && (c == '"' || c == '\\' || c < 0x20)) { q = u == 0 && c >= 0x20; plain = false; }
                if (u >= 0) { cps += u == 0; u = utf8_next(u, c); }
                if (u < 0) { plain_r = false; if (plain) { plain = false; q = false; } }
            }
            if (plain) pj.push_back({ cps, i });
            if (plain && std::strchr("/bfnrt", s[0])) pe.push_back({ cps - 1, i });
            if (plain && hex(s[0])) ph.push_back({ cps - 1, i });
            if (plain && s[0] == 'u' && (s.size() == 1 || hex(s[1]))) iu.push_back(i);
            const size_t ws = std::min(s.find_first_not_of(" \t\n"), s.size());
            if (ws == s.size() || s[ws] == '{' || s[ws] == '`') il.push_back(i);
            else if (ws == 0) text_at_once[(size_t) i >> 6] |= 1ull << (i & 63);
            else {
                const auto at = after.emplace(s.substr(0, ws), text_after.size());
                if (at.second) text_after.push_back({ s.substr(0, ws), {} });
                text_after[at.first->second].second.push_back(i);
            }
            if (q) { iq.push_back(i); quote_set[(size_t) i >> 6] |= 1ull << (i & 63); }
            if (tag) ig.push_back(i); else if (plain_r) pr.push_back({ cps, i });
        }
        all.build(bytes, ia, nv);
        quote.build(bytes, iq, nv);
        angle.build(bytes, ig, nv);
        uni.build(bytes, iu, nv);
        lead.build(bytes, il, nv);
        esc.build(pe, words());
        hexd.build(ph, words());
        json.build(pj, words());
        raw.build(pr, words());
    }
};

// ---- the matcher
enum Kind : uint8_t { ROOT, FREE, NAME, CALL, OBJ, ARR, STR, NUM, LIT, RAW };

struct Frame {
    uint64_t m0 = 0, m1 = 0, h = 0;    // OBJ / CALL: used keys, the hash of the key being written; NUM: m0 = the digits
    int32_t a = 0, b = 0, c = 0, i = 0, x = -1, parent = -1;
    uint8_t kind = 0, ph = 0, u8 = 0, neg = 0, nl = 0, bl = 0, depth = 0, pad = 0;
    bool operator==(const Frame & o) const { return std::memcmp(this, &o, sizeof(Frame)) == 0; }
};
static_assert(sizeof(Frame) == 56, "Frame has padding: operator== and the hash read every byte");

using Threads = std::vector<Frame>;

class Matcher {
  public:
    const Program * p = nullptr;
    const Vocab * v = nullptr;
    // `same`: the program and the vocabulary of the call before (their masks still hold)
    void bind(const Program * prog, const Vocab * voc, bool same) {
        p = prog; v = voc;
        clear();
        if (!same) cache_.clear();
        hits = misses = 0;
        steps = spent = 0;
        full = false;
    }
    void clear() { arena_.clear(); ahash_.clear(); keys_.clear(); }

    struct Mark { size_t arena = 0, keys = 0; };
    Mark mark() const { return { arena_.size(), keys_.size() }; }
    void rewind(const Mark & m) { arena_.resize(m.arena); ahash_.resize(m.arena); keys_.resize(m.keys); }

    Threads start() const {
        Frame f;
        f.kind = p->root >= 0 ? ROOT : FREE;
        return { f };
    }
    // one byte: the threads that take it (none: the byte is refused)
    void byte(const Threads & in, uint8_t b, Threads & out) {
        out.clear();
        for (const Frame & f : in) {
            const size_t had = out.size();
            ++steps;
            advance(f, b, out);
            if (out.size() > 1 && !merge(out, had)) { full = true; return; }
        }
    }
    bool full = false;                 // byte(): more than kMaxThreads threads.  The state is not usable then
    long steps = 0, spent = 0;         // of the mask or token under way; of the reply beyond the usual
    long last = 0;                     // of the mask or token before (tests)
    size_t most_kept = kMaxKept;       // (tests lower it)
    bool over() const { return full || steps > kMaskSteps || spent > kReplySteps || arena_.size() > most_kept || keys_.size() > most_kept; }
    void begin() { steps = 0; full = false; }
    void charge() { spent += std::max(0l, steps - kUsualSteps); last = steps; steps = 0; full = false; }
    void written(int tokens) { spent = std::max(0l, spent - kTokenSteps * tokens); }
    // may the reply end here?
    static bool done(const Threads & t) {
        for (const Frame & f : t) if ((f.kind == ROOT && f.ph == 1) || f.kind == FREE) return true;
        return false;
    }
    // one token.  A control token ends every thread but free text.  (over(): it took too much, and the answer is none)
    bool token(const Threads & in, int tok, Threads & out) {
        out.clear();
        if (tok < 0 || tok >= v->nv) return false;
        const uint8_t k = v->kind[(size_t) tok];
        if (k == Vocab::CONTROL) {
            for (Frame f : in) if (f.kind == FREE) { f.b = 0; out.push_back(f); }
            return !out.empty();
        }
        Threads cur, nxt;
        if (k == Vocab::MARKER) { for (const Frame & f : in) if (marker_ok(f)) cur.push_back(f); }
        else cur = in;
        for (char c : v->bytes[(size_t) tok]) {
            byte(cur, (uint8_t) c, nxt);
            cur.swap(nxt);
            if (cur.empty() || over()) return false;
        }
        out.swap(cur);
        return !out.empty();
    }
    // the tokens allowed next, one bit each; nullptr: it took too much (kMaskSteps).  Stop tokens are the caller's (done()).
    // A token that would need too many threads is allowed: taking it is what ends the grammar
    const Bits * mask(const Threads & t0) {
        begin();
        Threads t = t0;
        for (Frame & f : t) same_mask(f);
        last = 0;
        uint64_t key = 0x9E3779B97F4A7C15ull;
        for (const Frame & f : t) key = mix(key, hash(f));
        const auto it = cache_.find(key);
        if (it != cache_.end()) { ++hits; return &it->second; }
        ++misses;
        if (cache_.size() >= 512) cache_.clear();   // 512 x 16 KB
        Bits & out = cache_[key];
        out.assign(v->words(), 0);
        const Mark m = mark();
        for (const Frame & f : t) { if (over()) break; mask_one(f, out); }
        rewind(m);
        const bool much = over();
        charge();
        if (much) { cache_.erase(key); return nullptr; }
        return &out;
    }
    long hits = 0, misses = 0;

  private:
    struct SeenKey { uint64_t h, sum; int32_t prev; };
    std::vector<Frame> arena_;
    std::vector<uint64_t> ahash_;
    std::vector<SeenKey> keys_;        // the names an object has used that its schema does not declare
    std::unordered_map<uint64_t, Bits> cache_;
    std::vector<Threads> path_;
    // the names of one object, looked up by hash: a mask asks at every token that can end a name, so walking the chain each
    // time used up kReplySteps in an object of some 120 names.  The chain's sum says which names the set holds
    std::unordered_set<uint64_t> named_;
    uint64_t named_sum_ = 0;
    bool named(int x, uint64_t h) {
        ++steps;
        const uint64_t sum = keys_[(size_t) x].sum;
        if (named_sum_ != sum) {
            named_.clear();
            for (; x >= 0; x = keys_[(size_t) x].prev, ++steps) named_.insert(keys_[(size_t) x].h);
            named_sum_ = sum;
        }
        return named_.count(h) != 0;
    }

    static uint64_t mix(uint64_t h, uint64_t x) {
        h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29; h *= 0x94D049BB133111EBull;
        return h ^ (h >> 32);
    }
    uint64_t hash(const Frame & f) const {
        uint64_t w[7];
        Frame g = f;
        const uint64_t up = f.parent >= 0 ? ahash_[(size_t) f.parent] : 1;
        const uint64_t seen = f.x >= 0 ? keys_[(size_t) f.x].sum : 2;
        g.parent = 0; g.x = 0;
        std::memcpy(w, &g, sizeof g);
        uint64_t h = mix(up, seen);
        for (uint64_t x : w) h = mix(h, x);
        return h;
    }
    int intern(const Frame & f) {
        ahash_.push_back(hash(f));
        arena_.push_back(f);
        return (int) arena_.size() - 1;
    }
    // t[had..) into t[0..had), which has no thread twice.  False: too many
    bool merge(Threads & t, size_t had) {
        size_t n = had;
        for (size_t j = had; j < t.size(); ++j) {
            size_t i = 0;
            while (i < n && !(t[i] == t[j])) ++i;
            steps += (long) (n >> 3);
            if (i < n) continue;
            if (n >= (size_t) kMaxThreads) return false;
            if (n != j) t[n] = t[j];
            ++n;
        }
        t.resize(n);
        return true;
    }
    // the characters written so far do not matter for the mask while both limits are far: one count for all of them, so the
    // mask comes from the cache
    void same_mask(Frame & f) const {
        if (f.kind != STR && f.kind != RAW) return;
        const Program::Str & s = p->strs[(size_t) f.a];
        const int tag = f.kind == RAW ? (int) p->param_close.size() : 0;
        if (s.max >= 0 && f.b >= s.min + tag && f.b <= s.max - v->longest - tag) f.b = s.min + tag;
    }
    bool marker_ok(const Frame & f) const {
        // the ｜DSML｜ token: only where a tag's own bytes are due, never as text
        switch (f.kind) {
            case FREE: return true;
            case CALL: return f.ph == 1 || f.ph == 4;
            case LIT:  return true;    // (a raw enum value is followed by its closing tag)
            case RAW:  return f.i == 2;
            default:   return false;
        }
    }

    // ---- whitespace between a document's parts: one space, or up to two line ends and an indent
    static bool ws(Frame & f, uint8_t b) {
        if (b == '\n') { if (f.bl || f.nl >= 2) return false; ++f.nl; return true; }
        if (b != ' ' && b != '\t') return false;
        if (!f.nl) { if (b != ' ' || f.bl) return false; f.bl = 1; return true; }
        if (f.bl >= std::min(250, 8 * (int) f.depth + 2)) return false;
        ++f.bl;
        return true;
    }
    static bool isws(uint8_t b) { return b == ' ' || b == '\t' || b == '\n'; }

    bool fits(int node, int depth) const { return node >= 0 && depth + p->nodes[(size_t) node].h <= kMaxDepth; }

    // ---- values
    void open(const std::vector<Program::Alt> & alts, const Frame & parent, uint8_t b, Threads & out) {
        int up = -1;
        steps += (long) (alts.size() >> 2);
        for (const auto & x : alts) {
            if (parent.depth + x.h > kMaxDepth) continue;
            Frame f;
            f.a = x.i;
            f.depth = parent.depth;
            switch (x.t) {
                case 'S': if (b != '"') continue; f.kind = STR; break;
                case 'O': if (b != '{') continue; f.kind = OBJ; ++f.depth; init_keys(f, p->objs[(size_t) x.i], false); break;
                case 'A': if (b != '[') continue; f.kind = ARR; ++f.depth; break;
                case 'N': if (b != '-' && !(b >= '0' && b <= '9')) continue; f.kind = NUM; break;
                case 'L': if ((f.b = p->lits[(size_t) x.i].child(0, b)) < 0) continue; f.kind = LIT; break;
                default: continue;
            }
            if (up < 0) up = intern(parent);
            f.parent = up;
            if (f.kind == NUM) { if (number(f, b)) out.push_back(f); }
            else if (f.kind == LIT) lit_at(f, out);
            else out.push_back(f);
        }
    }
    void lit_at(const Frame & f, Threads & out) {
        const LitTrie & t = p->lits[(size_t) f.a];
        if (t.term(f.b) >= 0 && t.leaf(f.b)) out.push_back(arena_[(size_t) f.parent]);
        else out.push_back(f);
    }
    void init_keys(Frame & f, const Program::Obj & o, bool raw) const {
        const Program::Keys & k = raw ? o.raw : o.key;
        Bits128 no = k.forbid;
        if (f.depth + o.max_h > kMaxDepth)
            for (size_t i = 0; i < k.val.size(); ++i) {
                const Program::Val & x = k.val[i];
                if (raw ? x.raw < 0 && !fits(x.json, f.depth) : !fits(x.node, f.depth)) no.set((int) i);
            }
        f.m0 = no.w[0]; f.m1 = no.w[1];
    }

    // ---- an object's keys (OBJ: JSON; CALL: a tool's parameters, spelled raw)
    bool more_ok(const Frame & f, const Program::Obj & o, bool raw) const {
        return raw ? o.more.raw >= 0 || fits(o.more.json, f.depth) : fits(o.more.node, f.depth);
    }
    bool can_key(const Frame & f, const Program::Obj & o, bool raw) const {
        const uint64_t used[2] = { f.m0, f.m1 };
        return any_clear(used, 0, (int) (raw ? o.raw : o.key).val.size()) || more_ok(f, o, raw);
    }
    static bool can_close(const Frame & f, const Program::Keys & k) {
        return (f.m0 & k.req.w[0]) == k.req.w[0] && (f.m1 & k.req.w[1]) == k.req.w[1];
    }
    static void key_begin(Frame & f) { f.b = 0; f.h = 1469598103934665603ull; f.i = 0; f.u8 = 0; f.neg = 0; f.nl = f.bl = 0; }
    // 0 refused, 1 inside the key, 2 the key is complete (its closing quote; f.c = the property, -1 = not a declared one).
    // f.b: the place in the declared keys' trie, -1 = this is another name; f.neg: a backslash was written (declared keys only)
    int key(Frame & f, const Program::Obj & o, bool raw, uint8_t b) {
        const Program::Keys & k = raw ? o.raw : o.key;
        const bool more = more_ok(f, o, raw);
        const int child = f.b >= 0 ? k.t.child(f.b, b) : -1;
        if (child >= 0 && k.t.term(child) >= 0) {   // the closing quote of a declared key
            const int s = k.t.term(child);
            const uint64_t used[2] = { f.m0, f.m1 };
            if (!any_clear(used, s, s + 1)) return 0;
            (s < 64 ? f.m0 : f.m1) |= 1ull << (s & 63);
            f.c = s;
            f.b = 0; f.h = 0; f.i = 0; f.neg = 0;
            return 2;
        }
        if (b == '"' && child < 0) {                // the end of another name
            if (!more || f.u8 || f.neg) return 0;
            if (f.x >= 0 && named(f.x, f.h)) return 0;
            keys_.push_back({ f.h, (f.x >= 0 ? keys_[(size_t) f.x].sum : 0) + (f.h | 1), f.x });
            f.x = (int) keys_.size() - 1;
            f.c = -1;
            f.b = 0; f.h = 0; f.i = 0;
            return 2;
        }
        const int u = utf8_next(f.u8, b);
        if (u < 0 || b < 0x20) return 0;
        const bool esc = b == '\\' && !raw;
        const bool lead = f.u8 == 0;
        const bool other = more && !f.neg && !esc && (!lead || f.i < kMaxKey) && !(raw && (b == '<' || b == '>' || b == '&'));
        if (child >= 0) {
            const uint64_t used[2] = { f.m0, f.m1 };
            const auto & c = k.t.n[(size_t) child];
            if (!other && !any_clear(used, c.lo, c.hi)) return 0;
            f.b = child;
            if (esc) f.neg = 1;
        } else {
            if (!other) return 0;
            f.b = -1;
        }
        f.u8 = (uint8_t) u;
        f.h = (f.h ^ b) * 1099511628211ull;
        f.i += lead;
        return 1;
    }

    // ---- numbers.  ph: 0 start, 1 after '-', 2 a leading zero, 3 integer digits, 4 after '.', 5 decimals, 6 after 'e',
    // 7 after its sign, 8 one exponent digit, 9 two.  A bounded number is only ever at a prefix some value in range has
    static uint64_t p10(int n) {
        static const std::vector<uint64_t> t = [] { std::vector<uint64_t> r(20, 1); for (size_t i = 1; i < 20; ++i) r[i] = r[i - 1] * 10; return r; }();
        return t[(size_t) std::min(std::max(n, 0), 19)];
    }
    static bool int_reach(const Program::Num & d, bool neg, uint64_t val, int digits) {
        // target magnitudes [lo, hi]
        int64_t lo = neg ? (d.ihi < 0 ? -d.ihi : 1) : std::max<int64_t>(0, d.ilo), hi = neg ? -d.ilo : d.ihi;
        if (hi < lo) return false;
        if (digits == 0) return true;   // after '-'
        if (val == 0) return lo == 0;
        for (int j = 0; digits + j <= 18; ++j) {
            const uint64_t a = val * p10(j), e = a + p10(j) - 1;
            if ((uint64_t) lo <= e && (uint64_t) hi >= a) return true;
            if (a > (uint64_t) hi) break;
        }
        return false;
    }
    static bool dbl_in(const Program::Num & d, bool neg, uint64_t m, int k) {
        const double x = (neg ? -1.0 : 1.0) * ((double) m / (double) p10(k));   // correctly rounded: m < 2^53, 10^k <= 10^15
        return (d.xlo ? x > d.dlo : x >= d.dlo) && (d.xhi ? x < d.dhi : x <= d.dhi);
    }
    // is a value in range among m / 10^k, m in [a, e]?
    static bool dbl_reach(const Program::Num & d, bool neg, uint64_t a, uint64_t e, int k) {
        const double near_ = neg ? -d.dhi : d.dlo;    // the smallest magnitude allowed on this side of zero
        const double x = near_ * (double) p10(k);
        if (x > (double) e + 4.0) return false;
        const uint64_t c = x > (double) a + 4.0 ? (uint64_t) x : a;
        for (uint64_t m = c > a + 4 ? c - 4 : a, n = 0; m <= e && n < 10; ++m, ++n) if (dbl_in(d, neg, m, k)) return true;
        return false;
    }
    static constexpr int kDig = 15;
    static bool dbl_prefix(const Program::Num & d, const Frame & f) {
        const bool neg = f.neg != 0;
        if (f.ph == 1) return neg ? d.dlo < 0 : true;
        const int r = kDig - f.b;                      // digits left
        const uint64_t a = f.m0 * p10(r), e = a + p10(r) - 1;
        if (f.ph == 2 || f.ph == 4 || f.ph == 5) return (f.ph != 4 || r > 0) && dbl_reach(d, neg, a, e, f.i + r);
        for (int j = 0; j <= r; ++j) if (dbl_reach(d, neg, a, e, r - j)) return true;
        return false;
    }
    bool num_done(const Frame & f) const {
        const Program::Num & d = p->nums[(size_t) f.a];
        const bool end = f.ph == 2 || f.ph == 3 || f.ph == 5 || f.ph >= 8;
        if (!end) return false;
        if (d.kind == 2) return f.neg ? -(int64_t) f.m0 >= d.ilo && -(int64_t) f.m0 <= d.ihi : (int64_t) f.m0 >= d.ilo && (int64_t) f.m0 <= d.ihi;
        if (d.kind == 3) return dbl_in(d, f.neg != 0, f.m0, f.i);
        return true;
    }
    bool number(Frame & f, uint8_t b) {
        const Program::Num & d = p->nums[(size_t) f.a];
        const bool bounded = d.kind >= 2, whole = d.kind == 0 || d.kind == 2, digit = b >= '0' && b <= '9';
        const int most_int = d.kind == 2 ? 18 : d.kind == 3 ? kDig : 20;
        switch (f.ph) {
            case 0: case 1:
                if (f.ph == 0 && b == '-') { f.neg = 1; f.ph = 1; break; }
                if (!digit) return false;
                if (b == '0') { if (f.neg && whole) return false; f.ph = 2; }
                else { f.ph = 3; f.b = 1; if (bounded) f.m0 = (uint64_t) (b - '0'); }
                break;
            case 2: case 3:
                if (digit && f.ph == 3 && f.b < most_int) { ++f.b; if (bounded) f.m0 = f.m0 * 10 + (uint64_t) (b - '0'); }
                else if (b == '.' && !whole) f.ph = 4;
                else if ((b == 'e' || b == 'E') && d.kind == 1) f.ph = 6;
                else return false;
                break;
            case 4: case 5:
                if (digit && (d.kind == 3 ? f.b < kDig : f.i < 17)) {
                    f.ph = 5; ++f.i;
                    if (d.kind == 3) { ++f.b; f.m0 = f.m0 * 10 + (uint64_t) (b - '0'); }
                } else if (f.ph == 5 && (b == 'e' || b == 'E') && d.kind == 1) f.ph = 6;
                else return false;
                break;
            case 6: if (b == '+' || b == '-') { f.ph = 7; break; }   // fall through
            case 7: if (!digit) return false; f.ph = 8; break;
            case 8: if (!digit) return false; f.ph = 9; break;
            default: return false;
        }
        if (!bounded) return true;
        steps += d.kind == 2 ? 2 : 12;
        return d.kind == 2 ? int_reach(d, f.neg != 0, f.m0, f.ph == 2 ? 1 : f.b) : dbl_prefix(d, f);
    }

    // ---- one thread, one byte
    void advance(const Frame & f0, uint8_t b, Threads & out) {
        Frame f = f0;
        switch (f.kind) {
            case ROOT: {
                if (f.ph == 1) return;
                if (isws(b)) { if (ws(f, b)) out.push_back(f); return; }
                if (p->calls && b != '{') {   // a reply that does not start as JSON is text, with or without a call
                    if (b == '`') return;     // ... but not the document in a code fence
                    Frame g;
                    g.kind = FREE;
                    advance(g, b, out);
                    return;
                }
                f.ph = 1; f.nl = f.bl = 0;
                open(p->nodes[(size_t) p->root].alt, f, b, out);
                return;
            }
            case FREE: {
                if (p->tools.empty()) { out.push_back(f); return; }
                f.b = (uint8_t) p->invoke_open[(size_t) f.b] == b ? f.b + 1 : (uint8_t) p->invoke_open[0] == b ? 1 : 0;
                if (f.b == (int) p->invoke_open.size()) { f.kind = NAME; f.b = 0; }
                out.push_back(f);
                return;
            }
            case NAME: {
                if ((f.b = p->names.child(f.b, b)) < 0) return;
                const int s = p->names.term(f.b);
                if (s < 0) { out.push_back(f); return; }
                const int node = p->tools[(size_t) p->names.order[(size_t) s]].node;
                if (node < 0) { Frame g; g.kind = FREE; out.push_back(g); return; }
                for (const auto & x : p->nodes[(size_t) node].alt) if (x.t == 'O') {
                    Frame g;
                    g.kind = CALL; g.a = x.i; g.depth = 1;
                    init_keys(g, p->objs[(size_t) x.i], true);
                    out.push_back(g);
                }
                return;
            }
            case CALL: call(f, b, out); return;
            case OBJ: {
                const Program::Obj & o = p->objs[(size_t) f.a];
                switch (f.ph) {
                    case 0: case 1:
                        if (isws(b)) { if (ws(f, b)) out.push_back(f); return; }
                        if (b == '"' && can_key(f, o, false)) { f.ph = 3; key_begin(f); out.push_back(f); }
                        else if (b == '}' && f.ph == 0 && can_close(f, o.key)) out.push_back(arena_[(size_t) f.parent]);
                        return;
                    case 2:
                        if (isws(b)) { if (can_close(f, o.key) && ws(f, b)) out.push_back(f); return; }
                        if (b == ',' && !f.nl && !f.bl && can_key(f, o, false)) { f.ph = 1; out.push_back(f); }
                        else if (b == '}' && can_close(f, o.key)) out.push_back(arena_[(size_t) f.parent]);
                        return;
                    case 3: {
                        const int r = key(f, o, false, b);
                        if (r == 2) f.ph = 4;
                        if (r) out.push_back(f);
                        return;
                    }
                    case 4: if (b == ':') { f.ph = 5; out.push_back(f); } return;
                    default: {
                        if (b == ' ') { if (ws(f, b)) out.push_back(f); return; }
                        const int node = f.c >= 0 ? o.key.val[(size_t) f.c].node : o.more.node;
                        f.ph = 2; f.c = 0; f.nl = f.bl = 0;
                        open(p->nodes[(size_t) node].alt, f, b, out);
                        return;
                    }
                }
            }
            case ARR: {
                const Program::Arr & x = p->arrs[(size_t) f.a];
                const int np = (int) x.prefix.size();
                const int node = f.b < np ? x.prefix[(size_t) f.b] : x.items;
                const bool item = (x.max < 0 || f.b < x.max) && fits(node, f.depth);
                if (f.ph == 2) {
                    if (isws(b)) { if (f.b >= x.min && ws(f, b)) out.push_back(f); }
                    else if (b == ',') { if (item && !f.nl && !f.bl) { f.ph = 1; out.push_back(f); } }
                    else if (b == ']' && f.b >= x.min) out.push_back(arena_[(size_t) f.parent]);
                    return;
                }
                if (isws(b)) { if (ws(f, b)) out.push_back(f); return; }
                if (b == ']') { if (f.ph == 0 && x.min == 0) out.push_back(arena_[(size_t) f.parent]); return; }
                if (!item) return;
                f.ph = 2; f.nl = f.bl = 0;
                if (x.max >= 0 || f.b < std::max(x.min, np)) ++f.b;   // (without a limit the count stops there: fewer states)
                open(p->nodes[(size_t) node].alt, f, b, out);
                return;
            }
            case STR: string(f, b, out); return;
            case NUM: {
                if (number(f, b)) { out.push_back(f); return; }
                if (num_done(f0)) advance(copy_parent(f0), b, out);
                return;
            }
            case LIT: {
                const LitTrie & t = p->lits[(size_t) f.a];
                const int c = t.child(f.b, b);
                if (c >= 0) { f.b = c; lit_at(f, out); }
                else if (t.term(f.b) >= 0) advance(copy_parent(f0), b, out);
                return;
            }
            case RAW: raw_text(f, b, out); return;
            default: return;
        }
    }
    Frame copy_parent(const Frame & f) const { return arena_[(size_t) f.parent]; }

    // ph: 0 text, 1 after a backslash, 2 \u, 3 \uD, 4-5 the last two digits; a high surrogate: 6 its third digit, 7 its
    // fourth, 8 '\', 9 'u', 10 'D', 11 [C-F], then 4-5
    void string(Frame & f, uint8_t b, Threads & out) {
        const Program::Str & s = p->strs[(size_t) f.a];
        const bool hex = (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
        auto one_more = [&]() {        // room for another character?
            if (s.max >= 0) { if (f.b >= s.max) return false; ++f.b; }
            else if (f.b < s.min) ++f.b;
            return true;
        };
        auto to = [&](int ph) { f.ph = (uint8_t) ph; out.push_back(f); };
        switch (f.ph) {
            case 0: {
                if (b == '"') { if (!f.u8 && f.b >= s.min) out.push_back(copy_parent(f)); return; }
                if (b < 0x20) return;
                if (b == '\\') { if (!f.u8 && one_more()) to(1); return; }
                if (!f.u8 && !one_more()) return;
                const int u = utf8_next(f.u8, b);
                if (u < 0) return;
                f.u8 = (uint8_t) u;
                out.push_back(f);
                return;
            }
            case 1:
                if (b == 'u') to(2);
                else if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') to(0);
                return;
            case 2: if (hex) { if (b == 'd' || b == 'D') to(3); else { f.i = 1; to(4); } } return;   // i: digits still due after ph 4
            case 3:
                if (b >= '0' && b <= '7') { f.i = 0; to(4); }
                else if (b == '8' || b == '9' || b == 'a' || b == 'b' || b == 'A' || b == 'B') to(6);
                return;
            case 4: if (hex) { if (f.i > 0) { f.i = 0; to(4); } else to(5); } return;
            case 5: if (hex) to(0); return;
            case 6: if (hex) to(7); return;
            case 7: if (hex) to(8); return;
            case 8: if (b == '\\') to(9); return;
            case 9: if (b == 'u') to(10); return;
            case 10: if (b == 'd' || b == 'D') to(11); return;
            case 11: if ((b >= 'c' && b <= 'f') || (b >= 'C' && b <= 'F')) { f.i = 0; to(4); } return;
            default: return;
        }
    }

    // ---- a call's body.  ph: 0 a line end is due, 1 a parameter's opening or the call's end, 2 the parameter's name,
    // 3 string="true|false">, 4 the closing tag after a JSON value, 5 a JSON value starts.  neg while ph 1: a parameter was written
    void call(Frame & f, uint8_t b, Threads & out) {
        const Program::Obj & o = p->objs[(size_t) f.a];
        switch (f.ph) {
            case 0: if (b == '\n') { f.ph = 1; f.b = 0; f.bl = 0; out.push_back(f); } return;
            case 1: {
                if (b == '\n') {       // the encoder leaves an empty line in a call without parameters
                    if (f.b == 0 && !f.nl && !f.bl && can_close(f, o.raw)) { f.bl = 1; out.push_back(f); }
                    return;
                }
                if ((f.b = p->body.child(f.b, b)) < 0) return;
                bool may = false;
                const auto & n = p->body.n[(size_t) f.b];
                for (int s = n.lo; s < n.hi; ++s)
                    may |= p->body.order[(size_t) s] == 0 ? !f.bl && can_key(f, o, true) : can_close(f, o.raw);
                if (!may) return;
                if (n.term < 0) { out.push_back(f); return; }
                if (p->body.order[(size_t) n.term] == 0) { const uint8_t w = f.nl; key_begin(f); f.nl = w; f.bl = 0; f.ph = 2; out.push_back(f); }
                else { Frame g; g.kind = FREE; out.push_back(g); }
                return;
            }
            case 2: {
                const int r = key(f, o, true, b);
                if (r == 2) { f.ph = 3; f.nl = 1; }   // nl: this call has a parameter
                if (r) out.push_back(f);
                return;
            }
            case 3: {
                if ((f.b = p->isstr.child(f.b, b)) < 0) return;
                const Program::Val & x = f.c >= 0 ? o.raw.val[(size_t) f.c] : o.more;
                const bool json = fits(x.json, f.depth);
                const auto & n = p->isstr.n[(size_t) f.b];
                bool may = false;
                for (int s = n.lo; s < n.hi; ++s) may |= p->isstr.order[(size_t) s] == 0 ? x.raw >= 0 : json;
                if (!may) return;
                if (n.term < 0) { out.push_back(f); return; }
                f.b = 0;
                if (p->isstr.order[(size_t) n.term] != 0) { f.ph = 5; out.push_back(f); return; }
                f.ph = 0; f.c = 0;
                const int up = intern(f);
                for (const auto & r : p->raws[(size_t) x.raw]) {
                    Frame g;
                    g.kind = r.t == 'S' ? RAW : LIT;
                    g.a = r.i; g.depth = f.depth; g.parent = up;
                    out.push_back(g);
                }
                return;
            }
            case 4:
                if ((f.b = p->pclose.child(f.b, b)) < 0) return;
                if (p->pclose.term(f.b) >= 0) { f.ph = 0; f.b = 0; }
                out.push_back(f);
                return;
            default: {
                const int node = f.c >= 0 ? o.raw.val[(size_t) f.c].json : o.more.json;
                f.ph = 4; f.c = 0; f.b = 0;
                open(p->nodes[(size_t) node].alt, f, b, out);
                return;
            }
        }
    }
    // a parameter's text as it is, up to its closing tag.  i: bytes of the closing tag matched; b: characters so far, a tag
    // that is being matched included (without a limit the count stops a little above the minimum)
    void raw_text(Frame & f, uint8_t b, Threads & out) {
        const Program::Str & s = p->strs[(size_t) f.a];
        const std::string & end = p->param_close;
        const bool lead = f.u8 == 0;
        const int u = utf8_next(f.u8, b);
        if (u < 0) return;
        f.u8 = (uint8_t) u;
        auto count = [&]() { if (lead && (s.max >= 0 || f.b < s.min + (int) end.size())) ++f.b; };
        const bool match = (uint8_t) end[(size_t) f.i] == b;
        if (match) {
            count();
            if (++f.i == p->commit && f.b - p->pend[(size_t) f.i] < s.min) return;
            if (f.i == (int) end.size()) { out.push_back(copy_parent(f)); return; }
            out.push_back(f);
            return;
        }
        if (f.i >= p->commit) return;
        if (b < 0x20 && b != '\n' && b != '\t' && b != '\r') return;
        if (f.i > 0 && s.max >= 0 && f.b > s.max) return;   // what looked like the tag was text, and too much of it
        f.i = 0;
        if (b == (uint8_t) end[0]) { count(); f.i = 1; out.push_back(f); return; }
        if (lead && s.max >= 0 && f.b >= s.max) return;
        count();
        out.push_back(f);
    }

    // ---- the mask of one thread, added to `out`
    void walk(const Vocab::Trie & t, const Frame & f, Bits & out) {
        const size_t n = t.n.size();
        const Mark m0 = mark();
        if (path_.empty()) path_.resize(1);
        path_[0].assign(1, f);
        for (size_t i = 0; i < n;) {
            const auto & x = t.n[i];
            const size_t d = (size_t) x.depth;
            if (path_.size() < d + 2) path_.resize(d + 2);
            byte(path_[d], x.byte, path_[d + 1]);
            if (steps > kMaskSteps) break;
            if (full) {                // every token from here on: see mask()
                full = false;
                for (; i < (size_t) x.end; ++i, ++steps)
                    for (int id = t.n[i].tok; id >= 0; id = t.same[(size_t) id]) out[(size_t) id >> 6] |= 1ull << (id & 63);
            }
            else if (path_[d + 1].empty()) { i = (size_t) x.end; }
            else {
                for (int id = x.tok; id >= 0; id = t.same[(size_t) id]) out[(size_t) id >> 6] |= 1ull << (id & 63);
                ++i;
            }
            if (i < n && t.n[i].depth == 0) rewind(m0);
        }
        rewind(m0);
    }
    void mask_one(const Frame & f, Bits & out) {
        Threads tmp;
        if (v->marker >= 0 && marker_ok(f)) {
            const Mark m = mark();
            if (token({ f }, v->marker, tmp) || full) out[(size_t) v->marker >> 6] |= 1ull << (v->marker & 63);
            rewind(m);
            full = false;
        }
        steps += (long) (out.size() >> 4);
        switch (f.kind) {
            case FREE: {
                // every token, but none that finishes a call's opening with a name no tool has
                const bool near_ = !p->tools.empty() && f.b > (int) p->invoke_open.size() / 2;
                for (size_t i = 0; i < out.size(); ++i) out[i] |= near_ ? ~v->quote_set[i] : ~0ull;
                if (near_) walk(v->quote, f, out);
                if (v->nv & 63) out.back() &= (1ull << (v->nv & 63)) - 1;
                return;
            }
            case ROOT:
                if (f.ph == 0 && p->calls) {
                    for (size_t i = 0; i < out.size(); ++i) out[i] |= v->text_at_once[i];
                    for (const auto & x : v->text_after) {
                        Frame g = f;
                        bool ok = true;
                        for (char c : x.first) ok = ok && ws(g, (uint8_t) c);
                        steps += 1 + (long) (ok ? x.second.size() >> 4 : 0);
                        if (ok) for (int id : x.second) out[(size_t) id >> 6] |= 1ull << (id & 63);
                    }
                    walk(v->lead, f, out);
                    return;
                }
                break;
            case STR:
                if (f.ph == 1 || f.ph == 5) {   // the end of an escape, and text after it
                    const int most = p->strs[(size_t) f.a].max;
                    (f.ph == 1 ? v->esc : v->hexd).add(out, most < 0 ? -1 : most - f.b);
                    walk(v->quote, f, out);
                    if (f.ph == 1) walk(v->uni, f, out);
                    return;
                }
                if (f.ph == 0 && f.u8 == 0) {
                    const int most = p->strs[(size_t) f.a].max;
                    v->json.add(out, most < 0 ? -1 : most - f.b);
                    walk(v->quote, f, out);
                    return;
                }
                break;
            case OBJ:
                if (f.ph == 3 && f.u8 == 0 && !f.neg && more_ok(f, p->objs[(size_t) f.a], false)) {
                    v->json.add(out, kMaxKey - f.i);
                    walk(v->quote, f, out);
                    if (f.b >= 0 && f.i + v->longest > kMaxKey) break;   // a declared name may be longer
                    return;
                }
                break;
            case RAW:
                if (f.u8 == 0 && f.i < p->commit) {
                    const int most = p->strs[(size_t) f.a].max;
                    if (most >= 0 && f.i > 0) break;   // the closing tag's own characters do not count: token by token
                    v->raw.add(out, most < 0 ? -1 : most - f.b);
                    walk(v->angle, f, out);
                    return;
                }
                break;
            default: break;
        }
        walk(v->all, f, out);
    }
};

// ---- one reply, as the serve loop sees it
class Reply {
  public:
    bool on = false;                   // this request has a grammar
    struct State { int phase = 0; Threads t; };   // 0 thinking (anything goes), 1 held, 2 ended, 3 not held any more (off)
    bool off = false;                  // the grammar became too much work: the reply goes on without it

    // `stop`: the tokens that end a reply; `ids`: the prompt.  False: `err` says why, and the reply is not held
    bool begin(const std::string & b64, const Vocab & voc, const std::vector<int> & ids, int think_beg, int think_end,
               std::vector<int> stop, std::string & err) {
        on = false;
        const bool same = b64 == text_ && voc_ == &voc;
        if (b64 != text_) {
            Program p;
            std::string t;
            text_.clear();
            if (!Program::unbase64(b64, t)) { err = "not base64"; return false; }
            if (!p.parse(t, err)) return false;
            prog_ = std::move(p);
            text_ = b64;
        }
        m_.bind(&prog_, &voc, same);
        voc_ = &voc;
        stop_ = std::move(stop);
        think_end_ = think_end;
        masks = cuts = stuck = 0;
        off = refused = false;
        mask_ns = 0;
        note.clear();
        gs_.clear(); marks_.clear();
        long b = -1, e = -1;
        for (size_t i = 0; i < ids.size(); ++i) { if (ids[i] == think_beg) b = (long) i; else if (ids[i] == think_end) e = (long) i; }
        now_ = State();
        if (e >= b) {
            now_.phase = 1;
            now_.t = m_.start();
            if (e >= 0) prefix(ids, (size_t) e + 1);
            m_.charge();
        }
        prev_ = now_;
        on = true;
        return true;
    }

    const State & now() const { return now_; }
    // the token at the head of the next pass (drawn from the row `now` masks)
    void take(int tok) { prev_ = now_; now_ = step(prev_, tok); off |= now_.phase == 3; m_.written(1); }
    // the head token was replaced (the sink correction): the same place, another token
    void retake(int tok) { now_ = step(prev_, tok); off |= now_.phase == 3; }

    // the states after the head token and each draft; how many drafts the pass can take.  refused: it ends in front of a
    // draft the grammar does not take.  Else, short of k, a mask was too much work: that place is drawn afresh (this did not
    // look at the draft there), and if the reply gets to it, it is the place where the grammar ends
    bool refused = false;
    int plan(const int * dr, int k) {
        gs_.assign(1, now_);
        marks_.assign(1, m_.mark());
        refused = false;
        for (int i = 0; i < k; ++i) {
            const Row r = row_of(gs_.back());
            if (r.over || gs_.back().phase == 2) return i;   // (nothing after the end is written)
            if (!r.has(dr[i])) { ++cuts; refused = true; return i; }
            gs_.push_back(step(gs_.back(), dr[i]));
            marks_.push_back(m_.mark());
        }
        return k;
    }
    // row i of the pass (the draw after the head token and i drafts)
    void mask_row(int i, float * row, int nv) { apply(gs_[(size_t) i], row, nv); }
    void mask_now(float * row, int nv) { apply(now_, row, nv); if (off) prev_.phase = 3; }
    // the pass kept i drafts and drew `tok` after them
    void resolve(int i, int tok) {
        m_.rewind(marks_[(size_t) i]);
        prev_ = gs_[(size_t) i];
        now_ = step(prev_, tok);
        off |= now_.phase == 3;
        m_.written(i + 1);
    }
    bool allowed(const State & s, int tok) { return row_of(s).has(tok); }
    // the allowed tokens (tests)
    Bits bits(const State & s) {
        const Row r = row_of(s);
        Bits b(voc_->words(), 0);
        for (int i = 0; i < voc_->nv; ++i) if (r.has(i)) b[(size_t) i >> 6] |= 1ull << (i & 63);
        return b;
    }
    Matcher & matcher() { return m_; }
    const Program & program() const { return prog_; }

    long masks = 0, cuts = 0, stuck = 0;
    double mask_ns = 0;
    std::string note;                  // how the prompt's own part of the answer was read, when it matters

  private:
    Program prog_;
    Matcher m_;
    const Vocab * voc_ = nullptr;
    std::string text_;
    std::vector<int> stop_;
    int think_end_ = -1;
    State now_, prev_;
    std::vector<State> gs_;
    std::vector<Matcher::Mark> marks_;

    // what may follow a state - the one rule for the masks, the drafts and the tests
    struct Row {
        const Reply * r = nullptr;
        const Bits * b = nullptr;      // nullptr: anything (`any`) or nothing
        bool any = false, end = false, over = false, stuck = false;
        bool has(int t) const {
            if (any) return true;
            if (t < 0 || t >= r->voc_->nv || !b) return false;
            return r->is_stop(t) ? end : ((*b)[(size_t) t >> 6] >> (t & 63)) & 1;
        }
    };
    Row row_of(const State & s) {
        Row r;
        r.r = this;
        if (s.phase != 1) { r.any = true; return r; }
        r.b = m_.mask(s.t);
        if (!r.b) { r.any = r.over = true; return r; }
        // the end of the reply: only once the document is complete - or when nothing else is left (the server's check then
        // refuses the reply; it is never passed on as valid)
        r.end = Matcher::done(s.t);
        if (!r.end) {
            r.stuck = true;
            for (size_t i = 0; i < r.b->size() && r.stuck; ++i) {
                uint64_t w = (*r.b)[i];
                if (w) for (int x : stop_) if (x >= 0 && (size_t) x >> 6 == i) w &= ~(1ull << (x & 63));
                r.stuck = w == 0;
            }
            r.end = r.stuck;
        }
        return r;
    }

    bool is_stop(int t) const { return std::find(stop_.begin(), stop_.end(), t) != stop_.end(); }
    State step(const State & s, int tok) {
        State n;
        n.phase = s.phase;
        if (s.phase == 0) { if (tok == think_end_) { n.phase = 1; n.t = m_.start(); } return n; }
        if (s.phase >= 2) return n;
        if (is_stop(tok)) { n.phase = 2; return n; }
        m_.begin();
        if (!m_.token(s.t, tok, n.t)) n.t.clear();   // (not reached with a masked draw: nothing but the end is left then)
        if (m_.over()) { n.phase = 3; n.t.clear(); }
        m_.charge();
        return n;
    }
    // the answer's part that is already in the prompt: a prefill, or a forced call's opening
    void prefix(const std::vector<int> & ids, size_t at) {
        if (at >= ids.size()) return;
        std::string s;
        bool text = true;
        Threads t = m_.start(), n;
        bool ok = true;
        for (size_t i = at; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= voc_->nv) { ok = text = false; break; }
            text &= voc_->kind[(size_t) ids[i]] == Vocab::TEXT;
            s += voc_->bytes[(size_t) ids[i]];
            if (ok) { m_.begin(); ok = m_.token(t, ids[i], n); t.swap(n); if (m_.over()) { now_ = State(); now_.phase = 3; off = true; return; } m_.charge(); }
        }
        if (ok) { now_.t = t; return; }
        // words before the object (a prefill such as "Here it is: {"): the object alone
        const size_t br = s.find('{');
        if (text && br != std::string::npos && prog_.root >= 0) {
            t = m_.start();
            for (size_t i = br; i < s.size() && !t.empty(); ++i) {
                m_.begin(); m_.byte(t, (uint8_t) s[i], n); t.swap(n);
                if (m_.over()) { now_ = State(); now_.phase = 3; off = true; return; }
                m_.charge();
            }
            if (!t.empty()) { now_.t = t; note = "the answer's start in the prompt has words before its object"; return; }
        }
        now_.t = m_.start();
        note = "the answer's start in the prompt does not fit the format: the reply starts a document of its own";
    }
    void apply(State & s, float * row, int nv) {
        if (s.phase != 1) return;
        const auto t0 = std::chrono::steady_clock::now();
        const Row r = row_of(s);
        if (r.over) { s.phase = 3; s.t.clear(); off = true; return; }   // from here on without the grammar
        const Bits & b = *r.b;
        const float no = -std::numeric_limits<float>::infinity();
        float keep[16];
        const size_t ns = std::min<size_t>(stop_.size(), 16);
        for (size_t i = 0; i < ns; ++i) keep[i] = stop_[i] >= 0 && stop_[i] < nv ? row[stop_[i]] : no;
        const int n = std::min(nv, voc_->nv);
        for (int at = 0; at < n; at += 64) {
            const uint64_t w = b[(size_t) at >> 6];
            const int m = std::min(64, n - at);
            if (w == ~0ull) continue;
            if (!w) { std::fill(row + at, row + at + m, no); continue; }
            if (m < 64) { for (int j = 0; j < m; ++j) if (!((w >> j) & 1)) row[at + j] = no; continue; }
            float * const x = row + at;    // the rarer kind bit by bit
            uint64_t z = ~w;
            if (bits_in(w) >= 32) for (; z; z &= z - 1) x[low_bit(z)] = no;
            else {
                float kept[32];
                int c = 0;
                for (uint64_t o = w; o; o &= o - 1) kept[c++] = x[low_bit(o)];
                std::fill(x, x + 64, no);
                c = 0;
                for (uint64_t o = w; o; o &= o - 1) x[low_bit(o)] = kept[c++];
            }
        }
        std::fill(row + n, row + nv, no);
        stuck += r.stuck;
        for (size_t i = 0; i < ns; ++i)
            if (stop_[i] >= 0 && stop_[i] < nv) row[stop_[i]] = r.end ? keep[i] : no;
        ++masks;
        mask_ns += (double) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
};

}  // namespace ds41_grammar
