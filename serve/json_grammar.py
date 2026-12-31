"""JSON schema -> the flat table the engine holds a reply to while it writes (1.0, ds41_grammar.hpp).

serve/structured.py puts the schema into the prompt and checks the finished reply; that stays.  With an engine that says
`json_grammar=1` in its INFO line the request also carries the compiled schema (GEN key grammar=), and the model cannot
write anything else: no broken JSON, no missing field, no value outside an enum.  The same for the arguments of a tool
marked `"strict": true`.  STRATA_JSON_GRAMMAR=0 turns it off.

What the table cannot say (LATER) is left open in it, never guessed: the grammar then allows more than the schema does, one
log line names the keywords, and the check of the finished reply decides as before.  A schema that no JSON document can
match is a ValueError (a 400).  Client schemas are bounded in size, nesting and compile time (Limits); one over a limit
gets the check alone, with a log line.
"""
import base64
import collections
import json
import math
import os
import re
import threading
import time

try:
    from serve.structured import strict_tool_schemas
except ImportError:                                  # run as a script beside structured.py
    from structured import strict_tool_schemas

MAX_NODES = 4096
MAX_PROPS = 128                    # of one object (the engine keeps them as 128 bits)
MAX_ENUM = 4096
MAX_ALTS = 64                      # branches of one value
MAX_BYTES = 512 << 10              # of the table (the engine reads it in up to ~15 ms)
MAX_NESTING = 100                  # of the schema itself, references followed once
MAX_DEPTH = 64                     # of the document: ds41_grammar.hpp kMaxDepth
MAX_COUNT = 1_000_000_000
COMPILE_S = 0.5
TYPES = ("string", "integer", "number", "boolean", "null", "object", "array")

# keywords the finished reply is checked for, not the reply while it is written
LATER = {"pattern", "multipleOf", "uniqueItems", "contains", "minContains", "maxContains", "patternProperties",
         "propertyNames", "minProperties", "maxProperties", "dependentRequired", "dependentSchemas", "dependencies",
         "not", "if", "then", "else", "unevaluatedProperties", "unevaluatedItems", "$dynamicRef", "$recursiveRef"}

# the tool-call markup of the model being served; serve_ds41.py sets it.  None: strict tools are only checked
MARKUP = None


class Impossible(ValueError):
    """Nothing matches."""


class TooMuch(Exception):
    """Over a limit, or something the table cannot hold: the finished reply is checked instead.  `log`: the same without
    the request's own words (serve/quietlog.py), when the text quotes some."""

    def __init__(self, text: str, log: str = ""):
        super().__init__(text)
        self.log = log or text


class Compiled(str):
    """The table as the GEN line carries it.  A type of its own: a client's JSON can never pass for one."""


class Unheld(str):
    """Why a request's schema is not enforced (attach); a type of its own as well."""


def not_held(sampling, segments):
    """What a client is told (the reply's "strata_format") when its schema was not enforced to the reply's end; else None."""
    why = (sampling or {}).get("strata_unheld")
    if not isinstance(why, Unheld):
        if not isinstance((sampling or {}).get("strata_grammar"), Compiled) or not any(s.get("grammar_off") for s in segments):
            return None
        why = "enforcing it became too much work"
    return {"enforced": False, "reason": f"{why}; the finished reply was checked"}


def noted(error, note):
    """A failed check's error, with the reason when the schema was not enforced."""
    return type(error)(f"{error} (the schema was not enforced while the reply was written: {note['reason']})") if note else error


def enabled() -> bool:
    return os.environ.get("STRATA_JSON_GRAMMAR", "1").strip().lower() not in ("0", "off", "false", "no")


def _number(v):
    return isinstance(v, int) and not isinstance(v, bool) or isinstance(v, float) and math.isfinite(v)


def _whole(v):
    """A length or count keyword's value, or None (2.0 is one in JSON Schema)."""
    return int(v) if _number(v) and v == int(v) and v >= 0 else None


def _same(a, b) -> bool:
    """JSON equality: 1 == 1.0, but true != 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _type_of(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "integer" if v == v and abs(v) != math.inf and v == int(v) else "number"
    return {str: "string", list: "array", dict: "object"}[type(v)]


def _ref_alone(root) -> bool:
    """Up to draft 7 a $ref stands alone: what is written beside it says nothing (jsonschema reads it so too)."""
    uri = root.get("$schema") if isinstance(root, dict) else None
    return isinstance(uri, str) and re.fullmatch(r"http://json-schema\.org/draft-0[3467]/schema#?", uri) is not None


class _Compiler:
    """`items` below is a tuple of schema objects that must all hold (allOf, $ref with siblings): each plain schema is
    one item, and what several items ask is merged where the value is described."""

    def __init__(self, root, markup=None):
        self.root, self.markup = root, markup
        self.later = set()                     # the LATER keywords seen
        self.strs, self.nums, self.lits, self.objs, self.arrs, self.nodes, self.raws = [], [], [], [], [], [], []
        self.lit_values = []                   # lits' values, for a tool's raw strings
        self.memo, self.kept, self.parts = {}, [], {}
        self.until = time.monotonic() + COMPILE_S
        self.work = 0

    # ---- schemas -> items
    def tick(self, n=1):
        self.work += n
        if self.work > 200_000 or (self.work & 63) < n and time.monotonic() > self.until:
            raise TooMuch("it takes too long to compile")

    def part(self, schema, drop):
        """`schema` without the keywords in `drop` - the same object for the same question."""
        key = (id(schema), drop)
        if key not in self.parts:
            self.parts[key] = {k: v for k, v in schema.items() if k not in drop}
            self.kept.append(self.parts[key])
        return self.parts[key]

    def ref(self, ref):
        if not isinstance(ref, str) or not ref.startswith("#"):
            raise ValueError("only local schema references (#...) are supported")
        at = self.root
        if ref in ("#", "#/"):
            return at
        if not ref.startswith("#/"):
            raise TooMuch(f"the reference {ref[:60]!r} is not a path", "a reference is not a path")
        for key in ref[2:].split("/"):
            key = _unquote(key).replace("~1", "/").replace("~0", "~")
            if isinstance(at, list) and key.isdigit() and int(key) < len(at):
                at = at[int(key)]
            elif isinstance(at, dict) and key in at:
                at = at[key]
            else:
                raise ValueError(f"the schema reference {ref[:80]!r} points to nothing")
        return at

    def items(self, schemas) -> tuple:
        out, seen, todo = [], set(), list(schemas)[::-1]
        while todo:
            self.tick()
            s = todo.pop()
            if s is True:
                continue
            if s is False:
                raise Impossible("false")
            if not isinstance(s, dict):
                raise ValueError("a schema must be an object or a boolean")
            if id(s) in seen:
                continue
            seen.add(id(s))
            if "$ref" in s and _ref_alone(self.root):
                todo.append(self.ref(s["$ref"]))
                continue
            if "$ref" in s or "allOf" in s:
                all_of = s.get("allOf", [])
                if not isinstance(all_of, list):
                    raise ValueError("allOf must be a list")
                todo += all_of[::-1]
                if "$ref" in s:
                    todo.append(self.ref(s["$ref"]))
                s = self.part(s, ("$ref", "allOf", "$defs", "definitions"))
                if id(s) in seen:
                    continue
                seen.add(id(s))
            if s:
                out.append(s)
        return tuple(out)

    # ---- items -> a node (what one value may be)
    def node(self, schemas, nesting) -> int:
        """The node for a value all of `schemas` hold for; -1 when that is plainly nothing."""
        if nesting > MAX_NESTING:
            raise TooMuch(f"it is nested more than {MAX_NESTING} deep")
        try:
            items = self.items(schemas)
        except Impossible:
            return -1
        key = frozenset(map(id, items))
        if key in self.memo:
            return self.memo[key]
        if len(self.nodes) >= MAX_NODES:
            raise TooMuch(f"it describes more than {MAX_NODES} different values")
        at = self.memo[key] = len(self.nodes)
        self.nodes.append(None)
        self.kept.append(items)
        alts, literals = [], []
        self.alts(items, nesting, alts, literals, set())
        if literals:
            alts.append(("L", self.literals(literals)))
        self.nodes[at] = list(dict.fromkeys(alts))
        return at

    def alts(self, items, nesting, out, literals, active):
        self.tick()
        for i, s in enumerate(items):
            word = "anyOf" if "anyOf" in s else "oneOf" if "oneOf" in s else None
            if word is None:
                continue
            key = frozenset(map(id, items))
            if key in active:                  # a union that is its own branch adds nothing
                return
            branches = s[word]
            if not isinstance(branches, list) or not branches:
                raise ValueError(f"{word} must be a list of schemas")
            if word == "oneOf" and len(branches) > 1 and not self.disjoint(branches):
                self.later.add("oneOf (exactly one)")
            rest = items[:i] + (self.part(s, (word,)),) + items[i + 1:]
            for b in branches:
                try:
                    sub = self.items(rest + (b,))
                except Impossible:
                    continue
                self.alts(sub, nesting, out, literals, active | {key})
            return
        self.leaf(items, nesting, out, literals)
        if len(out) > MAX_ALTS:
            raise TooMuch(f"one value has more than {MAX_ALTS} alternatives")

    def disjoint(self, branches) -> bool:
        """Do the branches have different types?  (integer and number overlap)"""
        seen = set()
        for b in branches:
            if not isinstance(b, dict) or not isinstance(b.get("type"), str):
                return False
            t = "number" if b["type"] == "integer" else b["type"]
            if t in seen:
                return False
            seen.add(t)
        return True

    def leaf(self, items, nesting, out, literals):
        types = set(TYPES)
        for s in items:
            for k in LATER.intersection(s):
                if not (k == "uniqueItems" and s[k] is False) and not (k == "minProperties" and s[k] == 0):
                    self.later.add(k)
            t = s.get("type")
            if t is None:
                continue
            t = t if isinstance(t, list) else [t]
            if not all(isinstance(x, str) and x in TYPES for x in t):
                raise ValueError(f"unknown schema type {str(s['type'])[:80]}")
            types &= set(t) | ({"integer"} if "number" in t else set())
        fixed = [[s["const"]] if "const" in s else s["enum"] for s in items if "const" in s or "enum" in s]
        fixed += [s["enum"] for s in items if "const" in s and "enum" in s]
        if fixed:
            if not all(isinstance(f, list) for f in fixed):
                raise ValueError("enum must be a list")
            if max(map(len, fixed)) > MAX_ENUM:
                raise TooMuch(f"an enum has more than {MAX_ENUM} values")
            for v in fixed[0]:
                self.tick(1 + sum(map(len, fixed[1:])))
                if _type_of(v) in types and all(any(_same(v, w) for w in f) for f in fixed[1:]) and self.holds(v, items):
                    if not any(type(v) is type(w) and v == w for w in literals[-8:]):
                        literals.append(v)
            return
        if "string" in types:
            low, high = self.span(items, "minLength", "maxLength")
            if high < 0 or low <= high:
                out.append(("S", self.add(self.strs, (low, high))))
        if "number" in types or "integer" in types:
            n = self.number(items, "number" not in types)
            if n is not None:
                out.append(("N", self.add(self.nums, n)))
        if "boolean" in types:
            literals += [True, False]
        if "null" in types:
            literals.append(None)
        if "object" in types:
            o = self.object(items, nesting)
            if o is not None:
                out.append(("O", o))
        if "array" in types:
            a = self.array(items, nesting)
            if a is not None:
                out.append(("A", a))

    @staticmethod
    def add(table, row) -> int:
        try:
            return table.index(row) if len(table) < 64 else table.index(row, len(table) - 64)
        except ValueError:
            table.append(row)
            return len(table) - 1

    @staticmethod
    def span(items, low, high) -> tuple:
        lo, hi = 0, -1
        for s in items:
            if low in s:
                v = _whole(s[low])
                if v is None:
                    raise ValueError(f"{low} must be a whole number")
                lo = max(lo, v)
            if high in s:
                v = _whole(s[high])
                if v is None:
                    raise ValueError(f"{high} must be a whole number")
                hi = v if hi < 0 else min(hi, v)
        if lo > MAX_COUNT:
            raise TooMuch(f"{low} is too large")
        return lo, min(hi, MAX_COUNT)

    def bounds(self, items) -> tuple:
        """(low, low is excluded, high, high is excluded), None where there is none."""
        lo = hi = None
        xlo = xhi = False
        for s in items:
            for word, ex, sign in (("minimum", "exclusiveMinimum", 1), ("maximum", "exclusiveMaximum", -1)):
                got = []
                if word in s:
                    got.append((s[word], s.get(ex) is True))          # draft 4: a flag beside the bound
                if ex in s and not isinstance(s[ex], bool):
                    got.append((s[ex], True))
                for v, x in got:
                    if not _number(v):
                        raise ValueError(f"{word} must be a number")
                    if sign > 0:
                        if lo is None or v > lo or v == lo and x:
                            lo, xlo = v, x
                    elif hi is None or v < hi or v == hi and x:
                        hi, xhi = v, x
        return lo, xlo, hi, xhi

    def number(self, items, whole):
        lo, xlo, hi, xhi = self.bounds(items)
        if lo is None and hi is None:
            return (0,) if whole else (1,)
        if whole:
            most = 10 ** 18 - 1
            a = -most if lo is None else math.floor(lo) + 1 if xlo or lo != math.ceil(lo) else int(lo)
            b = most if hi is None else math.ceil(hi) - 1 if xhi or hi != math.floor(hi) else int(hi)
            if a > b:
                return None
            if a > most or b < -most:
                self.later.add("minimum / maximum past 18 digits")
                return (0,)
            return 2, max(a, -most), min(b, most)
        most = 999999999999999.0                   # 15 digits: every such decimal is exact enough to compare as Python does
        a, b = -most if lo is None else _float(lo, up=True), most if hi is None else _float(hi, up=False)
        xlo, xhi = xlo and lo == a, xhi and hi == b
        if a > b or a == b and (xlo or xhi):
            return None
        a, xlo = (a, xlo) if a >= -most else (-most, False)
        b, xhi = (b, xhi) if b <= most else (most, False)
        row = (3, a, b, xlo, xhi)
        if a > b or not _decimal_between(*row[1:]):
            self.later.add("minimum / maximum closer than 15 digits")
            return (1,)
        return row

    def holds(self, v, items) -> bool:
        """Does an enum's value pass the other plain limits beside it?  (The rest is checked at the end.)"""
        if isinstance(v, str):
            low, high = self.span(items, "minLength", "maxLength")
            return len(v) >= low and (high < 0 or len(v) <= high)
        if _number(v):
            lo, xlo, hi, xhi = self.bounds(items)
            return (lo is None or v > lo or v == lo and not xlo) and (hi is None or v < hi or v == hi and not xhi)
        if isinstance(v, list):
            low, high = self.span(items, "minItems", "maxItems")
            return len(v) >= low and (high < 0 or len(v) <= high)
        if isinstance(v, dict):
            return all(k in v for s in items for k in s.get("required", ()) if isinstance(k, str))
        return True

    def literals(self, values) -> int:
        text = {}
        for v in values:
            try:
                t = json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                t.encode("utf-8")
            except ValueError:                     # NaN, or half a surrogate pair
                raise TooMuch("an enum value cannot be written as JSON text") from None
            text.setdefault(t, v)
        key = tuple(text)
        if key in self.lits:
            return self.lits.index(key)
        self.lits.append(key)
        self.lit_values.append(list(text.values()))
        return len(self.lits) - 1

    def object(self, items, nesting):
        """-> objs index: [[(name, schemas -> node, required)], the node of other names]"""
        names, required = {}, {}
        for s in items:
            props, req = s.get("properties", {}), s.get("required", [])
            if not isinstance(props, dict):
                raise ValueError("properties must be an object")
            if isinstance(req, bool):
                req = []                            # draft 3
            if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
                raise ValueError("required must be a list of names")
            names.update(dict.fromkeys(props))
            required.update(dict.fromkeys(req))
        names.update(dict.fromkeys(required))
        if len(names) > MAX_PROPS:
            raise TooMuch(f"an object has more than {MAX_PROPS} properties")

        def other(s):
            """What `s` says of a name it does not declare."""
            if s.get("patternProperties"):
                return True                         # may be one of the patterns: the check at the end decides
            return s.get("additionalProperties", True)

        at = len(self.objs)
        self.objs.append(None)
        rows = []
        for name in names:
            self.tick()
            sub = [s["properties"][name] if name in s.get("properties", {}) else other(s) for s in items]
            rows.append((name, self.node(sub, nesting + 1), name in required))
        self.objs[at] = (rows, self.node([other(s) for s in items], nesting + 1))
        return at

    def array(self, items, nesting):
        low, high = self.span(items, "minItems", "maxItems")
        if 0 <= high < low:
            return None
        lists = []
        for s in items:
            first, rest = s.get("prefixItems"), s.get("items", True)
            if isinstance(rest, list):              # draft 7's tuple
                first, rest = rest, s.get("additionalItems", True)
            if first is not None and not isinstance(first, list):
                raise ValueError("prefixItems must be a list")
            lists.append((first or [], rest))
        n = max(len(f) for f, _ in lists) if lists else 0
        if n > 256:
            raise TooMuch("an array names more than 256 items one by one")
        at = len(self.arrs)
        self.arrs.append(None)
        prefix = [self.node([f[i] if i < len(f) else r for f, r in lists], nesting + 1) for i in range(n)]
        self.arrs[at] = (low, high, prefix, self.node([r for _, r in lists], nesting + 1))
        return at

    # ---- which values can be finished, and how deep the shallowest is
    def heights(self):
        inf = math.inf
        h = [inf] * len(self.nodes)

        def of(n):
            return h[n] if n >= 0 else inf

        def alt(a):
            t, i = a
            if t == "O":
                return 1 + max([of(n) for _, n, req in self.objs[i][0] if req], default=0)
            if t == "A":
                low, _, prefix, rest = self.arrs[i]
                need = [of(n) for n in prefix[:low]] + ([of(rest)] if low > len(prefix) else [])
                return 1 + max(need, default=0)
            return 0

        for _ in range(MAX_DEPTH + 2):
            self.tick(len(self.nodes))
            new = [min([alt(a) for a in n], default=inf) for n in self.nodes]
            if new == h:
                break
            h = new
        self.h = [x if x <= MAX_DEPTH else inf for x in h]
        self.alt_h = alt
        h[:] = self.h

    # ---- a strict tool's parameters: raw text for strings, JSON for the rest
    def raw_forms(self, node, kind) -> tuple:
        """(raws index, node index) of a parameter's `string="true"` text and its `string="false"` JSON, -1 = none."""
        if node < 0 or self.h[node] == math.inf:
            return -1, -1
        raw, rest = [], []
        for t, i in self.nodes[node]:
            if t == "S":
                raw.append((t, i))
            elif t == "L":
                texts = [v for v in self.lit_values[i] if isinstance(v, str)]
                if texts:
                    close = self.markup["param_close"]
                    if any(self.markup["marker"] in v for v in texts):
                        raise TooMuch("an enum value holds the tool-call markup")
                    raw.append(("L", self.add(self.lits, tuple(v + close for v in texts))))
                    self.lit_values += [[]] * (len(self.lits) - len(self.lit_values))
                others = [v for v in self.lit_values[i] if not isinstance(v, str)]
                if others:
                    rest.append(("L", self.literals(others)))
            else:
                rest.append((t, i))
        if kind != "json":                          # a parameter that may be text: the parser reads all but null as text
            rest = [("L", self.literals([None]))] if kind == "text?" and any(
                t == "L" and None in self.lit_values[i] for t, i in rest) else []
        r = j = -1
        if raw:
            r = self.add(self.raws, raw)
        if rest:
            if rest == self.nodes[node]:
                j = node
            else:
                j = len(self.nodes)
                self.nodes.append(rest)
                self.h.append(min(self.alt_h(a) for a in rest))
        return r, j

    # ---- the text form (ds41_grammar.hpp Program::parse)
    def emit(self, root, calls, free, tools, forms) -> Compiled:
        inf = math.inf
        out = ["G1"]
        if not self.lits and any(h == inf for h in self.h):
            self.lits.append(("null",))             # something for a node nothing fits (below) to name

        def hexed(b):
            return b.hex() or "-"

        def val(n):
            return n if n >= 0 and self.h[n] != inf else -1

        def alts(rows):
            good = [(t, i, self.alt_h((t, i))) for t, i in rows]
            good = [g for g in good if g[2] <= MAX_DEPTH]
            return f"{len(good)} " + " ".join(f"{t} {i} {h}" for t, i, h in good)

        out.append(f"strs {len(self.strs)}")
        out += [f"{a} {b}" for a, b in self.strs]
        out.append(f"nums {len(self.nums)}")
        for n in self.nums:
            out.append(" ".join([str(n[0])] + ([str(n[1]), str(n[2])] if n[0] == 2 else
                                               [n[1].hex(), n[2].hex(), str(int(n[3])), str(int(n[4]))] if n[0] == 3 else [])))
        out.append(f"lits {len(self.lits)}")
        out += [f"{len(l)} " + " ".join(hexed(t.encode("utf-8")) for t in l) for l in self.lits]
        out.append(f"objs {len(self.objs)}")
        for i, (rows, more) in enumerate(self.objs):
            f = forms.get(i, {})
            out.append(str(len(rows)))
            for k, (name, node, req) in enumerate(rows):
                try:
                    spelled = json.dumps(name, ensure_ascii=False)[1:-1].encode("utf-8")
                except UnicodeEncodeError:
                    raise TooMuch("a property's name is not text") from None
                # (a required one with nothing to fit makes its object impossible: such an object is never entered)
                r, j = f.get(k, (-1, -1))
                need = req and val(node) >= 0 and (not f or r >= 0 or j >= 0)
                out.append(f"{hexed(spelled)} {hexed(name.encode('utf-8'))} {int(need)} {val(node)} {r} {val(j)}")
            r, j = f.get("more", (-1, -1))
            out.append(f"{val(more)} {r} {val(j)}")
        out.append(f"arrs {len(self.arrs)}")
        for low, high, prefix, rest in self.arrs:
            good = next((i for i, n in enumerate(prefix) if val(n) < 0), None)   # a place nothing fits ends the array
            if good is not None:
                prefix, rest, high = prefix[:good], -1, good if high < 0 else min(high, good)
            if low > high >= 0:
                low = high                          # (impossible, and so never entered)
            out.append(f"{low} {high} {len(prefix)} " + " ".join([str(n) for n in prefix] + [str(val(rest))]))
        out.append(f"nodes {len(self.nodes)}")
        for n, h in zip(self.nodes, self.h):        # (a node nothing fits is never referred to; the reader wants one alternative)
            out.append(f"{h} {alts(n)}" if h != inf else "0 1 L 0 0")
        out.append(f"raws {len(self.raws)}")
        out += [alts(r) for r in self.raws]
        out.append(f"root {root} {int(calls)} {int(free)}")
        out.append(f"tools {len(tools)}")
        out += [f"{hexed(name.encode('utf-8'))} {node}" for name, node in tools]
        m = self.markup if calls or tools else None
        words = ("calls_open", "invoke_open", "name_close", "param_open", "str_true", "str_false", "param_close", "invoke_close")
        out.append("dsml " + " ".join(hexed(m[w].encode("utf-8")) if m else "-" for w in words))
        close = m["param_close"] if m else ""
        out.append(str(len(close[:close.index(m["marker"]) + len(m["marker"])].encode("utf-8")) if m else 0))
        out.append("end")
        text = "\n".join(out)
        if len(text) > MAX_BYTES:
            raise TooMuch("its compiled form is too large")
        return Compiled(base64.b64encode(text.encode("ascii")).decode("ascii"))


def _unquote(s):
    from urllib.parse import unquote
    return unquote(s) if "%" in s else s


def _float(v, up) -> float:
    """The nearest float that is not outside the bound `v`."""
    try:
        f = float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf
    if up and f < v:
        return math.nextafter(f, math.inf)
    if not up and f > v:
        return math.nextafter(f, -math.inf)
    return f


def _decimal_between(a, b, xa, xb) -> bool:
    """Is there a number of at most 15 digits in the range?"""
    def ok(x):
        return (x > a if xa else x >= a) and (x < b if xb else x <= b)
    if ok(0.0):
        return True
    small = min(abs(a), abs(b))
    whole = len(str(int(small))) if small >= 1 else 0
    k = max(0, 15 - whole)
    m = int(small * 10 ** k)
    sign = -1.0 if b <= 0 else 1.0
    return any(ok(sign * (i / 10 ** k)) for i in range(max(0, m - 4), m + 6) if i < 10 ** 15)


_NAME_BAD = set('"<>&\n\r\t\\')


def compile_schema(schema=None, tools=None, strict=None, markup=None, param_kind=None) -> tuple:
    """-> (Compiled, the keywords left to the final check).  `schema`: the reply's format, or None.  `tools`: the names a
    reply may call; `strict`: {name: parameters schema} of those held to it.  ValueError: nothing matches the schema, or
    it is not one; TooMuch: over a limit."""
    strict = strict or {}
    root, later, compilers = -1, set(), []
    try:
        c = _Compiler(schema if schema is not None else {}, markup)
        tool_rows, forms = [], {}
        if schema is not None:
            root = c.node([schema], 0)
        nodes = {}
        for name, s in strict.items():
            c.root = s                              # references are looked up in the tool's own schema
            c.memo = {}
            nodes[name] = c.node([s, {"type": "object"}], 0)
        c.heights()
        if schema is not None and (root < 0 or c.h[root] == math.inf):
            raise Impossible("the schema accepts nothing: no JSON document can match it")
        for name in tools or ():
            if strict or name in nodes:
                if not name or _NAME_BAD & set(name):
                    raise TooMuch("a tool's name holds markup")
            node = nodes.get(name, -1)
            if name in nodes:
                if node < 0 or c.h[node] == math.inf:
                    raise ValueError(f"tool {name}: its parameters accept nothing")
                c.root = strict[name]
                for t, i in c.nodes[node]:
                    if t != "O" or i in forms:
                        continue
                    rows, more = c.objs[i]
                    f = forms[i] = {}
                    for k, (key, n, _) in enumerate(rows):
                        if not key or _NAME_BAD & set(key) or any(ord(ch) < 32 for ch in key):
                            raise TooMuch(f"tool {name}: a parameter's name holds markup", "a parameter's name holds markup")
                        f[k] = c.raw_forms(n, param_kind(strict[name], key) if param_kind else "json")
                    f["more"] = c.raw_forms(more, "json")
            if strict:
                tool_rows.append((name, node))
        later |= c.later
        out = c.emit(root, bool(tools) and schema is not None and markup is not None, schema is None, tool_rows, forms)
        return out, sorted(later)
    except RecursionError:
        raise TooMuch("it is nested too deeply") from None


_cache = collections.OrderedDict()
_lock = threading.Lock()


def compiled(schema, tools, strict, markup, param_kind) -> tuple:
    """compile_schema through a small cache (an agent sends the same schema with every turn)."""
    try:
        key = json.dumps([schema, tools, strict], ensure_ascii=True, sort_keys=False)
    except (TypeError, ValueError, RecursionError):
        raise TooMuch("it is not plain JSON") from None
    if len(key) > MAX_BYTES:
        raise TooMuch("it is too large")
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    out = compile_schema(schema, tools, strict, markup, param_kind)
    with _lock:
        _cache[key] = out
        while len(_cache) > 32:
            _cache.popitem(last=False)
    return out


def attach(req: dict, response_format, tools=None, raw_tools=None, what="response_format") -> dict:
    """The request with its compiled grammar, for the engine (StrataEngine.generate); unchanged when nothing asks for one.
    `response_format`: as prepare_format takes it (and has checked it); `tools`: the ones this reply may call;
    `raw_tools`: the request's own list, where the strict flags are."""
    if not enabled():
        return req
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    schema = {"type": "object"} if kind == "json_object" else \
        response_format["json_schema"]["schema"] if kind == "json_schema" else None
    names = [t["name"] for t in tools or [] if isinstance(t, dict) and isinstance(t.get("name"), str)]
    names = list(dict.fromkeys(names))
    strict = {n: s for n, s in strict_tool_schemas(raw_tools).items() if n in names} if names else {}
    if MARKUP is None:
        if names and schema is not None:            # a call's markup is not known: the reply stays free for one
            return req
        strict = {}
    if schema is None and not strict:
        return req
    if strict and any(t.get("namespace") for t in tools if isinstance(t, dict)):
        print("[strata] strict tools with namespaces: their calls are checked once written, not held to the schema while "
              "written", flush=True)
        strict = {}
        if schema is None:
            return req
    req = {k: v for k, v in req.items() if k != "strata_unheld"}
    try:
        table, later = compiled(schema, names, strict, MARKUP, MARKUP and MARKUP.get("param_kind"))
    except TooMuch as e:
        print(f"[strata] {what if schema is not None else 'strict tools'}: the schema is not enforced while the reply is "
              f"written ({e.log}); the finished reply is checked", flush=True)
        return {**req, "strata_unheld": Unheld(e)}
    except Impossible as e:
        raise ValueError(f"{what}: {e}") from None
    if later:
        print(f"[strata] {what if schema is not None else 'strict tools'}: {', '.join(later)}: checked once the reply is "
              "finished; the rest of the schema is enforced while it is written", flush=True)
    return {**req, "strata_grammar": table}


def engine_key(sampling, info) -> str:
    """` grammar=<table>` for an engine that takes one, else ""."""
    g = (sampling or {}).get("strata_grammar")
    return f" grammar={g}" if isinstance(g, Compiled) and (info or {}).get("json_grammar") == 1 else ""
