"""1.0: JSON schemas enforced while the reply is written (serve/json_grammar.py, tools/v41/engine/ds41_grammar.hpp).

    python -m unittest serve.test_json_grammar -v

The engine's side runs in test_ds41_grammar (CPU, no model): with its path in DS41_GRAMMAR_TEST the documents below go
through the real matcher, checked against the jsonschema package.  DS41_TOKENIZER_JSON=<tokenizer.json> uses the model's
own vocabulary there instead of a small made-up one; DS41_GRAMMAR_ROUNDS=<n> runs more random schemas.
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import struct
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import json_grammar as G
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve

try:
    import jsonschema
except ImportError:
    jsonschema = None

EXE, TOKENIZER = os.environ.get("DS41_GRAMMAR_TEST"), os.environ.get("DS41_TOKENIZER_JSON")
ROUNDS = int(os.environ.get("DS41_GRAMMAR_ROUNDS", "150"))
TEXT, WHOLE = {"type": "string"}, {"type": "integer"}
M = "\uff5cDSML\uff5c"


def kind(schema, name):
    t = (schema.get("properties") or {}).get(name, {}).get("type")
    t = {t} if isinstance(t, str) else set(t or ())
    return "json" if "string" not in t else "text?" if "null" in t else "text"


MARKUP = {"marker": M, "calls_open": f"<{M} calls>", "invoke_open": f"<{M} invoke name=\"", "name_close": '">',
          "param_open": f"<{M} parameter name=\"", "str_true": ' string="true">', "str_false": ' string="false">',
          "param_close": f"</{M} parameter>", "invoke_close": f"</{M} invoke>", "param_kind": kind}


def obj(properties, required=None, **more):
    return {"type": "object", "properties": properties, "required": list(properties) if required is None else required,
            "additionalProperties": False, **more}


class Compile(unittest.TestCase):
    def later(self, schema):
        return G.compile_schema(schema)[1]

    def test_what_is_enforced_leaves_nothing_for_later(self):
        for schema in ({"type": "object"}, obj({"a": TEXT, "b": {"type": ["integer", "null"]}}),
                       obj({"a": {"anyOf": [TEXT, {"type": "array", "items": WHOLE, "minItems": 1, "maxItems": 3}]}}),
                       {"$defs": {"n": obj({"next": {"anyOf": [{"$ref": "#/$defs/n"}, {"type": "null"}]}})}, "$ref": "#/$defs/n"},
                       obj({"a": {"type": "number", "minimum": 0, "exclusiveMaximum": 1}, "b": {"const": 3}}),
                       obj({"a": {"type": "string", "description": "x", "title": "y", "format": "date", "default": "z"}})):
            table, later = G.compile_schema(schema)
            self.assertEqual(later, [])
            self.assertTrue(base64.b64decode(table).startswith(b"G1\n"))
            self.assertIsInstance(table, G.Compiled)

    def test_what_is_not_is_named(self):
        self.assertEqual(self.later(obj({"a": {"type": "string", "pattern": "^x"}, "b": {"type": "number", "multipleOf": 2}})),
                         ["multipleOf", "pattern"])
        self.assertEqual(self.later({"oneOf": [obj({"a": TEXT}), obj({"b": TEXT})]}), ["oneOf (exactly one)"])
        self.assertEqual(self.later(obj({"a": {"oneOf": [TEXT, WHOLE]}})), [])

    def test_nothing_matches(self):
        for schema in (obj({"a": False}), obj({"a": {"type": "string", "enum": [1, 2]}}),
                       obj({"a": {"type": "string", "minLength": 3, "maxLength": 2}}),
                       obj({"a": {"type": "integer", "minimum": 5, "maximum": 4}}),
                       obj({"a": {"type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 2}}),
                       obj({"a": {"type": "array", "items": False, "minItems": 1}}), obj({}, ["a"]),
                       {"$defs": {"n": obj({"next": {"$ref": "#/$defs/n"}})}, "$ref": "#/$defs/n"},
                       {"allOf": [obj({"a": TEXT}), obj({"b": TEXT})]}):
            with self.assertRaises(G.Impossible, msg=str(schema)):
                G.compile_schema(schema)

    def test_limits(self):
        deep = TEXT
        for _ in range(150):
            deep = {"type": "array", "items": deep}
        wide = {"type": "object", "properties": {f"p{i}": TEXT for i in range(200)}}
        union = {"allOf": [{"anyOf": [obj({f"a{i}{j}": TEXT}) for j in range(12)]} for i in range(12)]}
        many = obj({f"x{i}": obj({f"y{j}": {"type": "string", "maxLength": i * 100 + j} for j in range(100)}) for i in range(100)})
        for schema in (obj({"a": deep}), wide, union, many, obj({"a": {"enum": [f"v{i}" for i in range(5000)]}}),
                       obj({"a": {"$ref": "#anchor"}})):
            began = time.monotonic()
            with self.assertRaises(G.TooMuch, msg=str(schema)[:80]):
                G.compile_schema(schema)
            self.assertLess(time.monotonic() - began, 3)

    def test_beside_a_reference(self):
        # draft 7: the words beside a $ref say nothing.  From 2019-09 on both hold, and here nothing fits the two
        s = obj({"x": {"$ref": "#/definitions/a", "additionalProperties": False}}, definitions={"a": obj({"q": WHOLE})})
        for uri in ("http://json-schema.org/draft-07/schema#", "http://json-schema.org/draft-04/schema"):
            G.compile_schema({**s, "$schema": uri})
        for uri in ("https://json-schema.org/draft/2020-12/schema", None, 7):
            with self.assertRaises(G.Impossible):
                G.compile_schema({**s, "$schema": uri})

    def test_a_number_of_400_digits(self):
        big = 10 ** 400
        G.compile_schema(obj({"a": {"type": "integer", "maximum": big}, "b": {"type": "number", "minimum": -big}, "c": {"enum": [big, 1]}}))
        with self.assertRaises(G.Impossible):
            G.compile_schema(obj({"a": {"type": "number", "minimum": big, "maximum": 1}}))

    def test_a_reference_loop_ends(self):
        for schema in ({"$ref": "#"}, {"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"},
                       {"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "object"}]}}, "$ref": "#/$defs/a"}):
            G.compile_schema(schema)

    def test_bad_schemas_are_value_errors(self):
        for schema in (obj({"a": {"type": "text"}}), obj({"a": {"$ref": "#/$defs/none"}}), obj({"a": {"$ref": "http://x/y"}}),
                       {"type": "object", "properties": []}, obj({"a": {"anyOf": []}}), obj({"a": 5}),
                       obj({"a": {"type": "string", "maxLength": "3"}}), obj({"a": {"enum": 3}})):
            with self.assertRaises(ValueError, msg=str(schema)):
                G.compile_schema(schema)

    def test_the_same_schema_is_compiled_once(self):
        schema = obj({"once": TEXT})
        a = G.compiled(schema, [], {}, None, None)
        with mock.patch.object(G, "compile_schema", side_effect=AssertionError):
            self.assertIs(G.compiled(json.loads(json.dumps(schema)), [], {}, None, None), a)


class Attach(unittest.TestCase):
    FORMAT = {"type": "json_schema", "json_schema": {"name": "a", "schema": obj({"a": TEXT})}}

    def test_a_request_without_a_format_is_untouched(self):
        req = {"messages": [], "tools": [{"name": "f"}]}
        for fmt in (None, {"type": "text"}):
            self.assertIs(G.attach(req, fmt, [{"name": "f"}], req["tools"]), req)

    def test_off_switch(self):
        req = {}
        with mock.patch.dict(os.environ, {"STRATA_JSON_GRAMMAR": "0"}):
            self.assertIs(G.attach(req, self.FORMAT), req)
        self.assertIn("strata_grammar", G.attach(req, self.FORMAT))

    def test_only_an_engine_that_says_so_gets_it_and_no_client_can_send_one(self):
        req = G.attach({}, self.FORMAT)
        self.assertTrue(G.engine_key(req, {"json_grammar": 1}).startswith(" grammar="))
        self.assertEqual(G.engine_key(req, {}), "")
        self.assertEqual(G.engine_key({"strata_grammar": "x\nQUIT"}, {"json_grammar": 1}), "")
        self.assertRegex(G.engine_key(req, {"json_grammar": 1}), r"^ grammar=[A-Za-z0-9+/]+=*$")

    def test_too_much_falls_back_with_a_line(self):
        wide = {"type": "object", "properties": {f"p{i}": TEXT for i in range(200)}}
        req = {}
        with mock.patch("builtins.print") as said:
            self.assertEqual(list(G.attach(req, {"type": "json_schema", "json_schema": {"schema": wide}})), ["strata_unheld"])
        self.assertIn("not enforced", said.call_args[0][0])

    def test_tools(self):
        raw = [{"type": "function", "function": {"name": "f", "strict": True, "parameters": obj({"a": TEXT})}},
               {"type": "function", "function": {"name": "g", "parameters": obj({})}}]
        flat = [t["function"] for t in raw]
        req = {}
        self.assertIs(G.attach(req, None, flat, raw), req)            # no markup known: strict calls are only checked
        self.assertIs(G.attach(req, self.FORMAT, flat, raw), req)     # ... and a format leaves room for a call
        with mock.patch.object(G, "MARKUP", MARKUP):
            table = base64.b64decode(G.attach(req, None, flat, raw)["strata_grammar"]).decode()
            self.assertIn("\nroot -1 0 1\ntools 2\n", table)
            table = base64.b64decode(G.attach(req, self.FORMAT, flat, raw)["strata_grammar"]).decode()
            self.assertRegex(table, r"\nroot 0 1 0\ntools 2\n")
            self.assertIs(G.attach(req, None, flat, raw[1:]), req)    # no strict tool


class Http(unittest.TestCase):
    """The table reaches the engine's sampling on each API, and a cut reply is still refused."""

    def setUp(self):
        test = self

        class Engine(MockEngine):
            info = {"json_grammar": 1}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                test.key = G.engine_key(sampling, self.info)
                return super().generate(ids, max_new, sampling, cancel, embeddings)

        self.key = None
        tok = ByteTokenizer()
        self.svc = Service(Engine(tok, '{"a":"x"}', max_context=16384), tok,
                           ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(lambda: (self.httpd.shutdown(), self.httpd.server_close()))

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    SCHEMA = obj({"a": TEXT})
    BODIES = {
        "/v1/chat/completions": {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none",
                                 "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": SCHEMA}}},
        "/v1/responses": {"input": "x", "reasoning": {"effort": "none"},
                          "text": {"format": {"type": "json_schema", "name": "n", "schema": SCHEMA}}},
        "/v1/messages": {"messages": [{"role": "user", "content": "x"}], "max_tokens": 200, "thinking": {"type": "disabled"},
                         "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}},
        "/api/chat": {"messages": [{"role": "user", "content": "x"}], "stream": False, "think": False, "format": SCHEMA}}

    def test_every_api(self):
        for path, body in self.BODIES.items():
            with self.subTest(path):
                self.key = None
                code, reply = self.post(path, body)
                self.assertEqual(code, 200, reply)
                self.assertEqual(self.key, " grammar=" + G.compile_schema(self.SCHEMA)[0])

    def test_a_client_is_told_when_its_schema_was_not_enforced(self):
        engine, whole = self.svc.engine, self.svc.engine.script
        plain = engine.generate

        def generate(*a, **k):
            try:
                yield from plain(*a, **k)
            finally:
                engine.last = {"generated": 3, "grammar_off": True}

        for path, body in self.BODIES.items():
            with self.subTest(path):
                self.assertNotIn("strata_format", self.post(path, {**body, "strata_unheld": "x"})[1])
                with mock.patch.object(G, "compiled", side_effect=G.TooMuch("it is nested too deeply")):
                    self.assertIn("nested", self.post(path, body)[1]["strata_format"]["reason"])
                with mock.patch.object(engine, "generate", generate):
                    code, reply = self.post(path, body)
                    self.assertEqual((code, reply["strata_format"]["enforced"]), (200, False))
                    engine.script = whole[:4] + whole[-1:]
                    code, reply = self.post(path, body)
                    self.assertIn("was not enforced", json.dumps(reply))
                    self.assertGreaterEqual(code, 400)
                    engine.script = whole

    def test_the_done_line(self):
        e = StrataEngine.__new__(StrataEngine)
        for end, off in (("", None), (" grammar=off", True)):
            e._parse_done("DONE 3 9 1.0 2.0 stop 0 0 5 7 8 0 0 0 4" + end)
            self.assertEqual((e.last["prompt_read"], e.last.get("grammar_off")), (4, off))

    def test_without_a_format_nothing_is_sent(self):
        body = dict(self.BODIES["/v1/chat/completions"])
        del body["response_format"]
        self.assertEqual(self.post("/v1/chat/completions", {**body, "strata_grammar": "RzE="})[0], 200)
        self.assertEqual(self.key, "")

    def test_a_cut_reply_is_not_passed_as_valid(self):
        code, reply = self.post("/v1/chat/completions", {**self.BODIES["/v1/chat/completions"], "max_tokens": 5})
        self.assertEqual(code, 502)
        self.assertIn("incomplete", reply["error"]["message"])

    def test_nothing_matches_is_a_400(self):
        bad = obj({"a": {"type": "string", "minLength": 3, "maxLength": 2}})
        body = {**self.BODIES["/v1/chat/completions"], "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": bad}}}
        code, reply = self.post("/v1/chat/completions", body)
        self.assertEqual(code, 400)
        self.assertIn("accepts nothing", reply["error"]["message"])

    def test_the_gen_line(self):
        sent = []

        class Pipe:
            write, flush = sent.append, staticmethod(lambda: None)

        for info, want in (({"json_grammar": 1}, True), ({}, False)):
            e = StrataEngine.__new__(StrataEngine)
            e.info, e.batch, e.silence_s = info, 0, 0
            e.proc = mock.Mock(stdin=Pipe)
            sent.clear()
            with mock.patch.object(StrataEngine, "alive", return_value=True):
                gen = e.generate([1, 2], 5, G.attach({"temperature": 0.5}, Attach.FORMAT), mock.Mock())
                try:
                    next(gen)
                except Exception:       # there is no engine to answer
                    pass
            self.assertRegex(sent[0], r"^GEN 5 temperature=0\.5" + (r" grammar=\S+" if want else "") + r" 1,2\n$")


# ------------------------------------------------------------------------------------------------ with the matcher
def vocabulary():
    """[(kind, bytes)]: 0 text, 1 the DSML marker, 2 control; the tool wants <think>, </think>, <eos> first."""
    out = [(2, b"<think>"), (2, b"</think>"), (2, b"<eos>"), (1, M.encode())]
    if not TOKENIZER:
        rng = random.Random(3)
        have = {bytes([b]) for b in range(256)}
        al = '""{}[],:: \n\\nu0123de-.+abr\u00e9dl<x/>\u4e2d'
        while len(have) < 3000:
            have.add("".join(rng.choice(al) for _ in range(rng.randint(2, 6))).encode())
        return out + [(0, t) for t in sorted(have)]
    extra, spell = 256, {}
    for b in range(256):
        same = 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b
        spell[chr(b if same else extra)] = b
        extra += not same
    tok = json.loads(Path(TOKENIZER).read_text(encoding="utf-8"))
    added = {t["id"] for t in tok["added_tokens"]}
    for t, i in sorted(tok["model"]["vocab"].items(), key=lambda x: x[1]):
        if i not in added:
            out.append((0, bytes(spell[c] for c in t)))
    return out


class Matcher:
    def __init__(self):
        self.p = subprocess.Popen([EXE, "--pipe"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with tempfile.NamedTemporaryFile(delete=False) as f:
            for k, t in vocabulary():
                f.write(struct.pack("<BI", k, len(t)) + t)
        self.vocab = self.ask("V " + f.name)
        os.unlink(f.name)

    def ask(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        said = self.p.stdout.readline().strip()
        if not said:
            raise RuntimeError(f"the test program ended ({self.p.wait(10)}) at {line[:300]}")
        return said

    def grammar(self, *a, **k):
        table, later = G.compile_schema(*a, **k)
        said = self.ask("G " + table)
        assert said == "ok", said
        return later

    def takes(self, text, tokens=False):
        return self.ask(("K " if tokens else "D ") + (text.encode("utf-8", "surrogatepass").hex() or "-")).split()[0] == "1"

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)
        self.p.stdout.close()


def random_schema(r, depth=0):
    """A schema of supported parts, now and then odd ones (empty, contradictory, recursive)."""
    k = r.choice(("string", "integer", "number", "boolean", "null", "enum", "const", "any", "ref") +
                 (("object",) * 4 + ("array",) * 3 + ("anyOf",) * 2 + ("allOf", "types") if depth < 3 else ()))
    if k == "string":
        s = {"type": "string"}
        if r.random() < .3:
            s["minLength"] = r.randint(0, 3)
        if r.random() < .3:
            s["maxLength"] = r.randint(2, 6)
        return s
    if k in ("integer", "number"):
        s = {"type": k}
        a, b = sorted(r.choice((-250, -7, -1, 0, 0, 1, 3, 12, 99, 100, 4096, 2 ** 53)) for _ in range(2))
        if k == "number":
            a, b = a + r.choice((0, .5, .125)), b + r.choice((0, .5, .75))
        if r.random() < .4:
            s[r.choice(("minimum", "exclusiveMinimum"))] = a
        if r.random() < .4:
            s[r.choice(("maximum", "exclusiveMaximum"))] = b
        return s
    if k == "enum":
        return {"enum": r.sample(["red", "re", "gr\u00fcn", "a\"b", "x\\y", "", 1, 12, 120, -3, 2.5, True, None], r.randint(1, 5))}
    if k in ("boolean", "null"):
        return {"type": k}
    if k == "const":
        return {"const": r.choice(["v", 7, False, None])}
    if k == "any":
        return r.choice(({}, True))
    if k == "ref":
        return {"$ref": r.choice(("#/$defs/leaf", "#/$defs/tree"))}
    if k == "object":
        names = r.sample(["a", "ab", "abc", "name", "x y", "\u00e4", "q't", "n", "id"], r.randint(0, 5))
        s = {"type": "object", "properties": {n: random_schema(r, depth + 1) for n in names},
             "required": [n for n in names if r.random() < .5]}
        more = r.choice((None, False, False, True, {"type": "integer"}))
        if more is not None:
            s["additionalProperties"] = more
        return s
    if k == "array":
        s = {"type": "array", "items": random_schema(r, depth + 1)}
        if r.random() < .4:
            s["minItems"] = r.randint(0, 2)
        if r.random() < .4:
            s["maxItems"] = r.randint(1, 4)
        if r.random() < .2:
            s["prefixItems"] = [random_schema(r, depth + 1) for _ in range(r.randint(1, 2))]
        return s
    if k == "types":
        return {"type": r.sample(["string", "integer", "null", "boolean", "array"], 2)}
    return {k: [random_schema(r, depth + 1) for _ in range(r.randint(2, 3))]}


def random_value(r, schema, root, depth=0):
    """A value that often matches."""
    if schema is True or schema == {} or depth > 7:
        return r.choice((1, "t", None, [], {}, {"z": [1, {}]}, True, -2.5))
    if "$ref" in schema:
        return random_value(r, root["$defs"][schema["$ref"].rsplit("/", 1)[1]], root, depth + 1)
    for k in ("anyOf", "allOf"):
        if k in schema:
            return random_value(r, r.choice(schema[k]), root, depth + 1)
    if "enum" in schema:
        return r.choice(schema["enum"])
    if "const" in schema:
        return schema["const"]
    t = schema["type"]
    t = r.choice(t) if isinstance(t, list) else t
    if t == "string":
        n = r.randint(schema.get("minLength", 0), max(schema.get("maxLength", 9), schema.get("minLength", 0)))
        return "".join(r.choice('ab "\\\n/{}[]<\u00e9\u4e2d\U0001f600') for _ in range(n))
    if t in ("integer", "number"):
        ends = [schema[k] for k in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum") if k in schema] or [0]
        v = r.choice(ends) + r.choice((0, 0, 1, -1, 5, -5, 60))
        return int(v) if t == "integer" else r.choice((v, round(v + .25, 3), round(v - .001, 3)))
    if t == "boolean":
        return r.random() < .5
    if t == "null":
        return None
    if t == "array":
        n = r.randint(schema.get("minItems", 0), max(schema.get("minItems", 0), schema.get("maxItems", 3)))
        pre = schema.get("prefixItems", [])
        return [random_value(r, pre[i] if i < len(pre) else schema.get("items", True), root, depth + 1) for i in range(n)]
    out = {n: random_value(r, s, root, depth + 1) for n, s in schema.get("properties", {}).items()
           if n in schema.get("required", ()) or r.random() < .5}
    if schema.get("additionalProperties") is not False and r.random() < .3:
        out[r.choice(("z", "ab", "na", "other"))] = 5
    items = list(out.items())
    r.shuffle(items)
    return dict(items)


def broken(r, v):
    """`v` with one thing changed."""
    if isinstance(v, dict) and v and r.random() < .8:
        k = r.choice(list(v))
        how = r.randrange(3)
        if how == 0:
            return {n: x for n, x in v.items() if n != k}
        if how == 1:
            return {**v, "zz": 1}
        return {**v, k: broken(r, v[k])}
    if isinstance(v, list) and v and r.random() < .8:
        i = r.randrange(len(v))
        return r.choice((v[:i] + v[i + 1:], v + [v[i]], v[:i] + [broken(r, v[i])] + v[i + 1:]))
    return r.choice(("s", 3, None, True, [], {}, 1.5, "longer than most"))


def written(r, v):
    """JSON text in one of the usual styles.  (Names and enum values have one spelling in the grammar: characters as they are.)"""
    style = r.choice(({"separators": (",", ":")}, {}, {"indent": 2}, {"indent": 4}, {"indent": "\t"}))
    return json.dumps(v, ensure_ascii=False, **style)


def strict_json(text):
    def pairs(items):
        assert len({k for k, _ in items}) == len(items), "a key twice"
        return dict(items)
    return json.loads(text, object_pairs_hook=pairs)


@unittest.skipUnless(EXE and jsonschema, "DS41_GRAMMAR_TEST names no test program (or jsonschema is not installed)")
class WithMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Matcher()

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def check(self, yes=(), no=()):
        for t in yes:
            self.assertTrue(self.m.takes(t), f"refused: {t!r}")
            self.assertTrue(self.m.takes(t, tokens=True), f"refused as tokens: {t!r}")
        for t in no:
            self.assertFalse(self.m.takes(t), f"taken: {t!r}")
            self.assertFalse(self.m.takes(t, tokens=True), f"taken as tokens: {t!r}")

    def test_json(self):
        self.m.grammar({"type": "object"})
        self.check(['{}', '{ }', '{"a": 1}', '\n\n{"a": [1, 2.5e-3, -0.0, "x"], "b": {"a": null}}', '{"a":"\\u00e9\\ud83d\\ude00\\n"}',
                    '{\n  "a": [\n    1,\n    2\n  ]\n}', '{"":0}'],
                   ['', '{', '[]', '"a"', '{"a":1}x', '{"a":1} ', '{"a" :1}', "{'a':1}", '{"a":01}', '{"a":1.}', '{"a":+1}', '{"a":NaN}',
                    '{"a":1,}', '{,}', '{"a":1,"a":2}', '{"a":"\n"}', '{"a":"\\x"}', '{"a":"\\ud83d"}', '{"a":"\\ude00"}', '{"a":"\udc80"}',
                    '{"a":   1}', '{\n\n\n"a":1}', '{"a":tru}', '{"a":1e999}', "```json\n{}\n```", '{"a\\n":1}', '{"a":[1 2]}'])
        self.assertFalse(self.m.takes('{"a":' * 70 + "1" + "}" * 70))
        self.assertTrue(self.m.takes('{"a":' * 64 + "1" + "}" * 64))

    def test_numbers(self):
        s = obj({"i": {"type": "integer", "minimum": -12, "maximum": 105}}, [], additionalProperties=False)
        self.m.grammar(s)
        for i in range(-130, 1200):
            self.assertEqual(self.m.takes(f'{{"i":{i}}}'), -12 <= i <= 105, i)
        self.check(no=['{"i":1.0}', '{"i":-0}', '{"i":1e1}'])
        for lo, hi, xlo, xhi in ((0, 1, False, True), (-.5, .25, True, False), (99.5, 100.5, False, False), (1e-3, 2e-3, False, False), (-3, -2, True, True)):
            s = {"type": "number", "exclusiveMinimum" if xlo else "minimum": lo, "exclusiveMaximum" if xhi else "maximum": hi}
            self.m.grammar(obj({"x": s}))
            ok = jsonschema.Draft202012Validator(s)
            for t in ["0", "0.0", "1", "0.9999999", "0.25", "0.250001", "-0.5", "-0.4999", "-0.50001", "99.5", "99.49", "100", "100.5", "100.51", "1000",
                      "0.001", "0.0015", "0.002", "0.0021", "-2", "-2.5", "-3", "-2.999999999999"]:
                self.assertEqual(self.m.takes('{"x":' + t + "}"), ok.is_valid(json.loads(t)), (s, t))

    def test_enum(self):
        self.m.grammar(obj({"e": {"enum": [1, 12, "gr\u00fcn", [1, "a"], {"k": None}]}}))
        self.check(['{"e":1}', '{"e":12}', '{"e": "gr\u00fcn"}', '{"e":[1,"a"]}', '{"e":{"k":null}}'],
                   ['{"e":2}', '{"e":122}', '{"e":"gr"}', '{"e":[1]}', '{"e":{}}'])

    def test_names(self):
        self.m.grammar(obj({'q"t\\': WHOLE, "ab": WHOLE, "abc": WHOLE, "": WHOLE}, ["ab"]))
        self.check(['{"ab":1}', '{"abc":1,"ab":1,"":3,"q\\"t\\\\":2}'],
                   ['{"abc":1}', '{"ab":1,"ab":2}', '{"a":1,"ab":1}', '{"abcd":1,"ab":1}', '{"ab":1,"q":2}'])
        self.m.grammar({"type": "object", "properties": {"ab": TEXT, "no": False}, "additionalProperties": WHOLE})
        self.check(['{"a":1,"abc":2,"ab":"x"}', '{"nob":1}'],
                   ['{"ab":1}', '{"no":1}', '{"a":"x"}', '{"a":1,"a":2}', '{"a\\u0062":1}'])

    def test_an_object_of_many_names_stays_held(self):
        self.m.grammar({"type": "object", "additionalProperties": {"enum": ["T", "F"]}})
        names = ", ".join(f'"note_{i:03d}": "T"' for i in range(400))
        self.assertTrue(self.m.takes("{" + names + "}", tokens=True))
        for end in (', "z": "X"}', ', "note_007": "F"}', "}}"):
            self.assertFalse(self.m.takes("{" + names + end, tokens=True), end)

    def test_a_long_list_stays_held(self):
        # each bounded decimal costs a mask of its own
        row = obj({"id": WHOLE, "score": {"type": "number", "minimum": 0, "maximum": 1}})
        self.m.grammar(obj({"rows": {"type": "array", "items": row}}))
        text = '{"rows": [' + ", ".join(f'{{"id": {i}, "score": {i / 1009:.4f}}}' for i in range(400))
        self.assertTrue(self.m.takes(text + "]}", tokens=True))
        self.assertFalse(self.m.takes(text + ', {"id": 1, "score": 2.5}]}', tokens=True))

    def test_lengths_count_characters(self):
        self.m.grammar(obj({"s": {"type": "string", "minLength": 2, "maxLength": 3}}))
        self.check(['{"s":"ab"}', '{"s":"\u4e2d\U0001f600\u00e9"}', '{"s":"\\n\\ud83d\\ude00"}'],
                   ['{"s":"a"}', '{"s":"abcd"}', '{"s":"\\n\\n\\n\\n"}', '{"s":"\\ud83d\\ude00"}'])

    def test_random_schemas(self):
        r = random.Random(11)
        tried = valid = invalid = finished = walks = 0
        for n in range(ROUNDS):
            props = {k: random_schema(r) for k in ("a", "b", "c")[:r.randint(1, 3)]}
            root = {"type": "object", "properties": props, "required": [k for k in props if r.random() < .7],
                    "$defs": {"leaf": {"type": "integer"}, "tree": {"type": "object", "properties": {
                        "v": {"$ref": "#/$defs/leaf"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/tree"}, "maxItems": 2}},
                        "required": ["v"], "additionalProperties": False}}}
            if r.random() < .7:
                root["additionalProperties"] = False
            check = jsonschema.Draft202012Validator(root)
            try:
                later = self.m.grammar(root)
            except G.Impossible:
                for _ in range(30):
                    self.assertFalse(check.is_valid(random_value(r, root, root)), root)
                continue
            tried += 1
            self.assertEqual(later, [], root)
            for _ in range(25):
                v = random_value(r, root, root)
                for v in (v, broken(r, v)):
                    text = written(r, v)
                    # what the grammar leaves out on purpose: 1.0 for an integer, more than 15 digits
                    if re.search(r"\d\.0\b|\d{15}|e[-+]", text) or not isinstance(v, dict):
                        continue
                    if check.is_valid(v):
                        valid += 1
                        self.assertTrue(self.m.takes(text), (root, text))
                        self.assertTrue(self.m.takes(text, tokens=True), (root, text))
                    else:
                        invalid += 1
                        self.assertFalse(self.m.takes(text), (root, text))
            for seed in range(4):
                said, text = self.m.ask(f"R {n * 10 + seed} 160").split(" ", 1)
                self.assertNotEqual(said, "bad", (root, text))
                walks += 1
                if said == "done":
                    finished += 1
                    text = bytes.fromhex(text).decode("utf-8")
                    value = strict_json(text)
                    self.assertIsNone(next(check.iter_errors(value), None), (root, text))
            if n % (100 if TOKENIZER else 5) == 0:
                self.assertRegex(self.m.ask(f"M {n} 60"), "^ok")
        print(f"\n{tried} schemas: {valid} valid documents taken, {invalid} invalid refused, {finished} of {walks} random replies "
              "finished and valid")
        self.assertGreater(min(valid, invalid, finished), ROUNDS)

    def test_tools(self):
        strict = {"f": obj({"path": TEXT, "n": {"type": ["integer", "null"]}, "mode": {"type": "string", "enum": ["r", "rw"]},
                            "tag": {"type": "string", "maxLength": 4}}, ["path"])}
        self.assertEqual(self.m.grammar(None, ["f", "free"], strict, MARKUP, kind), [])

        def call(name, *params, lead="Words.\n\n"):
            body = "".join(f"<{M} parameter name=\"{k}\" string=\"{s}\">{v}</{M} parameter>\n" for k, s, v in params) or "\n"
            return f"{lead}<{M} calls>\n<{M} invoke name=\"{name}\">\n{body}</{M} invoke>\n</{M} calls>"
        path = ("path", "true", 'a <b> </b> "q" \\ </ \n\u00e9')
        self.check(["Just words, <b>no</b> call.", call("f", path), call("f", ("n", "false", "12"), path), call("free", ("any", "true", "x")),
                    call("f", path, ("mode", "true", "rw"), ("n", "false", "null"), ("tag", "true", "<\u00e9</")), call("free"),
                    call("f", path) + "\n" + call("f", path, lead="")],
                   [call("f"), call("f", ("n", "false", "12")), call("other"), call("f", path, path), call("f", ("path", "false", '"a"')),
                    call("f", path, ("n", "false", "1.5")), call("f", path, ("n", "true", "1")), call("f", path, ("mode", "true", "x")),
                    call("f", path, ("tag", "true", "abcde")), call("f", path, ("more", "true", "x")), call("f", path)[:-40]])
        for seed in range(2 if TOKENIZER else 40):
            self.assertRegex(self.m.ask(f"M {seed} 80"), "^ok")
        self.m.grammar(obj({"a": WHOLE}), ["f"], {}, MARKUP, kind)
        self.check(['{"a": 1}', "\n\n" + call("f", ("x", "true", "1"), lead=""), call("f", ("x", "true", "1")), "words", " <b> {"],
                   ['{"a": "x"}', '{"a": 1} words', "```json\n{}", " `", '\n{"b": 1}', "", "\n"])
        for seed in range(2 if TOKENIZER else 40):
            self.assertRegex(self.m.ask(f"M {seed} 30"), "^ok")


if __name__ == "__main__":
    unittest.main()
