"""Repetition, frequency and presence penalties: what reaches the engine (serve/penalties.py).  The mock engine only; the
penalties themselves: tools/v41/engine/test_ds41_penalty.cpp."""
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import penalties as P  # noqa: E402
from serve import test_turns as turns  # noqa: E402
from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, StrataEngine, check_request_sampling, sampling_defaults_from_config, serve  # noqa: E402

ON = {"penalties": 1}


def setUpModule():
    P.ENABLED = True


def tearDownModule():
    P.ENABLED = False


class Off(unittest.TestCase):
    """Off is the default, and what a client sends then changes nothing and is never refused."""

    def configured(self, cfg, env=None):
        self.addCleanup(setattr, P, "ENABLED", True)
        with mock.patch.dict(os.environ, {} if env is None else {"STRATA_SAMPLING_PENALTIES": env}), mock.patch("builtins.print") as said:
            if env is None:
                os.environ.pop("STRATA_SAMPLING_PENALTIES", None)
            P.configure(cfg)
        return P.supported(ON), " ".join(str(c.args[0]) for c in said.call_args_list)

    def test_the_switch(self):
        for cfg, env, want in (({}, None, False), (None, None, False), ({"sampling_penalties": False}, None, False), ({"sampling_penalties": True}, None, True),
                               ({"sampling_penalties": "yes"}, None, False), ({}, "1", True), ({"sampling_penalties": True}, "0", False), ({}, "", False)):
            self.assertEqual(self.configured(cfg, env)[0], want, (cfg, env))
        shipped = json.loads((Path(__file__).resolve().parents[1] / "tools/v41/serve/ds41-windows.json").read_text(encoding="utf-8"))
        self.assertIsNot(shipped.get("sampling_penalties"), True)      # (not in the file: it stays as 0.95.1 had it, so git pull goes through where a user edited it)

    def test_as_before(self):
        self.configured({})
        s = {"presence_penalty": 0.5, "repetition_penalty": 1.1}
        self.assertEqual(P.engine_key(s, ON), "")
        for same in (P.without(s, ON), P.going_on(s, 5), P.with_tools(s), P.json_answer(s)):
            self.assertIs(same, s)
        self.assertIn("STRATA_SAMPLING_PENALTIES=1", P.why_not(ON))
        self.assertIn("this engine has no", P.why_not({}))

    def test_config_values_out_of_range(self):
        for on in (False, True):
            cfg = {"sampling": {"presence_penalty": 3, "frequency_penalty": 0.5}, "sampling_penalties": on}
            self.assertEqual(sampling_defaults_from_config(cfg)["presence_penalty"], 3.0)
            said = self.configured(cfg)[1]
            self.assertEqual("presence_penalty=3: 2 is used" in said, on)
            self.assertNotIn("frequency", said)


class Keys(unittest.TestCase):
    def key(self, **s):
        return P.engine_key(s, ON)

    def test_neutral_or_unknown_engine_sends_nothing(self):
        for s in ({}, {"repetition_penalty": 1, "frequency_penalty": 0.0, "presence_penalty": None, "penalty_last_n": 9},
                  {"repetition_penalty": True}):
            self.assertEqual(P.engine_key(s, ON), "")
            self.assertIs(P.going_on(s, 5), s)
        for info in (None, {}, {"penalties": 0}):
            self.assertEqual(P.engine_key({"presence_penalty": 1}, info), "")
        with mock.patch.dict(os.environ, {"STRATA_PENALTIES": "0"}):
            self.assertEqual(self.key(presence_penalty=1), "")

    def test_keys(self):
        self.assertEqual(self.key(repetition_penalty=1.1), " rep_pen=1.1")
        self.assertEqual(self.key(frequency_penalty=0.5, presence_penalty=-1, penalty_last_n=128),
                         " freq_pen=0.5 pres_pen=-1.0 pen_last_n=128")
        self.assertEqual(self.key(presence_penalty=1, penalty_last_n=9, strata_json=True, strata_reply=12),
                         " pres_pen=1.0 pen_last_n=9 pen_answer=0 pen_reply=12")
        self.assertEqual(self.key(presence_penalty=1, strata_json=True), "")         # only the answer has them, and it has none
        self.assertEqual(P.engine_key(P.with_tools({"presence_penalty": 1}), ON), " pres_pen=1.0 pen_tools=1")
        self.assertEqual(self.key(presence_penalty=1, strata_json=1, strata_reply="x 5"), " pres_pen=1.0")

    def test_window(self):
        self.assertEqual(self.key(presence_penalty=1, penalty_last_n=10 ** 9), " pres_pen=1.0 pen_last_n=65536")
        for name in ("penalty_last_n", "repeat_last_n"):            # llama.cpp: 0 = off, -1 = all
            self.assertEqual(self.key(presence_penalty=1, **{name: 0}), "")
            self.assertEqual(self.key(presence_penalty=1, **{name: -1}), " pres_pen=1.0 pen_last_n=65536")
        self.assertEqual(self.key(presence_penalty=1, penalty_last_n=64, repeat_last_n=0), "")   # the config's, the request's
        both = {"presence_penalty": 1, "penalty_last_n": 64, "repeat_last_n": 0}
        check_request_sampling(both)                                                             # a request with both
        self.assertEqual(self.key(**both), " pres_pen=1.0 pen_last_n=64")

    def test_the_gen_line(self):
        sent = []

        class Pipe:
            write, flush = sent.append, staticmethod(lambda: None)

        s = {"temperature": 0.5, "presence_penalty": 0.5}
        for info, sampling, want in (
                (ON, s, "GEN 5 temperature=0.5 pres_pen=0.5 1,2\n"),
                ({}, s, "GEN 5 temperature=0.5 penalty_present=0.5 penalty_last_n=64 1,2\n"),        # as before
                (ON, {"temperature": 0.5}, "GEN 5 temperature=0.5 1,2\n"), ({}, {"temperature": 0.5}, "GEN 5 temperature=0.5 1,2\n")):
            e = StrataEngine.__new__(StrataEngine)
            e.info, e.batch, e.silence_s = info, 0, 0
            e.proc = mock.Mock(stdin=Pipe)
            sent.clear()
            with mock.patch.object(StrataEngine, "alive", return_value=True):
                try:
                    next(e.generate([1, 2], 5, sampling, mock.Mock()))
                except Exception:       # there is no engine to answer
                    pass
            self.assertEqual(sent[0], want)

    def test_out_of_range(self):
        self.assertEqual(self.key(repetition_penalty=0), "")
        self.assertEqual(self.key(repetition_penalty=-1), "")
        self.assertEqual(self.key(repetition_penalty=50, presence_penalty=3, frequency_penalty=-9), " rep_pen=10.0 freq_pen=-2.0 pres_pen=2.0")


class Http(unittest.TestCase):
    def setUp(self):
        test = self

        class Engine(MockEngine):
            info = dict(ON)

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                test.keys.append(P.engine_key(sampling, self.info))
                return super().generate(ids, max_new, sampling, cancel, embeddings)

        self.keys = []
        tok = ByteTokenizer()
        self.svc = Service(Engine(tok, 'hm</think>{"a":"x"}', max_context=16384), tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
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

    SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}
    TALK = {"messages": [{"role": "user", "content": "x"}]}
    BODIES = {   # the request, its JSON format, where the penalties go
        "/v1/chat/completions": (TALK, {"response_format": {"type": "json_object"}}, None),
        "/v1/responses": ({"input": "x"}, {"text": {"format": {"type": "json_schema", "name": "n", "schema": SCHEMA}}}, None),
        "/v1/messages": ({**TALK, "max_tokens": 200}, {"output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}, None),
        "/api/chat": ({**TALK, "stream": False}, {"format": SCHEMA}, "options")}

    def body(self, path, fmt=False, **pen):
        b, f, where = self.BODIES[path]
        return {**b, **(f if fmt else {}), **({where: pen} if where else pen)}

    def test_every_api(self):
        name = {"repeat_penalty": "repeat_last_n", "repetition_penalty": "penalty_last_n"}
        for path in self.BODIES:
            rep = "repeat_penalty" if path.startswith("/api") else "repetition_penalty"
            for fmt in (False, True):
                with self.subTest(path, fmt=fmt):
                    for last in (None, 32):
                        self.keys.clear()
                        code, out = self.post(path, self.body(path, fmt, presence_penalty=0.5, **{rep: 1.1}, **({name[rep]: last} if last else {})))
                        self.assertEqual(code, 200, out)
                        self.assertEqual(self.keys, ["" if fmt and not last else " rep_pen=1.1 pres_pen=0.5" + (" pen_last_n=32" if last else "")
                                                     + (" pen_answer=0" if fmt else "")])

    def test_nothing_is_refused(self):
        for on in (True, False):
            for path in self.BODIES:
                rep = "repeat_penalty" if path.startswith("/api") else "repetition_penalty"
                for pen, want in (({rep: 0}, ""), ({"presence_penalty": 3}, " pres_pen=2.0"), ({"frequency_penalty": -5}, " freq_pen=-2.0"),
                                  ({"presence_penalty": 1, "penalty_last_n": -2}, " pres_pen=1.0 pen_last_n=65536")):
                    with self.subTest(path, pen=pen, on=on), mock.patch.object(P, "ENABLED", on), mock.patch("builtins.print"):
                        self.keys.clear()
                        code, out = self.post(path, self.body(path, **pen))
                        self.assertEqual(code, 200, out)
                        if "penalty_last_n" not in pen or not path.startswith("/api"):
                            self.assertEqual(self.keys, [want if on else ""])

    def test_a_client_cannot_set_the_marks(self):
        for path in self.BODIES:
            with self.subTest(path):
                self.keys.clear()
                marks = {"strata_reply": 9, "strata_json": True, "strata_tools": True}
                self.assertEqual(self.post(path, {**self.body(path, presence_penalty=1), **marks})[0], 200)
                self.assertEqual(self.post(path, self.body(path, presence_penalty=1, **marks))[0], 200)
                self.assertEqual(self.keys, [" pres_pen=1.0"] * 2)

    def test_tools(self):
        tool = {"type": "function", "function": {"name": "f", "description": "d", "parameters": self.SCHEMA}}
        self.assertEqual(self.post("/v1/chat/completions", {**self.TALK, "tools": [tool], "presence_penalty": 1})[0], 200)
        self.assertEqual(self.keys, [" pres_pen=1.0 pen_tools=1"])


class GoingOn(turns.Base):
    """Each further pass of a reply says how many of the prompt's tokens are the reply's own."""

    def passes(self, name):
        legs = self.legs(name)
        first = legs[0][1]
        return [(n - first, s) for _, n, s in legs]

    def test_pauses(self):
        for pen in ({"presence_penalty": 0.5}, {}):
            self.start(1e-9)
            names = list(turns.SCRIPTS)[:2]
            self.together([("/v1/chat/completions", turns.ask(n, **pen)) for n in names])
            for name in names:
                passes = self.passes(name)
                self.assertGreater(len(passes), 3)
                for own, s in passes:
                    self.assertEqual(s.get("strata_reply"), own if pen and own else None)

    def test_a_closed_thinking(self):
        self.start(0)
        name = next(n for n, t in turns.SCRIPTS.items() if "</think>" in t)
        self.post("/v1/chat/completions", turns.ask(name, presence_penalty=0.5, reasoning_budget_tokens=20))
        passes = self.passes(name)
        self.assertEqual(len(passes), 2)
        self.assertGreater(passes[1][0], 20)
        self.assertEqual(passes[1][1]["strata_reply"], passes[1][0])     # the thinking and the server's wrap-up

    def test_a_recovered_loop(self):
        from serve import test_reasoning_loop_recovery as loops
        case = next(c for c in vars(loops).values() if isinstance(c, type) and hasattr(c, "run_case"))
        t = case("run_case")
        t.setUp()
        engine = loops.RecordingEngine(t.tok, [t.loop, "Verified.\n</think>\nComplete solution."])
        svc = Service(engine, t.tok, None)
        svc.reasoning_loop_recovery = True
        with mock.patch("builtins.print"):
            list(svc.run(t.ids, True, [], 40000, {}, threading.Event()))
        own = engine.sampling_calls[1]["strata_reply"]
        self.assertGreater(own, 100)
        self.assertTrue(own % 512 == 0, own)          # every token written before the check, none of the prompt's


if __name__ == "__main__":
    unittest.main()
