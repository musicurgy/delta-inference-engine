"""Turn-taking (Service.turn_s): an answer that has had its turn is paused at a token boundary while another request
waits, and goes on later.  Here the turn is over after every single token, so every place a pause can fall on is tried:
inside the thinking, a tool call, a character, a tag, a stop string and just before max_tokens.  What each client gets
must be what it gets alone.

    python -m unittest serve.test_turns -v
"""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import serve.helpers as H
import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
THINK = "Let me think \u2014 na\u00efve \U0001f600 first <b> and a < b.\n" * 3
CALL = ("<tool_call>\n<function=read_file>\n<parameter=path>\nC:/d\u00e4ta/\U0001f600.txt\n</parameter>\n</function>\n"
        "</tool_call>")
SCRIPTS = {"ALPHA": THINK + "</think>\n\nAlpha says caf\u00e9 \U0001f468\u200d\U0001f469\u200d\U0001f467 and STO not STOP this.",
           "BRAVO": THINK + "</think>\n\nI look at the file." + CALL,
           "CHARLIE": THINK + "</think>\n\n" + "Charlie writes on and on. " * 6,
           "DELTA": THINK * 3 + "</think>\n\nDelta is done."}
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}]


class GoesOn(MockEngine):
    """A mock that goes on from the tokens already in the prompt, as the real engine does: each request's text is chosen by
    the word in its prompt, and what follows the prompt's "<think>" is what has been written so far.  After an early
    </think> (the thinking budget) it writes its answer.  `legs`: (name, tokens in the prompt, sampling) per call."""

    def __init__(self, tok, delay=0.0, scripts=None):
        super().__init__(tok, "")
        self.delay, self.legs, self.running, self.base = delay, [], 0, {}
        self.texts = scripts or SCRIPTS

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        assert not self.running, "two requests in the engine at once"
        self.running += 1
        try:
            prompt = self.tok.decode(ids)
            name = max(self.texts, key=prompt.rfind)
            base = next((b for b in self.base.get(name, []) if ids[:len(b)] == b), None)
            if base is None:
                base = list(ids)
                self.base.setdefault(name, []).append(base)
            self.legs.append((name, len(ids), dict(sampling or {})))
            text = self.tok.encode(self.texts[name], parse_special=True) + self.tok.encode(server.IM_END, parse_special=True)
            done = ids[len(base):]
            if done != text[:len(done)]:                    # the thinking was closed early
                end = self.tok.encode("</think>\n\n", parse_special=True)
                at = max(i for i in range(len(done)) if done[i:i + len(end)] == end) + len(end)
                start = next(i for i in range(len(text)) if text[i:i + len(end)] == end) + len(end)
                text, done = text[start:], done[at:]
                assert done == text[:len(done)], (self.tok.decode(done), self.tok.decode(text))
            for t in text[len(done):][:max_new]:
                if cancel.is_set():
                    return
                if self.delay:
                    time.sleep(self.delay)
                yield t
        finally:
            self.running -= 1


def ask(name, **more):
    return {"messages": [{"role": "user", "content": f"{name}: say something"}], "max_tokens": 3000, **more}


class Base(unittest.TestCase):
    def start(self, turn_s, delay=0.0, scripts=None, keys="", cost=0.0):
        """`cost` 0: the turn's length does not grow with what a pause costs."""
        for k, v in (("TURN_COST", cost), ("TURN_MIN_LEFT", 1), ("TURN_KEPT_FROM", 0)):
            p = mock.patch.object(server, k, v)
            p.start()
            self.addCleanup(p.stop)
        tok = ByteTokenizer()
        self.engine = GoesOn(tok, delay, scripts)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.turn_s, self.svc.api_key = turn_s, keys
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=120) as f:
            return f.read().decode()

    def together(self, jobs):
        """The answers of (path, body) jobs sent at once: the engine's turn is held until all of them wait."""
        out = [None] * len(jobs)

        def go(i):
            try:
                out[i] = self.post(*jobs[i])
            except Exception as e:  # noqa: BLE001 - shown by the comparison
                out[i] = repr(e)
        self.svc.fifo.acquire()
        threads = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(len(jobs))]
        for i, t in enumerate(threads):
            t.start()
            until = time.monotonic() + 60
            while self.svc.status["queued"] <= i and time.monotonic() < until:
                time.sleep(0.005)
        self.svc.fifo.release()
        for t in threads:
            t.join(120)
        self.assertEqual((self.svc.status["queued"], self.svc.status["busy"], self.svc.paused), (0, False, {}))
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.main_first.line, [])
        return out

    def legs(self, name):
        return [x for x in self.engine.legs if x[0] == name]


def plain(text):
    """An answer without what differs between any two requests: ids, times and the engine's clock."""
    if text.lstrip().startswith("{") and "\n{" not in text.strip():
        docs = [json.loads(text)]
    else:
        docs = []
        for line in text.splitlines():
            line = line.removeprefix("data: ")
            if line.startswith("{"):
                docs.append(json.loads(line))
    drop = {"id", "created", "created_at", "completed_at", "item_id", "response_id", "call_id", "tool_use_id", "timings",
            "signature", "obfuscation", "total_duration", "load_duration", "prompt_eval_duration", "eval_duration"}

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in drop}
        return [clean(v) for v in x] if isinstance(x, list) else x
    return [clean(d) for d in docs]


RESPONSES_TOOL = [{"type": "function", "name": "read_file", "parameters": TOOLS[0]["function"]["parameters"]}]
ANTHROPIC_TOOL = [{"name": "read_file", "input_schema": TOOLS[0]["function"]["parameters"]}]


def jobs(stream):
    """The four kinds of answer on the four APIs."""
    chat = "/v1/chat/completions"
    more = {"stream": stream}
    return [
        [(chat, ask("ALPHA", stop=["STOP"], **more)), (chat, ask("BRAVO", tools=TOOLS, **more)),
         (chat, ask("CHARLIE", **{**more, "max_tokens": 300})), (chat, ask("DELTA", reasoning_budget_tokens=70, **more))],
        [("/v1/messages", ask("ALPHA", stop_sequences=["STOP"], thinking={"type": "enabled", "budget_tokens": 2000}, **more)),
         ("/v1/messages", ask("BRAVO", tools=ANTHROPIC_TOOL, thinking={"type": "enabled", "budget_tokens": 2000}, **more)),
         ("/v1/messages", ask("DELTA", thinking={"type": "enabled", "budget_tokens": 1024}, **{**more, "max_tokens": 200}))],
        [("/v1/responses", {"input": "BRAVO: go", "tools": RESPONSES_TOOL, "max_output_tokens": 3000, **more}),
         ("/v1/responses", {"input": "CHARLIE: go", "max_output_tokens": 300, **more})],
        [("/api/chat", ask("BRAVO", tools=TOOLS, **more)), ("/api/generate", {"prompt": "ALPHA: go", **more}),
         ("/api/chat", ask("CHARLIE", options={"num_predict": 300, "stop": ["on and on"]}, **more))],
        [(chat, ask("BRAVO", tools=TOOLS, **more)), ("/v1/messages", ask("CHARLIE", **more)),
         ("/v1/responses", {"input": "ALPHA: go", "max_output_tokens": 3000, **more}), ("/api/chat", ask("DELTA", **more))]]


class SameAnswers(Base):
    def compare(self, stream):
        self.start(0)
        for group in jobs(stream):
            self.svc.turn_s = 0
            alone = [plain(self.post(*j)) for j in group]
            self.engine.legs.clear()
            self.svc.turn_s = 1e-9
            got = self.together(group)
            for job, a, g in zip(group, alone, got):
                self.assertTrue(a)
                self.assertEqual(plain(g), a, (job[0], job[1]))
            n = [len(self.legs(x)) for x in SCRIPTS if self.legs(x)]
            self.assertGreater(max(n), 100, "the answers did not take turns")

    def test_unstreamed(self):
        self.compare(False)

    def test_streamed(self):
        self.compare(True)

    def test_the_figures_of_a_paused_request(self):
        self.start(1e-9)
        self.together([("/v1/chat/completions", ask("ALPHA")), ("/v1/chat/completions", ask("CHARLIE"))])
        self.assertEqual(self.svc.totals["requests"], 2)
        rows = {h["output_tokens"]: h for h in self.svc.history}
        self.assertEqual(sorted(rows), sorted(len(self.engine.tok.encode(SCRIPTS[x], parse_special=True)) + 1
                                              for x in ("ALPHA", "CHARLIE")))
        for h in rows.values():
            self.assertGreater(h["paused_s"], 0)
            self.assertEqual(h["finish"], "stop")
        self.assertGreater(self.svc.totals["pauses"], 100)


class Turns(Base):
    LONG = {n: n.lower() + " writes. " * 40 for n in ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO")}

    def run_it(self, name, cancel=None, out=None, **sampling):
        """Service.run for one request in a thread; `out` collects its items."""
        out = [] if out is None else out
        ids = self.engine.tok.encode(name)
        cancel = cancel or threading.Event()
        t = threading.Thread(target=lambda: out.extend(self.svc.run(ids, False, None, 3000, sampling, cancel)), daemon=True)
        t.start()
        return t, out

    def until(self, ok, what=""):
        end = time.monotonic() + 60         # (new threads and processes can take seconds while an engine loads)
        while not ok():
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.002)

    def text(self, out):
        return "".join(x.text or "" for k, x in out if k == "event" and x.kind == "content")

    def done(self, out):
        return next(x for k, x in out if k == "done")

    def test_one_user_alone_is_never_paused(self):
        self.start(1e-9, scripts=self.LONG)
        t, out = self.run_it("ALPHA")
        t.join(20)
        self.assertEqual(self.text(out), self.LONG["ALPHA"])
        self.assertEqual(len(self.engine.legs), 1)
        self.assertNotIn("pauses", self.svc.totals)
        self.assertNotIn("paused_s", self.svc.status)
        self.assertNotIn("paused_s", self.svc.history[-1])

    def test_off(self):
        self.start(0, 0.001, self.LONG)
        ts = [self.run_it(n) for n in ("ALPHA", "BRAVO")]
        for t, _ in ts:
            t.join(20)
        self.assertEqual(len(self.engine.legs), 2)

    def test_round_robin_and_a_new_one_goes_first(self):
        self.start(0.1, 0.002, self.LONG)
        a = self.run_it("ALPHA")
        self.until(lambda: self.svc.status.get("generated", 0) > 5)
        b, c = self.run_it("BRAVO"), None
        self.until(lambda: self.svc.main_first.main_waiting == 1)
        c = self.run_it("CHARLIE")
        self.until(lambda: self.legs("BRAVO"))              # ALPHA is paused and waits; CHARLIE waits for its first word
        d = self.run_it("DELTA")
        for t, _ in (a, b, c, d):
            t.join(30)
        order = [x[0] for x in self.engine.legs]
        self.assertEqual(order[:8], ["ALPHA", "BRAVO", "CHARLIE", "DELTA"] + ["ALPHA", "BRAVO", "CHARLIE", "DELTA"])
        for (_, out), n in zip((a, b, c, d), ("ALPHA", "BRAVO", "CHARLIE", "DELTA")):
            self.assertEqual(self.text(out), self.LONG[n])

    def test_a_paused_answer_is_not_overtaken_for_ever(self):
        o = H.MainFirst()
        new = lambda: o.enter(threading.Event(), False)  # noqa: E731
        first = new()
        paused = o.enter(threading.Event(), False, resume=True)
        later = [new() for _ in range(H.OVERTAKEN + 2)]
        self.assertEqual([x for x in o.line if x is not first], later[:H.OVERTAKEN] + [paused] + later[H.OVERTAKEN:])

    def test_cancelled_while_paused(self):
        self.start(0.05, 0.002, self.LONG)
        gone = threading.Event()
        a = self.run_it("ALPHA", gone)
        self.until(lambda: self.svc.status.get("generated", 0) > 5)
        b = self.run_it("BRAVO")
        self.until(lambda: self.svc.paused)
        self.svc.turn_s = 100                               # BRAVO keeps the turn: ALPHA is paused when it is cancelled
        t0 = time.monotonic()
        gone.set()
        a[0].join(5)
        self.assertFalse(a[0].is_alive())
        self.assertLess(time.monotonic() - t0, 1.0)
        done = self.done(a[1])
        self.assertEqual(done["finish"], "cancel")
        self.assertTrue(0 < done["completion_tokens"] < 200)
        self.assertEqual(self.svc.paused, {})
        self.assertTrue(self.svc.status["busy"])            # BRAVO's status is untouched
        b[0].join(20)
        self.assertEqual(self.text(b[1]), self.LONG["BRAVO"])
        self.assertEqual([h["finish"] for h in self.svc.history], ["cancel", "stop"])
        self.assertEqual((self.svc.status["queued"], self.svc.status["busy"]), (0, False))

    def test_the_client_of_a_paused_answer_leaves(self):
        self.start(0.05, 0.002, self.LONG)
        with mock.patch.object(server, "QUEUE_BEAT_S", 0.02):
            run = self.svc.run(self.engine.tok.encode("ALPHA"), False, None, 3000, {}, threading.Event())
            next(run)
            b = self.run_it("BRAVO")
            self.until(lambda: self.svc.main_first.waits())
            item = next(x for x in run if x[0] == "ping")
            self.assertEqual(item, ("ping", "paused"))      # its keep-alives go on
            run.close()
        self.assertEqual((self.svc.paused, self.svc.status["queued"]), ({}, 0))
        b[0].join(20)
        self.assertEqual(self.text(b[1]), self.LONG["BRAVO"])
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual([h["finish"] for h in self.svc.history], ["disconnect", "stop"])

    def test_nothing_unloads_the_model_under_a_paused_answer(self):
        self.start(0.05, 0.002, self.LONG)
        self.engine.unload = lambda: self.fail("unloaded")
        a = self.run_it("ALPHA")
        self.until(lambda: self.svc.status.get("generated", 0) > 5)
        b = self.run_it("BRAVO")
        while a[0].is_alive() or b[0].is_alive():
            self.assertEqual(self.svc.unload() if self.svc.status["busy"] or self.svc.paused else "busy", "busy")
            time.sleep(0.01)
            if self.svc.totals["requests"] == 1:
                break
        a[0].join(20)
        b[0].join(20)

    def test_the_engine_dies_in_the_others_turn(self):
        self.start(0.05, 0.002, self.LONG)
        a = self.run_it("ALPHA")
        self.until(lambda: self.svc.status.get("generated", 0) > 5)
        b = self.run_it("BRAVO")
        self.until(lambda: self.svc.paused)
        starts = []
        self.svc.ensure_loaded = lambda: starts.append(1)   # called before every turn: it starts a dead engine again
        for t in (a[0], b[0]):
            t.join(20)
        self.assertTrue(starts)
        self.assertEqual([self.text(x[1]) for x in (a, b)], [self.LONG["ALPHA"], self.LONG["BRAVO"]])

    def test_a_seed(self):
        """A request's own seed: never paused.  The server's (every sampled request has one): each turn draws anew."""
        self.start(1e-9, 0.001, self.LONG)
        p = mock.patch.dict("os.environ", {"STRATA_SERVE_SEED": "1"})
        p.start()
        self.addCleanup(p.stop)
        ts = [self.run_it("ALPHA", temperature=0.6, seed=7), self.run_it("BRAVO", temperature=0.6),
              self.run_it("CHARLIE", temperature=0)]
        for t, _ in ts:
            t.join(30)
        self.assertEqual([x[2]["seed"] for x in self.legs("ALPHA")], [7])
        seeds = [x[2]["seed"] for x in self.legs("BRAVO")]
        self.assertGreater(len(seeds), 5)
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertTrue(all(0 < s < 2 ** 31 for s in seeds))
        self.assertTrue(all("seed" not in x[2] for x in self.legs("CHARLIE")))

    def test_when_going_on_costs_too_much(self):
        """Short prompts (the engine keeps none under 2,048 tokens) are read again, so their turns are longer; a cost over
        the limit, too many paused answers or too few tokens left: no pause at all."""
        self.start(2.0, cost=10.0)
        svc, o = self.svc, self.svc.main_first
        with mock.patch.object(server, "TURN_KEPT_FROM", 2048), mock.patch.object(server, "TURN_MIN_LEFT", 64):
            self.assertFalse(svc._turn_over(100, 5000, 80, 1000, None))         # nobody waits
            e = o.enter(threading.Event(), False)
            e["away"] = None
            self.assertTrue(svc._turn_over(2.1, 5000, 80, 1000, None))          # the setting, until a pause was measured
            self.assertFalse(svc._turn_over(1.9, 5000, 80, 1000, None))
            self.assertFalse(svc._turn_over(100, 5000, 80, 63, None))           # nearly at max_tokens
            self.assertFalse(svc._turn_over(5, 400, 200, 1000, None))           # 600 tokens to read again: 1.2 s
            self.assertTrue(svc._turn_over(12.1, 400, 200, 1000, None))
            self.assertTrue(svc._turn_over(20.1, 2047, 900, 1000, None))        # any short prompt after 20 s at 45 tok/s
            self.assertFalse(svc._turn_over(100, 2000, 1100, 1000, None))       # 6.2 s: not worth it
            svc.switch_s.extend([0.1, 0.1, 9.0])                                # (one outlier does not decide)
            self.assertTrue(svc._turn_over(2.1, 5000, 80, 1000, None))
            svc.switch_s.extend([1.5] * 9)
            self.assertFalse(svc._turn_over(14, 5000, 80, 1000, None))          # a pause costs 1.5 s: turns of 15 s
            self.assertTrue(svc._turn_over(15.1, 5000, 80, 1000, None))
            self.assertTrue(svc._turn_over(20.1, 5000, 80, 1000, 4.0))          # this one's own cost counts first
            self.assertFalse(svc._turn_over(500, 5000, 80, 1000, 6.1))
            svc.paused = {i: 10 for i in range(server.TURN_PAUSED)}
            self.assertFalse(svc._turn_over(100, 5000, 80, 1000, None))
            svc.paused = {1: server.TURN_PAUSED_TOKENS}
            self.assertFalse(svc._turn_over(100, 5000, 80, 1000, None))
            svc.paused = {}
            e["cancel"].set()
            self.assertFalse(svc._turn_over(100, 5000, 80, 1000, None))         # the one that waited has left
            o.leave(e)

    def test_pictures_and_suggestions_are_not_paused(self):
        self.start(1e-9, 0.001, self.LONG)
        emb = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "emb"
        emb.write_bytes(b"x")

        def pictures():
            self.svc.embeddings.path = str(emb)
            out.extend(self.svc.run(self.engine.tok.encode("ALPHA"), False, None, 3000, {}, threading.Event()))
        out = []
        t = threading.Thread(target=pictures, daemon=True)
        t.start()
        self.until(lambda: self.legs("ALPHA"))
        b = self.run_it("BRAVO")
        t.join(20)
        b[0].join(20)
        self.assertEqual((len(self.legs("ALPHA")), self.text(out)), (1, self.LONG["ALPHA"]))

    def test_a_reply_held_to_a_schema_is_not_paused(self):
        # its grammar would begin anew in the middle of the JSON; an engine that takes no grammar pauses it as before
        from serve import json_grammar
        table = json_grammar.Compiled("RzE=")
        for info, whole in (({"json_grammar": 1}, True), ({}, False)):
            with self.subTest(info=info):
                self.start(1e-9, 0.001, self.LONG)
                self.engine.info = info
                out = []
                t = threading.Thread(target=lambda: out.extend(self.svc.run(
                    self.engine.tok.encode("ALPHA"), False, None, 3000, {"strata_grammar": table}, threading.Event())), daemon=True)
                t.start()
                self.until(lambda: self.legs("ALPHA"))
                b = self.run_it("BRAVO")
                t.join(20)
                b[0].join(20)
                self.assertEqual(self.text(out), self.LONG["ALPHA"])
                self.assertEqual(len(self.legs("ALPHA")) == 1, whole)

    def test_an_engine_that_starts_with_the_request_says_it_then(self):
        # what the engine can do is known once it has started, not when the request is queued
        from serve import json_grammar
        self.start(1e-9, 0.001, self.LONG)
        self.engine.info = {}
        load = self.svc.ensure_loaded

        def loaded():
            load()
            self.engine.info = {"json_grammar": 1}
        self.svc.ensure_loaded = loaded
        out = []
        t = threading.Thread(target=lambda: out.extend(self.svc.run(
            self.engine.tok.encode("ALPHA"), False, None, 3000, {"strata_grammar": json_grammar.Compiled("RzE=")},
            threading.Event())), daemon=True)
        t.start()
        self.until(lambda: self.legs("ALPHA"))
        b = self.run_it("BRAVO")
        t.join(20)
        b[0].join(20)
        self.assertEqual(self.text(out), self.LONG["ALPHA"])
        self.assertEqual(len(self.legs("ALPHA")), 1)

    def test_a_background_response_makes_room(self):
        self.start(0.05, 0.002, self.LONG)
        a = self.run_it("ALPHA", strata_background=True)
        self.until(lambda: self.svc.status.get("generated", 0) > 5)
        b = self.run_it("BRAVO")
        for t, _ in (a, b):
            t.join(20)
        self.assertEqual([x[0] for x in self.engine.legs], ["ALPHA", "BRAVO", "ALPHA"])      # and waits for all of BRAVO
        self.assertEqual(self.text(a[1]), self.LONG["ALPHA"])


class QueueLimit(Base):
    BUSY = [("/v1/chat/completions", ask("ALPHA")), ("/v1/messages", ask("ALPHA")),
            ("/v1/responses", {"input": "ALPHA: go"}), ("/v1/responses", {"input": "ALPHA: go", "background": True}),
            ("/api/chat", ask("ALPHA")), ("/v1/completions", {"prompt": "ALPHA"})]

    def fill(self, n):
        """n requests in the server, none served yet."""
        self.svc.fifo.acquire()
        out = []
        ts = [threading.Thread(target=lambda: out.append(self.post(*self.BUSY[0])), daemon=True) for _ in range(n)]
        for t in ts:
            t.start()
        until = time.monotonic() + 20
        while self.svc.status["queued"] < n and time.monotonic() < until:
            time.sleep(0.005)

        def finish():
            self.svc.fifo.release()
            for t in ts:
                t.join(30)
            self.assertEqual(len(out), n)
        return finish

    def test_full_is_a_429(self):
        self.start(0)
        self.svc.queue_limit = 2
        finish = self.fill(2)
        try:
            for stream in (False, True):
                for path, body in self.BUSY:
                    if stream and body.get("background"):
                        continue
                    with self.assertRaises(urllib.error.HTTPError) as e:
                        self.post(path, {**body, "stream": stream})
                    self.assertEqual((e.exception.code, path), (429, path))
                    self.assertGreater(int(e.exception.headers["Retry-After"]), 0)
                    error = json.loads(e.exception.read())["error"]
                    self.assertIn("2 requests", error if isinstance(error, str) else error["message"])
            self.assertEqual(self.svc.status["queued"], 2)
            self.post("/tokenize", {"content": "x"})            # what needs no turn is still answered
        finally:
            finish()
        self.assertIn("Alpha", self.post(*self.BUSY[0]))        # there is room again
        self.assertEqual(self.svc.in_flight, 0)

    def test_off_by_default(self):
        self.start(0)
        self.assertEqual(self.svc.queue_limit, 0)
        self.fill(12)()

    def test_the_settings(self):
        self.assertEqual(server.seconds_setting({}, "turn_seconds", 2.0), 2.0)
        self.assertEqual(server.seconds_setting({"turn_seconds": 0}, "turn_seconds", 2.0), 0.0)
        for bad in (-1, True, "5", float("inf"), float("nan")):
            with self.assertRaises(SystemExit):
                server.seconds_setting({"turn_seconds": bad}, "turn_seconds", 2.0)
        self.assertEqual(server.queue_limit_setting({}), 0)
        self.assertEqual(server.queue_limit_setting({"queue_limit": 8}), 8)
        for bad in (-1, True, "5", 1.5):
            with self.assertRaises(SystemExit):
                server.queue_limit_setting({"queue_limit": bad})


if __name__ == "__main__":
    unittest.main()
